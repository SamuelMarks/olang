// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Deterministic `.cmi` / `.ocmi` v2 binary interface codec, `PersistentSigLoader`, and `.ocmt` v2 codec.
//!
//! Provides `O(1)` demand-driven persistent signature loading, canonical OCaml 5.5.2 signature
//! unparsing, and span-indexed [`CompiledTypedArtifact`] serialization.
//! Serializes minimal reachable [`crate::types::SemSig`] + [`crate::types::TypeArena`] subgraphs under [`OCMI_V2_MAGIC`]
//! (`OLANGCMI\x02`) with SHA-256 payload integrity and cross-module nominal [`olang_types::compiler::StampId`] identity,
//! while remaining 100% backward-compatible with legacy [`OCMI_MAGIC`] (`OLANGCMI\x01`) envelopes.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;
use olang_syntax::{
    ast::{
        ClosedFlag, InjectivityFlag, MutableFlag, ParamLabel, PolyVariantKind, PresenceFlag,
        PrivateFlag, Variance, VirtualFlag,
    },
    parser::parse_interface_with_source_map,
};
use olang_types::{
    compiler::{
        ExternalTypeTag, LabelIdent, SkolemId, StampId, SymbolId, TypeLevel, TypeVarId, UpperIdent,
    },
    span::{ByteOffset, SourceSpan},
};
use sha2::{Digest, Sha256};

use crate::{
    checker::TypeChecker,
    modules::check_sig_items,
    resolve::{LexicalEnv, Namespace, SymbolTable},
    types::{
        AtomicFieldFlag, ClassInfo, CtorInfo, CtorPayload, DynamicSlot, ExternalAllocMode,
        ExternalDeclMeta, ExtractedDocstring, FieldInfo, GadtFlag, ImmediateFlag,
        LexicalScopeSnapshot, ModuleSigBody, ObjMethodEntry, ObjRowId, ObjRowState, PolyRowId,
        PolyRowState, PolyTagSpec, PrimTy, SemFunctorParam, SemSig, SemTypeKind, SigId,
        SigModuleEntry, SigOrderedItem, SigValueEntry, SkolemOrigin, Ty, TypeArena, TypeDeclInfo,
        TypeId, TypeScheme, TypeVarState, UnboxedFlag, WeakFlag, builtin_stamps,
    },
};

/// 9-byte binary header magic identifying a clean-room `olang` `.ocmi` v1 interface file.
pub const OCMI_MAGIC: &[u8; 9] = b"OLANGCMI\x01";

/// 9-byte binary header magic identifying a clean-room `olang` `.cmi` / `.ocmi` v2 binary subgraph file.
pub const OCMI_V2_MAGIC: &[u8; 9] = b"OLANGCMI\x02";

/// 9-byte binary header magic identifying a clean-room `olang` `.cmt` / `.ocmt` v2 typed artifact file.
pub const OCMT_V2_MAGIC: &[u8; 9] = b"OLANGCMT\x02";

/// Imported interface assumption entry `(module_name, sha256_digest)` recorded in `.cmi` / `.ocmi` artifacts.
pub type CmiAssumptionEntry = (String, [u8; 32]);

/// On-demand callback loading a missing root module into `(TypeArena, LexicalEnv)` during hydration.
type DemandModuleHook<'a> =
    dyn FnMut(&str, &mut TypeArena, &mut LexicalEnv) -> OlangResult<()> + 'a;

/// Checked little-endian binary writer for `.ocmi` v2 and `.ocmt` v2 payloads.
struct BinWriter {
    /// Accumulated payload bytes.
    buf: Vec<u8>,
}

impl BinWriter {
    /// Creates a new [`BinWriter`] pre-allocated with `capacity` bytes.
    ///
    /// # Arguments
    /// * `capacity` - Initial byte capacity.
    ///
    /// # Returns
    /// Empty [`BinWriter`].
    fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity),
        }
    }

    /// Consumes the writer and returns the encoded byte buffer.
    ///
    /// # Returns
    /// Owned payload byte vector.
    fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    /// Appends a single `u8` tag or flag byte.
    ///
    /// # Arguments
    /// * `val` - Byte value to write.
    fn put_u8(&mut self, val: u8) {
        self.buf.push(val);
    }

    /// Appends a little-endian `u16`.
    ///
    /// # Arguments
    /// * `val` - 16-bit unsigned integer to write.
    fn put_u16(&mut self, val: u16) {
        self.buf.extend_from_slice(&val.to_le_bytes());
    }

    /// Appends a little-endian `u32`.
    ///
    /// # Arguments
    /// * `val` - 32-bit unsigned integer to write.
    fn put_u32(&mut self, val: u32) {
        self.buf.extend_from_slice(&val.to_le_bytes());
    }

    /// Appends a little-endian `u64`.
    ///
    /// # Arguments
    /// * `val` - 64-bit unsigned integer to write.
    fn put_u64(&mut self, val: u64) {
        self.buf.extend_from_slice(&val.to_le_bytes());
    }

    /// Appends a `usize` count or length saturated into a little-endian `u32`.
    ///
    /// # Arguments
    /// * `val` - Length or count value.
    fn put_len(&mut self, val: usize) {
        self.put_u32(u32::try_from(val).unwrap_or(u32::MAX));
    }

    /// Appends a length-prefixed UTF-8 string (`u32_le` byte length followed by UTF-8 bytes).
    ///
    /// # Arguments
    /// * `text` - UTF-8 string slice.
    fn put_str(&mut self, text: &str) {
        let bytes = text.as_bytes();
        self.put_len(bytes.len());
        self.buf.extend_from_slice(bytes);
    }

    /// Appends an optional UTF-8 string (`0` for `None`, `1` + length-prefixed string for `Some`).
    ///
    /// # Arguments
    /// * `opt` - Optional string slice.
    fn put_opt_str(&mut self, opt: Option<&str>) {
        if let Some(s) = opt {
            self.put_u8(1);
            self.put_str(s);
        } else {
            self.put_u8(0);
        }
    }

    /// Appends an optional little-endian `u32` (`0` for `None`, `1` + `u32_le` for `Some`).
    ///
    /// # Arguments
    /// * `opt` - Optional `u32` value.
    fn put_opt_u32(&mut self, opt: Option<u32>) {
        if let Some(v) = opt {
            self.put_u8(1);
            self.put_u32(v);
        } else {
            self.put_u8(0);
        }
    }

    /// Appends a raw 32-byte digest array without length prefix.
    ///
    /// # Arguments
    /// * `digest` - Fixed 32-byte SHA-256 digest.
    fn put_fixed_32(&mut self, digest: &[u8; 32]) {
        self.buf.extend_from_slice(digest);
    }
}

/// Bounds-checked binary cursor for decoding `.ocmi` v2 and `.ocmt` v2 payloads without panics or indexing.
struct BinReader<'a> {
    /// Source artifact path for diagnostic reporting.
    path: &'a Path,
    /// Remaining unread payload slice.
    rest: &'a [u8],
}

impl<'a> BinReader<'a> {
    /// Creates a [`BinReader`] over `bytes` associated with `path`.
    ///
    /// # Arguments
    /// * `path` - Artifact path for diagnostics.
    /// * `bytes` - Payload byte slice.
    ///
    /// # Returns
    /// Initialized [`BinReader`].
    const fn new(path: &'a Path, bytes: &'a [u8]) -> Self {
        Self { path, rest: bytes }
    }

    /// Constructs an [`OlangError::CmiSerialization`] diagnostic for `self.path`.
    ///
    /// # Arguments
    /// * `reason` - Human-readable failure explanation.
    ///
    /// # Returns
    /// Serialization error value.
    fn err(&self, reason: impl Into<String>) -> OlangError {
        OlangError::CmiSerialization {
            path: self.path.to_path_buf(),
            reason: reason.into(),
        }
    }

    /// Consumes exactly `len` bytes from `self.rest` using `split_at_checked`.
    ///
    /// # Arguments
    /// * `len` - Exact byte count to consume.
    /// * `field` - Field label for truncation diagnostics.
    ///
    /// # Returns
    /// Borrowed subslice of length `len`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] if fewer than `len` bytes remain.
    fn take_exact(&mut self, len: usize, field: &'static str) -> OlangResult<&'a [u8]> {
        let Some((head, tail)) = self.rest.split_at_checked(len) else {
            return Err(self.err(format!("truncated binary field '{field}'")));
        };
        self.rest = tail;
        Ok(head)
    }

    /// Reads one `u8` byte.
    ///
    /// # Arguments
    /// * `field` - Field label for diagnostics.
    ///
    /// # Returns
    /// Decoded `u8`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on EOF.
    fn read_u8(&mut self, field: &'static str) -> OlangResult<u8> {
        let Some((&byte, tail)) = self.rest.split_first() else {
            return Err(self.err(format!("truncated binary field '{field}'")));
        };
        self.rest = tail;
        Ok(byte)
    }

    /// Reads a little-endian `u16`.
    ///
    /// # Arguments
    /// * `field` - Field label for diagnostics.
    ///
    /// # Returns
    /// Decoded `u16`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] if fewer than 2 bytes remain.
    fn read_u16(&mut self, field: &'static str) -> OlangResult<u16> {
        let s = self.take_exact(2, field)?;
        Ok(u16::from_le_bytes([
            s.first().copied().unwrap_or(0),
            s.get(1).copied().unwrap_or(0),
        ]))
    }

    /// Reads a little-endian `u32`.
    ///
    /// # Arguments
    /// * `field` - Field label for diagnostics.
    ///
    /// # Returns
    /// Decoded `u32`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] if fewer than 4 bytes remain.
    fn read_u32(&mut self, field: &'static str) -> OlangResult<u32> {
        let s = self.take_exact(4, field)?;
        Ok(u32::from_le_bytes([
            s.first().copied().unwrap_or(0),
            s.get(1).copied().unwrap_or(0),
            s.get(2).copied().unwrap_or(0),
            s.get(3).copied().unwrap_or(0),
        ]))
    }

    /// Reads a little-endian `u64`.
    ///
    /// # Arguments
    /// * `field` - Field label for diagnostics.
    ///
    /// # Returns
    /// Decoded `u64`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] if fewer than 8 bytes remain.
    fn read_u64(&mut self, field: &'static str) -> OlangResult<u64> {
        let s = self.take_exact(8, field)?;
        Ok(u64::from_le_bytes([
            s.first().copied().unwrap_or(0),
            s.get(1).copied().unwrap_or(0),
            s.get(2).copied().unwrap_or(0),
            s.get(3).copied().unwrap_or(0),
            s.get(4).copied().unwrap_or(0),
            s.get(5).copied().unwrap_or(0),
            s.get(6).copied().unwrap_or(0),
            s.get(7).copied().unwrap_or(0),
        ]))
    }

    /// Reads a `u32` count/length and pre-flight validates that `count <= self.rest.len()`.
    ///
    /// Since every encoded vector element or string byte occupies at least 1 byte on the wire,
    /// `count > self.rest.len()` safely rejects forged `u32::MAX` lengths before allocation.
    ///
    /// # Arguments
    /// * `field` - Field label for diagnostics.
    ///
    /// # Returns
    /// Validated `usize` count.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on truncation or out-of-bounds count.
    fn read_count(&mut self, field: &'static str) -> OlangResult<usize> {
        let raw = self.read_u32(field)?;
        let count = usize::try_from(raw).unwrap_or(usize::MAX);
        if count > self.rest.len() {
            return Err(self.err(format!(
                "count {count} exceeds remaining payload ({}) in '{field}'",
                self.rest.len()
            )));
        }
        Ok(count)
    }

    /// Reads a length-prefixed UTF-8 string.
    ///
    /// # Arguments
    /// * `field` - Field label for diagnostics.
    ///
    /// # Returns
    /// Decoded `String`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on truncation or invalid UTF-8.
    fn read_str(&mut self, field: &'static str) -> OlangResult<String> {
        let len = self.read_count(field)?;
        let bytes = self.take_exact(len, field)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|_| self.err(format!("invalid UTF-8 in '{field}'")))
    }

    /// Reads an optional length-prefixed UTF-8 string.
    ///
    /// # Arguments
    /// * `field` - Field label for diagnostics.
    ///
    /// # Returns
    /// Decoded `Option<String>`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on invalid option tag, truncation, or bad UTF-8.
    fn read_opt_str(&mut self, field: &'static str) -> OlangResult<Option<String>> {
        match self.read_u8(field)? {
            0 => Ok(None),
            1 => self.read_str(field).map(Some),
            tag => Err(self.err(format!("invalid option tag {tag} in '{field}'"))),
        }
    }

    /// Reads an optional little-endian `u32`.
    ///
    /// # Arguments
    /// * `field` - Field label for diagnostics.
    ///
    /// # Returns
    /// Decoded `Option<u32>`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on invalid option tag or truncation.
    fn read_opt_u32(&mut self, field: &'static str) -> OlangResult<Option<u32>> {
        match self.read_u8(field)? {
            0 => Ok(None),
            1 => self.read_u32(field).map(Some),
            tag => Err(self.err(format!("invalid option tag {tag} in '{field}'"))),
        }
    }

    /// Reads a fixed 32-byte SHA-256 digest array.
    ///
    /// # Arguments
    /// * `field` - Field label for diagnostics.
    ///
    /// # Returns
    /// 32-byte digest array.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] if fewer than 32 bytes remain.
    fn read_fixed_32(&mut self, field: &'static str) -> OlangResult<[u8; 32]> {
        let slice = self.take_exact(32, field)?;
        let mut out = [0_u8; 32];
        out.copy_from_slice(slice);
        Ok(out)
    }

    /// Asserts that zero unread trailing bytes remain in the payload.
    ///
    /// # Arguments
    /// * `context` - Envelope description for diagnostics.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] if trailing bytes remain.
    fn finish(self, context: &'static str) -> OlangResult<()> {
        if self.rest.is_empty() {
            Ok(())
        } else {
            Err(self.err(format!("unexpected trailing bytes in {context}")))
        }
    }
}

/// Frames `payload` with a 9-byte `magic` header and a 32-byte outer SHA-256 integrity digest.
///
/// # Arguments
/// * `magic` - 9-byte artifact magic constant.
/// * `payload` - Inner binary payload slice.
///
/// # Returns
/// Framed artifact byte vector `[magic (9B) | sha256 (32B) | payload]`.
fn frame_envelope(magic: &[u8; 9], payload: &[u8]) -> Vec<u8> {
    let digest = Sha256::digest(payload);
    let mut out = Vec::with_capacity(magic.len().saturating_add(32).saturating_add(payload.len()));
    out.extend_from_slice(magic);
    out.extend_from_slice(digest.as_slice());
    out.extend_from_slice(payload);
    out
}

/// Verifies the 32-byte outer SHA-256 digest of `after_magic` and returns the inner payload slice.
///
/// # Arguments
/// * `path` - Artifact path for error diagnostics.
/// * `after_magic` - Byte slice immediately following the 9-byte magic header.
/// * `kind_label` - Artifact label (`".ocmi"` or `".ocmt"`).
///
/// # Returns
/// Verified inner payload slice.
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on truncated SHA-256 header or checksum mismatch.
fn verify_sha256_body<'a>(
    path: &Path,
    after_magic: &'a [u8],
    kind_label: &'static str,
) -> OlangResult<&'a [u8]> {
    let Some((expected_sha, payload)) = after_magic.split_at_checked(32) else {
        return Err(OlangError::CmiSerialization {
            path: path.to_path_buf(),
            reason: format!("truncated {kind_label} SHA-256 digest"),
        });
    };
    let actual_sha = Sha256::digest(payload);
    if actual_sha.as_slice() != expected_sha {
        return Err(OlangError::CmiSerialization {
            path: path.to_path_buf(),
            reason: format!("{kind_label} SHA-256 integrity checksum mismatch"),
        });
    }
    Ok(payload)
}

/// Distinguishes `Classes` vs `ClassTypes` namespace for external class stamp resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BinaryClassNamespace {
    /// Value-constructible `class c`.
    Class,
    /// Pure signature `class type ct`.
    ClassType,
}

/// Distinguishes synthetic destructive `with type :=` alias stamps from ordinary nominal/alias stamps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DestructiveAliasMarker {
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

/// Serialized representation of a [`CtorPayload`] using dense subgraph indices.
#[derive(Clone, Debug, PartialEq, Eq)]
enum BinaryCtorPayload {
    /// Nullary constructor (`None`).
    Nullary,
    /// Positional product payload (`Some of 'a`).
    Tuple(Vec<u32>),
    /// Inline record payload (`Node of { x : int }`).
    InlineRecord(Vec<BinaryFieldInfo>),
}

/// Serialized representation of a [`CtorInfo`] inside [`BinarySemSigGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
struct BinaryCtorInfo {
    /// Unqualified constructor identifier.
    name: String,
    /// Stamp table index of `owner_stamp`.
    owner_stamp_idx: u32,
    /// Display name of the owning type.
    owner_name: String,
    /// Variable table indices of `universal_vars`.
    universal_vars: Vec<u32>,
    /// `(source_name, var_idx)` entries for GADT `existential_vars`.
    existential_vars: Vec<(String, u32)>,
    /// Constructor payload shape.
    payload: BinaryCtorPayload,
    /// Type table indices of `ret_args`.
    ret_args: Vec<u32>,
    /// Standard ADT vs GADT flag.
    gadt_flag: GadtFlag,
    /// Runtime constructor tag within its partition.
    runtime_tag: u16,
}

/// Serialized representation of a [`FieldInfo`] inside [`BinarySemSigGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
struct BinaryFieldInfo {
    /// Record field identifier.
    name: String,
    /// Stamp table index of `owner_stamp`.
    owner_stamp_idx: u32,
    /// Display name of the owning record type.
    owner_name: String,
    /// Variable table indices of `type_params`.
    type_params: Vec<u32>,
    /// Type table indices of `owner_args`.
    owner_args: Vec<u32>,
    /// Type table index of `field_ty`.
    field_ty_idx: u32,
    /// Field mutability flag.
    mutability: MutableFlag,
    /// OCaml 5.4 `[@atomic]` field modifier.
    atomic: AtomicFieldFlag,
    /// 0-based physical block slot index.
    slot_index: u32,
}

/// Serialized representation of [`SemTypeKind`] inside [`BinarySemSigGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
enum BinarySemTypeKind {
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

/// Serialized representation of [`TypeDeclInfo`] inside [`BinarySemSigGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
struct BinaryTypeDeclInfo {
    /// Display name of the type declaration.
    display_name: String,
    /// Variable table indices of formal `param_vars`.
    param_vars: Vec<u32>,
    /// Per-parameter variances.
    variances: Vec<Variance>,
    /// Per-parameter injectivity flags.
    injectivities: Vec<InjectivityFlag>,
    /// Optional manifest `ty_idx`.
    manifest: Option<u32>,
    /// Semantic type body kind.
    kind: BinarySemTypeKind,
    /// `Public` vs `Private` representation visibility.
    private_flag: PrivateFlag,
    /// `[@@unboxed]` single-field erasure marker.
    unboxed: UnboxedFlag,
    /// Optional OCaml 5.5 `let type` lexical scope depth.
    local_scope_depth: Option<u32>,
}

/// Serialized stamp slot pairing [`BinaryStampOrigin`] with all [`TypeArena`] side-table metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
struct BinaryStampEntry {
    /// Built-in, local, or external cross-module provenance.
    origin: BinaryStampOrigin,
    /// Optional registered [`BinaryTypeDeclInfo`].
    type_decl: Option<BinaryTypeDeclInfo>,
    /// `[@@immediate]` / `[@@immediate64]` flag.
    immediate_flag: ImmediateFlag,
    /// `(param_idx, constraint_ty_idx)` pairs from `type_param_constraints`.
    type_param_constraints: Vec<(u32, u32)>,
    /// Optional class/class-type parameter variances.
    class_variances: Option<Vec<Variance>>,
    /// Whether marked as a destructive `with type :=` synthetic alias.
    destructive_alias: DestructiveAliasMarker,
    /// Optional creation `TypeLevel` for OCaml 5.5 local `let type` stamps.
    local_stamp_level: Option<u32>,
}

/// Serialized representation of [`TypeVarState`] inside [`BinarySemSigGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BinaryTypeVarState {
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
struct BinarySkolemEntry {
    /// Source-level skolem identifier.
    name: String,
    /// Escape-check lexical/branch scope depth.
    scope_depth: u32,
    /// Skolem origin category.
    origin: SkolemOrigin,
    /// Raw creation `TypeLevel`.
    level: u32,
}

/// Serialized representation of [`PolyTagSpec`] inside [`BinaryPolyRowState`].
#[derive(Clone, Debug, PartialEq, Eq)]
enum BinaryPolyTagSpec {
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

/// Serialized representation of [`PolyRowState`] supporting cyclic equirecursive rows.
#[derive(Clone, Debug, PartialEq, Eq)]
struct BinaryPolyRowState {
    /// `Exact`, `Open`, or `Closed`.
    kind: PolyVariantKind,
    /// Sorted `(tag_name, spec)` pairs.
    tags: Vec<(String, BinaryPolyTagSpec)>,
    /// Sorted lower-bound required tags (`gt_tags`).
    gt_tags: Vec<String>,
    /// Optional explicit `row_tail` `ty_idx`.
    row_tail: Option<u32>,
    /// Optional linked `poly_row_idx`.
    link: Option<u32>,
    /// Raw `TypeLevel`.
    level: u32,
}

/// Serialized representation of [`ObjMethodEntry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BinaryObjMethodEntry {
    /// Method `ty_idx`.
    ty_idx: u32,
    /// `Public` vs `Private` method visibility.
    visibility: PrivateFlag,
}

/// Serialized representation of [`ObjRowState`] supporting cyclic equirecursive object rows.
#[derive(Clone, Debug, PartialEq, Eq)]
struct BinaryObjRowState {
    /// Sorted `(method_name, entry)` pairs.
    methods: Vec<(String, BinaryObjMethodEntry)>,
    /// `Closed` vs `Open`.
    open_flag: ClosedFlag,
    /// Optional explicit `row_tail` `ty_idx`.
    row_tail: Option<u32>,
    /// Optional linked `obj_row_idx`.
    link: Option<u32>,
    /// Raw `TypeLevel`.
    level: u32,
}

/// Serialized representation of [`TypeScheme`].
#[derive(Clone, Debug, PartialEq, Eq)]
struct BinaryTypeScheme {
    /// Quantified variable table indices.
    vars: Vec<u32>,
    /// Body `ty_idx`.
    body_ty_idx: u32,
}

/// Serialized representation of [`ParamLabel`].
#[derive(Clone, Debug, PartialEq, Eq)]
enum BinaryParamLabel {
    /// Positional unlabeled parameter.
    Nolabel,
    /// Labeled `~lbl:` parameter.
    Labeled(String),
    /// Optional `?lbl:` parameter.
    Optional(String),
}

/// Serialized representation of [`Ty`] inside [`BinarySemSigGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
enum BinaryTy {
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

/// Serialized representation of [`ClassInfo`].
#[derive(Clone, Debug, PartialEq, Eq)]
struct BinaryClassInfo {
    /// Stamp table index of `stamp`.
    stamp_idx: u32,
    /// Class or class-type identifier.
    name: String,
    /// Formal bracketed type parameter `var_idx` list.
    type_params: Vec<u32>,
    /// `Concrete` vs `Virtual`.
    virtual_flag: VirtualFlag,
    /// Constructor / object `ty_idx`.
    constructor_ty_idx: u32,
    /// Public methods `(name, ty_idx)`.
    public_methods: Vec<(String, u32)>,
    /// Private methods `(name, ty_idx)`.
    private_methods: Vec<(String, u32)>,
    /// Unimplemented virtual member names.
    virtual_members: Vec<String>,
    /// Instance variables `(name, ty_idx, mutability)`.
    inst_vars: Vec<(String, u32, MutableFlag)>,
}

/// Serialized representation of [`SigOrderedItem`].
#[derive(Clone, Debug, PartialEq, Eq)]
enum BinarySigOrderedItem {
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

/// Serialized representation of [`ModuleSigBody`] preserving all 17 semantic tables.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct BinaryModuleSigBody {
    /// Value specifications `(name, scheme)`.
    values: Vec<(String, BinaryTypeScheme)>,
    /// Type declarations `(name, stamp_idx)`.
    types: Vec<(String, u32)>,
    /// Active constructors `(name, ctor_info)`.
    ctors: Vec<(String, BinaryCtorInfo)>,
    /// Active record fields `(name, field_info)`.
    fields: Vec<(String, BinaryFieldInfo)>,
    /// Nested submodules `(name, stamp_idx, sig_idx)`.
    modules: Vec<(String, u32, u32)>,
    /// Nested module types `(name, sig_idx)`.
    mod_types: Vec<(String, u32)>,
    /// Classes `(name, class_info)`.
    classes: Vec<(String, BinaryClassInfo)>,
    /// Class types `(name, class_info)`.
    class_types: Vec<(String, BinaryClassInfo)>,
    /// Ordered declaration items.
    ordered_items: Vec<BinarySigOrderedItem>,
    /// Runtime physical block slot layout.
    dynamic_slots: Vec<DynamicSlot>,
    /// Per-item byte spans `(ns_tag, name, start_byte, end_byte)`.
    item_spans: Vec<(u8, String, u64, u64)>,
    /// Disambiguation constructor candidate stacks `(name, stack)`.
    ctor_candidates: Vec<(String, Vec<BinaryCtorInfo>)>,
    /// Disambiguation record field candidate stacks `(name, stack)`.
    field_candidates: Vec<(String, Vec<BinaryFieldInfo>)>,
    /// Exported `type +=` extensible constructors.
    ext_ctors: Vec<BinaryCtorInfo>,
    /// Exported `external` C ABI declarations.
    external_decls: Vec<(String, ExternalDeclMeta)>,
    /// Attached `[@@deprecated]` / `[@@alert]` attributes `(ns_tag, name, alerts)`.
    item_alerts: Vec<BinaryItemAlertEntry>,
    /// Extracted `(** ... *)` docstrings `(ns_tag, name, doc)`.
    item_docs: Vec<(u8, String, String)>,
}

/// Serialized `(namespace_tag, item_name, alerts)` entry inside [`BinaryModuleSigBody`].
type BinaryItemAlertEntry = (u8, String, Vec<(String, String)>);

/// Converted candidate stacks and extensible constructors for [`BinaryModuleSigBody`].
struct ConvertedSigCandidates {
    /// Constructor candidate stacks.
    ctor_candidates: Vec<(String, Vec<BinaryCtorInfo>)>,
    /// Record-field candidate stacks.
    field_candidates: Vec<(String, Vec<BinaryFieldInfo>)>,
    /// Extensible constructors.
    ext_ctors: Vec<BinaryCtorInfo>,
}

/// Serialized representation of [`SemFunctorParam`].
#[derive(Clone, Debug, PartialEq, Eq)]
enum BinaryFunctorParam {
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

/// Serialized representation of [`SemSig`].
#[derive(Clone, Debug, PartialEq, Eq)]
enum BinarySemSig {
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
    /// Index of the exported root [`SemSig`] inside `sigs`.
    pub root_sig_idx: u32,
    /// Reachable stamp table with cross-module provenance and type declarations.
    stamps: Vec<BinaryStampEntry>,
    /// Private extensible constructor markers `(stamp_idx, ctor_name)`.
    private_ext_ctors: Vec<(u32, String)>,
    /// Reachable unification variable states.
    vars: Vec<BinaryTypeVarState>,
    /// Reachable skolem constants.
    skolems: Vec<BinarySkolemEntry>,
    /// Reachable polymorphic variant rows (cycle-capable).
    poly_rows: Vec<BinaryPolyRowState>,
    /// Reachable structural object rows (cycle-capable).
    obj_rows: Vec<BinaryObjRowState>,
    /// Reachable [`Ty`] nodes.
    tys: Vec<BinaryTy>,
    /// Reachable [`SemSig`] nodes.
    sigs: Vec<BinarySemSig>,
}

/// Stateful reachability collector extracting a minimal [`BinarySemSigGraph`] from a [`TypeArena`].
struct SubgraphCollector<'a> {
    /// Exporting compilation unit name.
    unit_name: &'a str,
    /// Source [`TypeArena`].
    arena: &'a TypeArena,
    /// Pre-indexed external imported type stamps `stamp -> (module_path, type_name)`.
    ext_types: BTreeMap<StampId, (Vec<String>, String)>,
    /// Pre-indexed external imported module stamps `stamp -> module_path`.
    ext_mods: BTreeMap<StampId, Vec<String>>,
    /// Pre-indexed external imported class/class-type stamps `stamp -> (module_path, name, kind)`.
    ext_classes: BTreeMap<StampId, (Vec<String>, String, BinaryClassNamespace)>,
    /// Locally owned stamps declared inside `root_sig` or its nested signatures/functors.
    local_declared_stamps: BTreeSet<StampId>,
    /// Local submodule and functor parameter names declared inside `root_sig`.
    local_mod_names: BTreeSet<String>,
    /// Memoized `StampId -> stamp_idx`.
    stamp_to_idx: BTreeMap<StampId, u32>,
    /// Memoized `TypeVarId -> var_idx`.
    var_to_idx: BTreeMap<TypeVarId, u32>,
    /// Memoized `SkolemId -> skolem_idx`.
    skolem_to_idx: BTreeMap<SkolemId, u32>,
    /// Memoized canonical `PolyRowId -> poly_row_idx`.
    poly_row_to_idx: BTreeMap<PolyRowId, u32>,
    /// Memoized canonical `ObjRowId -> obj_row_idx`.
    obj_row_to_idx: BTreeMap<ObjRowId, u32>,
    /// Memoized `TypeId -> ty_idx`.
    ty_to_idx: BTreeMap<TypeId, u32>,
    /// Memoized `SigId -> sig_idx`.
    sig_to_idx: BTreeMap<SigId, u32>,
    /// Collected stamp entries.
    stamps: Vec<BinaryStampEntry>,
    /// Collected variable states.
    vars: Vec<BinaryTypeVarState>,
    /// Collected skolem entries.
    skolems: Vec<BinarySkolemEntry>,
    /// Collected polymorphic variant rows.
    poly_rows: Vec<BinaryPolyRowState>,
    /// Collected object rows.
    obj_rows: Vec<BinaryObjRowState>,
    /// Collected type nodes.
    tys: Vec<BinaryTy>,
    /// Collected module signatures.
    sigs: Vec<BinarySemSig>,
}

impl<'a> SubgraphCollector<'a> {
    /// Initializes a [`SubgraphCollector`] and indexes external vs local stamp ownership.
    ///
    /// # Arguments
    /// * `unit_name` - Capitalized exporting unit name.
    /// * `arena` - Shared [`TypeArena`].
    /// * `root_sig` - Exported unit [`SigId`].
    /// * `external_modules` - Optional map of imported root modules (`name -> SigId`).
    ///
    /// # Returns
    /// Ready-to-run [`SubgraphCollector`].
    fn new(
        unit_name: &'a str,
        arena: &'a TypeArena,
        root_sig: SigId,
        external_modules: Option<&BTreeMap<String, SigId>>,
    ) -> Self {
        let mut collector = Self {
            unit_name,
            arena,
            ext_types: BTreeMap::new(),
            ext_mods: BTreeMap::new(),
            ext_classes: BTreeMap::new(),
            local_declared_stamps: BTreeSet::new(),
            local_mod_names: BTreeSet::new(),
            stamp_to_idx: BTreeMap::new(),
            var_to_idx: BTreeMap::new(),
            skolem_to_idx: BTreeMap::new(),
            poly_row_to_idx: BTreeMap::new(),
            obj_row_to_idx: BTreeMap::new(),
            ty_to_idx: BTreeMap::new(),
            sig_to_idx: BTreeMap::new(),
            stamps: Vec::new(),
            vars: Vec::new(),
            skolems: Vec::new(),
            poly_rows: Vec::new(),
            obj_rows: Vec::new(),
            tys: Vec::new(),
            sigs: Vec::new(),
        };
        if let Some(ext_map) = external_modules {
            let mut visited_ext = BTreeSet::new();
            for (mname, &msig) in ext_map {
                if mname != unit_name {
                    collector.index_external_sig(
                        msig,
                        std::slice::from_ref(mname),
                        &mut visited_ext,
                    );
                }
            }
        }
        let mut visited_local = BTreeSet::new();
        collector.index_local_owned_sig(root_sig, &mut visited_local);
        collector
    }

    /// Recursively indexes type, class, and submodule stamps belonging to an external module signature.
    ///
    /// # Arguments
    /// * `sig_id` - External [`SigId`] to inspect.
    /// * `mod_path` - Current module path prefix (`["Base"]`, `["Base", "Sub"]`).
    /// * `visited` - Cycle guard over [`SigId`]s.
    fn index_external_sig(
        &mut self,
        sig_id: SigId,
        mod_path: &[String],
        visited: &mut BTreeSet<SigId>,
    ) {
        if !visited.insert(sig_id) {
            return;
        }
        let Ok(sem) = self.arena.get_sig(sig_id) else {
            return;
        };
        if let SemSig::Structure(body) = sem {
            let path_vec = mod_path.to_vec();
            for (tname, &st) in &body.types {
                if st.raw() >= 100 {
                    self.ext_types
                        .entry(st)
                        .or_insert_with(|| (path_vec.clone(), tname.clone()));
                }
            }
            for (cname, cinfo) in &body.classes {
                if cinfo.stamp.raw() >= 100 {
                    self.ext_classes.entry(cinfo.stamp).or_insert_with(|| {
                        (path_vec.clone(), cname.clone(), BinaryClassNamespace::Class)
                    });
                }
            }
            for (ctname, ctinfo) in &body.class_types {
                if ctinfo.stamp.raw() >= 100 {
                    self.ext_classes.entry(ctinfo.stamp).or_insert_with(|| {
                        (
                            path_vec.clone(),
                            ctname.clone(),
                            BinaryClassNamespace::ClassType,
                        )
                    });
                }
            }
            for (sub_name, sub_entry) in &body.modules {
                let mut sub_path = path_vec.clone();
                sub_path.push(sub_name.clone());
                if sub_entry.stamp.raw() >= 100 {
                    self.ext_mods
                        .entry(sub_entry.stamp)
                        .or_insert_with(|| sub_path.clone());
                }
                self.index_external_sig(sub_entry.sig_id, &sub_path, visited);
            }
        }
    }

    /// Pre-scans `sig_id` to record stamps locally owned by the exporting compilation unit.
    ///
    /// # Arguments
    /// * `sig_id` - Local [`SigId`] to scan.
    /// * `visited` - Cycle guard over [`SigId`]s.
    fn index_local_owned_sig(&mut self, sig_id: SigId, visited: &mut BTreeSet<SigId>) {
        if !visited.insert(sig_id) {
            return;
        }
        let Ok(sem) = self.arena.get_sig(sig_id) else {
            return;
        };
        match sem {
            SemSig::Structure(body) => {
                for &st in body.types.values() {
                    if st.raw() >= 100 && !self.ext_types.contains_key(&st) {
                        self.local_declared_stamps.insert(st);
                    }
                }
                for (mname, mentry) in &body.modules {
                    self.local_mod_names.insert(mname.clone());
                    if mentry.stamp.raw() >= 100 && !self.ext_mods.contains_key(&mentry.stamp) {
                        self.local_declared_stamps.insert(mentry.stamp);
                    }
                    self.index_local_owned_sig(mentry.sig_id, visited);
                }
                for &mt_sig in body.mod_types.values() {
                    self.index_local_owned_sig(mt_sig, visited);
                }
                for c in body.classes.values() {
                    if c.stamp.raw() >= 100 && !self.ext_classes.contains_key(&c.stamp) {
                        self.local_declared_stamps.insert(c.stamp);
                    }
                }
                for ct in body.class_types.values() {
                    if ct.stamp.raw() >= 100 && !self.ext_classes.contains_key(&ct.stamp) {
                        self.local_declared_stamps.insert(ct.stamp);
                    }
                }
            }
            SemSig::Functor { param, result } => {
                if let SemFunctorParam::Named {
                    name,
                    param_stamp,
                    sig_id: param_sig,
                } = param
                {
                    if let Some(u) = name {
                        self.local_mod_names.insert(u.as_str().to_owned());
                    }
                    self.local_declared_stamps.insert(*param_stamp);
                    self.index_local_owned_sig(*param_sig, visited);
                }
                self.index_local_owned_sig(*result, visited);
            }
        }
    }

    /// Parses a qualified display name (`"Base.box"` or `"M.Sub.t"`) into `(module_path, type_name)`
    /// when it refers to a genuine external module outside `self.unit_name`.
    ///
    /// # Arguments
    /// * `display_name` - Candidate qualified type name.
    ///
    /// # Returns
    /// `Some((module_path, type_name))` if external, otherwise `None`.
    fn split_external_qual_type(&self, display_name: &str) -> Option<(Vec<String>, String)> {
        if !display_name.contains('.') || display_name.contains('(') || display_name.contains(')') {
            return None;
        }
        let mut parts: Vec<String> = display_name.split('.').map(str::to_owned).collect();
        let type_name = parts.pop()?;
        let root_mod = parts.first()?;
        let starts_upper = root_mod.chars().next().is_some_and(char::is_uppercase);
        if !starts_upper
            || type_name.is_empty()
            || root_mod == self.unit_name
            || self.local_mod_names.contains(root_mod)
        {
            return None;
        }
        Some((parts, type_name))
    }

    /// Classifies the [`BinaryStampOrigin`] of `stamp` using pre-indexed external maps and `hint_name`.
    ///
    /// # Arguments
    /// * `stamp` - Candidate [`StampId`].
    /// * `hint_name` - Optional qualified display name from an enclosing [`Ty::Constr`] / [`CtorInfo`] / [`FieldInfo`].
    ///
    /// # Returns
    /// Resolved [`BinaryStampOrigin`].
    fn classify_stamp_origin(&self, stamp: StampId, hint_name: Option<&str>) -> BinaryStampOrigin {
        if stamp.raw() < 100 {
            return BinaryStampOrigin::Builtin(stamp.raw());
        }
        if let Some((mp, tn)) = self.ext_types.get(&stamp) {
            return BinaryStampOrigin::ExternalType {
                module_path: mp.clone(),
                type_name: tn.clone(),
            };
        }
        if let Some((mp, cn, kind)) = self.ext_classes.get(&stamp) {
            let kind_tag = match kind {
                BinaryClassNamespace::Class => 0,
                BinaryClassNamespace::ClassType => 1,
            };
            return BinaryStampOrigin::ExternalClass {
                module_path: mp.clone(),
                name: cn.clone(),
                kind_tag,
            };
        }
        if let Some(mp) = self.ext_mods.get(&stamp) {
            return BinaryStampOrigin::ExternalModule {
                module_path: mp.clone(),
            };
        }
        if !self.local_declared_stamps.contains(&stamp) {
            let candidate = hint_name.or_else(|| {
                self.arena
                    .get_type_decl(stamp)
                    .map(|d| d.display_name.as_str())
            });
            if let Some(qname) = candidate
                && let Some((module_path, type_name)) = self.split_external_qual_type(qname)
            {
                return BinaryStampOrigin::ExternalType {
                    module_path,
                    type_name,
                };
            }
        }
        BinaryStampOrigin::Local
    }

    /// Interns `stamp` into `self.stamps`, recursively collecting its [`TypeDeclInfo`] and arena metadata.
    ///
    /// # Arguments
    /// * `stamp` - Target [`StampId`].
    /// * `hint_name` - Optional display-name hint for external module detection.
    ///
    /// # Returns
    /// Dense `u32` index into `self.stamps`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if an internal arena handle referenced by `stamp`'s declaration is invalid.
    fn intern_stamp(&mut self, stamp: StampId, hint_name: Option<&str>) -> OlangResult<u32> {
        if let Some(&existing_idx) = self.stamp_to_idx.get(&stamp) {
            if !self.local_declared_stamps.contains(&stamp)
                && let Some(qname) = hint_name
                && let Some((module_path, type_name)) = self.split_external_qual_type(qname)
            {
                let pos = usize::try_from(existing_idx).unwrap_or(usize::MAX);
                for slot in self.stamps.iter_mut().skip(pos).take(1) {
                    if slot.origin == BinaryStampOrigin::Local {
                        slot.origin = BinaryStampOrigin::ExternalType {
                            module_path: module_path.clone(),
                            type_name: type_name.clone(),
                        };
                    }
                }
            }
            return Ok(existing_idx);
        }

        let idx = u32::try_from(self.stamps.len()).unwrap_or(u32::MAX);
        let origin = self.classify_stamp_origin(stamp, hint_name);
        let immediate_flag = self.arena.type_immediate(stamp);
        let class_variances = self.arena.class_variances(stamp).map(<[Variance]>::to_vec);
        let destructive_alias = if self.arena.is_destructive_alias(stamp) {
            DestructiveAliasMarker::DestructiveAlias
        } else {
            DestructiveAliasMarker::Normal
        };
        let local_stamp_level = self.arena.local_stamp_level(stamp).map(TypeLevel::raw);

        self.stamp_to_idx.insert(stamp, idx);
        self.stamps.push(BinaryStampEntry {
            origin,
            type_decl: None,
            immediate_flag,
            type_param_constraints: Vec::new(),
            class_variances,
            destructive_alias,
            local_stamp_level,
        });

        let mut type_decl = if stamp.raw() >= 100 {
            if let Some(decl) = self.arena.get_type_decl(stamp).cloned() {
                Some(self.convert_type_decl(&decl)?)
            } else {
                None
            }
        } else {
            None
        };
        let raw_constraints = self.arena.type_param_constraints(stamp).to_vec();
        let mut constraints = Vec::with_capacity(raw_constraints.len());
        for (pidx, bound_ty) in raw_constraints {
            let pidx_u32 = u32::try_from(pidx).unwrap_or(u32::MAX);
            let bty_idx = self.intern_ty(bound_ty)?;
            constraints.push((pidx_u32, bty_idx));
        }

        let pos = usize::try_from(idx).unwrap_or(usize::MAX);
        for slot in self.stamps.iter_mut().skip(pos).take(1) {
            slot.type_decl = type_decl.take();
            slot.type_param_constraints = std::mem::take(&mut constraints);
        }
        Ok(idx)
    }

    /// Converts a [`TypeDeclInfo`] into [`BinaryTypeDeclInfo`].
    ///
    /// # Arguments
    /// * `decl` - Source [`TypeDeclInfo`].
    ///
    /// # Returns
    /// Serialized [`BinaryTypeDeclInfo`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid arena handles.
    fn convert_type_decl(&mut self, decl: &TypeDeclInfo) -> OlangResult<BinaryTypeDeclInfo> {
        let mut param_vars = Vec::with_capacity(decl.param_vars.len());
        for &pv in &decl.param_vars {
            param_vars.push(self.intern_var(pv)?);
        }
        let manifest = match decl.manifest {
            Some(m) => Some(self.intern_ty(m)?),
            None => None,
        };
        let kind = match &decl.kind {
            SemTypeKind::Abstract => BinarySemTypeKind::Abstract,
            SemTypeKind::Alias(t) => BinarySemTypeKind::Alias(self.intern_ty(*t)?),
            SemTypeKind::Variant(ctors) => {
                let mut bctors = Vec::with_capacity(ctors.len());
                for c in ctors {
                    bctors.push(self.convert_ctor_info(c)?);
                }
                BinarySemTypeKind::Variant(bctors)
            }
            SemTypeKind::Record(fields) => {
                let mut bfields = Vec::with_capacity(fields.len());
                for f in fields {
                    bfields.push(self.convert_field_info(f)?);
                }
                BinarySemTypeKind::Record(bfields)
            }
            SemTypeKind::Open => BinarySemTypeKind::Open,
            SemTypeKind::External(tag) => BinarySemTypeKind::External(tag.as_str().to_owned()),
        };
        Ok(BinaryTypeDeclInfo {
            display_name: decl.display_name.clone(),
            param_vars,
            variances: decl.variances.clone(),
            injectivities: decl.injectivities.clone(),
            manifest,
            kind,
            private_flag: decl.private_flag,
            unboxed: decl.unboxed,
            local_scope_depth: decl.local_scope_depth,
        })
    }

    /// Converts a [`CtorInfo`] into [`BinaryCtorInfo`].
    ///
    /// # Arguments
    /// * `c` - Source [`CtorInfo`].
    ///
    /// # Returns
    /// Serialized [`BinaryCtorInfo`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid arena handles.
    fn convert_ctor_info(&mut self, c: &CtorInfo) -> OlangResult<BinaryCtorInfo> {
        let owner_stamp_idx = self.intern_stamp(c.owner_stamp, Some(&c.owner_name))?;
        let mut universal_vars = Vec::with_capacity(c.universal_vars.len());
        for &uv in &c.universal_vars {
            universal_vars.push(self.intern_var(uv)?);
        }
        let mut existential_vars = Vec::with_capacity(c.existential_vars.len());
        for (ename, ev) in &c.existential_vars {
            existential_vars.push((ename.clone(), self.intern_var(*ev)?));
        }
        let payload = match &c.payload {
            CtorPayload::Nullary => BinaryCtorPayload::Nullary,
            CtorPayload::Tuple(tys) => {
                let mut btys = Vec::with_capacity(tys.len());
                for &t in tys {
                    btys.push(self.intern_ty(t)?);
                }
                BinaryCtorPayload::Tuple(btys)
            }
            CtorPayload::InlineRecord(fields) => {
                let mut bfields = Vec::with_capacity(fields.len());
                for f in fields {
                    bfields.push(self.convert_field_info(f)?);
                }
                BinaryCtorPayload::InlineRecord(bfields)
            }
        };
        let mut ret_args = Vec::with_capacity(c.ret_args.len());
        for &r in &c.ret_args {
            ret_args.push(self.intern_ty(r)?);
        }
        Ok(BinaryCtorInfo {
            name: c.name.clone(),
            owner_stamp_idx,
            owner_name: c.owner_name.clone(),
            universal_vars,
            existential_vars,
            payload,
            ret_args,
            gadt_flag: c.gadt_flag,
            runtime_tag: c.runtime_tag,
        })
    }

    /// Converts a [`FieldInfo`] into [`BinaryFieldInfo`].
    ///
    /// # Arguments
    /// * `f` - Source [`FieldInfo`].
    ///
    /// # Returns
    /// Serialized [`BinaryFieldInfo`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid arena handles.
    fn convert_field_info(&mut self, f: &FieldInfo) -> OlangResult<BinaryFieldInfo> {
        let owner_stamp_idx = self.intern_stamp(f.owner_stamp, Some(&f.owner_name))?;
        let mut type_params = Vec::with_capacity(f.type_params.len());
        for &tp in &f.type_params {
            type_params.push(self.intern_var(tp)?);
        }
        let mut owner_args = Vec::with_capacity(f.owner_args.len());
        for &oa in &f.owner_args {
            owner_args.push(self.intern_ty(oa)?);
        }
        let field_ty_idx = self.intern_ty(f.field_ty)?;
        Ok(BinaryFieldInfo {
            name: f.name.clone(),
            owner_stamp_idx,
            owner_name: f.owner_name.clone(),
            type_params,
            owner_args,
            field_ty_idx,
            mutability: f.mutability,
            atomic: f.atomic,
            slot_index: u32::try_from(f.slot_index).unwrap_or(u32::MAX),
        })
    }

    /// Interns a [`TypeVarId`] into `self.vars` with pre-reservation so cyclic variable/row knots terminate.
    ///
    /// # Arguments
    /// * `var` - Target [`TypeVarId`].
    ///
    /// # Returns
    /// Dense `u32` index into `self.vars`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `var` is out of bounds.
    fn intern_var(&mut self, var: TypeVarId) -> OlangResult<u32> {
        if let Some(&idx) = self.var_to_idx.get(&var) {
            return Ok(idx);
        }
        let idx = u32::try_from(self.vars.len()).unwrap_or(u32::MAX);
        self.var_to_idx.insert(var, idx);
        self.vars.push(BinaryTypeVarState::Unbound {
            level: TypeLevel::ROOT.raw(),
            weak: WeakFlag::Generalizable,
        });
        let bstate = match self.arena.var_state(var)? {
            TypeVarState::Unbound { level, weak } => BinaryTypeVarState::Unbound {
                level: level.raw(),
                weak,
            },
            TypeVarState::Link(target_ty) => BinaryTypeVarState::Link(self.intern_ty(target_ty)?),
        };
        let pos = usize::try_from(idx).unwrap_or(usize::MAX);
        for slot in self.vars.iter_mut().skip(pos).take(1) {
            *slot = bstate;
        }
        Ok(idx)
    }

    /// Interns a [`PolyRowId`] (following `repr_poly_row` canonicalization) with two-phase cycle memoization.
    ///
    /// # Arguments
    /// * `row_id` - Target [`PolyRowId`].
    ///
    /// # Returns
    /// Dense `u32` index into `self.poly_rows`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `row_id` is out of bounds.
    fn intern_poly_row(&mut self, row_id: PolyRowId) -> OlangResult<u32> {
        let (canon_id, row_ref) = self.arena.repr_poly_row(row_id)?;
        if let Some(&idx) = self.poly_row_to_idx.get(&canon_id) {
            return Ok(idx);
        }
        let cloned = row_ref.clone();
        let idx = u32::try_from(self.poly_rows.len()).unwrap_or(u32::MAX);
        self.poly_row_to_idx.insert(canon_id, idx);
        self.poly_rows.push(BinaryPolyRowState {
            kind: cloned.kind,
            tags: Vec::new(),
            gt_tags: Vec::new(),
            row_tail: None,
            link: None,
            level: cloned.level.raw(),
        });

        let mut tags = Vec::with_capacity(cloned.tags.len());
        for (tname, spec) in cloned.tags {
            let bspec = match spec {
                PolyTagSpec::Nullary => BinaryPolyTagSpec::Nullary,
                PolyTagSpec::Single(p) => BinaryPolyTagSpec::Single(self.intern_ty(p)?),
                PolyTagSpec::Conjunctive {
                    empty_present,
                    payloads,
                } => {
                    let mut ps = Vec::with_capacity(payloads.len());
                    for p in payloads {
                        ps.push(self.intern_ty(p)?);
                    }
                    BinaryPolyTagSpec::Conjunctive {
                        empty_present,
                        payloads: ps,
                    }
                }
            };
            tags.push((tname, bspec));
        }
        let row_tail = match cloned.row_tail {
            Some(rt) => Some(self.intern_ty(rt)?),
            None => None,
        };
        let mut gt_tags: Vec<String> = cloned.gt_tags.into_iter().collect();
        let pos = usize::try_from(idx).unwrap_or(usize::MAX);
        for slot in self.poly_rows.iter_mut().skip(pos).take(1) {
            slot.tags = std::mem::take(&mut tags);
            slot.gt_tags = std::mem::take(&mut gt_tags);
            slot.row_tail = row_tail;
        }
        Ok(idx)
    }

    /// Interns an [`ObjRowId`] (following `repr_obj_row` canonicalization) with two-phase cycle memoization.
    ///
    /// # Arguments
    /// * `obj_id` - Target [`ObjRowId`].
    ///
    /// # Returns
    /// Dense `u32` index into `self.obj_rows`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `obj_id` is out of bounds.
    fn intern_obj_row(&mut self, obj_id: ObjRowId) -> OlangResult<u32> {
        let (canon_id, row_ref) = self.arena.repr_obj_row(obj_id)?;
        if let Some(&idx) = self.obj_row_to_idx.get(&canon_id) {
            return Ok(idx);
        }
        let cloned = row_ref.clone();
        let idx = u32::try_from(self.obj_rows.len()).unwrap_or(u32::MAX);
        self.obj_row_to_idx.insert(canon_id, idx);
        self.obj_rows.push(BinaryObjRowState {
            methods: Vec::new(),
            open_flag: cloned.open_flag,
            row_tail: None,
            link: None,
            level: cloned.level.raw(),
        });

        let mut methods = Vec::with_capacity(cloned.methods.len());
        for (mname, entry) in cloned.methods {
            let ty_idx = self.intern_ty(entry.ty)?;
            methods.push((
                mname,
                BinaryObjMethodEntry {
                    ty_idx,
                    visibility: entry.visibility,
                },
            ));
        }
        let row_tail = match cloned.row_tail {
            Some(rt) => Some(self.intern_ty(rt)?),
            None => None,
        };
        let pos = usize::try_from(idx).unwrap_or(usize::MAX);
        for slot in self.obj_rows.iter_mut().skip(pos).take(1) {
            slot.methods = std::mem::take(&mut methods);
            slot.row_tail = row_tail;
        }
        Ok(idx)
    }

    /// Converts a [`TypeScheme`] into [`BinaryTypeScheme`].
    ///
    /// # Arguments
    /// * `scheme` - Source [`TypeScheme`].
    ///
    /// # Returns
    /// Serialized [`BinaryTypeScheme`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid arena handles.
    fn convert_scheme(&mut self, scheme: &TypeScheme) -> OlangResult<BinaryTypeScheme> {
        let mut vars = Vec::with_capacity(scheme.vars.len());
        for &v in &scheme.vars {
            vars.push(self.intern_var(v)?);
        }
        let body_ty_idx = self.intern_ty(scheme.body)?;
        Ok(BinaryTypeScheme { vars, body_ty_idx })
    }

    /// Interns a [`TypeId`] into `self.tys` in post-order (children before parents).
    ///
    /// # Arguments
    /// * `ty_id` - Target [`TypeId`].
    ///
    /// # Returns
    /// Dense `u32` index into `self.tys`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `ty_id` is out of bounds.
    fn intern_ty(&mut self, ty_id: TypeId) -> OlangResult<u32> {
        if let Some(&idx) = self.ty_to_idx.get(&ty_id) {
            return Ok(idx);
        }
        let node = self.arena.get(ty_id)?.clone();
        let bty = match node {
            Ty::Var(v) => BinaryTy::Var(self.intern_var(v)?),
            Ty::Prim(p) => BinaryTy::Prim(p),
            Ty::Tuple(items) => {
                let mut bitems = Vec::with_capacity(items.len());
                for (lbl, sub_ty) in items {
                    bitems.push((lbl.map(|l| l.as_str().to_owned()), self.intern_ty(sub_ty)?));
                }
                BinaryTy::Tuple(bitems)
            }
            Ty::Arrow {
                label,
                domain,
                codomain,
            } => self.intern_arrow_ty(label, domain, codomain)?,
            Ty::ModArrow {
                param_name,
                param_stamp,
                sig_id,
                codomain,
            } => {
                self.local_declared_stamps.insert(param_stamp);
                if let Some(ref u) = param_name {
                    self.local_mod_names.insert(u.as_str().to_owned());
                }
                let param_stamp_idx = self.intern_stamp(param_stamp, None)?;
                let sig_idx = self.intern_sig(sig_id)?;
                let cod_idx = self.intern_ty(codomain)?;
                BinaryTy::ModArrow {
                    param_name: param_name.map(|u| u.as_str().to_owned()),
                    param_stamp_idx,
                    sig_idx,
                    codomain: cod_idx,
                }
            }
            Ty::Constr {
                stamp,
                display_name,
                args,
            } => {
                let stamp_idx = self.intern_stamp(stamp, Some(&display_name))?;
                let mut bargs = Vec::with_capacity(args.len());
                for a in args {
                    bargs.push(self.intern_ty(a)?);
                }
                BinaryTy::Constr {
                    stamp_idx,
                    display_name,
                    args: bargs,
                }
            }
            Ty::Skolem(sk) => BinaryTy::Skolem(self.intern_skolem(sk)),
            Ty::Poly(scheme) => BinaryTy::Poly(self.convert_scheme(&scheme)?),
            Ty::PolyVariant(pr_id) => BinaryTy::PolyVariant(self.intern_poly_row(pr_id)?),
            Ty::Object(or_id) => BinaryTy::Object(self.intern_obj_row(or_id)?),
            Ty::Package {
                sig_name,
                sig_id,
                constraints,
            } => {
                let sig_idx = self.intern_sig(sig_id)?;
                let mut bcs = Vec::with_capacity(constraints.len());
                for (cname, cty) in constraints {
                    bcs.push((cname, self.intern_ty(cty)?));
                }
                BinaryTy::Package {
                    sig_name,
                    sig_idx,
                    constraints: bcs,
                }
            }
        };
        if let Some(&already) = self.ty_to_idx.get(&ty_id) {
            return Ok(already);
        }
        let idx = u32::try_from(self.tys.len()).unwrap_or(u32::MAX);
        self.ty_to_idx.insert(ty_id, idx);
        self.tys.push(bty);
        Ok(idx)
    }

    /// Converts a [`Ty::Arrow`] triple into a [`BinaryTy::Arrow`].
    ///
    /// # Arguments
    /// * `label` - Source [`ParamLabel`].
    /// * `domain` - Domain [`TypeId`].
    /// * `codomain` - Codomain [`TypeId`].
    ///
    /// # Returns
    /// Interned [`BinaryTy::Arrow`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `domain` or `codomain` is out of bounds.
    fn intern_arrow_ty(
        &mut self,
        label: ParamLabel,
        domain: TypeId,
        codomain: TypeId,
    ) -> OlangResult<BinaryTy> {
        let blabel = match label {
            ParamLabel::Nolabel => BinaryParamLabel::Nolabel,
            ParamLabel::Labeled(l) => BinaryParamLabel::Labeled(l.as_str().to_owned()),
            ParamLabel::Optional(l) => BinaryParamLabel::Optional(l.as_str().to_owned()),
        };
        let d_idx = self.intern_ty(domain)?;
        let c_idx = self.intern_ty(codomain)?;
        Ok(BinaryTy::Arrow {
            label: blabel,
            domain: d_idx,
            codomain: c_idx,
        })
    }

    /// Interns a [`crate::types::SkolemInfo`] into `self.skolems`.
    ///
    /// # Arguments
    /// * `sk` - [`crate::types::SkolemInfo`].
    ///
    /// # Returns
    /// Dense `u32` skolem index.
    fn intern_skolem(&mut self, sk: crate::types::SkolemInfo) -> u32 {
        if let Some(&existing) = self.skolem_to_idx.get(&sk.id) {
            existing
        } else {
            let next = u32::try_from(self.skolems.len()).unwrap_or(u32::MAX);
            let lvl = self.arena.skolem_level(sk.id).raw();
            self.skolem_to_idx.insert(sk.id, next);
            self.skolems.push(BinarySkolemEntry {
                name: sk.name,
                scope_depth: sk.scope_depth,
                origin: sk.origin,
                level: lvl,
            });
            next
        }
    }

    /// Converts a [`ClassInfo`] into [`BinaryClassInfo`].
    ///
    /// # Arguments
    /// * `info` - Source [`ClassInfo`].
    ///
    /// # Returns
    /// Serialized [`BinaryClassInfo`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid arena handles.
    fn convert_class_info(&mut self, info: &ClassInfo) -> OlangResult<BinaryClassInfo> {
        let stamp_idx = self.intern_stamp(info.stamp, None)?;
        let mut type_params = Vec::with_capacity(info.type_params.len());
        for &tp in &info.type_params {
            type_params.push(self.intern_var(tp)?);
        }
        let constructor_ty_idx = self.intern_ty(info.constructor_ty)?;
        let mut public_methods = Vec::with_capacity(info.public_methods.len());
        for (mname, &mty) in &info.public_methods {
            public_methods.push((mname.clone(), self.intern_ty(mty)?));
        }
        let mut private_methods = Vec::with_capacity(info.private_methods.len());
        for (mname, &mty) in &info.private_methods {
            private_methods.push((mname.clone(), self.intern_ty(mty)?));
        }
        let virtual_members: Vec<String> = info.virtual_members.iter().cloned().collect();
        let mut inst_vars = Vec::with_capacity(info.inst_vars.len());
        for (vname, &(vty, mf)) in &info.inst_vars {
            inst_vars.push((vname.clone(), self.intern_ty(vty)?, mf));
        }
        Ok(BinaryClassInfo {
            stamp_idx,
            name: info.name.clone(),
            type_params,
            virtual_flag: info.virtual_flag,
            constructor_ty_idx,
            public_methods,
            private_methods,
            virtual_members,
            inst_vars,
        })
    }

    /// Converts a [`ModuleSigBody`] into [`BinaryModuleSigBody`].
    ///
    /// # Arguments
    /// * `body` - Source [`ModuleSigBody`].
    ///
    /// # Returns
    /// Serialized [`BinaryModuleSigBody`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid arena handles.
    fn convert_sig_body(&mut self, body: &ModuleSigBody) -> OlangResult<BinaryModuleSigBody> {
        let mut values = Vec::with_capacity(body.values.len());
        for (k, v) in &body.values {
            values.push((k.clone(), self.convert_scheme(&v.scheme)?));
        }
        let mut types = Vec::with_capacity(body.types.len());
        for (k, &st) in &body.types {
            types.push((k.clone(), self.intern_stamp(st, None)?));
        }
        let mut ctors = Vec::with_capacity(body.ctors.len());
        for (k, c) in &body.ctors {
            ctors.push((k.clone(), self.convert_ctor_info(c)?));
        }
        let mut fields = Vec::with_capacity(body.fields.len());
        for (k, f) in &body.fields {
            fields.push((k.clone(), self.convert_field_info(f)?));
        }
        let mut modules = Vec::with_capacity(body.modules.len());
        for (k, m) in &body.modules {
            let mod_stamp_idx = self.intern_stamp(m.stamp, None)?;
            let mod_sig_idx = self.intern_sig(m.sig_id)?;
            modules.push((k.clone(), mod_stamp_idx, mod_sig_idx));
        }
        let mut mod_types = Vec::with_capacity(body.mod_types.len());
        for (k, &sid) in &body.mod_types {
            mod_types.push((k.clone(), self.intern_sig(sid)?));
        }
        let mut classes = Vec::with_capacity(body.classes.len());
        for (k, c) in &body.classes {
            classes.push((k.clone(), self.convert_class_info(c)?));
        }
        let mut class_types = Vec::with_capacity(body.class_types.len());
        for (k, ct) in &body.class_types {
            class_types.push((k.clone(), self.convert_class_info(ct)?));
        }
        let ordered_items = self.convert_ordered_items(&body.ordered_items)?;
        let cand = self.convert_sig_candidates(body)?;
        let item_spans = body
            .item_spans
            .iter()
            .map(|((ns, name), sp)| {
                (
                    *ns,
                    name.clone(),
                    u64::try_from(sp.start().get()).unwrap_or(u64::MAX),
                    u64::try_from(sp.end().get()).unwrap_or(u64::MAX),
                )
            })
            .collect();
        let external_decls = body
            .external_decls
            .iter()
            .map(|(k, meta)| (k.clone(), meta.clone()))
            .collect();
        let item_alerts = body
            .item_alerts
            .iter()
            .map(|((ns, name), alerts)| (*ns, name.clone(), alerts.clone()))
            .collect();
        let item_docs = body
            .item_docs
            .iter()
            .map(|((ns, name), doc)| (*ns, name.clone(), doc.clone()))
            .collect();

        Ok(BinaryModuleSigBody {
            values,
            types,
            ctors,
            fields,
            modules,
            mod_types,
            classes,
            class_types,
            ordered_items,
            dynamic_slots: body.dynamic_slots.clone(),
            item_spans,
            ctor_candidates: cand.ctor_candidates,
            field_candidates: cand.field_candidates,
            ext_ctors: cand.ext_ctors,
            external_decls,
            item_alerts,
            item_docs,
        })
    }

    /// Converts constructor candidate stacks, field candidate stacks, and extensible constructors of `body`.
    ///
    /// # Arguments
    /// * `body` - Source [`ModuleSigBody`].
    ///
    /// # Returns
    /// Converted [`ConvertedSigCandidates`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid arena handles.
    fn convert_sig_candidates(
        &mut self,
        body: &ModuleSigBody,
    ) -> OlangResult<ConvertedSigCandidates> {
        let mut ctor_candidates = Vec::with_capacity(body.ctor_candidates.len());
        for (k, stack) in &body.ctor_candidates {
            let mut bstack = Vec::with_capacity(stack.len());
            for c in stack {
                bstack.push(self.convert_ctor_info(c)?);
            }
            ctor_candidates.push((k.clone(), bstack));
        }
        let mut field_candidates = Vec::with_capacity(body.field_candidates.len());
        for (k, stack) in &body.field_candidates {
            let mut bstack = Vec::with_capacity(stack.len());
            for f in stack {
                bstack.push(self.convert_field_info(f)?);
            }
            field_candidates.push((k.clone(), bstack));
        }
        let mut ext_ctors = Vec::with_capacity(body.ext_ctors.len());
        for ec in &body.ext_ctors {
            ext_ctors.push(self.convert_ctor_info(ec)?);
        }
        Ok(ConvertedSigCandidates {
            ctor_candidates,
            field_candidates,
            ext_ctors,
        })
    }

    /// Converts a slice of [`SigOrderedItem`]s into [`BinarySigOrderedItem`]s.
    ///
    /// # Arguments
    /// * `items` - Source [`SigOrderedItem`] slice.
    ///
    /// # Returns
    /// Serialized [`BinarySigOrderedItem`] vector.
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid arena handles.
    fn convert_ordered_items(
        &mut self,
        items: &[SigOrderedItem],
    ) -> OlangResult<Vec<BinarySigOrderedItem>> {
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            let bitem = match item {
                SigOrderedItem::Type(name, st) => {
                    BinarySigOrderedItem::Type(name.clone(), self.intern_stamp(*st, None)?)
                }
                SigOrderedItem::Value(name) => BinarySigOrderedItem::Value(name.clone()),
                SigOrderedItem::Exception(name) => BinarySigOrderedItem::Exception(name.clone()),
                SigOrderedItem::Module(name) => BinarySigOrderedItem::Module(name.clone()),
                SigOrderedItem::ModuleType(name, sid_opt) => {
                    let bsid = match sid_opt {
                        Some(sid) => Some(self.intern_sig(*sid)?),
                        None => None,
                    };
                    BinarySigOrderedItem::ModuleType(name.clone(), bsid)
                }
                SigOrderedItem::Class(name) => BinarySigOrderedItem::Class(name.clone()),
                SigOrderedItem::ClassType(name) => BinarySigOrderedItem::ClassType(name.clone()),
                SigOrderedItem::ModuleAlias(name, target) => {
                    BinarySigOrderedItem::ModuleAlias(name.clone(), target.clone())
                }
            };
            out.push(bitem);
        }
        Ok(out)
    }

    /// Interns a [`SigId`] into `self.sigs` with two-phase placeholder insertion for `module rec` cycles.
    ///
    /// # Arguments
    /// * `sig_id` - Target [`SigId`].
    ///
    /// # Returns
    /// Dense `u32` index into `self.sigs`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `sig_id` is out of bounds.
    fn intern_sig(&mut self, sig_id: SigId) -> OlangResult<u32> {
        if let Some(&idx) = self.sig_to_idx.get(&sig_id) {
            return Ok(idx);
        }
        let idx = u32::try_from(self.sigs.len()).unwrap_or(u32::MAX);
        self.sig_to_idx.insert(sig_id, idx);
        self.sigs.push(BinarySemSig::Structure(Box::default()));

        let mut bsig = match self.arena.get_sig(sig_id)?.clone() {
            SemSig::Structure(body) => {
                BinarySemSig::Structure(Box::new(self.convert_sig_body(&body)?))
            }
            SemSig::Functor { param, result } => {
                let bparam = match param {
                    SemFunctorParam::Unit => BinaryFunctorParam::Unit,
                    SemFunctorParam::Named {
                        name,
                        param_stamp,
                        sig_id: ps,
                    } => {
                        self.local_declared_stamps.insert(param_stamp);
                        if let Some(ref u) = name {
                            self.local_mod_names.insert(u.as_str().to_owned());
                        }
                        let param_stamp_idx = self.intern_stamp(param_stamp, None)?;
                        let sig_idx = self.intern_sig(ps)?;
                        BinaryFunctorParam::Named {
                            name: name.map(|u| u.as_str().to_owned()),
                            param_stamp_idx,
                            sig_idx,
                        }
                    }
                };
                let result_sig_idx = self.intern_sig(result)?;
                BinarySemSig::Functor {
                    param: bparam,
                    result_sig_idx,
                }
            }
        };
        let pos = usize::try_from(idx).unwrap_or(usize::MAX);
        for slot in self.sigs.iter_mut().skip(pos).take(1) {
            *slot = std::mem::replace(&mut bsig, BinarySemSig::Structure(Box::default()));
        }
        Ok(idx)
    }

    /// Finalizes collection from `root_sig` into a self-contained [`BinarySemSigGraph`].
    ///
    /// # Arguments
    /// * `root_sig` - Root exported [`SigId`].
    ///
    /// # Returns
    /// Complete [`BinarySemSigGraph`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid arena handles.
    fn finish(mut self, root_sig: SigId) -> OlangResult<BinarySemSigGraph> {
        let root_sig_idx = self.intern_sig(root_sig)?;
        let mut private_ext_ctors = Vec::new();
        for (owner_st, ctor_name) in self.arena.private_ext_ctors_set() {
            if let Some(&st_idx) = self.stamp_to_idx.get(owner_st) {
                private_ext_ctors.push((st_idx, ctor_name.clone()));
            }
        }
        Ok(BinarySemSigGraph {
            unit_name: self.unit_name.to_owned(),
            root_sig_idx,
            stamps: self.stamps,
            private_ext_ctors,
            vars: self.vars,
            skolems: self.skolems,
            poly_rows: self.poly_rows,
            obj_rows: self.obj_rows,
            tys: self.tys,
            sigs: self.sigs,
        })
    }
}

/// Encodes a [`Variance`] value to its 1-byte wire tag.
///
/// # Arguments
/// * `v` - [`Variance`] enum value.
///
/// # Returns
/// Deterministic wire tag in `0..=3`.
const fn encode_variance_tag(v: Variance) -> u8 {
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
/// Returns [`OlangError::CmiSerialization`] on unknown tag byte.
fn decode_variance_tag(r: &mut BinReader<'_>) -> OlangResult<Variance> {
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
const fn encode_injectivity_tag(inj: InjectivityFlag) -> u8 {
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
/// Returns [`OlangError::CmiSerialization`] on unknown tag byte.
fn decode_injectivity_tag(r: &mut BinReader<'_>) -> OlangResult<InjectivityFlag> {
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
const fn encode_private_tag(pf: PrivateFlag) -> u8 {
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
/// Returns [`OlangError::CmiSerialization`] on unknown tag byte.
fn decode_private_tag(r: &mut BinReader<'_>) -> OlangResult<PrivateFlag> {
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
const fn encode_unboxed_tag(uf: UnboxedFlag) -> u8 {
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
/// Returns [`OlangError::CmiSerialization`] on unknown tag byte.
fn decode_unboxed_tag(r: &mut BinReader<'_>) -> OlangResult<UnboxedFlag> {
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
const fn encode_mutable_tag(mf: MutableFlag) -> u8 {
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
/// Returns [`OlangError::CmiSerialization`] on unknown tag byte.
fn decode_mutable_tag(r: &mut BinReader<'_>) -> OlangResult<MutableFlag> {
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
const fn encode_prim_ty(p: PrimTy) -> u8 {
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
/// Returns [`OlangError::CmiSerialization`] on unknown tag byte.
fn decode_prim_ty(r: &mut BinReader<'_>) -> OlangResult<PrimTy> {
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
fn write_binary_field(w: &mut BinWriter, f: &BinaryFieldInfo) {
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
/// Returns [`OlangError::CmiSerialization`] on malformed wire bytes.
fn read_binary_field(r: &mut BinReader<'_>) -> OlangResult<BinaryFieldInfo> {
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
fn write_binary_ctor(w: &mut BinWriter, c: &BinaryCtorInfo) {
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
/// Returns [`OlangError::CmiSerialization`] on malformed wire bytes.
fn read_binary_ctor(r: &mut BinReader<'_>) -> OlangResult<BinaryCtorInfo> {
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
fn write_binary_stamp_entry(w: &mut BinWriter, entry: &BinaryStampEntry) {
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
fn write_binary_type_decl(w: &mut BinWriter, td: &BinaryTypeDeclInfo) {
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

/// Reads a [`BinaryStampEntry`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
///
/// # Returns
/// Decoded [`BinaryStampEntry`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on malformed wire bytes.
fn read_binary_stamp_entry(r: &mut BinReader<'_>) -> OlangResult<BinaryStampEntry> {
    let origin = match r.read_u8("stamp.origin")? {
        0 => BinaryStampOrigin::Builtin(r.read_u32("stamp.builtin")?),
        1 => BinaryStampOrigin::Local,
        2 => {
            let n = r.read_count("stamp.ext_type_path")?;
            let mut module_path = Vec::with_capacity(n);
            for _ in 0..n {
                module_path.push(r.read_str("stamp.mod_seg")?);
            }
            let type_name = r.read_str("stamp.ext_type_name")?;
            BinaryStampOrigin::ExternalType {
                module_path,
                type_name,
            }
        }
        3 => {
            let n = r.read_count("stamp.ext_mod_path")?;
            let mut module_path = Vec::with_capacity(n);
            for _ in 0..n {
                module_path.push(r.read_str("stamp.mod_seg")?);
            }
            BinaryStampOrigin::ExternalModule { module_path }
        }
        4 => {
            let n = r.read_count("stamp.ext_cls_path")?;
            let mut module_path = Vec::with_capacity(n);
            for _ in 0..n {
                module_path.push(r.read_str("stamp.mod_seg")?);
            }
            let name = r.read_str("stamp.ext_cls_name")?;
            let kind_tag = r.read_u8("stamp.ext_cls_kind")?;
            BinaryStampOrigin::ExternalClass {
                module_path,
                name,
                kind_tag,
            }
        }
        other => return Err(r.err(format!("invalid stamp origin tag {other}"))),
    };
    let type_decl = match r.read_u8("stamp.has_decl")? {
        0 => None,
        1 => Some(read_binary_type_decl(r)?),
        other => return Err(r.err(format!("invalid stamp.has_decl tag {other}"))),
    };
    let immediate_flag = match r.read_u8("stamp.immediate")? {
        0 => ImmediateFlag::Standard,
        1 => ImmediateFlag::Immediate,
        2 => ImmediateFlag::Immediate64,
        other => return Err(r.err(format!("invalid immediate_flag tag {other}"))),
    };
    let c_count = r.read_count("stamp.constraints")?;
    let mut type_param_constraints = Vec::with_capacity(c_count);
    for _ in 0..c_count {
        type_param_constraints.push((r.read_u32("constraint.idx")?, r.read_u32("constraint.ty")?));
    }
    let class_variances = match r.read_u8("stamp.has_cls_var")? {
        0 => None,
        1 => {
            let n = r.read_count("stamp.cls_variances")?;
            let mut vs = Vec::with_capacity(n);
            for _ in 0..n {
                vs.push(decode_variance_tag(r)?);
            }
            Some(vs)
        }
        other => return Err(r.err(format!("invalid has_cls_var tag {other}"))),
    };
    let destructive_alias = match r.read_u8("stamp.destructive")? {
        0 => DestructiveAliasMarker::Normal,
        1 => DestructiveAliasMarker::DestructiveAlias,
        other => return Err(r.err(format!("invalid destructive_alias tag {other}"))),
    };
    let local_stamp_level = r.read_opt_u32("stamp.local_level")?;
    Ok(BinaryStampEntry {
        origin,
        type_decl,
        immediate_flag,
        type_param_constraints,
        class_variances,
        destructive_alias,
        local_stamp_level,
    })
}

/// Reads a [`BinaryTypeDeclInfo`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
///
/// # Returns
/// Decoded [`BinaryTypeDeclInfo`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on malformed wire bytes.
fn read_binary_type_decl(r: &mut BinReader<'_>) -> OlangResult<BinaryTypeDeclInfo> {
    let display_name = r.read_str("td.display_name")?;
    let pv_count = r.read_count("td.param_vars")?;
    let mut param_vars = Vec::with_capacity(pv_count);
    for _ in 0..pv_count {
        param_vars.push(r.read_u32("td.pvar")?);
    }
    let v_count = r.read_count("td.variances")?;
    let mut variances = Vec::with_capacity(v_count);
    for _ in 0..v_count {
        variances.push(decode_variance_tag(r)?);
    }
    let inj_count = r.read_count("td.injectivities")?;
    let mut injectivities = Vec::with_capacity(inj_count);
    for _ in 0..inj_count {
        injectivities.push(decode_injectivity_tag(r)?);
    }
    let manifest = r.read_opt_u32("td.manifest")?;
    let kind = match r.read_u8("td.kind")? {
        0 => BinarySemTypeKind::Abstract,
        1 => BinarySemTypeKind::Alias(r.read_u32("td.alias")?),
        2 => {
            let n = r.read_count("td.ctors")?;
            let mut cs = Vec::with_capacity(n);
            for _ in 0..n {
                cs.push(read_binary_ctor(r)?);
            }
            BinarySemTypeKind::Variant(cs)
        }
        3 => {
            let n = r.read_count("td.fields")?;
            let mut fs = Vec::with_capacity(n);
            for _ in 0..n {
                fs.push(read_binary_field(r)?);
            }
            BinarySemTypeKind::Record(fs)
        }
        4 => BinarySemTypeKind::Open,
        5 => BinarySemTypeKind::External(r.read_str("td.external_tag")?),
        other => return Err(r.err(format!("invalid SemTypeKind tag {other}"))),
    };
    let private_flag = decode_private_tag(r)?;
    let unboxed = decode_unboxed_tag(r)?;
    let local_scope_depth = r.read_opt_u32("td.local_scope_depth")?;
    Ok(BinaryTypeDeclInfo {
        display_name,
        param_vars,
        variances,
        injectivities,
        manifest,
        kind,
        private_flag,
        unboxed,
        local_scope_depth,
    })
}

/// Writes a [`BinaryTypeScheme`] into `w`.
///
/// # Arguments
/// * `w` - Destination [`BinWriter`].
/// * `scheme` - [`BinaryTypeScheme`].
fn write_binary_scheme(w: &mut BinWriter, scheme: &BinaryTypeScheme) {
    w.put_len(scheme.vars.len());
    for &v in &scheme.vars {
        w.put_u32(v);
    }
    w.put_u32(scheme.body_ty_idx);
}

/// Reads a [`BinaryTypeScheme`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
///
/// # Returns
/// Decoded [`BinaryTypeScheme`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on malformed wire bytes.
fn read_binary_scheme(r: &mut BinReader<'_>) -> OlangResult<BinaryTypeScheme> {
    let n = r.read_count("scheme.vars")?;
    let mut vars = Vec::with_capacity(n);
    for _ in 0..n {
        vars.push(r.read_u32("scheme.var")?);
    }
    let body_ty_idx = r.read_u32("scheme.body")?;
    Ok(BinaryTypeScheme { vars, body_ty_idx })
}

/// Writes a [`BinaryTy`] into `w`.
///
/// # Arguments
/// * `w` - Destination [`BinWriter`].
/// * `ty` - [`BinaryTy`] node.
fn write_binary_ty(w: &mut BinWriter, ty: &BinaryTy) {
    match ty {
        BinaryTy::Var(v) => {
            w.put_u8(0);
            w.put_u32(*v);
        }
        BinaryTy::Prim(p) => {
            w.put_u8(1);
            w.put_u8(encode_prim_ty(*p));
        }
        BinaryTy::Tuple(items) => {
            w.put_u8(2);
            w.put_len(items.len());
            for (lbl, t) in items {
                w.put_opt_str(lbl.as_deref());
                w.put_u32(*t);
            }
        }
        BinaryTy::Arrow {
            label,
            domain,
            codomain,
        } => write_binary_arrow_ty(w, label, *domain, *codomain),
        BinaryTy::ModArrow {
            param_name,
            param_stamp_idx,
            sig_idx,
            codomain,
        } => {
            w.put_u8(4);
            w.put_opt_str(param_name.as_deref());
            w.put_u32(*param_stamp_idx);
            w.put_u32(*sig_idx);
            w.put_u32(*codomain);
        }
        BinaryTy::Constr {
            stamp_idx,
            display_name,
            args,
        } => {
            w.put_u8(5);
            w.put_u32(*stamp_idx);
            w.put_str(display_name);
            w.put_len(args.len());
            for &a in args {
                w.put_u32(a);
            }
        }
        BinaryTy::Skolem(sk) => {
            w.put_u8(6);
            w.put_u32(*sk);
        }
        BinaryTy::Poly(scheme) => {
            w.put_u8(7);
            write_binary_scheme(w, scheme);
        }
        BinaryTy::PolyVariant(pr) => {
            w.put_u8(8);
            w.put_u32(*pr);
        }
        BinaryTy::Object(or) => {
            w.put_u8(9);
            w.put_u32(*or);
        }
        BinaryTy::Package {
            sig_name,
            sig_idx,
            constraints,
        } => {
            w.put_u8(10);
            w.put_str(sig_name);
            w.put_u32(*sig_idx);
            w.put_len(constraints.len());
            for (cname, cty) in constraints {
                w.put_str(cname);
                w.put_u32(*cty);
            }
        }
    }
}

/// Writes a [`BinaryTy::Arrow`] node into `w`.
///
/// # Arguments
/// * `w` - Destination [`BinWriter`].
/// * `label` - Serialized [`BinaryParamLabel`].
/// * `domain` - Domain type table index.
/// * `codomain` - Codomain type table index.
fn write_binary_arrow_ty(w: &mut BinWriter, label: &BinaryParamLabel, domain: u32, codomain: u32) {
    w.put_u8(3);
    match label {
        BinaryParamLabel::Nolabel => w.put_u8(0),
        BinaryParamLabel::Labeled(s) => {
            w.put_u8(1);
            w.put_str(s);
        }
        BinaryParamLabel::Optional(s) => {
            w.put_u8(2);
            w.put_str(s);
        }
    }
    w.put_u32(domain);
    w.put_u32(codomain);
}

/// Reads a [`BinaryTy`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
///
/// # Returns
/// Decoded [`BinaryTy`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on malformed wire bytes.
fn read_binary_ty(r: &mut BinReader<'_>) -> OlangResult<BinaryTy> {
    match r.read_u8("ty.tag")? {
        0 => Ok(BinaryTy::Var(r.read_u32("ty.var")?)),
        1 => Ok(BinaryTy::Prim(decode_prim_ty(r)?)),
        2 => {
            let n = r.read_count("ty.tuple")?;
            let mut items = Vec::with_capacity(n);
            for _ in 0..n {
                items.push((
                    r.read_opt_str("ty.tuple_lbl")?,
                    r.read_u32("ty.tuple_elem")?,
                ));
            }
            Ok(BinaryTy::Tuple(items))
        }
        3 => {
            let label = match r.read_u8("ty.arrow_lbl")? {
                0 => BinaryParamLabel::Nolabel,
                1 => BinaryParamLabel::Labeled(r.read_str("ty.lbl")?),
                2 => BinaryParamLabel::Optional(r.read_str("ty.opt_lbl")?),
                other => return Err(r.err(format!("invalid arrow label tag {other}"))),
            };
            let domain = r.read_u32("ty.domain")?;
            let codomain = r.read_u32("ty.codomain")?;
            Ok(BinaryTy::Arrow {
                label,
                domain,
                codomain,
            })
        }
        4 => Ok(BinaryTy::ModArrow {
            param_name: r.read_opt_str("ty.mod_arrow_name")?,
            param_stamp_idx: r.read_u32("ty.mod_arrow_stamp")?,
            sig_idx: r.read_u32("ty.mod_arrow_sig")?,
            codomain: r.read_u32("ty.mod_arrow_cod")?,
        }),
        5 => {
            let stamp_idx = r.read_u32("ty.constr_stamp")?;
            let display_name = r.read_str("ty.constr_name")?;
            let n = r.read_count("ty.constr_args")?;
            let mut args = Vec::with_capacity(n);
            for _ in 0..n {
                args.push(r.read_u32("ty.constr_arg")?);
            }
            Ok(BinaryTy::Constr {
                stamp_idx,
                display_name,
                args,
            })
        }
        6 => Ok(BinaryTy::Skolem(r.read_u32("ty.skolem")?)),
        7 => Ok(BinaryTy::Poly(read_binary_scheme(r)?)),
        8 => Ok(BinaryTy::PolyVariant(r.read_u32("ty.poly_row")?)),
        9 => Ok(BinaryTy::Object(r.read_u32("ty.obj_row")?)),
        10 => {
            let sig_name = r.read_str("ty.pkg_name")?;
            let sig_idx = r.read_u32("ty.pkg_sig")?;
            let n = r.read_count("ty.pkg_constraints")?;
            let mut constraints = Vec::with_capacity(n);
            for _ in 0..n {
                constraints.push((r.read_str("ty.pkg_cname")?, r.read_u32("ty.pkg_cty")?));
            }
            Ok(BinaryTy::Package {
                sig_name,
                sig_idx,
                constraints,
            })
        }
        other => Err(r.err(format!("invalid BinaryTy tag {other}"))),
    }
}

/// Writes a [`BinaryPolyRowState`] into `w`.
///
/// # Arguments
/// * `w` - Destination [`BinWriter`].
/// * `row` - [`BinaryPolyRowState`].
fn write_binary_poly_row(w: &mut BinWriter, row: &BinaryPolyRowState) {
    w.put_u8(match row.kind {
        PolyVariantKind::Exact => 0,
        PolyVariantKind::Open => 1,
        PolyVariantKind::Closed => 2,
    });
    w.put_len(row.tags.len());
    for (tname, spec) in &row.tags {
        w.put_str(tname);
        match spec {
            BinaryPolyTagSpec::Nullary => w.put_u8(0),
            BinaryPolyTagSpec::Single(p) => {
                w.put_u8(1);
                w.put_u32(*p);
            }
            BinaryPolyTagSpec::Conjunctive {
                empty_present,
                payloads,
            } => {
                w.put_u8(2);
                w.put_u8(match empty_present {
                    PresenceFlag::Absent => 0,
                    PresenceFlag::Present => 1,
                });
                w.put_len(payloads.len());
                for &p in payloads {
                    w.put_u32(p);
                }
            }
        }
    }
    w.put_len(row.gt_tags.len());
    for gt in &row.gt_tags {
        w.put_str(gt);
    }
    w.put_opt_u32(row.row_tail);
    w.put_opt_u32(row.link);
    w.put_u32(row.level);
}

/// Reads a [`BinaryPolyRowState`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
///
/// # Returns
/// Decoded [`BinaryPolyRowState`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on malformed wire bytes.
fn read_binary_poly_row(r: &mut BinReader<'_>) -> OlangResult<BinaryPolyRowState> {
    let kind = match r.read_u8("prow.kind")? {
        0 => PolyVariantKind::Exact,
        1 => PolyVariantKind::Open,
        2 => PolyVariantKind::Closed,
        other => return Err(r.err(format!("invalid PolyVariantKind tag {other}"))),
    };
    let t_count = r.read_count("prow.tags")?;
    let mut tags = Vec::with_capacity(t_count);
    for _ in 0..t_count {
        let tname = r.read_str("prow.tag_name")?;
        let spec = match r.read_u8("prow.tag_spec")? {
            0 => BinaryPolyTagSpec::Nullary,
            1 => BinaryPolyTagSpec::Single(r.read_u32("prow.single_ty")?),
            2 => {
                let empty_present = match r.read_u8("prow.presence")? {
                    0 => PresenceFlag::Absent,
                    1 => PresenceFlag::Present,
                    other => return Err(r.err(format!("invalid PresenceFlag tag {other}"))),
                };
                let pn = r.read_count("prow.conj_payloads")?;
                let mut payloads = Vec::with_capacity(pn);
                for _ in 0..pn {
                    payloads.push(r.read_u32("prow.conj_ty")?);
                }
                BinaryPolyTagSpec::Conjunctive {
                    empty_present,
                    payloads,
                }
            }
            other => return Err(r.err(format!("invalid PolyTagSpec tag {other}"))),
        };
        tags.push((tname, spec));
    }
    let gt_count = r.read_count("prow.gt_tags")?;
    let mut gt_tags = Vec::with_capacity(gt_count);
    for _ in 0..gt_count {
        gt_tags.push(r.read_str("prow.gt_tag")?);
    }
    let row_tail = r.read_opt_u32("prow.row_tail")?;
    let link = r.read_opt_u32("prow.link")?;
    let level = r.read_u32("prow.level")?;
    Ok(BinaryPolyRowState {
        kind,
        tags,
        gt_tags,
        row_tail,
        link,
        level,
    })
}

/// Writes a [`BinaryObjRowState`] into `w`.
///
/// # Arguments
/// * `w` - Destination [`BinWriter`].
/// * `row` - [`BinaryObjRowState`].
fn write_binary_obj_row(w: &mut BinWriter, row: &BinaryObjRowState) {
    w.put_len(row.methods.len());
    for (mname, entry) in &row.methods {
        w.put_str(mname);
        w.put_u32(entry.ty_idx);
        w.put_u8(encode_private_tag(entry.visibility));
    }
    w.put_u8(match row.open_flag {
        ClosedFlag::Closed => 0,
        ClosedFlag::Open => 1,
    });
    w.put_opt_u32(row.row_tail);
    w.put_opt_u32(row.link);
    w.put_u32(row.level);
}

/// Reads a [`BinaryObjRowState`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
///
/// # Returns
/// Decoded [`BinaryObjRowState`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on malformed wire bytes.
fn read_binary_obj_row(r: &mut BinReader<'_>) -> OlangResult<BinaryObjRowState> {
    let m_count = r.read_count("orow.methods")?;
    let mut methods = Vec::with_capacity(m_count);
    for _ in 0..m_count {
        let mname = r.read_str("orow.mname")?;
        let ty_idx = r.read_u32("orow.ty")?;
        let visibility = decode_private_tag(r)?;
        methods.push((mname, BinaryObjMethodEntry { ty_idx, visibility }));
    }
    let open_flag = match r.read_u8("orow.open_flag")? {
        0 => ClosedFlag::Closed,
        1 => ClosedFlag::Open,
        other => return Err(r.err(format!("invalid ClosedFlag tag {other}"))),
    };
    let row_tail = r.read_opt_u32("orow.row_tail")?;
    let link = r.read_opt_u32("orow.link")?;
    let level = r.read_u32("orow.level")?;
    Ok(BinaryObjRowState {
        methods,
        open_flag,
        row_tail,
        link,
        level,
    })
}

/// Writes a [`BinaryClassInfo`] into `w`.
///
/// # Arguments
/// * `w` - Destination [`BinWriter`].
/// * `cls` - [`BinaryClassInfo`].
fn write_binary_class(w: &mut BinWriter, cls: &BinaryClassInfo) {
    w.put_u32(cls.stamp_idx);
    w.put_str(&cls.name);
    w.put_len(cls.type_params.len());
    for &tp in &cls.type_params {
        w.put_u32(tp);
    }
    w.put_u8(match cls.virtual_flag {
        VirtualFlag::Concrete => 0,
        VirtualFlag::Virtual => 1,
    });
    w.put_u32(cls.constructor_ty_idx);
    w.put_len(cls.public_methods.len());
    for (m, t) in &cls.public_methods {
        w.put_str(m);
        w.put_u32(*t);
    }
    w.put_len(cls.private_methods.len());
    for (m, t) in &cls.private_methods {
        w.put_str(m);
        w.put_u32(*t);
    }
    w.put_len(cls.virtual_members.len());
    for vm in &cls.virtual_members {
        w.put_str(vm);
    }
    w.put_len(cls.inst_vars.len());
    for (iv, t, mf) in &cls.inst_vars {
        w.put_str(iv);
        w.put_u32(*t);
        w.put_u8(encode_mutable_tag(*mf));
    }
}

/// Reads a [`BinaryClassInfo`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
///
/// # Returns
/// Decoded [`BinaryClassInfo`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on malformed wire bytes.
fn read_binary_class(r: &mut BinReader<'_>) -> OlangResult<BinaryClassInfo> {
    let stamp_idx = r.read_u32("cls.stamp")?;
    let name = r.read_str("cls.name")?;
    let tp_n = r.read_count("cls.tparams")?;
    let mut type_params = Vec::with_capacity(tp_n);
    for _ in 0..tp_n {
        type_params.push(r.read_u32("cls.tparam")?);
    }
    let virtual_flag = match r.read_u8("cls.virtual")? {
        0 => VirtualFlag::Concrete,
        1 => VirtualFlag::Virtual,
        other => return Err(r.err(format!("invalid VirtualFlag tag {other}"))),
    };
    let constructor_ty_idx = r.read_u32("cls.ctor_ty")?;
    let pub_n = r.read_count("cls.pub_methods")?;
    let mut public_methods = Vec::with_capacity(pub_n);
    for _ in 0..pub_n {
        public_methods.push((r.read_str("cls.pub_m")?, r.read_u32("cls.pub_ty")?));
    }
    let priv_n = r.read_count("cls.priv_methods")?;
    let mut private_methods = Vec::with_capacity(priv_n);
    for _ in 0..priv_n {
        private_methods.push((r.read_str("cls.priv_m")?, r.read_u32("cls.priv_ty")?));
    }
    let vm_n = r.read_count("cls.virt_members")?;
    let mut virtual_members = Vec::with_capacity(vm_n);
    for _ in 0..vm_n {
        virtual_members.push(r.read_str("cls.vm")?);
    }
    let iv_n = r.read_count("cls.inst_vars")?;
    let mut inst_vars = Vec::with_capacity(iv_n);
    for _ in 0..iv_n {
        inst_vars.push((
            r.read_str("cls.iv_name")?,
            r.read_u32("cls.iv_ty")?,
            decode_mutable_tag(r)?,
        ));
    }
    Ok(BinaryClassInfo {
        stamp_idx,
        name,
        type_params,
        virtual_flag,
        constructor_ty_idx,
        public_methods,
        private_methods,
        virtual_members,
        inst_vars,
    })
}

/// Writes a [`BinaryModuleSigBody`] into `w`.
///
/// # Arguments
/// * `w` - Destination [`BinWriter`].
/// * `b` - [`BinaryModuleSigBody`].
fn write_binary_sig_body(w: &mut BinWriter, b: &BinaryModuleSigBody) {
    w.put_len(b.values.len());
    for (k, sch) in &b.values {
        w.put_str(k);
        write_binary_scheme(w, sch);
    }
    w.put_len(b.types.len());
    for (k, st) in &b.types {
        w.put_str(k);
        w.put_u32(*st);
    }
    w.put_len(b.ctors.len());
    for (k, c) in &b.ctors {
        w.put_str(k);
        write_binary_ctor(w, c);
    }
    w.put_len(b.fields.len());
    for (k, f) in &b.fields {
        w.put_str(k);
        write_binary_field(w, f);
    }
    w.put_len(b.modules.len());
    for (k, st, sg) in &b.modules {
        w.put_str(k);
        w.put_u32(*st);
        w.put_u32(*sg);
    }
    w.put_len(b.mod_types.len());
    for (k, sg) in &b.mod_types {
        w.put_str(k);
        w.put_u32(*sg);
    }
    w.put_len(b.classes.len());
    for (k, c) in &b.classes {
        w.put_str(k);
        write_binary_class(w, c);
    }
    w.put_len(b.class_types.len());
    for (k, ct) in &b.class_types {
        w.put_str(k);
        write_binary_class(w, ct);
    }
    write_binary_sig_body_extras(w, b);
}

/// Writes the secondary metadata tables of [`BinaryModuleSigBody`] into `w`.
///
/// # Arguments
/// * `w` - Destination [`BinWriter`].
/// * `b` - [`BinaryModuleSigBody`].
fn write_binary_sig_body_extras(w: &mut BinWriter, b: &BinaryModuleSigBody) {
    w.put_len(b.ordered_items.len());
    for item in &b.ordered_items {
        match item {
            BinarySigOrderedItem::Type(n, st) => {
                w.put_u8(0);
                w.put_str(n);
                w.put_u32(*st);
            }
            BinarySigOrderedItem::Value(n) => {
                w.put_u8(1);
                w.put_str(n);
            }
            BinarySigOrderedItem::Exception(n) => {
                w.put_u8(2);
                w.put_str(n);
            }
            BinarySigOrderedItem::Module(n) => {
                w.put_u8(3);
                w.put_str(n);
            }
            BinarySigOrderedItem::ModuleType(n, sid) => {
                w.put_u8(4);
                w.put_str(n);
                w.put_opt_u32(*sid);
            }
            BinarySigOrderedItem::Class(n) => {
                w.put_u8(5);
                w.put_str(n);
            }
            BinarySigOrderedItem::ClassType(n) => {
                w.put_u8(6);
                w.put_str(n);
            }
            BinarySigOrderedItem::ModuleAlias(n, target) => {
                w.put_u8(7);
                w.put_str(n);
                w.put_str(target);
            }
        }
    }
    w.put_len(b.dynamic_slots.len());
    for slot in &b.dynamic_slots {
        match slot {
            DynamicSlot::Value(n) => {
                w.put_u8(0);
                w.put_str(n);
            }
            DynamicSlot::Exception(n) => {
                w.put_u8(1);
                w.put_str(n);
            }
            DynamicSlot::Module(n) => {
                w.put_u8(2);
                w.put_str(n);
            }
            DynamicSlot::Class(n) => {
                w.put_u8(3);
                w.put_str(n);
            }
        }
    }
    w.put_len(b.item_spans.len());
    for (ns, name, sb, eb) in &b.item_spans {
        w.put_u8(*ns);
        w.put_str(name);
        w.put_u64(*sb);
        w.put_u64(*eb);
    }
    write_binary_sig_body_candidates_and_attrs(w, b);
}

/// Writes candidate stacks, `ext_ctors`, `external_decls`, `item_alerts`, and `item_docs` into `w`.
///
/// # Arguments
/// * `w` - Destination [`BinWriter`].
/// * `b` - [`BinaryModuleSigBody`].
fn write_binary_sig_body_candidates_and_attrs(w: &mut BinWriter, b: &BinaryModuleSigBody) {
    w.put_len(b.ctor_candidates.len());
    for (k, stack) in &b.ctor_candidates {
        w.put_str(k);
        w.put_len(stack.len());
        for c in stack {
            write_binary_ctor(w, c);
        }
    }
    w.put_len(b.field_candidates.len());
    for (k, stack) in &b.field_candidates {
        w.put_str(k);
        w.put_len(stack.len());
        for f in stack {
            write_binary_field(w, f);
        }
    }
    w.put_len(b.ext_ctors.len());
    for ec in &b.ext_ctors {
        write_binary_ctor(w, ec);
    }
    w.put_len(b.external_decls.len());
    for (k, meta) in &b.external_decls {
        w.put_str(k);
        w.put_len(meta.prim_names.len());
        for pn in &meta.prim_names {
            w.put_str(pn);
        }
        w.put_u8(match meta.alloc_mode {
            ExternalAllocMode::MayAllocate => 0,
            ExternalAllocMode::Noalloc => 1,
        });
        w.put_u8(encode_unboxed_tag(meta.unboxed_return));
        w.put_len(meta.unboxed_args.len());
        for &ua in &meta.unboxed_args {
            w.put_u8(encode_unboxed_tag(ua));
        }
    }
    w.put_len(b.item_alerts.len());
    for (ns, name, alerts) in &b.item_alerts {
        w.put_u8(*ns);
        w.put_str(name);
        w.put_len(alerts.len());
        for (an, am) in alerts {
            w.put_str(an);
            w.put_str(am);
        }
    }
    w.put_len(b.item_docs.len());
    for (ns, name, doc) in &b.item_docs {
        w.put_u8(*ns);
        w.put_str(name);
        w.put_str(doc);
    }
}

/// Reads a [`BinaryModuleSigBody`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
///
/// # Returns
/// Decoded [`BinaryModuleSigBody`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on malformed wire bytes.
fn read_binary_sig_body(r: &mut BinReader<'_>) -> OlangResult<BinaryModuleSigBody> {
    let val_n = r.read_count("body.values")?;
    let mut values = Vec::with_capacity(val_n);
    for _ in 0..val_n {
        values.push((r.read_str("body.val_k")?, read_binary_scheme(r)?));
    }
    let ty_n = r.read_count("body.types")?;
    let mut types = Vec::with_capacity(ty_n);
    for _ in 0..ty_n {
        types.push((r.read_str("body.ty_k")?, r.read_u32("body.ty_st")?));
    }
    let ctor_n = r.read_count("body.ctors")?;
    let mut ctors = Vec::with_capacity(ctor_n);
    for _ in 0..ctor_n {
        ctors.push((r.read_str("body.ctor_k")?, read_binary_ctor(r)?));
    }
    let fld_n = r.read_count("body.fields")?;
    let mut fields = Vec::with_capacity(fld_n);
    for _ in 0..fld_n {
        fields.push((r.read_str("body.fld_k")?, read_binary_field(r)?));
    }
    let mod_n = r.read_count("body.modules")?;
    let mut modules = Vec::with_capacity(mod_n);
    for _ in 0..mod_n {
        modules.push((
            r.read_str("body.mod_k")?,
            r.read_u32("body.mod_st")?,
            r.read_u32("body.mod_sg")?,
        ));
    }
    let mt_n = r.read_count("body.mod_types")?;
    let mut mod_types = Vec::with_capacity(mt_n);
    for _ in 0..mt_n {
        mod_types.push((r.read_str("body.mt_k")?, r.read_u32("body.mt_sg")?));
    }
    let cls_n = r.read_count("body.classes")?;
    let mut classes = Vec::with_capacity(cls_n);
    for _ in 0..cls_n {
        classes.push((r.read_str("body.cls_k")?, read_binary_class(r)?));
    }
    let ct_n = r.read_count("body.class_types")?;
    let mut class_types = Vec::with_capacity(ct_n);
    for _ in 0..ct_n {
        class_types.push((r.read_str("body.ct_k")?, read_binary_class(r)?));
    }
    let mut body = BinaryModuleSigBody {
        values,
        types,
        ctors,
        fields,
        modules,
        mod_types,
        classes,
        class_types,
        ..BinaryModuleSigBody::default()
    };
    read_binary_sig_body_extras(r, &mut body)?;
    Ok(body)
}

/// Reads secondary metadata tables of [`BinaryModuleSigBody`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
/// * `body` - Partially populated [`BinaryModuleSigBody`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on malformed wire bytes.
fn read_binary_sig_body_extras(
    r: &mut BinReader<'_>,
    body: &mut BinaryModuleSigBody,
) -> OlangResult<()> {
    let ord_n = r.read_count("body.ordered_items")?;
    let mut ordered_items = Vec::with_capacity(ord_n);
    for _ in 0..ord_n {
        let item = match r.read_u8("body.ord_tag")? {
            0 => BinarySigOrderedItem::Type(r.read_str("ord.ty")?, r.read_u32("ord.st")?),
            1 => BinarySigOrderedItem::Value(r.read_str("ord.val")?),
            2 => BinarySigOrderedItem::Exception(r.read_str("ord.exn")?),
            3 => BinarySigOrderedItem::Module(r.read_str("ord.mod")?),
            4 => BinarySigOrderedItem::ModuleType(
                r.read_str("ord.mt")?,
                r.read_opt_u32("ord.mt_sid")?,
            ),
            5 => BinarySigOrderedItem::Class(r.read_str("ord.cls")?),
            6 => BinarySigOrderedItem::ClassType(r.read_str("ord.ct")?),
            7 => BinarySigOrderedItem::ModuleAlias(
                r.read_str("ord.ma_name")?,
                r.read_str("ord.ma_target")?,
            ),
            other => return Err(r.err(format!("invalid ordered_item tag {other}"))),
        };
        ordered_items.push(item);
    }
    let dyn_n = r.read_count("body.dynamic_slots")?;
    let mut dynamic_slots = Vec::with_capacity(dyn_n);
    for _ in 0..dyn_n {
        let slot = match r.read_u8("body.dyn_tag")? {
            0 => DynamicSlot::Value(r.read_str("dyn.val")?),
            1 => DynamicSlot::Exception(r.read_str("dyn.exn")?),
            2 => DynamicSlot::Module(r.read_str("dyn.mod")?),
            3 => DynamicSlot::Class(r.read_str("dyn.cls")?),
            other => return Err(r.err(format!("invalid DynamicSlot tag {other}"))),
        };
        dynamic_slots.push(slot);
    }
    let sp_n = r.read_count("body.item_spans")?;
    let mut item_spans = Vec::with_capacity(sp_n);
    for _ in 0..sp_n {
        item_spans.push((
            r.read_u8("sp.ns")?,
            r.read_str("sp.name")?,
            r.read_u64("sp.start")?,
            r.read_u64("sp.end")?,
        ));
    }
    body.ordered_items = ordered_items;
    body.dynamic_slots = dynamic_slots;
    body.item_spans = item_spans;
    read_binary_sig_body_candidates_and_attrs(r, body)
}

/// Reads candidate stacks, `ext_ctors`, `external_decls`, `item_alerts`, and `item_docs` from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
/// * `body` - Mutable [`BinaryModuleSigBody`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on malformed wire bytes.
fn read_binary_sig_body_candidates_and_attrs(
    r: &mut BinReader<'_>,
    body: &mut BinaryModuleSigBody,
) -> OlangResult<()> {
    let cc_n = r.read_count("body.ctor_candidates")?;
    let mut ctor_candidates = Vec::with_capacity(cc_n);
    for _ in 0..cc_n {
        let k = r.read_str("cc.name")?;
        let sn = r.read_count("cc.stack")?;
        let mut stack = Vec::with_capacity(sn);
        for _ in 0..sn {
            stack.push(read_binary_ctor(r)?);
        }
        ctor_candidates.push((k, stack));
    }
    let fc_n = r.read_count("body.field_candidates")?;
    let mut field_candidates = Vec::with_capacity(fc_n);
    for _ in 0..fc_n {
        let k = r.read_str("fc.name")?;
        let sn = r.read_count("fc.stack")?;
        let mut stack = Vec::with_capacity(sn);
        for _ in 0..sn {
            stack.push(read_binary_field(r)?);
        }
        field_candidates.push((k, stack));
    }
    let ec_n = r.read_count("body.ext_ctors")?;
    let mut ext_ctors = Vec::with_capacity(ec_n);
    for _ in 0..ec_n {
        ext_ctors.push(read_binary_ctor(r)?);
    }
    let ext_n = r.read_count("body.external_decls")?;
    let mut external_decls = Vec::with_capacity(ext_n);
    for _ in 0..ext_n {
        let k = r.read_str("ext.name")?;
        let pn = r.read_count("ext.prim_names")?;
        let mut prim_names = Vec::with_capacity(pn);
        for _ in 0..pn {
            prim_names.push(r.read_str("ext.prim")?);
        }
        let alloc_mode = match r.read_u8("ext.alloc_mode")? {
            0 => ExternalAllocMode::MayAllocate,
            1 => ExternalAllocMode::Noalloc,
            other => return Err(r.err(format!("invalid ExternalAllocMode tag {other}"))),
        };
        let unboxed_return = decode_unboxed_tag(r)?;
        let ua_n = r.read_count("ext.unboxed_args")?;
        let mut unboxed_args = Vec::with_capacity(ua_n);
        for _ in 0..ua_n {
            unboxed_args.push(decode_unboxed_tag(r)?);
        }
        external_decls.push((
            k,
            ExternalDeclMeta {
                prim_names,
                alloc_mode,
                unboxed_return,
                unboxed_args,
            },
        ));
    }
    let al_n = r.read_count("body.item_alerts")?;
    let mut item_alerts = Vec::with_capacity(al_n);
    for _ in 0..al_n {
        let ns = r.read_u8("alert.ns")?;
        let name = r.read_str("alert.item")?;
        let an = r.read_count("alert.list")?;
        let mut list = Vec::with_capacity(an);
        for _ in 0..an {
            list.push((r.read_str("alert.k")?, r.read_str("alert.msg")?));
        }
        item_alerts.push((ns, name, list));
    }
    let doc_n = r.read_count("body.item_docs")?;
    let mut item_docs = Vec::with_capacity(doc_n);
    for _ in 0..doc_n {
        item_docs.push((
            r.read_u8("doc.ns")?,
            r.read_str("doc.item")?,
            r.read_str("doc.body")?,
        ));
    }
    body.ctor_candidates = ctor_candidates;
    body.field_candidates = field_candidates;
    body.ext_ctors = ext_ctors;
    body.external_decls = external_decls;
    body.item_alerts = item_alerts;
    body.item_docs = item_docs;
    Ok(())
}

/// Evaluation state of a `BinaryTy` slot during cycle-checked arena materialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TyHydrateSlot {
    /// Not yet visited.
    Unvisited,
    /// Currently on the active recursion stack.
    Visiting,
    /// Allocated in target [`TypeArena`].
    Ready(TypeId),
}

/// Resolution result for a stamp slot during hydration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StampResolutionKind {
    /// Resolved against an already-loaded external module or reserved `< 100` built-in stamp.
    ReusedLive(StampId),
    /// Minted fresh in the target [`TypeArena`] (local declaration or standalone fallback).
    MintedFresh(StampId),
}

impl StampResolutionKind {
    /// Extracts the underlying [`StampId`].
    ///
    /// # Returns
    /// Resolved [`StampId`].
    const fn stamp(self) -> StampId {
        match self {
            Self::ReusedLive(s) | Self::MintedFresh(s) => s,
        }
    }
}

impl BinarySemSigGraph {
    /// Extracts the minimal reachable [`BinarySemSigGraph`] from an elaborated [`crate::TypedModule`].
    ///
    /// Uses `typed.external_modules` to preserve exact cross-module nominal [`StampId`] provenance.
    ///
    /// # Arguments
    /// * `typed` - Elaborated [`crate::TypedModule`].
    ///
    /// # Returns
    /// Minimal [`BinarySemSigGraph`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `typed.unit_sig` or any reachable arena handle is out of bounds.
    pub fn from_typed_module(typed: &crate::TypedModule) -> OlangResult<Self> {
        Self::from_arena_sig_with_externals(
            &typed.unit_name,
            &typed.arena,
            typed.unit_sig,
            Some(&typed.external_modules),
        )
    }

    /// Extracts the minimal reachable [`BinarySemSigGraph`] from `(unit_name, arena, root_sig)`.
    ///
    /// # Arguments
    /// * `unit_name` - Capitalized compilation unit name.
    /// * `arena` - Shared [`TypeArena`].
    /// * `root_sig` - Root exported [`SigId`].
    ///
    /// # Returns
    /// Minimal [`BinarySemSigGraph`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `root_sig` or any reachable arena handle is out of bounds.
    pub fn from_arena_sig(
        unit_name: &str,
        arena: &TypeArena,
        root_sig: SigId,
    ) -> OlangResult<Self> {
        Self::from_arena_sig_with_externals(unit_name, arena, root_sig, None)
    }

    /// Extracts the minimal reachable [`BinarySemSigGraph`] with an explicit external module index.
    ///
    /// # Arguments
    /// * `unit_name` - Capitalized compilation unit name.
    /// * `arena` - Shared [`TypeArena`].
    /// * `root_sig` - Root exported [`SigId`].
    /// * `external_modules` - Optional `module_name -> SigId` map of imported modules.
    ///
    /// # Returns
    /// Minimal [`BinarySemSigGraph`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `root_sig` or any reachable arena handle is out of bounds.
    pub fn from_arena_sig_with_externals(
        unit_name: &str,
        arena: &TypeArena,
        root_sig: SigId,
        external_modules: Option<&BTreeMap<String, SigId>>,
    ) -> OlangResult<Self> {
        SubgraphCollector::new(unit_name, arena, root_sig, external_modules).finish(root_sig)
    }

    /// Returns `(sig_count, ty_count, stamp_count)` of the serialized reachable subgraph.
    ///
    /// # Returns
    /// Tuple `(sigs.len(), tys.len(), stamps.len())`.
    #[must_use]
    pub const fn reachable_counts(&self) -> (usize, usize, usize) {
        (self.sigs.len(), self.tys.len(), self.stamps.len())
    }

    /// Appends the binary wire representation of `self` into `w`.
    ///
    /// # Arguments
    /// * `w` - Destination [`BinWriter`].
    fn write_into(&self, w: &mut BinWriter) {
        w.put_str(&self.unit_name);
        w.put_u32(self.root_sig_idx);
        w.put_len(self.stamps.len());
        for s in &self.stamps {
            write_binary_stamp_entry(w, s);
        }
        w.put_len(self.private_ext_ctors.len());
        for (st_idx, cname) in &self.private_ext_ctors {
            w.put_u32(*st_idx);
            w.put_str(cname);
        }
        w.put_len(self.vars.len());
        for v in &self.vars {
            match v {
                BinaryTypeVarState::Unbound { level, weak } => {
                    w.put_u8(0);
                    w.put_u32(*level);
                    w.put_u8(match weak {
                        WeakFlag::Generalizable => 0,
                        WeakFlag::WeakMonomorphic => 1,
                    });
                }
                BinaryTypeVarState::Link(t) => {
                    w.put_u8(1);
                    w.put_u32(*t);
                }
            }
        }
        w.put_len(self.skolems.len());
        for sk in &self.skolems {
            w.put_str(&sk.name);
            w.put_u32(sk.scope_depth);
            w.put_u8(match sk.origin {
                SkolemOrigin::LocallyAbstract => 0,
                SkolemOrigin::Existential => 1,
                SkolemOrigin::PolyCheck => 2,
            });
            w.put_u32(sk.level);
        }
        w.put_len(self.poly_rows.len());
        for pr in &self.poly_rows {
            write_binary_poly_row(w, pr);
        }
        w.put_len(self.obj_rows.len());
        for or in &self.obj_rows {
            write_binary_obj_row(w, or);
        }
        w.put_len(self.tys.len());
        for ty in &self.tys {
            write_binary_ty(w, ty);
        }
        w.put_len(self.sigs.len());
        for sig in &self.sigs {
            match sig {
                BinarySemSig::Structure(body) => {
                    w.put_u8(0);
                    write_binary_sig_body(w, body);
                }
                BinarySemSig::Functor {
                    param,
                    result_sig_idx,
                } => {
                    w.put_u8(1);
                    match param {
                        BinaryFunctorParam::Unit => w.put_u8(0),
                        BinaryFunctorParam::Named {
                            name,
                            param_stamp_idx,
                            sig_idx,
                        } => {
                            w.put_u8(1);
                            w.put_opt_str(name.as_deref());
                            w.put_u32(*param_stamp_idx);
                            w.put_u32(*sig_idx);
                        }
                    }
                    w.put_u32(*result_sig_idx);
                }
            }
        }
    }

    /// Decodes a [`BinarySemSigGraph`] from an active [`BinReader`].
    ///
    /// # Arguments
    /// * `r` - Source [`BinReader`].
    ///
    /// # Returns
    /// Decoded [`BinarySemSigGraph`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on malformed or truncated subgraph bytes.
    fn read_from(r: &mut BinReader<'_>) -> OlangResult<Self> {
        let unit_name = r.read_str("graph.unit_name")?;
        let root_sig_idx = r.read_u32("graph.root_sig_idx")?;
        let stamp_count = r.read_count("graph.stamps")?;
        let mut stamps = Vec::with_capacity(stamp_count);
        for _ in 0..stamp_count {
            stamps.push(read_binary_stamp_entry(r)?);
        }
        let pec_n = r.read_count("graph.private_ext_ctors")?;
        let mut private_ext_ctors = Vec::with_capacity(pec_n);
        for _ in 0..pec_n {
            private_ext_ctors.push((r.read_u32("pec.st")?, r.read_str("pec.name")?));
        }
        let var_n = r.read_count("graph.vars")?;
        let mut vars = Vec::with_capacity(var_n);
        for _ in 0..var_n {
            let vst = match r.read_u8("var.tag")? {
                0 => {
                    let level = r.read_u32("var.level")?;
                    let weak = match r.read_u8("var.weak")? {
                        0 => WeakFlag::Generalizable,
                        1 => WeakFlag::WeakMonomorphic,
                        other => return Err(r.err(format!("invalid WeakFlag tag {other}"))),
                    };
                    BinaryTypeVarState::Unbound { level, weak }
                }
                1 => BinaryTypeVarState::Link(r.read_u32("var.link")?),
                other => return Err(r.err(format!("invalid TypeVarState tag {other}"))),
            };
            vars.push(vst);
        }
        let skolem_count = r.read_count("graph.skolems")?;
        let mut skolems = Vec::with_capacity(skolem_count);
        for _ in 0..skolem_count {
            let name = r.read_str("sk.name")?;
            let scope_depth = r.read_u32("sk.depth")?;
            let origin = match r.read_u8("sk.origin")? {
                0 => SkolemOrigin::LocallyAbstract,
                1 => SkolemOrigin::Existential,
                2 => SkolemOrigin::PolyCheck,
                other => return Err(r.err(format!("invalid SkolemOrigin tag {other}"))),
            };
            let level = r.read_u32("sk.level")?;
            skolems.push(BinarySkolemEntry {
                name,
                scope_depth,
                origin,
                level,
            });
        }
        Self::read_rows_tys_and_sigs(
            r,
            unit_name,
            root_sig_idx,
            stamps,
            private_ext_ctors,
            (vars, skolems),
        )
    }

    /// Reads the trailing `poly_rows`, `obj_rows`, `tys`, and `sigs` pools of a [`BinarySemSigGraph`].
    ///
    /// # Arguments
    /// * `r` - Source [`BinReader`].
    /// * `unit_name` - Decoded unit name.
    /// * `root_sig_idx` - Decoded root signature index.
    /// * `stamps` - Decoded stamp entries.
    /// * `private_ext_ctors` - Decoded private extensible constructor entries.
    /// * `vars_and_skolems` - Pair `(vars, skolems)`.
    ///
    /// # Returns
    /// Complete [`BinarySemSigGraph`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on malformed wire bytes.
    fn read_rows_tys_and_sigs(
        r: &mut BinReader<'_>,
        unit_name: String,
        root_sig_idx: u32,
        stamps: Vec<BinaryStampEntry>,
        private_ext_ctors: Vec<(u32, String)>,
        vars_and_skolems: (Vec<BinaryTypeVarState>, Vec<BinarySkolemEntry>),
    ) -> OlangResult<Self> {
        let (vars, skolems) = vars_and_skolems;
        let pr_n = r.read_count("graph.poly_rows")?;
        let mut poly_rows = Vec::with_capacity(pr_n);
        for _ in 0..pr_n {
            poly_rows.push(read_binary_poly_row(r)?);
        }
        let or_n = r.read_count("graph.obj_rows")?;
        let mut obj_rows = Vec::with_capacity(or_n);
        for _ in 0..or_n {
            obj_rows.push(read_binary_obj_row(r)?);
        }
        let ty_n = r.read_count("graph.tys")?;
        let mut tys = Vec::with_capacity(ty_n);
        for _ in 0..ty_n {
            tys.push(read_binary_ty(r)?);
        }
        let sig_n = r.read_count("graph.sigs")?;
        let mut sigs = Vec::with_capacity(sig_n);
        for _ in 0..sig_n {
            let bsig = match r.read_u8("sig.tag")? {
                0 => BinarySemSig::Structure(Box::new(read_binary_sig_body(r)?)),
                1 => {
                    let param = match r.read_u8("sig.fparam")? {
                        0 => BinaryFunctorParam::Unit,
                        1 => BinaryFunctorParam::Named {
                            name: r.read_opt_str("fparam.name")?,
                            param_stamp_idx: r.read_u32("fparam.st")?,
                            sig_idx: r.read_u32("fparam.sig")?,
                        },
                        other => return Err(r.err(format!("invalid FunctorParam tag {other}"))),
                    };
                    let result_sig_idx = r.read_u32("sig.fresult")?;
                    BinarySemSig::Functor {
                        param,
                        result_sig_idx,
                    }
                }
                other => return Err(r.err(format!("invalid SemSig tag {other}"))),
            };
            sigs.push(bsig);
        }
        Ok(Self {
            unit_name,
            root_sig_idx,
            stamps,
            private_ext_ctors,
            vars,
            skolems,
            poly_rows,
            obj_rows,
            tys,
            sigs,
        })
    }

    /// Hydrates this [`BinarySemSigGraph`] directly into `(arena, env)` in `O(subgraph_size)`
    /// without re-parsing `.mli` text, returning the hydrated root [`SigId`].
    ///
    /// Resolves external stamps (`"Base.box"`, `"M.Sub.t"`) against `env` so nominal type equality
    /// holds across separate-compilation diamond dependency graphs.
    ///
    /// # Arguments
    /// * `path` - Artifact path for error reporting.
    /// * `arena` - Target [`TypeArena`].
    /// * `env` - Target [`LexicalEnv`] supplying already-loaded external modules.
    ///
    /// # Returns
    /// Hydrated root [`SigId`] in `arena`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] if any serialized table index is out of bounds.
    pub fn hydrate_into_arena(
        &self,
        path: &Path,
        arena: &mut TypeArena,
        env: &mut LexicalEnv,
    ) -> OlangResult<SigId> {
        let mut no_loader = |_mod_name: &str,
                             _a: &mut TypeArena,
                             _e: &mut LexicalEnv|
         -> OlangResult<()> { Ok(()) };
        self.hydrate_with_demand_hook(path, arena, env, &mut no_loader)
    }

    /// Hydrates this [`BinarySemSigGraph`] into `(arena, env)` and registers `self.unit_name` as a root module in `env`.
    ///
    /// # Arguments
    /// * `path` - Artifact path for error reporting.
    /// * `arena` - Target [`TypeArena`].
    /// * `env` - Target [`LexicalEnv`].
    ///
    /// # Returns
    /// Pair `(module_stamp, root_sig_id)`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid binary indices.
    pub fn hydrate_and_register_module(
        &self,
        path: &Path,
        arena: &mut TypeArena,
        env: &mut LexicalEnv,
    ) -> OlangResult<(StampId, SigId)> {
        let sig_id = self.hydrate_into_arena(path, arena, env)?;
        let mstamp = arena.fresh_stamp();
        env.insert_module(&self.unit_name, mstamp, sig_id, None);
        Ok((mstamp, sig_id))
    }

    /// Hydrates `self` into `(arena, env)` invoking `ensure_ext_module` whenever an external module
    /// path's root unit is not yet present in `env`.
    ///
    /// # Arguments
    /// * `path` - Artifact path for diagnostics.
    /// * `arena` - Target [`TypeArena`].
    /// * `env` - Target [`LexicalEnv`].
    /// * `ensure_ext_module` - Callback ensuring a referenced root module name is demand-loaded into `env`.
    ///
    /// # Returns
    /// Hydrated root [`SigId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on demand-load failure or out-of-bounds binary indices.
    fn hydrate_with_demand_hook(
        &self,
        path: &Path,
        arena: &mut TypeArena,
        env: &mut LexicalEnv,
        ensure_ext_module: &mut DemandModuleHook<'_>,
    ) -> OlangResult<SigId> {
        let mut stamp_res = Vec::with_capacity(self.stamps.len());
        for entry in &self.stamps {
            stamp_res.push(resolve_or_mint_stamp(
                &entry.origin,
                arena,
                env,
                ensure_ext_module,
            )?);
        }
        let stamp_map: Vec<StampId> = stamp_res.iter().map(|r| r.stamp()).collect();

        let mut var_map = Vec::with_capacity(self.vars.len());
        for vstate in &self.vars {
            let init = match vstate {
                BinaryTypeVarState::Unbound { level, weak } => TypeVarState::Unbound {
                    level: TypeLevel::new(*level),
                    weak: *weak,
                },
                BinaryTypeVarState::Link(_) => TypeVarState::Unbound {
                    level: TypeLevel::ROOT,
                    weak: WeakFlag::Generalizable,
                },
            };
            var_map.push(arena.alloc_var_with_state(init));
        }

        let mut skolem_map = Vec::with_capacity(self.skolems.len());
        for sk in &self.skolems {
            let (_, sk_ty) = arena.fresh_skolem_at_level(
                &sk.name,
                sk.scope_depth,
                TypeLevel::new(sk.level),
                sk.origin,
            );
            skolem_map.push(sk_ty);
        }

        let mut poly_row_map = Vec::with_capacity(self.poly_rows.len());
        for _ in &self.poly_rows {
            poly_row_map.push(arena.alloc_poly_row(PolyRowState {
                kind: PolyVariantKind::Exact,
                tags: BTreeMap::new(),
                gt_tags: BTreeSet::new(),
                row_tail: None,
                link: None,
                level: TypeLevel::ROOT,
            }));
        }

        let mut obj_row_map = Vec::with_capacity(self.obj_rows.len());
        for _ in &self.obj_rows {
            obj_row_map.push(arena.alloc_obj_row(ObjRowState {
                methods: BTreeMap::new(),
                open_flag: ClosedFlag::Closed,
                row_tail: None,
                link: None,
                level: TypeLevel::ROOT,
            }));
        }

        let mut sig_map = Vec::with_capacity(self.sigs.len());
        for _ in &self.sigs {
            sig_map.push(arena.alloc_sig(SemSig::Structure(Box::default())));
        }

        let ctx = HydrateHandles {
            path,
            stamp_map: &stamp_map,
            var_map: &var_map,
            skolem_map: &skolem_map,
            poly_row_map: &poly_row_map,
            obj_row_map: &obj_row_map,
            sig_map: &sig_map,
        };
        let ty_map = self.materialize_all_tys(&ctx, arena)?;
        self.seal_links_rows_and_decls(&ctx, &stamp_res, &ty_map, arena)?;
        self.populate_all_sigs(&ctx, &ty_map, arena, env)?;
        ctx.sig(self.root_sig_idx)
    }

    /// Materializes every [`BinaryTy`] in `self.tys` into `arena` with cycle detection.
    ///
    /// # Arguments
    /// * `ctx` - Pre-allocated [`HydrateHandles`].
    /// * `arena` - Target [`TypeArena`].
    ///
    /// # Returns
    /// Dense `Vec<TypeId>` aligned with `self.tys`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on out-of-bounds or cyclic direct `Ty` indices.
    fn materialize_all_tys(
        &self,
        ctx: &HydrateHandles<'_>,
        arena: &mut TypeArena,
    ) -> OlangResult<Vec<TypeId>> {
        let mut slots = vec![TyHydrateSlot::Unvisited; self.tys.len()];
        let mut out = Vec::with_capacity(self.tys.len());
        for idx in 0..self.tys.len() {
            let idx_u32 = u32::try_from(idx).unwrap_or(u32::MAX);
            out.push(self.materialize_one_ty(idx_u32, ctx, &mut slots, arena)?);
        }
        Ok(out)
    }

    /// Cycle-checked recursive worker materializing `self.tys[idx]` into `arena`.
    ///
    /// # Arguments
    /// * `idx` - Target index in `self.tys`.
    /// * `ctx` - Pre-allocated [`HydrateHandles`].
    /// * `slots` - Memo/cycle table.
    /// * `arena` - Target [`TypeArena`].
    ///
    /// # Returns
    /// Hydrated [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on invalid or cyclic indices.
    fn materialize_one_ty(
        &self,
        idx: u32,
        ctx: &HydrateHandles<'_>,
        slots: &mut [TyHydrateSlot],
        arena: &mut TypeArena,
    ) -> OlangResult<TypeId> {
        let pos = usize::try_from(idx).unwrap_or(usize::MAX);
        let Some((state, bty)) = slots.get(pos).copied().zip(self.tys.get(pos)) else {
            return Err(ctx.err(format!("out-of-bounds BinaryTy index {idx}")));
        };
        match state {
            TyHydrateSlot::Ready(tid) => return Ok(tid),
            TyHydrateSlot::Visiting => {
                return Err(ctx.err(format!("cyclic direct BinaryTy index {idx}")));
            }
            TyHydrateSlot::Unvisited => {}
        }
        for s in slots.iter_mut().skip(pos).take(1) {
            *s = TyHydrateSlot::Visiting;
        }
        let tid = match bty {
            BinaryTy::Var(v_idx) => ctx.var_pair(*v_idx)?.1,
            BinaryTy::Prim(p) => arena.alloc(Ty::Prim(*p)),
            BinaryTy::Skolem(sk_idx) => ctx.skolem(*sk_idx)?,
            BinaryTy::PolyVariant(pr_idx) => ctx.poly_row(*pr_idx)?.1,
            BinaryTy::Object(or_idx) => ctx.obj_row(*or_idx)?.1,
            BinaryTy::Tuple(items) => self.materialize_tuple_ty(items, ctx, slots, arena)?,
            BinaryTy::Arrow {
                label,
                domain,
                codomain,
            } => self.materialize_arrow_ty(label, (*domain, *codomain), ctx, slots, arena)?,
            BinaryTy::ModArrow {
                param_name,
                param_stamp_idx,
                sig_idx,
                codomain,
            } => self.materialize_mod_arrow_ty(
                (param_name.as_deref(), *param_stamp_idx, *sig_idx, *codomain),
                ctx,
                slots,
                arena,
            )?,
            BinaryTy::Constr {
                stamp_idx,
                display_name,
                args,
            } => {
                let st = ctx.stamp(*stamp_idx)?;
                let mut hargs = Vec::with_capacity(args.len());
                for &a in args {
                    hargs.push(self.materialize_one_ty(a, ctx, slots, arena)?);
                }
                arena.alloc(Ty::Constr {
                    stamp: st,
                    display_name: display_name.clone(),
                    args: hargs,
                })
            }
            BinaryTy::Poly(sch) => {
                let mut vars = Vec::with_capacity(sch.vars.len());
                for &v in &sch.vars {
                    vars.push(ctx.var_pair(v)?.0);
                }
                let body = self.materialize_one_ty(sch.body_ty_idx, ctx, slots, arena)?;
                arena.alloc(Ty::Poly(TypeScheme { vars, body }))
            }
            BinaryTy::Package {
                sig_name,
                sig_idx,
                constraints,
            } => {
                let sid = ctx.sig(*sig_idx)?;
                let mut hcs = Vec::with_capacity(constraints.len());
                for (cn, cty) in constraints {
                    hcs.push((
                        cn.clone(),
                        self.materialize_one_ty(*cty, ctx, slots, arena)?,
                    ));
                }
                arena.alloc(Ty::Package {
                    sig_name: sig_name.clone(),
                    sig_id: sid,
                    constraints: hcs,
                })
            }
        };
        for s in slots.iter_mut().skip(pos).take(1) {
            *s = TyHydrateSlot::Ready(tid);
        }
        Ok(tid)
    }

    /// Materializes a [`BinaryTy::Tuple`] into `arena`.
    ///
    /// # Arguments
    /// * `items` - Serialized `(optional_label, ty_idx)` element pairs.
    /// * `ctx` - [`HydrateHandles`].
    /// * `slots` - Cycle/memo table.
    /// * `arena` - Target [`TypeArena`].
    ///
    /// # Returns
    /// Hydrated tuple [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid tuple label or child indices.
    fn materialize_tuple_ty(
        &self,
        items: &[(Option<String>, u32)],
        ctx: &HydrateHandles<'_>,
        slots: &mut [TyHydrateSlot],
        arena: &mut TypeArena,
    ) -> OlangResult<TypeId> {
        let mut hitems = Vec::with_capacity(items.len());
        for (lbl, sub) in items {
            let hlbl = match lbl {
                Some(s) => Some(
                    LabelIdent::new(s.clone())
                        .map_err(|_| ctx.err(format!("invalid tuple label '{s}'")))?,
                ),
                None => None,
            };
            hitems.push((hlbl, self.materialize_one_ty(*sub, ctx, slots, arena)?));
        }
        Ok(arena.alloc(Ty::Tuple(hitems)))
    }

    /// Materializes a [`BinaryTy::Arrow`] into `arena`.
    ///
    /// # Arguments
    /// * `label` - Serialized [`BinaryParamLabel`].
    /// * `ends` - Pair `(domain_idx, codomain_idx)`.
    /// * `ctx` - [`HydrateHandles`].
    /// * `slots` - Cycle/memo table.
    /// * `arena` - Target [`TypeArena`].
    ///
    /// # Returns
    /// Hydrated arrow [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid label or child indices.
    fn materialize_arrow_ty(
        &self,
        label: &BinaryParamLabel,
        ends: (u32, u32),
        ctx: &HydrateHandles<'_>,
        slots: &mut [TyHydrateSlot],
        arena: &mut TypeArena,
    ) -> OlangResult<TypeId> {
        let hlabel = match label {
            BinaryParamLabel::Nolabel => ParamLabel::Nolabel,
            BinaryParamLabel::Labeled(s) => ParamLabel::Labeled(
                LabelIdent::new(s.clone())
                    .map_err(|_| ctx.err(format!("invalid arrow label '{s}'")))?,
            ),
            BinaryParamLabel::Optional(s) => ParamLabel::Optional(
                LabelIdent::new(s.clone())
                    .map_err(|_| ctx.err(format!("invalid optional label '{s}'")))?,
            ),
        };
        let d = self.materialize_one_ty(ends.0, ctx, slots, arena)?;
        let c = self.materialize_one_ty(ends.1, ctx, slots, arena)?;
        Ok(arena.alloc(Ty::Arrow {
            label: hlabel,
            domain: d,
            codomain: c,
        }))
    }

    /// Materializes a [`BinaryTy::ModArrow`] into `arena`.
    ///
    /// # Arguments
    /// * `spec` - Tuple `(param_name, param_stamp_idx, sig_idx, codomain_idx)`.
    /// * `ctx` - [`HydrateHandles`].
    /// * `slots` - Cycle/memo table.
    /// * `arena` - Target [`TypeArena`].
    ///
    /// # Returns
    /// Hydrated modular-arrow [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid identifier or child indices.
    fn materialize_mod_arrow_ty(
        &self,
        spec: (Option<&str>, u32, u32, u32),
        ctx: &HydrateHandles<'_>,
        slots: &mut [TyHydrateSlot],
        arena: &mut TypeArena,
    ) -> OlangResult<TypeId> {
        let (param_name, param_stamp_idx, sig_idx, codomain) = spec;
        let pname = match param_name {
            Some(s) => Some(
                UpperIdent::new(s.to_owned())
                    .map_err(|_| ctx.err(format!("invalid ModArrow param '{s}'")))?,
            ),
            None => None,
        };
        let pstamp = ctx.stamp(param_stamp_idx)?;
        let psig = ctx.sig(sig_idx)?;
        let cod = self.materialize_one_ty(codomain, ctx, slots, arena)?;
        Ok(arena.alloc(Ty::ModArrow {
            param_name: pname,
            param_stamp: pstamp,
            sig_id: psig,
            codomain: cod,
        }))
    }

    /// Seals variable links, cyclic rows, `TypeDeclInfo` records, and [`TypeArena`] side-table metadata.
    ///
    /// # Arguments
    /// * `ctx` - Pre-allocated [`HydrateHandles`].
    /// * `stamp_res` - Per-stamp [`StampResolutionKind`] vector.
    /// * `ty_map` - Hydrated [`TypeId`] table.
    /// * `arena` - Target [`TypeArena`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on out-of-bounds binary indices.
    fn seal_links_rows_and_decls(
        &self,
        ctx: &HydrateHandles<'_>,
        stamp_res: &[StampResolutionKind],
        ty_map: &[TypeId],
        arena: &mut TypeArena,
    ) -> OlangResult<()> {
        for (idx, vstate) in self.vars.iter().enumerate() {
            if let BinaryTypeVarState::Link(target_idx) = vstate {
                let idx_u32 = u32::try_from(idx).unwrap_or(u32::MAX);
                let var_id = ctx.var_pair(idx_u32)?.0;
                let target_ty = lookup_ty(ctx, ty_map, *target_idx)?;
                arena.set_var_state(var_id, TypeVarState::Link(target_ty))?;
            }
        }
        for (idx, brow) in self.poly_rows.iter().enumerate() {
            let idx_u32 = u32::try_from(idx).unwrap_or(u32::MAX);
            let row_id = ctx.poly_row(idx_u32)?.0;
            let mut tags = BTreeMap::new();
            for (tname, bspec) in &brow.tags {
                let spec = match bspec {
                    BinaryPolyTagSpec::Nullary => PolyTagSpec::Nullary,
                    BinaryPolyTagSpec::Single(p) => {
                        PolyTagSpec::Single(lookup_ty(ctx, ty_map, *p)?)
                    }
                    BinaryPolyTagSpec::Conjunctive {
                        empty_present,
                        payloads,
                    } => {
                        let mut ps = Vec::with_capacity(payloads.len());
                        for &p in payloads {
                            ps.push(lookup_ty(ctx, ty_map, p)?);
                        }
                        PolyTagSpec::Conjunctive {
                            empty_present: *empty_present,
                            payloads: ps,
                        }
                    }
                };
                tags.insert(tname.clone(), spec);
            }
            let row_tail = match brow.row_tail {
                Some(rt) => Some(lookup_ty(ctx, ty_map, rt)?),
                None => None,
            };
            let link = match brow.link {
                Some(l) => Some(ctx.poly_row(l)?.0),
                None => None,
            };
            arena.set_poly_row(
                row_id,
                PolyRowState {
                    kind: brow.kind,
                    tags,
                    gt_tags: brow.gt_tags.iter().cloned().collect(),
                    row_tail,
                    link,
                    level: TypeLevel::new(brow.level),
                },
            )?;
        }
        for (idx, brow) in self.obj_rows.iter().enumerate() {
            let idx_u32 = u32::try_from(idx).unwrap_or(u32::MAX);
            let obj_id = ctx.obj_row(idx_u32)?.0;
            let mut methods = BTreeMap::new();
            for (mname, entry) in &brow.methods {
                methods.insert(
                    mname.clone(),
                    ObjMethodEntry {
                        ty: lookup_ty(ctx, ty_map, entry.ty_idx)?,
                        visibility: entry.visibility,
                    },
                );
            }
            let row_tail = match brow.row_tail {
                Some(rt) => Some(lookup_ty(ctx, ty_map, rt)?),
                None => None,
            };
            let link = match brow.link {
                Some(l) => Some(ctx.obj_row(l)?.0),
                None => None,
            };
            arena.set_obj_row(
                obj_id,
                ObjRowState {
                    methods,
                    open_flag: brow.open_flag,
                    row_tail,
                    link,
                    level: TypeLevel::new(brow.level),
                },
            )?;
        }
        self.register_hydrated_stamp_decls(ctx, stamp_res, ty_map, arena)
    }

    /// Registers `TypeDeclInfo` and per-stamp [`TypeArena`] side-table metadata for freshly minted stamps.
    ///
    /// # Arguments
    /// * `ctx` - Pre-allocated [`HydrateHandles`].
    /// * `stamp_res` - Per-stamp [`StampResolutionKind`] slice.
    /// * `ty_map` - Hydrated [`TypeId`] table.
    /// * `arena` - Target [`TypeArena`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid binary indices or empty external type tag.
    fn register_hydrated_stamp_decls(
        &self,
        ctx: &HydrateHandles<'_>,
        stamp_res: &[StampResolutionKind],
        ty_map: &[TypeId],
        arena: &mut TypeArena,
    ) -> OlangResult<()> {
        for (entry, &res) in self.stamps.iter().zip(stamp_res.iter()) {
            let st = res.stamp();
            if matches!(res, StampResolutionKind::ReusedLive(_)) {
                continue;
            }
            if let Some(btd) = &entry.type_decl {
                let decl = hydrate_type_decl(ctx, ty_map, st, btd)?;
                arena.register_type_decl(decl);
            }
            if entry.immediate_flag != ImmediateFlag::Standard {
                arena.set_type_immediate(st, entry.immediate_flag);
            }
            if !entry.type_param_constraints.is_empty() {
                let mut cs = Vec::with_capacity(entry.type_param_constraints.len());
                for &(pidx, bty) in &entry.type_param_constraints {
                    let p_usize = usize::try_from(pidx).unwrap_or(usize::MAX);
                    cs.push((p_usize, lookup_ty(ctx, ty_map, bty)?));
                }
                arena.set_type_param_constraints(st, cs);
            }
            if let Some(vs) = &entry.class_variances {
                arena.set_class_variances(st, vs.clone());
            }
            if entry.destructive_alias == DestructiveAliasMarker::DestructiveAlias {
                arena.mark_destructive_alias(st);
            }
            if let Some(lvl) = entry.local_stamp_level {
                arena.set_local_stamp_level(st, TypeLevel::new(lvl));
            }
        }
        for (st_idx, cname) in &self.private_ext_ctors {
            let st = ctx.stamp(*st_idx)?;
            arena.mark_private_ext_ctor(st, cname.clone());
        }
        Ok(())
    }

    /// Populates all pre-allocated [`SigId`] slots via `arena.replace_sig` and registers submodule stamps in `env`.
    ///
    /// # Arguments
    /// * `ctx` - Pre-allocated [`HydrateHandles`].
    /// * `ty_map` - Hydrated [`TypeId`] table.
    /// * `arena` - Target [`TypeArena`].
    /// * `env` - Target [`LexicalEnv`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid binary indices.
    fn populate_all_sigs(
        &self,
        ctx: &HydrateHandles<'_>,
        ty_map: &[TypeId],
        arena: &mut TypeArena,
        env: &mut LexicalEnv,
    ) -> OlangResult<()> {
        for (idx, bsig) in self.sigs.iter().enumerate() {
            let idx_u32 = u32::try_from(idx).unwrap_or(u32::MAX);
            let target_sig_id = ctx.sig(idx_u32)?;
            let sem_sig = match bsig {
                BinarySemSig::Structure(wire_body) => {
                    let hydrated_body = hydrate_sig_body(ctx, ty_map, wire_body, env)?;
                    SemSig::Structure(Box::new(hydrated_body))
                }
                BinarySemSig::Functor {
                    param,
                    result_sig_idx,
                } => {
                    let hparam = match param {
                        BinaryFunctorParam::Unit => SemFunctorParam::Unit,
                        BinaryFunctorParam::Named {
                            name,
                            param_stamp_idx,
                            sig_idx,
                        } => {
                            let uname = match name {
                                Some(s) => Some(UpperIdent::new(s.clone()).map_err(|_| {
                                    ctx.err(format!("invalid functor param '{s}'"))
                                })?),
                                None => None,
                            };
                            let pst = ctx.stamp(*param_stamp_idx)?;
                            let psg = ctx.sig(*sig_idx)?;
                            env.register_module_stamp(pst, psg);
                            SemFunctorParam::Named {
                                name: uname,
                                param_stamp: pst,
                                sig_id: psg,
                            }
                        }
                    };
                    let result = ctx.sig(*result_sig_idx)?;
                    SemSig::Functor {
                        param: hparam,
                        result,
                    }
                }
            };
            arena.replace_sig(target_sig_id, sem_sig)?;
        }
        Ok(())
    }
}

/// Borrowed pre-allocated arena handle tables used while hydrating a [`BinarySemSigGraph`].
struct HydrateHandles<'a> {
    /// Artifact path for diagnostics.
    path: &'a Path,
    /// Hydrated `StampId` table.
    stamp_map: &'a [StampId],
    /// Hydrated `(TypeVarId, TypeId)` table.
    var_map: &'a [(TypeVarId, TypeId)],
    /// Hydrated skolem `TypeId` table.
    skolem_map: &'a [TypeId],
    /// Hydrated `(PolyRowId, TypeId)` table.
    poly_row_map: &'a [(PolyRowId, TypeId)],
    /// Hydrated `(ObjRowId, TypeId)` table.
    obj_row_map: &'a [(ObjRowId, TypeId)],
    /// Hydrated `SigId` table.
    sig_map: &'a [SigId],
}

impl HydrateHandles<'_> {
    /// Constructs a [`OlangError::CmiSerialization`] diagnostic for `self.path`.
    ///
    /// # Arguments
    /// * `reason` - Diagnostic failure message.
    ///
    /// # Returns
    /// [`OlangError::CmiSerialization`].
    fn err(&self, reason: impl Into<String>) -> OlangError {
        OlangError::CmiSerialization {
            path: self.path.to_path_buf(),
            reason: reason.into(),
        }
    }

    /// Looks up `stamp_map[idx]`.
    ///
    /// # Arguments
    /// * `idx` - Stamp index.
    ///
    /// # Returns
    /// Hydrated [`StampId`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] if `idx` is out of bounds.
    fn stamp(&self, idx: u32) -> OlangResult<StampId> {
        self.stamp_map
            .get(usize::try_from(idx).unwrap_or(usize::MAX))
            .copied()
            .ok_or_else(|| self.err(format!("out-of-bounds stamp index {idx}")))
    }

    /// Looks up `var_map[idx]`.
    ///
    /// # Arguments
    /// * `idx` - Variable index.
    ///
    /// # Returns
    /// Hydrated `(TypeVarId, TypeId)`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] if `idx` is out of bounds.
    fn var_pair(&self, idx: u32) -> OlangResult<(TypeVarId, TypeId)> {
        self.var_map
            .get(usize::try_from(idx).unwrap_or(usize::MAX))
            .copied()
            .ok_or_else(|| self.err(format!("out-of-bounds var index {idx}")))
    }

    /// Looks up `skolem_map[idx]`.
    ///
    /// # Arguments
    /// * `idx` - Skolem index.
    ///
    /// # Returns
    /// Hydrated skolem [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] if `idx` is out of bounds.
    fn skolem(&self, idx: u32) -> OlangResult<TypeId> {
        self.skolem_map
            .get(usize::try_from(idx).unwrap_or(usize::MAX))
            .copied()
            .ok_or_else(|| self.err(format!("out-of-bounds skolem index {idx}")))
    }

    /// Looks up `poly_row_map[idx]`.
    ///
    /// # Arguments
    /// * `idx` - Polymorphic row index.
    ///
    /// # Returns
    /// Hydrated `(PolyRowId, TypeId)`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] if `idx` is out of bounds.
    fn poly_row(&self, idx: u32) -> OlangResult<(PolyRowId, TypeId)> {
        self.poly_row_map
            .get(usize::try_from(idx).unwrap_or(usize::MAX))
            .copied()
            .ok_or_else(|| self.err(format!("out-of-bounds poly_row index {idx}")))
    }

    /// Looks up `obj_row_map[idx]`.
    ///
    /// # Arguments
    /// * `idx` - Object row index.
    ///
    /// # Returns
    /// Hydrated `(ObjRowId, TypeId)`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] if `idx` is out of bounds.
    fn obj_row(&self, idx: u32) -> OlangResult<(ObjRowId, TypeId)> {
        self.obj_row_map
            .get(usize::try_from(idx).unwrap_or(usize::MAX))
            .copied()
            .ok_or_else(|| self.err(format!("out-of-bounds obj_row index {idx}")))
    }

    /// Looks up `sig_map[idx]`.
    ///
    /// # Arguments
    /// * `idx` - Signature index.
    ///
    /// # Returns
    /// Hydrated [`SigId`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] if `idx` is out of bounds.
    fn sig(&self, idx: u32) -> OlangResult<SigId> {
        self.sig_map
            .get(usize::try_from(idx).unwrap_or(usize::MAX))
            .copied()
            .ok_or_else(|| self.err(format!("out-of-bounds sig index {idx}")))
    }
}

/// Looks up `ty_map[idx]` with bounds checking.
///
/// # Arguments
/// * `ctx` - [`HydrateHandles`] for diagnostics.
/// * `ty_map` - Hydrated [`TypeId`] slice.
/// * `idx` - Target `u32` index.
///
/// # Returns
/// Hydrated [`TypeId`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] if `idx` is out of bounds.
fn lookup_ty(ctx: &HydrateHandles<'_>, ty_map: &[TypeId], idx: u32) -> OlangResult<TypeId> {
    ty_map
        .get(usize::try_from(idx).unwrap_or(usize::MAX))
        .copied()
        .ok_or_else(|| ctx.err(format!("out-of-bounds ty index {idx}")))
}

/// Walks a dot-separated external `module_path` in `(arena, env)`, demand-loading the root module if absent.
///
/// # Arguments
/// * `module_path` - Non-empty path `["Base"]` or `["M", "Sub"]`.
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `ensure_ext_module` - On-demand root module loader hook.
///
/// # Returns
/// Optional `(module_stamp_opt, target_sig_id)` of the terminal module in `module_path`.
///
/// # Errors
/// Returns [`OlangError`] if demand-loading fails.
fn resolve_external_module_sig(
    module_path: &[String],
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    ensure_ext_module: &mut DemandModuleHook<'_>,
) -> OlangResult<Option<(Option<StampId>, SigId)>> {
    let Some(root_name) = module_path.first() else {
        return Ok(None);
    };
    let find_root = |e: &LexicalEnv| -> Option<(Option<StampId>, SigId)> {
        if let Some(&sid) = e.root_module_sigs().get(root_name) {
            return Some((None, sid));
        }
        e.hidden_module_sigs()
            .get(root_name)
            .map(|&(st, sid)| (Some(st), sid))
    };
    let mut current = if let Some(found) = find_root(env) {
        found
    } else {
        ensure_ext_module(root_name, arena, env)?;
        let Some(found) = find_root(env) else {
            return Ok(None);
        };
        found
    };
    for sub in module_path.iter().skip(1) {
        let Ok(SemSig::Structure(body)) = arena.get_sig(current.1) else {
            return Ok(None);
        };
        let Some(mentry) = body.modules.get(sub) else {
            return Ok(None);
        };
        current = (Some(mentry.stamp), mentry.sig_id);
    }
    Ok(Some(current))
}

/// Resolves or mints a [`StampId`] for `origin` during `.ocmi` v2 subgraph hydration.
///
/// # Arguments
/// * `origin` - Serialized [`BinaryStampOrigin`].
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `ensure_ext_module` - On-demand root module loader hook.
///
/// # Returns
/// [`StampResolutionKind`] indicating whether a live stamp was reused or a fresh stamp was minted.
///
/// # Errors
/// Returns [`OlangError`] if demand-loading a dependency module fails.
fn resolve_or_mint_stamp(
    origin: &BinaryStampOrigin,
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    ensure_ext_module: &mut DemandModuleHook<'_>,
) -> OlangResult<StampResolutionKind> {
    match origin {
        BinaryStampOrigin::Builtin(raw) => Ok(StampResolutionKind::ReusedLive(StampId::new(*raw))),
        BinaryStampOrigin::Local => Ok(StampResolutionKind::MintedFresh(arena.fresh_stamp())),
        BinaryStampOrigin::ExternalType {
            module_path,
            type_name,
        } => {
            if let Some((_, sig_id)) =
                resolve_external_module_sig(module_path, arena, env, ensure_ext_module)?
                && let Ok(SemSig::Structure(body)) = arena.get_sig(sig_id)
                && let Some(&live_stamp) = body.types.get(type_name)
            {
                return Ok(StampResolutionKind::ReusedLive(live_stamp));
            }
            Ok(StampResolutionKind::MintedFresh(arena.fresh_stamp()))
        }
        BinaryStampOrigin::ExternalModule { module_path } => {
            if let Some((Some(live_mod_stamp), _)) =
                resolve_external_module_sig(module_path, arena, env, ensure_ext_module)?
            {
                return Ok(StampResolutionKind::ReusedLive(live_mod_stamp));
            }
            Ok(StampResolutionKind::MintedFresh(arena.fresh_stamp()))
        }
        BinaryStampOrigin::ExternalClass {
            module_path,
            name,
            kind_tag,
        } => {
            if let Some((_, sig_id)) =
                resolve_external_module_sig(module_path, arena, env, ensure_ext_module)?
                && let Ok(SemSig::Structure(body)) = arena.get_sig(sig_id)
            {
                let cls_opt = if *kind_tag == 0 {
                    body.classes.get(name)
                } else {
                    body.class_types.get(name)
                };
                if let Some(cls) = cls_opt {
                    return Ok(StampResolutionKind::ReusedLive(cls.stamp));
                }
            }
            Ok(StampResolutionKind::MintedFresh(arena.fresh_stamp()))
        }
    }
}

/// Hydrates a [`BinaryFieldInfo`] into a [`FieldInfo`].
///
/// # Arguments
/// * `ctx` - [`HydrateHandles`].
/// * `ty_map` - Hydrated [`TypeId`] table.
/// * `bf` - Serialized [`BinaryFieldInfo`].
///
/// # Returns
/// Hydrated [`FieldInfo`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on out-of-bounds indices.
fn hydrate_field_info(
    ctx: &HydrateHandles<'_>,
    ty_map: &[TypeId],
    bf: &BinaryFieldInfo,
) -> OlangResult<FieldInfo> {
    let owner_stamp = ctx.stamp(bf.owner_stamp_idx)?;
    let mut type_params = Vec::with_capacity(bf.type_params.len());
    for &tp in &bf.type_params {
        type_params.push(ctx.var_pair(tp)?.0);
    }
    let mut owner_args = Vec::with_capacity(bf.owner_args.len());
    for &oa in &bf.owner_args {
        owner_args.push(lookup_ty(ctx, ty_map, oa)?);
    }
    let field_ty = lookup_ty(ctx, ty_map, bf.field_ty_idx)?;
    Ok(FieldInfo {
        name: bf.name.clone(),
        owner_stamp,
        owner_name: bf.owner_name.clone(),
        type_params,
        owner_args,
        field_ty,
        mutability: bf.mutability,
        atomic: bf.atomic,
        slot_index: usize::try_from(bf.slot_index).unwrap_or(usize::MAX),
    })
}

/// Hydrates a [`BinaryCtorInfo`] into a [`CtorInfo`].
///
/// # Arguments
/// * `ctx` - [`HydrateHandles`].
/// * `ty_map` - Hydrated [`TypeId`] table.
/// * `bc` - Serialized [`BinaryCtorInfo`].
///
/// # Returns
/// Hydrated [`CtorInfo`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on out-of-bounds indices.
fn hydrate_ctor_info(
    ctx: &HydrateHandles<'_>,
    ty_map: &[TypeId],
    bc: &BinaryCtorInfo,
) -> OlangResult<CtorInfo> {
    let owner_stamp = ctx.stamp(bc.owner_stamp_idx)?;
    let mut universal_vars = Vec::with_capacity(bc.universal_vars.len());
    for &uv in &bc.universal_vars {
        universal_vars.push(ctx.var_pair(uv)?.0);
    }
    let mut existential_vars = Vec::with_capacity(bc.existential_vars.len());
    for (ename, ev) in &bc.existential_vars {
        existential_vars.push((ename.clone(), ctx.var_pair(*ev)?.0));
    }
    let payload = match &bc.payload {
        BinaryCtorPayload::Nullary => CtorPayload::Nullary,
        BinaryCtorPayload::Tuple(ts) => {
            let mut hts = Vec::with_capacity(ts.len());
            for &t in ts {
                hts.push(lookup_ty(ctx, ty_map, t)?);
            }
            CtorPayload::Tuple(hts)
        }
        BinaryCtorPayload::InlineRecord(fs) => {
            let mut hfs = Vec::with_capacity(fs.len());
            for f in fs {
                hfs.push(hydrate_field_info(ctx, ty_map, f)?);
            }
            CtorPayload::InlineRecord(hfs)
        }
    };
    let mut ret_args = Vec::with_capacity(bc.ret_args.len());
    for &ra in &bc.ret_args {
        ret_args.push(lookup_ty(ctx, ty_map, ra)?);
    }
    Ok(CtorInfo {
        name: bc.name.clone(),
        owner_stamp,
        owner_name: bc.owner_name.clone(),
        universal_vars,
        existential_vars,
        payload,
        ret_args,
        gadt_flag: bc.gadt_flag,
        runtime_tag: bc.runtime_tag,
    })
}

/// Hydrates a [`BinaryTypeDeclInfo`] under `stamp` into a [`TypeDeclInfo`].
///
/// # Arguments
/// * `ctx` - [`HydrateHandles`].
/// * `ty_map` - Hydrated [`TypeId`] table.
/// * `stamp` - Target [`StampId`].
/// * `btd` - Serialized [`BinaryTypeDeclInfo`].
///
/// # Returns
/// Hydrated [`TypeDeclInfo`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on out-of-bounds indices or invalid external type tags.
fn hydrate_type_decl(
    ctx: &HydrateHandles<'_>,
    ty_map: &[TypeId],
    stamp: StampId,
    btd: &BinaryTypeDeclInfo,
) -> OlangResult<TypeDeclInfo> {
    let mut param_vars = Vec::with_capacity(btd.param_vars.len());
    for &pv in &btd.param_vars {
        param_vars.push(ctx.var_pair(pv)?.0);
    }
    let manifest = match btd.manifest {
        Some(m) => Some(lookup_ty(ctx, ty_map, m)?),
        None => None,
    };
    let kind = match &btd.kind {
        BinarySemTypeKind::Abstract => SemTypeKind::Abstract,
        BinarySemTypeKind::Alias(t) => SemTypeKind::Alias(lookup_ty(ctx, ty_map, *t)?),
        BinarySemTypeKind::Variant(cs) => {
            let mut hcs = Vec::with_capacity(cs.len());
            for c in cs {
                hcs.push(hydrate_ctor_info(ctx, ty_map, c)?);
            }
            SemTypeKind::Variant(hcs)
        }
        BinarySemTypeKind::Record(fs) => {
            let mut hfs = Vec::with_capacity(fs.len());
            for f in fs {
                hfs.push(hydrate_field_info(ctx, ty_map, f)?);
            }
            SemTypeKind::Record(hfs)
        }
        BinarySemTypeKind::Open => SemTypeKind::Open,
        BinarySemTypeKind::External(tag) => SemTypeKind::External(
            ExternalTypeTag::new(tag.clone())
                .map_err(|_| ctx.err(format!("invalid external type tag '{tag}'")))?,
        ),
    };
    Ok(TypeDeclInfo {
        stamp,
        display_name: btd.display_name.clone(),
        param_vars,
        variances: btd.variances.clone(),
        injectivities: btd.injectivities.clone(),
        manifest,
        kind,
        private_flag: btd.private_flag,
        unboxed: btd.unboxed,
        local_scope_depth: btd.local_scope_depth,
    })
}

/// Hydrates a [`BinaryClassInfo`] into a [`ClassInfo`].
///
/// # Arguments
/// * `ctx` - [`HydrateHandles`].
/// * `ty_map` - Hydrated [`TypeId`] table.
/// * `bcls` - Serialized [`BinaryClassInfo`].
///
/// # Returns
/// Hydrated [`ClassInfo`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on out-of-bounds indices.
fn hydrate_class_info(
    ctx: &HydrateHandles<'_>,
    ty_map: &[TypeId],
    bcls: &BinaryClassInfo,
) -> OlangResult<ClassInfo> {
    let stamp = ctx.stamp(bcls.stamp_idx)?;
    let mut type_params = Vec::with_capacity(bcls.type_params.len());
    for &tp in &bcls.type_params {
        type_params.push(ctx.var_pair(tp)?.0);
    }
    let constructor_ty = lookup_ty(ctx, ty_map, bcls.constructor_ty_idx)?;
    let mut public_methods = BTreeMap::new();
    for (m, t) in &bcls.public_methods {
        public_methods.insert(m.clone(), lookup_ty(ctx, ty_map, *t)?);
    }
    let mut private_methods = BTreeMap::new();
    for (m, t) in &bcls.private_methods {
        private_methods.insert(m.clone(), lookup_ty(ctx, ty_map, *t)?);
    }
    let mut inst_vars = BTreeMap::new();
    for (iv, t, mf) in &bcls.inst_vars {
        inst_vars.insert(iv.clone(), (lookup_ty(ctx, ty_map, *t)?, *mf));
    }
    Ok(ClassInfo {
        stamp,
        name: bcls.name.clone(),
        type_params,
        virtual_flag: bcls.virtual_flag,
        constructor_ty,
        public_methods,
        private_methods,
        virtual_members: bcls.virtual_members.iter().cloned().collect(),
        inst_vars,
    })
}

/// Hydrates a [`BinaryModuleSigBody`] into a [`ModuleSigBody`].
///
/// # Arguments
/// * `ctx` - [`HydrateHandles`].
/// * `ty_map` - Hydrated [`TypeId`] table.
/// * `wire_body` - Serialized [`BinaryModuleSigBody`].
/// * `env` - Target [`LexicalEnv`] (for indexing submodule stamps).
///
/// # Returns
/// Hydrated [`ModuleSigBody`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on out-of-bounds indices.
fn hydrate_sig_body(
    ctx: &HydrateHandles<'_>,
    ty_map: &[TypeId],
    wire_body: &BinaryModuleSigBody,
    env: &mut LexicalEnv,
) -> OlangResult<ModuleSigBody> {
    let mut values = BTreeMap::new();
    for (k, bsch) in &wire_body.values {
        let mut vars = Vec::with_capacity(bsch.vars.len());
        for &v in &bsch.vars {
            vars.push(ctx.var_pair(v)?.0);
        }
        let scheme_body = lookup_ty(ctx, ty_map, bsch.body_ty_idx)?;
        values.insert(
            k.clone(),
            SigValueEntry {
                scheme: TypeScheme {
                    vars,
                    body: scheme_body,
                },
                symbol_id: None,
            },
        );
    }
    let mut types = BTreeMap::new();
    for (k, st_idx) in &wire_body.types {
        types.insert(k.clone(), ctx.stamp(*st_idx)?);
    }
    let mut ctors = BTreeMap::new();
    for (k, bc) in &wire_body.ctors {
        ctors.insert(k.clone(), hydrate_ctor_info(ctx, ty_map, bc)?);
    }
    let mut fields = BTreeMap::new();
    for (k, bf) in &wire_body.fields {
        fields.insert(k.clone(), hydrate_field_info(ctx, ty_map, bf)?);
    }
    let mut modules = BTreeMap::new();
    for (k, mod_stamp_idx, mod_sig_idx) in &wire_body.modules {
        let stamp = ctx.stamp(*mod_stamp_idx)?;
        let sig_id = ctx.sig(*mod_sig_idx)?;
        env.register_module_stamp(stamp, sig_id);
        modules.insert(k.clone(), SigModuleEntry { stamp, sig_id });
    }
    let mut mod_types = BTreeMap::new();
    for (k, sg_idx) in &wire_body.mod_types {
        mod_types.insert(k.clone(), ctx.sig(*sg_idx)?);
    }
    let mut classes = BTreeMap::new();
    for (k, bc) in &wire_body.classes {
        classes.insert(k.clone(), hydrate_class_info(ctx, ty_map, bc)?);
    }
    let mut class_types = BTreeMap::new();
    for (k, bct) in &wire_body.class_types {
        class_types.insert(k.clone(), hydrate_class_info(ctx, ty_map, bct)?);
    }
    let mut out = ModuleSigBody {
        values,
        types,
        ctors,
        fields,
        modules,
        mod_types,
        classes,
        class_types,
        dynamic_slots: wire_body.dynamic_slots.clone(),
        ..ModuleSigBody::default()
    };
    hydrate_sig_body_extras(ctx, ty_map, wire_body, &mut out)?;
    Ok(out)
}

/// Hydrates secondary tables (`ordered_items`, `item_spans`, candidates, `ext_ctors`, `external_decls`, alerts, docs).
///
/// # Arguments
/// * `ctx` - [`HydrateHandles`].
/// * `ty_map` - Hydrated [`TypeId`] table.
/// * `bbody` - Serialized [`BinaryModuleSigBody`].
/// * `out` - Destination [`ModuleSigBody`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on out-of-bounds indices.
fn hydrate_sig_body_extras(
    ctx: &HydrateHandles<'_>,
    ty_map: &[TypeId],
    bbody: &BinaryModuleSigBody,
    out: &mut ModuleSigBody,
) -> OlangResult<()> {
    let mut ordered_items = Vec::with_capacity(bbody.ordered_items.len());
    for item in &bbody.ordered_items {
        let hitem = match item {
            BinarySigOrderedItem::Type(n, st) => SigOrderedItem::Type(n.clone(), ctx.stamp(*st)?),
            BinarySigOrderedItem::Value(n) => SigOrderedItem::Value(n.clone()),
            BinarySigOrderedItem::Exception(n) => SigOrderedItem::Exception(n.clone()),
            BinarySigOrderedItem::Module(n) => SigOrderedItem::Module(n.clone()),
            BinarySigOrderedItem::ModuleType(n, sid_opt) => {
                let hsid = match sid_opt {
                    Some(s) => Some(ctx.sig(*s)?),
                    None => None,
                };
                SigOrderedItem::ModuleType(n.clone(), hsid)
            }
            BinarySigOrderedItem::Class(n) => SigOrderedItem::Class(n.clone()),
            BinarySigOrderedItem::ClassType(n) => SigOrderedItem::ClassType(n.clone()),
            BinarySigOrderedItem::ModuleAlias(n, target) => {
                out.module_aliases.insert(n.clone(), target.clone());
                SigOrderedItem::ModuleAlias(n.clone(), target.clone())
            }
        };
        ordered_items.push(hitem);
    }
    out.ordered_items = ordered_items;

    for (ns, name, sb, eb) in &bbody.item_spans {
        let s_usize = usize::try_from(*sb).unwrap_or(usize::MAX);
        let e_usize = usize::try_from(*eb).unwrap_or(usize::MAX);
        let span =
            SourceSpan::from_ordered(ByteOffset::new(s_usize), e_usize.saturating_sub(s_usize));
        out.item_spans.insert((*ns, name.clone()), span);
    }
    for (k, bstack) in &bbody.ctor_candidates {
        let mut stack = Vec::with_capacity(bstack.len());
        for bc in bstack {
            stack.push(hydrate_ctor_info(ctx, ty_map, bc)?);
        }
        out.ctor_candidates.insert(k.clone(), stack);
    }
    for (k, bstack) in &bbody.field_candidates {
        let mut stack = Vec::with_capacity(bstack.len());
        for bf in bstack {
            stack.push(hydrate_field_info(ctx, ty_map, bf)?);
        }
        out.field_candidates.insert(k.clone(), stack);
    }
    for bec in &bbody.ext_ctors {
        out.ext_ctors.push(hydrate_ctor_info(ctx, ty_map, bec)?);
    }
    for (k, meta) in &bbody.external_decls {
        out.external_decls.insert(k.clone(), meta.clone());
    }
    for (ns, name, alerts) in &bbody.item_alerts {
        out.item_alerts.insert((*ns, name.clone()), alerts.clone());
    }
    for (ns, name, doc) in &bbody.item_docs {
        out.item_docs.insert((*ns, name.clone()), doc.clone());
    }
    Ok(())
}

/// Encodes an `OLANGCMI\x02` binary artifact bundling canonical signature, assumptions, and [`BinarySemSigGraph`].
///
/// # Arguments
/// * `cmi` - [`CompiledInterface`] header (`module_name` + `canonical_signature`).
/// * `graph` - Reachable [`BinarySemSigGraph`].
/// * `assumptions` - Imported `(module_name, interface_sha256)` assumption entries.
///
/// # Returns
/// Deterministic `OLANGCMI\x02` byte vector.
#[must_use]
pub fn encode_binary_cmi_v2(
    cmi: &CompiledInterface,
    graph: &BinarySemSigGraph,
    assumptions: &[CmiAssumptionEntry],
) -> Vec<u8> {
    let mut w = BinWriter::with_capacity(
        64_usize
            .saturating_add(cmi.module_name.len())
            .saturating_add(cmi.canonical_signature.len()),
    );
    w.put_str(&cmi.module_name);
    w.put_str(&cmi.canonical_signature);
    w.put_len(assumptions.len());
    for (dep_name, dep_digest) in assumptions {
        w.put_str(dep_name);
        w.put_fixed_32(dep_digest);
    }
    graph.write_into(&mut w);
    frame_envelope(OCMI_V2_MAGIC, &w.into_bytes())
}

/// Decodes and SHA-256-verifies either an `OLANGCMI\x02` binary subgraph artifact OR a legacy
/// `OLANGCMI\x01` canonical-text artifact.
///
/// # Arguments
/// * `path` - `.cmi` / `.ocmi` path for diagnostics.
/// * `bytes` - Raw `.cmi` / `.ocmi` byte slice.
///
/// # Returns
/// Triple `(CompiledInterface, assumptions, Some(graph) for v2 | None for v1)`.
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on bad magic, truncation, SHA-256 mismatch, or invalid UTF-8.
pub fn decode_binary_cmi_v2(
    path: &Path,
    bytes: &[u8],
) -> OlangResult<(
    CompiledInterface,
    Vec<CmiAssumptionEntry>,
    Option<BinarySemSigGraph>,
)> {
    let Some((magic, after_magic)) = bytes.split_at_checked(9) else {
        return Err(OlangError::CmiSerialization {
            path: path.to_path_buf(),
            reason: String::from("truncated .ocmi header (< 9 bytes)"),
        });
    };
    if magic == OCMI_V2_MAGIC {
        let payload = verify_sha256_body(path, after_magic, ".ocmi")?;
        let mut r = BinReader::new(path, payload);
        let module_name = r.read_str("cmi_v2.module_name")?;
        let canonical_signature = r.read_str("cmi_v2.canonical_signature")?;
        let a_count = r.read_count("cmi_v2.assumptions")?;
        let mut assumptions = Vec::with_capacity(a_count);
        for _ in 0..a_count {
            assumptions.push((
                r.read_str("cmi_v2.dep_name")?,
                r.read_fixed_32("cmi_v2.dep_sha256")?,
            ));
        }
        let graph = BinarySemSigGraph::read_from(&mut r)?;
        r.finish(".ocmi v2 payload")?;
        return Ok((
            CompiledInterface {
                module_name,
                canonical_signature,
            },
            assumptions,
            Some(graph),
        ));
    }
    if magic == OCMI_MAGIC {
        let payload = verify_sha256_body(path, after_magic, ".ocmi")?;
        let (cmi, assumptions) = decode_v1_payload(path, payload)?;
        return Ok((cmi, assumptions, None));
    }
    Err(OlangError::CmiSerialization {
        path: path.to_path_buf(),
        reason: String::from("invalid .ocmi magic header"),
    })
}

/// Serialized canonical `.cmi` / `.ocmi` module interface descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledInterface {
    /// Capitalized OCaml compilation unit module name (`"Counter"`, `"Foo"`).
    pub module_name: String,
    /// Canonical multi-line OCaml 5.5.2 signature text (valid `.mli` syntax).
    pub canonical_signature: String,
}

impl CompiledInterface {
    /// Constructs both a [`CompiledInterface`] and its minimal [`BinarySemSigGraph`] from `(module_name, arena, unit_sig)`.
    ///
    /// # Arguments
    /// * `module_name` - Capitalized OCaml compilation unit name.
    /// * `arena` - Shared [`TypeArena`].
    /// * `unit_sig` - Exported root [`SigId`].
    ///
    /// # Returns
    /// Pair `(CompiledInterface, BinarySemSigGraph)`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `unit_sig` or any reachable arena handle is out of bounds.
    pub fn from_arena_sig(
        module_name: impl Into<String>,
        arena: &TypeArena,
        unit_sig: SigId,
    ) -> OlangResult<(Self, BinarySemSigGraph)> {
        Self::from_arena_sig_owned(module_name.into(), arena, unit_sig)
    }

    /// Non-generic worker for [`Self::from_arena_sig`].
    ///
    /// # Arguments
    /// * `mname` - Owned compilation unit name.
    /// * `arena` - Shared [`TypeArena`].
    /// * `unit_sig` - Exported root [`SigId`].
    ///
    /// # Returns
    /// Pair `(CompiledInterface, BinarySemSigGraph)`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `unit_sig` or any reachable arena handle is out of bounds.
    fn from_arena_sig_owned(
        mname: String,
        arena: &TypeArena,
        unit_sig: SigId,
    ) -> OlangResult<(Self, BinarySemSigGraph)> {
        let canonical_signature = match arena.get_sig(unit_sig)? {
            SemSig::Structure(body) => format_sig_body_canonical(arena, body),
            SemSig::Functor { .. } => {
                format!("module M : {}\n", format_sem_sig_inline(arena, unit_sig))
            }
        };
        let graph = BinarySemSigGraph::from_arena_sig(&mname, arena, unit_sig)?;
        Ok((
            Self {
                module_name: mname,
                canonical_signature,
            },
            graph,
        ))
    }

    /// Constructs both a [`CompiledInterface`] and its minimal [`BinarySemSigGraph`] from an elaborated [`crate::TypedModule`].
    ///
    /// # Arguments
    /// * `typed` - Elaborated [`crate::TypedModule`].
    ///
    /// # Returns
    /// Pair `(CompiledInterface, BinarySemSigGraph)`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if any reachable arena handle in `typed` is out of bounds.
    pub fn from_typed_module(typed: &crate::TypedModule) -> OlangResult<(Self, BinarySemSigGraph)> {
        let canonical_signature = format_sig_body_canonical(&typed.arena, &typed.sig_body);
        let graph = BinarySemSigGraph::from_typed_module(typed)?;
        Ok((
            Self {
                module_name: typed.unit_name.clone(),
                canonical_signature,
            },
            graph,
        ))
    }

    /// Encodes an elaborated [`crate::TypedModule`] directly into verified `OLANGCMI\x02` binary subgraph bytes.
    ///
    /// # Arguments
    /// * `typed` - Elaborated [`crate::TypedModule`].
    ///
    /// # Returns
    /// Pair `(CompiledInterface, ocmi_v2_bytes)`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if subgraph extraction fails.
    pub fn encode_v2_from_typed(typed: &crate::TypedModule) -> OlangResult<(Self, Vec<u8>)> {
        let (cmi, graph) = Self::from_typed_module(typed)?;
        let mut assumptions = typed.arena.cmi_assumptions();
        assumptions.retain(|(m, _)| m != &typed.unit_name);
        let bytes = encode_binary_cmi_v2(&cmi, &graph, &assumptions);
        Ok((cmi, bytes))
    }

    /// Encodes this [`CompiledInterface`] and `graph` into `OLANGCMI\x02` bytes with `assumptions`.
    ///
    /// # Arguments
    /// * `graph` - Reachable [`BinarySemSigGraph`].
    /// * `assumptions` - Imported `(module_name, interface_sha256)` assumption slice.
    ///
    /// # Returns
    /// Deterministic `OLANGCMI\x02` byte vector.
    #[must_use]
    pub fn encode_v2_with_assumptions(
        &self,
        graph: &BinarySemSigGraph,
        assumptions: &[CmiAssumptionEntry],
    ) -> Vec<u8> {
        encode_binary_cmi_v2(self, graph, assumptions)
    }

    /// Computes the deterministic 32-byte SHA-256 assumption digest of `(module_name, canonical_signature)`.
    ///
    /// # Returns
    /// 32-byte SHA-256 digest array.
    #[must_use]
    pub fn interface_digest(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        let mod_bytes = self.module_name.as_bytes();
        let sig_bytes = self.canonical_signature.as_bytes();
        let mod_len = u32::try_from(mod_bytes.len()).unwrap_or(u32::MAX);
        let sig_len = u32::try_from(sig_bytes.len()).unwrap_or(u32::MAX);
        hasher.update(mod_len.to_le_bytes());
        hasher.update(mod_bytes);
        hasher.update(sig_len.to_le_bytes());
        hasher.update(sig_bytes);
        hasher.finalize().into()
    }

    /// Encodes this [`CompiledInterface`] into deterministic `.ocmi` v1 binary bytes (without trailing assumptions).
    ///
    /// Wire layout: `[OCMI_MAGIC (9B) | sha256 (32B) | mod_len u32_le | mod_utf8 | sig_len u32_le | sig_utf8]`.
    ///
    /// # Returns
    /// Deterministic `.ocmi` byte vector.
    #[must_use]
    pub fn encode_bytes(&self) -> Vec<u8> {
        self.encode_bytes_with_assumptions(&[])
    }

    /// Encodes this [`CompiledInterface`] along with imported `(module_name, sha256)` assumptions.
    ///
    /// # Arguments
    /// * `assumptions` - Imported `(module_name, interface_sha256)` assumption slice.
    ///
    /// # Returns
    /// Deterministic `.ocmi` byte vector covered by outer SHA-256 integrity checksum.
    #[must_use]
    pub fn encode_bytes_with_assumptions(&self, assumptions: &[(String, [u8; 32])]) -> Vec<u8> {
        let mod_bytes = self.module_name.as_bytes();
        let sig_bytes = self.canonical_signature.as_bytes();
        let mut w = BinWriter::with_capacity(
            8_usize
                .saturating_add(mod_bytes.len())
                .saturating_add(sig_bytes.len()),
        );
        w.put_str(&self.module_name);
        w.put_str(&self.canonical_signature);
        if !assumptions.is_empty() {
            w.put_len(assumptions.len());
            for (dep_name, dep_digest) in assumptions {
                w.put_str(dep_name);
                w.put_fixed_32(dep_digest);
            }
        }
        frame_envelope(OCMI_MAGIC, &w.into_bytes())
    }

    /// Decodes and SHA-256-verifies `.cmi` / `.ocmi` bytes (`OLANGCMI\x02` or legacy `OLANGCMI\x01`).
    ///
    /// # Arguments
    /// * `path` - `.cmi` / `.ocmi` artifact path for error reporting.
    /// * `bytes` - Raw `.cmi` / `.ocmi` byte slice.
    ///
    /// # Returns
    /// Verified [`CompiledInterface`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on bad magic, truncated headers, SHA-256 mismatch, or invalid UTF-8.
    pub fn decode_bytes(path: &Path, bytes: &[u8]) -> OlangResult<Self> {
        Self::decode_bytes_with_assumptions(path, bytes).map(|(cmi, _)| cmi)
    }

    /// Decodes and SHA-256-verifies `.cmi` / `.ocmi` bytes (`OLANGCMI\x02` or `OLANGCMI\x01`),
    /// returning both [`CompiledInterface`] and any embedded assumptions.
    ///
    /// # Arguments
    /// * `path` - `.cmi` / `.ocmi` artifact path for error reporting.
    /// * `bytes` - Raw `.cmi` / `.ocmi` byte slice.
    ///
    /// # Returns
    /// Pair `(CompiledInterface, assumptions)`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on bad magic, truncated payload, SHA-256 mismatch, or invalid UTF-8.
    pub fn decode_bytes_with_assumptions(
        path: &Path,
        bytes: &[u8],
    ) -> OlangResult<(Self, Vec<CmiAssumptionEntry>)> {
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        {
            let (cmi, assumptions, _) = decode_binary_cmi_v2(path, bytes)?;
            Ok((cmi, assumptions))
        }
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        {
            decode_v1_cmi_wasm_only(path, bytes)
        }
    }
}

/// Decodes an `OLANGCMI\x01` envelope without linking `BinarySemSigGraph` (`OLANGCMI\x02`) on freestanding WASM.
///
/// # Arguments
/// * `path` - `.ocmi` artifact path for diagnostics.
/// * `bytes` - Raw `.ocmi` byte slice.
///
/// # Returns
/// Pair `(CompiledInterface, assumptions)`.
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on bad magic, truncation, SHA-256 mismatch, or invalid UTF-8.
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
fn decode_v1_cmi_wasm_only(
    path: &Path,
    bytes: &[u8],
) -> OlangResult<(CompiledInterface, Vec<CmiAssumptionEntry>)> {
    let Some((magic, after_magic)) = bytes.split_at_checked(9) else {
        return Err(OlangError::CmiSerialization {
            path: path.to_path_buf(),
            reason: String::from("truncated .ocmi header (< 9 bytes)"),
        });
    };
    if magic == OCMI_MAGIC {
        let payload = verify_sha256_body(path, after_magic, ".ocmi")?;
        return decode_v1_payload(path, payload);
    }
    Err(OlangError::CmiSerialization {
        path: path.to_path_buf(),
        reason: String::from("invalid .ocmi magic header"),
    })
}

/// Decodes a verified inner `OLANGCMI\x01` payload into `(CompiledInterface, assumptions)`.
///
/// # Arguments
/// * `path` - `.ocmi` artifact path for diagnostics.
/// * `payload` - SHA-256-verified v1 inner payload slice.
///
/// # Returns
/// Pair `(CompiledInterface, assumptions)`.
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on truncated fields, invalid UTF-8, or trailing garbage.
fn decode_v1_payload(
    path: &Path,
    payload: &[u8],
) -> OlangResult<(CompiledInterface, Vec<CmiAssumptionEntry>)> {
    let mut r = BinReader::new(path, payload);
    let module_name = r.read_str(".ocmi module name")?;
    let canonical_signature = r.read_str(".ocmi signature")?;
    if r.rest.is_empty() {
        return Ok((
            CompiledInterface {
                module_name,
                canonical_signature,
            },
            Vec::new(),
        ));
    }
    let count = r.read_count(".ocmi assumption count")?;
    let mut assumptions = Vec::with_capacity(count);
    for _ in 0..count {
        let dep_name = r.read_str(".ocmi assumption module name")?;
        let dep_digest = r.read_fixed_32(".ocmi assumption digest")?;
        assumptions.push((dep_name, dep_digest));
    }
    r.finish(".ocmi assumption trailer")?;
    Ok((
        CompiledInterface {
            module_name,
            canonical_signature,
        },
        assumptions,
    ))
}

/// Typestate Stage 1 (`RawCmiEnvelope`): unverified raw `.cmi` / `.ocmi` bytes read from disk.
#[derive(Clone, Copy, Debug)]
pub struct RawCmiEnvelope<'a> {
    /// Artifact path for diagnostics.
    path: &'a Path,
    /// Unverified raw artifact bytes.
    bytes: &'a [u8],
}

/// Typestate Stage 2 (`ChecksumVerifiedCmi`): outer magic and SHA-256 integrity verified, assumptions not yet checked.
#[derive(Clone, Debug)]
pub struct ChecksumVerifiedCmi {
    /// Source artifact path.
    path: PathBuf,
    /// Decoded canonical [`CompiledInterface`].
    cmi: CompiledInterface,
    /// Embedded imported `(module_name, sha256)` assumptions.
    assumptions: Vec<CmiAssumptionEntry>,
    /// Embedded `OLANGCMI\x02` [`BinarySemSigGraph`] (`None` for legacy `OLANGCMI\x01`).
    binary_graph: Option<BinarySemSigGraph>,
}

/// Typestate Stage 3 (`AssumptionsVerifiedCmi`): self and transitive SHA-256 assumptions verified against [`TypeArena`].
#[derive(Clone, Debug)]
pub struct AssumptionsVerifiedCmi {
    /// Source artifact path.
    path: PathBuf,
    /// Decoded canonical [`CompiledInterface`].
    cmi: CompiledInterface,
    /// Optional `OLANGCMI\x02` [`BinarySemSigGraph`].
    binary_graph: Option<BinarySemSigGraph>,
}

/// Typestate Stage 4 (`HydratedSemSig`): module signature hydrated into [`TypeArena`] and bound in [`LexicalEnv`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HydratedSemSig {
    /// Capitalized OCaml compilation unit module name.
    pub module_name: String,
    /// Minted module [`StampId`] registered in [`LexicalEnv`].
    pub module_stamp: StampId,
    /// Hydrated root [`SigId`] in [`TypeArena`].
    pub sig_id: SigId,
}

impl<'a> RawCmiEnvelope<'a> {
    /// Wraps raw `.cmi` / `.ocmi` bytes at `path` into the initial [`RawCmiEnvelope`] typestate.
    ///
    /// # Arguments
    /// * `path` - `.cmi` / `.ocmi` path.
    /// * `bytes` - Raw file bytes.
    ///
    /// # Returns
    /// Unverified [`RawCmiEnvelope`].
    #[must_use]
    pub const fn new(path: &'a Path, bytes: &'a [u8]) -> Self {
        Self { path, bytes }
    }

    /// Verifies the `OLANGCMI\x02` or `OLANGCMI\x01` header and outer SHA-256 checksum, advancing to [`ChecksumVerifiedCmi`].
    ///
    /// # Returns
    /// [`ChecksumVerifiedCmi`] ready for assumption verification.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on bad magic, checksum mismatch, or malformed payload.
    pub fn verify_checksum(self) -> OlangResult<ChecksumVerifiedCmi> {
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        let (cmi, assumptions, binary_graph) = decode_binary_cmi_v2(self.path, self.bytes)?;
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        let (cmi, assumptions, binary_graph) = {
            let (v1_cmi, v1_assumptions) = decode_v1_cmi_wasm_only(self.path, self.bytes)?;
            (v1_cmi, v1_assumptions, None)
        };
        Ok(ChecksumVerifiedCmi {
            path: self.path.to_path_buf(),
            cmi,
            assumptions,
            binary_graph,
        })
    }
}

impl ChecksumVerifiedCmi {
    /// Borrows the decoded [`CompiledInterface`].
    ///
    /// # Returns
    /// Shared reference to [`CompiledInterface`].
    #[must_use]
    pub const fn interface(&self) -> &CompiledInterface {
        &self.cmi
    }

    /// Borrows the embedded imported `(module_name, sha256)` assumptions.
    ///
    /// # Returns
    /// Slice of [`CmiAssumptionEntry`] pairs.
    #[must_use]
    pub fn assumptions(&self) -> &[CmiAssumptionEntry] {
        &self.assumptions
    }

    /// Borrows the optional `OLANGCMI\x02` [`BinarySemSigGraph`].
    ///
    /// # Returns
    /// `Some(&BinarySemSigGraph)` for v2 envelopes, `None` for legacy v1 envelopes.
    #[must_use]
    pub const fn binary_graph(&self) -> Option<&BinarySemSigGraph> {
        self.binary_graph.as_ref()
    }

    /// Verifies self and imported `(module_name, sha256)` assumptions against `arena`, advancing to [`AssumptionsVerifiedCmi`].
    ///
    /// # Arguments
    /// * `arena` - Target [`TypeArena`] tracking active compilation unit assumptions.
    ///
    /// # Returns
    /// [`AssumptionsVerifiedCmi`] ready for arena hydration.
    ///
    /// # Errors
    /// Returns [`OlangError::InconsistentAssumptions`] if any digest conflicts with `arena`.
    pub fn verify_assumptions(self, arena: &mut TypeArena) -> OlangResult<AssumptionsVerifiedCmi> {
        arena.record_cmi_assumption(
            &self.cmi.module_name,
            &self.cmi.module_name,
            self.cmi.interface_digest(),
            &self.path,
        )?;
        for (dep_mod, dep_digest) in &self.assumptions {
            arena.record_cmi_assumption(&self.cmi.module_name, dep_mod, *dep_digest, &self.path)?;
        }
        Ok(AssumptionsVerifiedCmi {
            path: self.path,
            cmi: self.cmi,
            binary_graph: self.binary_graph,
        })
    }
}

impl AssumptionsVerifiedCmi {
    /// Hydrates this verified interface into `(arena, env)`, advancing to [`HydratedSemSig`].
    ///
    /// Uses `O(subgraph_size)` zero-parse binary hydration for `OLANGCMI\x02` and scoped elaboration for legacy `OLANGCMI\x01`.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `env` - Mutable [`LexicalEnv`].
    ///
    /// # Returns
    /// Completed [`HydratedSemSig`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if binary hydration or legacy v1 signature elaboration fails.
    pub fn hydrate(
        self,
        arena: &mut TypeArena,
        env: &mut LexicalEnv,
    ) -> OlangResult<HydratedSemSig> {
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        if let Some(graph) = self.binary_graph {
            let (module_stamp, sig_id) =
                graph.hydrate_and_register_module(&self.path, arena, env)?;
            return Ok(HydratedSemSig {
                module_name: self.cmi.module_name,
                module_stamp,
                sig_id,
            });
        }
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        let _ = self.binary_graph;
        let (iface_unit, smap) =
            parse_interface_with_source_map(&self.path, &self.cmi.canonical_signature)?;
        let (module_stamp, sig_id) =
            elaborate_parsed_cmi_scoped(&self.cmi.module_name, &iface_unit, &smap, arena, env)?;
        Ok(HydratedSemSig {
            module_name: self.cmi.module_name,
            module_stamp,
            sig_id,
        })
    }
}

/// Derives the OCaml capitalized compilation-unit module name from a `.ml` or `.mli` file stem.
///
/// # Arguments
/// * `source_path` - Source `.ml` or `.mli` path.
///
/// # Returns
/// Capitalized module identifier string (defaulting to `"Unit"`).
#[must_use]
pub fn module_name_from_path(source_path: &Path) -> String {
    let stem = source_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unit");
    let mut out = String::new();
    for (idx, ch) in stem.chars().enumerate() {
        if idx == 0 {
            for up in ch.to_uppercase() {
                out.push(up);
            }
        } else if olang_types::compiler::is_ocaml_ident_continue(ch) {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if UpperIdent::new(out.clone()).is_ok() {
        out
    } else {
        format!("M_{out}")
    }
}

/// Renders the `idx`-th canonical OCaml type parameter identifier (`'a`..`'z`, `'a1`..`'z1`, `'a2`...).
///
/// Matches [`TypeArena::seed_param_var_names`] so declarations with `> 26` type parameters never collide.
///
/// # Arguments
/// * `idx` - 0-based parameter index.
///
/// # Returns
/// Canonical type variable token with leading `'`.
fn canonical_param_var_name(idx: usize) -> String {
    let rem = idx.checked_rem(26).unwrap_or(0);
    let cycle = idx.checked_div(26).unwrap_or(0);
    let letter = char::from(b'a'.saturating_add(u8::try_from(rem).unwrap_or(0)));
    if cycle == 0 {
        format!("'{letter}")
    } else {
        format!("'{letter}{cycle}")
    }
}

/// Formats `[@@deprecated ...]` and `[@@alert ...]` suffixes attached to `(ns_tag, item_name)` in `body`.
///
/// # Arguments
/// * `body` - Enclosing [`ModuleSigBody`].
/// * `ns_tag` - Namespace tag (`1` = `Type`, `2` = `Value`, `3` = `Exception`/`Ctor`, `4` = `Module`, `5` = `ModuleType`, `6` = `Class`, `7` = `ClassType`).
/// * `item_name` - Item identifier string.
///
/// # Returns
/// Formatted attribute suffix (empty when no alerts are attached).
fn format_item_alert_suffix(body: &ModuleSigBody, ns_tag: u8, item_name: &str) -> String {
    let Some(alerts) = body.item_alerts.get(&(ns_tag, item_name.to_owned())) else {
        return String::new();
    };
    let mut out = String::new();
    for (alert_name, alert_msg) in alerts {
        if alert_name == "deprecated" {
            if alert_msg.is_empty() {
                out.push_str(" [@@deprecated]");
            } else {
                let _ = write!(out, " [@@deprecated {alert_msg:?}]");
            }
        } else if alert_msg.is_empty() {
            let _ = write!(out, " [@@alert {alert_name}]");
        } else {
            let _ = write!(out, " [@@alert {alert_name} {alert_msg:?}]");
        }
    }
    out
}

/// Keyword introducing a `type` or mutually recursive `and` specification line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TypeDeclKeyword {
    /// Leading `type` keyword.
    Type,
    /// Mutually recursive `and` continuation keyword.
    And,
}

impl TypeDeclKeyword {
    /// Returns `"type"` or `"and"`.
    ///
    /// # Returns
    /// Canonical keyword slice.
    const fn as_str(self) -> &'static str {
        match self {
            Self::Type => "type",
            Self::And => "and",
        }
    }
}

/// Computes `type` vs `and` keywords for `ordered_items` so forward-referencing mutually recursive
/// type blocks emit `type ... and ...` while non-mutual declarations remain separate `type` lines.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `items` - Ordered [`SigOrderedItem`] slice.
///
/// # Returns
/// Per-item [`TypeDeclKeyword`] table aligned with `items`.
fn compute_type_item_keywords(arena: &TypeArena, items: &[SigOrderedItem]) -> Vec<TypeDeclKeyword> {
    let mut kws = vec![TypeDeclKeyword::Type; items.len()];
    let mut i = 0;
    while i < items.len() {
        let Some(SigOrderedItem::Type(_, _)) = items.get(i) else {
            i = i.saturating_add(1);
            continue;
        };
        let run_start = i;
        let mut stamp_to_idx = BTreeMap::new();
        let mut run_stamps = Vec::new();
        while let Some(SigOrderedItem::Type(_, st)) = items.get(i) {
            stamp_to_idx.insert(*st, i);
            run_stamps.push((i, *st));
            i = i.saturating_add(1);
        }
        let mut mutual_until: Option<usize> = None;
        for ((pos, st), slot) in run_stamps.into_iter().zip(kws.iter_mut().skip(run_start)) {
            if mutual_until.is_some_and(|end_idx| pos <= end_idx) {
                *slot = TypeDeclKeyword::And;
            }
            let mut refs = BTreeSet::new();
            collect_decl_referenced_stamps(arena, st, &mut refs);
            for ref_st in refs {
                if let Some(&target_pos) = stamp_to_idx.get(&ref_st)
                    && target_pos > pos
                {
                    mutual_until = Some(mutual_until.map_or(target_pos, |c| c.max(target_pos)));
                }
            }
        }
    }
    kws
}

/// Collects all [`StampId`]s referenced inside `stamp`'s [`TypeDeclInfo`] and parameter constraints.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `stamp` - Owner [`StampId`].
/// * `out` - Destination [`StampId`] set.
fn collect_decl_referenced_stamps(arena: &TypeArena, stamp: StampId, out: &mut BTreeSet<StampId>) {
    let Some(decl) = arena.get_type_decl(stamp) else {
        return;
    };
    let mut seen_tys = BTreeSet::new();
    let mut seen_rows = BTreeSet::new();
    if let Some(m) = decl.manifest {
        collect_ty_referenced_stamps(arena, m, &mut seen_tys, &mut seen_rows, out);
    }
    for &(_, bound_ty) in arena.type_param_constraints(stamp) {
        collect_ty_referenced_stamps(arena, bound_ty, &mut seen_tys, &mut seen_rows, out);
    }
    match &decl.kind {
        SemTypeKind::Abstract | SemTypeKind::Open | SemTypeKind::External(_) => {}
        SemTypeKind::Alias(t) => {
            collect_ty_referenced_stamps(arena, *t, &mut seen_tys, &mut seen_rows, out);
        }
        SemTypeKind::Record(fields) => {
            for f in fields {
                collect_ty_referenced_stamps(arena, f.field_ty, &mut seen_tys, &mut seen_rows, out);
            }
        }
        SemTypeKind::Variant(ctors) => {
            for c in ctors {
                for &rt in &c.ret_args {
                    collect_ty_referenced_stamps(arena, rt, &mut seen_tys, &mut seen_rows, out);
                }
                match &c.payload {
                    CtorPayload::Nullary => {}
                    CtorPayload::Tuple(ts) => {
                        for &t in ts {
                            collect_ty_referenced_stamps(
                                arena,
                                t,
                                &mut seen_tys,
                                &mut seen_rows,
                                out,
                            );
                        }
                    }
                    CtorPayload::InlineRecord(fs) => {
                        for f in fs {
                            collect_ty_referenced_stamps(
                                arena,
                                f.field_ty,
                                &mut seen_tys,
                                &mut seen_rows,
                                out,
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Recursively collects nominal [`StampId`]s reachable from `ty_id` with cycle guards.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `ty_id` - Root [`TypeId`].
/// * `seen_tys` - Visited canonical [`TypeId`] guard set.
/// * `seen_rows` - Visited `(kind, raw_row_idx)` guard set for cyclic rows.
/// * `out` - Destination [`StampId`] set.
pub(crate) fn collect_ty_referenced_stamps(
    arena: &TypeArena,
    ty_id: TypeId,
    seen_tys: &mut BTreeSet<TypeId>,
    seen_rows: &mut BTreeSet<(u8, u32)>,
    out: &mut BTreeSet<StampId>,
) {
    let Ok((root, node)) = arena.repr(ty_id).and_then(|r| arena.get(r).map(|n| (r, n))) else {
        return;
    };
    if !seen_tys.insert(root) {
        return;
    }
    match node {
        Ty::Var(_) | Ty::Prim(_) | Ty::Skolem(_) => {}
        Ty::Tuple(slots) => {
            for &(_, sub_t) in slots {
                collect_ty_referenced_stamps(arena, sub_t, seen_tys, seen_rows, out);
            }
        }
        Ty::Arrow {
            domain, codomain, ..
        } => {
            collect_ty_referenced_stamps(arena, *domain, seen_tys, seen_rows, out);
            collect_ty_referenced_stamps(arena, *codomain, seen_tys, seen_rows, out);
        }
        Ty::ModArrow { codomain, .. } => {
            collect_ty_referenced_stamps(arena, *codomain, seen_tys, seen_rows, out);
        }
        Ty::Constr { stamp, args, .. } => {
            out.insert(*stamp);
            for &arg_t in args {
                collect_ty_referenced_stamps(arena, arg_t, seen_tys, seen_rows, out);
            }
        }
        Ty::Poly(scheme) => {
            collect_ty_referenced_stamps(arena, scheme.body, seen_tys, seen_rows, out);
        }
        Ty::PolyVariant(pr_id) => {
            if let Ok((canon, row)) = arena.repr_poly_row(*pr_id)
                && seen_rows.insert((0, canon.raw()))
            {
                for spec in row.tags.values() {
                    match spec {
                        PolyTagSpec::Nullary => {}
                        PolyTagSpec::Single(p) => {
                            collect_ty_referenced_stamps(arena, *p, seen_tys, seen_rows, out);
                        }
                        PolyTagSpec::Conjunctive { payloads, .. } => {
                            for &p in payloads {
                                collect_ty_referenced_stamps(arena, p, seen_tys, seen_rows, out);
                            }
                        }
                    }
                }
                if let Some(rt) = row.row_tail {
                    collect_ty_referenced_stamps(arena, rt, seen_tys, seen_rows, out);
                }
            }
        }
        Ty::Object(or_id) => {
            if let Ok((canon, row)) = arena.repr_obj_row(*or_id)
                && seen_rows.insert((1, canon.raw()))
            {
                for entry in row.methods.values() {
                    collect_ty_referenced_stamps(arena, entry.ty, seen_tys, seen_rows, out);
                }
                if let Some(rt) = row.row_tail {
                    collect_ty_referenced_stamps(arena, rt, seen_tys, seen_rows, out);
                }
            }
        }
        Ty::Package { constraints, .. } => {
            for &(_, ct) in constraints {
                collect_ty_referenced_stamps(arena, ct, seen_tys, seen_rows, out);
            }
        }
    }
}

/// Formats a `class` or `class type` specification line into `out`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `head_kw` - `"class"` or `"class type"`.
/// * `sep` - `":"` for classes or `"="` for class types.
/// * `info` - [`ClassInfo`].
/// * `alert_s` - Alert suffix string.
/// * `out` - Destination string buffer.
fn format_class_or_type_sig_line(
    arena: &TypeArena,
    head_kw: &str,
    sep: &str,
    info: &ClassInfo,
    alert_s: &str,
    out: &mut String,
) {
    let tp = format_class_params_prefix(arena, info.stamp, &info.type_params);
    let virt = if info.virtual_flag == VirtualFlag::Virtual {
        "virtual "
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "{head_kw} {virt}{tp}{} {sep} {}{alert_s}",
        info.name,
        format_class_sig_inline(arena, info)
    );
}

/// Formats a [`ModuleSigBody`] into deterministic canonical OCaml signature lines (without `;;`).
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `body` - Elaborated [`ModuleSigBody`].
///
/// # Returns
/// Canonical multi-line signature string verified by `olang-test check-cmi`.
#[must_use]
pub fn format_sig_body_canonical(arena: &TypeArena, body: &ModuleSigBody) -> String {
    let mut out = String::new();
    let mut emitted_exceptions = BTreeSet::new();
    let type_kws = compute_type_item_keywords(arena, &body.ordered_items);
    for (idx, item) in body.ordered_items.iter().enumerate() {
        match item {
            SigOrderedItem::Type(name, stamp) => {
                let alert_s = format_item_alert_suffix(body, 1, name);
                let kw = type_kws.get(idx).copied().unwrap_or(TypeDeclKeyword::Type);
                format_type_decl_sig(arena, kw, name, *stamp, &alert_s, &mut out);
            }
            SigOrderedItem::Value(name) => {
                if let Some(v) = body.values.get(name) {
                    let display_key = format_sig_val_name(name);
                    let alert_s = format_item_alert_suffix(body, 2, name);
                    let _ = writeln!(
                        out,
                        "val {display_key} : {}{alert_s}",
                        arena.format_scheme(&v.scheme)
                    );
                }
            }
            SigOrderedItem::Exception(name) => {
                emitted_exceptions.insert(name.clone());
                if let Some(c) = body.ctors.get(name) {
                    let alert_s = format_item_alert_suffix(body, 3, name);
                    format_exception_sig(arena, name, c, &alert_s, &mut out);
                }
            }
            SigOrderedItem::Module(mname) => {
                if let Some(m) = body.modules.get(mname) {
                    let raw_sig = format_sem_sig_inline(arena, m.sig_id);
                    let sig_s = strip_unqualified_self_mod_prefix(&raw_sig, mname);
                    let alert_s = format_item_alert_suffix(body, 4, mname);
                    let _ = writeln!(out, "module {mname} : {sig_s}{alert_s}");
                }
            }
            SigOrderedItem::ModuleType(mtname, sid_opt) => {
                let alert_s = format_item_alert_suffix(body, 5, mtname);
                if let Some(sid) = sid_opt {
                    let sig_s = format_sem_sig_inline(arena, *sid);
                    let _ = writeln!(out, "module type {mtname} = {sig_s}{alert_s}");
                } else {
                    let _ = writeln!(out, "module type {mtname}{alert_s}");
                }
            }
            SigOrderedItem::Class(cname) => {
                if let Some(c) = body.classes.get(cname) {
                    let alert_s = format_item_alert_suffix(body, 6, cname);
                    format_class_or_type_sig_line(arena, "class", ":", c, &alert_s, &mut out);
                }
            }
            SigOrderedItem::ClassType(ctname) => {
                if let Some(ct) = body.class_types.get(ctname) {
                    let alert_s = format_item_alert_suffix(body, 7, ctname);
                    format_class_or_type_sig_line(arena, "class type", "=", ct, &alert_s, &mut out);
                }
            }
            SigOrderedItem::ModuleAlias(mname, target) => {
                let alert_s = format_item_alert_suffix(body, 4, mname);
                let _ = writeln!(out, "module {mname} = {target}{alert_s}");
            }
        }
    }
    for ext_c in &body.ext_ctors {
        if ext_c.owner_stamp == PrimTy::Exn.builtin_stamp()
            && emitted_exceptions.contains(&ext_c.name)
        {
            continue;
        }
        let alert_s = format_item_alert_suffix(body, 3, &ext_c.name);
        format_ext_ctor_sig(arena, ext_c, &alert_s, &mut out);
    }
    out
}

/// Formats a `type ... += [private] ...` extensible variant constructor specification line into `out`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `c` - Extensible [`CtorInfo`].
/// * `alert_suffix` - Formatted `[@@deprecated]` / `[@@alert]` suffix.
/// * `out` - Destination string buffer.
fn format_ext_ctor_sig(arena: &TypeArena, c: &CtorInfo, alert_suffix: &str, out: &mut String) {
    let arity = arena.get_type_decl(c.owner_stamp).map_or_else(
        || {
            if c.owner_stamp == builtin_stamps::EFFECT_T {
                1
            } else {
                c.ret_args.len()
            }
        },
        |d| d.param_vars.len(),
    );
    let mut seeded = TypeArena::seed_param_var_names(&c.universal_vars);
    let params_prefix = if arity == 0 {
        String::new()
    } else if arity == 1 {
        if c.gadt_flag == GadtFlag::GeneralizedGadt {
            String::from("_ ")
        } else {
            String::from("'a ")
        }
    } else {
        let ps: Vec<String> = (0..arity)
            .map(|i| {
                if c.gadt_flag == GadtFlag::GeneralizedGadt {
                    String::from("_")
                } else {
                    canonical_param_var_name(i)
                }
            })
            .collect();
        format!("({}) ", ps.join(", "))
    };
    let priv_kw = if arena.is_private_ext_ctor(c.owner_stamp, &c.name) {
        "private "
    } else {
        ""
    };
    let ctor_s = format_variant_ctor_sig(arena, &c.owner_name, c, &mut seeded);
    let _ = writeln!(
        out,
        "type {params_prefix}{} += {priv_kw}{ctor_s}{alert_suffix}",
        c.owner_name
    );
}

/// Formats an `exception` specification line into `out`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `name` - Exception constructor name.
/// * `c` - [`CtorInfo`].
/// * `alert_suffix` - Formatted `[@@deprecated]` / `[@@alert]` suffix.
/// * `out` - Destination string buffer.
fn format_exception_sig(
    arena: &TypeArena,
    name: &str,
    c: &CtorInfo,
    alert_suffix: &str,
    out: &mut String,
) {
    let mut vars = BTreeMap::new();
    match &c.payload {
        CtorPayload::Nullary => {
            let _ = writeln!(out, "exception {name}{alert_suffix}");
        }
        CtorPayload::Tuple(tys) => {
            let parts: Vec<String> = tys
                .iter()
                .map(|&t| arena.format_type_seeded(t, true, &mut vars))
                .collect();
            let _ = writeln!(
                out,
                "exception {name} of {}{alert_suffix}",
                parts.join(" * ")
            );
        }
        CtorPayload::InlineRecord(fields) => {
            let f_s = format_record_fields_inline(arena, fields, &mut vars);
            let _ = writeln!(out, "exception {name} of {{ {f_s} }}{alert_suffix}");
        }
    }
}

/// Formats bracketed `[+'a, -'b] ` class type parameters (preserving variances and `> 26` parameters).
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `class_stamp` - Class or class-type [`StampId`].
/// * `type_params` - Formal class [`TypeVarId`]s.
///
/// # Returns
/// Bracketed parameter prefix string with trailing space, or empty string when nullary.
fn format_class_params_prefix(
    arena: &TypeArena,
    class_stamp: StampId,
    type_params: &[TypeVarId],
) -> String {
    if type_params.is_empty() {
        return String::new();
    }
    let variances = arena.class_variances(class_stamp);
    let parts: Vec<String> = (0..type_params.len())
        .map(|idx| {
            let v = variances
                .and_then(|vs| vs.get(idx))
                .copied()
                .unwrap_or(Variance::Invariant);
            let v_str = param_prefix(v, InjectivityFlag::NonInjective);
            format!("{v_str}{}", canonical_param_var_name(idx))
        })
        .collect();
    format!("[{}] ", parts.join(", "))
}

/// Formats the `+'a ` or `('a, 'b, ..., 'a1) ` type parameter prefix of a [`TypeDeclInfo`].
///
/// # Arguments
/// * `decl` - [`TypeDeclInfo`].
///
/// # Returns
/// Trailing-space parameter prefix string (empty when nullary).
fn format_type_params_prefix(decl: &TypeDeclInfo) -> String {
    let emit_inj =
        matches!(decl.kind, SemTypeKind::Abstract) || decl.private_flag == PrivateFlag::Private;
    let p_marker = |idx: usize| -> &'static str {
        let v = decl
            .variances
            .get(idx)
            .copied()
            .unwrap_or(Variance::Invariant);
        let inj = if emit_inj {
            decl.injectivities
                .get(idx)
                .copied()
                .unwrap_or(InjectivityFlag::NonInjective)
        } else {
            InjectivityFlag::NonInjective
        };
        param_prefix(v, inj)
    };
    if decl.param_vars.is_empty() {
        String::new()
    } else if decl.param_vars.len() == 1 {
        let v_str = p_marker(0);
        format!("{v_str}'a ")
    } else {
        let ps: Vec<String> = (0..decl.param_vars.len())
            .map(|i| {
                let v_str = p_marker(i);
                format!("{v_str}{}", canonical_param_var_name(i))
            })
            .collect();
        format!("({}) ", ps.join(", "))
    }
}

/// Formats a semicolon-separated `{ [mutable] name : ty [@atomic]; ... }` record field list body.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `fields` - [`FieldInfo`] slice.
/// * `var_names` - Shared variable alpha-renaming map.
///
/// # Returns
/// Formatted field specification list without surrounding braces.
fn format_record_fields_inline(
    arena: &TypeArena,
    fields: &[FieldInfo],
    var_names: &mut BTreeMap<TypeVarId, String>,
) -> String {
    fields
        .iter()
        .map(|f| {
            let m = if f.mutability == MutableFlag::Mutable {
                "mutable "
            } else {
                ""
            };
            let atomic_s = if f.atomic == AtomicFieldFlag::Atomic {
                " [@atomic]"
            } else {
                ""
            };
            format!(
                "{m}{} : {}{atomic_s}",
                f.name,
                arena.format_type_seeded(f.field_ty, false, var_names)
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// Formats one variant or GADT constructor clause inside `type ... = ...` or `type ... += ...`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `type_name` - Enclosing type name (used for GADT return types).
/// * `c` - [`CtorInfo`].
/// * `decl_vars` - Declaration-level seeded variable map for standard ADTs.
///
/// # Returns
/// Canonical constructor declaration clause.
fn format_variant_ctor_sig(
    arena: &TypeArena,
    type_name: &str,
    c: &CtorInfo,
    decl_vars: &mut BTreeMap<TypeVarId, String>,
) -> String {
    if c.gadt_flag == GadtFlag::GeneralizedGadt {
        let mut gvars = BTreeMap::new();
        let ret_s = match c.ret_args.as_slice() {
            [] => type_name.to_owned(),
            [single] => format!(
                "{} {type_name}",
                arena.format_type_seeded(*single, true, &mut gvars)
            ),
            many => {
                let args_s: Vec<String> = many
                    .iter()
                    .map(|&r| arena.format_type_seeded(r, false, &mut gvars))
                    .collect();
                format!("({}) {type_name}", args_s.join(", "))
            }
        };
        return match &c.payload {
            CtorPayload::Nullary => format!("{} : {ret_s}", c.name),
            CtorPayload::Tuple(ts) => {
                let t_s: Vec<String> = ts
                    .iter()
                    .map(|&t| arena.format_type_seeded(t, true, &mut gvars))
                    .collect();
                format!("{} : {} -> {ret_s}", c.name, t_s.join(" * "))
            }
            CtorPayload::InlineRecord(fs) => {
                let f_s = format_record_fields_inline(arena, fs, &mut gvars);
                format!("{} : {{ {f_s} }} -> {ret_s}", c.name)
            }
        };
    }
    match &c.payload {
        CtorPayload::Nullary => c.name.clone(),
        CtorPayload::Tuple(ts) => {
            let t_s: Vec<String> = ts
                .iter()
                .map(|&t| arena.format_type_seeded(t, true, decl_vars))
                .collect();
            format!("{} of {}", c.name, t_s.join(" * "))
        }
        CtorPayload::InlineRecord(fs) => {
            let f_s = format_record_fields_inline(arena, fs, decl_vars);
            format!("{} of {{ {f_s} }}", c.name)
        }
    }
}

/// Formats `constraint`, `[@@unboxed]`, `[@@immediate]`, and alert suffixes of a type declaration.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `stamp` - Type [`StampId`].
/// * `decl` - [`TypeDeclInfo`].
/// * `decl_vars` - Seeded parameter variable map.
/// * `alert_suffix` - Alert suffix string.
///
/// # Returns
/// Concatenated trailing suffix string.
fn format_type_decl_tail(
    arena: &TypeArena,
    stamp: StampId,
    decl: &TypeDeclInfo,
    decl_vars: &mut BTreeMap<TypeVarId, String>,
    alert_suffix: &str,
) -> String {
    let unboxed_s = if decl.unboxed == UnboxedFlag::Unboxed {
        " [@@unboxed]"
    } else {
        ""
    };
    let imm_s = match arena.type_immediate(stamp) {
        ImmediateFlag::Standard => "",
        ImmediateFlag::Immediate => " [@@immediate]",
        ImmediateFlag::Immediate64 => " [@@immediate64]",
    };
    let mut constraint_s = String::new();
    for &(pidx, bound_ty) in arena.type_param_constraints(stamp) {
        let pname = canonical_param_var_name(pidx);
        let rhs = arena.format_type_seeded(bound_ty, false, decl_vars);
        let _ = write!(constraint_s, " constraint {pname} = {rhs}");
    }
    format!("{constraint_s}{unboxed_s}{imm_s}{alert_suffix}")
}

/// Formats a single `type` or `and` specification line into `out`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `kw` - [`TypeDeclKeyword`] (`"type"` or `"and"`).
/// * `name` - Unqualified type name.
/// * `stamp` - Type [`StampId`].
/// * `alert_suffix` - Formatted `[@@deprecated]` / `[@@alert]` suffix.
/// * `out` - Destination string buffer.
fn format_type_decl_sig(
    arena: &TypeArena,
    kw: TypeDeclKeyword,
    name: &str,
    stamp: StampId,
    alert_suffix: &str,
    out: &mut String,
) {
    let kw_s = kw.as_str();
    let Some(decl) = arena.get_type_decl(stamp) else {
        let _ = writeln!(out, "{kw_s} {name}{alert_suffix}");
        return;
    };
    let params_prefix = format_type_params_prefix(decl);
    let mut decl_vars = TypeArena::seed_param_var_names(&decl.param_vars);
    let priv_kw = if decl.private_flag == PrivateFlag::Private {
        "private "
    } else {
        ""
    };
    let tail = format_type_decl_tail(arena, stamp, decl, &mut decl_vars, alert_suffix);
    let manifest_eq = decl.manifest.map_or_else(String::new, |m| {
        let mf = arena.format_type_seeded(m, false, &mut decl_vars);
        if mf.contains('.') {
            format!("{mf} = ")
        } else {
            String::new()
        }
    });
    match &decl.kind {
        SemTypeKind::Abstract => {
            if let Some(m) = decl.manifest {
                let _ = writeln!(
                    out,
                    "{kw_s} {params_prefix}{name} = {priv_kw}{}{tail}",
                    arena.format_type_seeded(m, false, &mut decl_vars)
                );
            } else {
                let _ = writeln!(out, "{kw_s} {params_prefix}{name}{tail}");
            }
        }
        SemTypeKind::Alias(t) => {
            let _ = writeln!(
                out,
                "{kw_s} {params_prefix}{name} = {priv_kw}{}{tail}",
                arena.format_type_seeded(*t, false, &mut decl_vars)
            );
        }
        SemTypeKind::Open => {
            let _ = writeln!(out, "{kw_s} {params_prefix}{name} = {manifest_eq}..{tail}");
        }
        SemTypeKind::External(ext_tag) => {
            let _ = writeln!(
                out,
                "{kw_s} {params_prefix}{name} = external {:?}{tail}",
                ext_tag.as_str()
            );
        }
        SemTypeKind::Variant(ctors) => {
            let parts: Vec<String> = ctors
                .iter()
                .map(|c| format_variant_ctor_sig(arena, name, c, &mut decl_vars))
                .collect();
            let _ = writeln!(
                out,
                "{kw_s} {params_prefix}{name} = {manifest_eq}{priv_kw}{}{tail}",
                parts.join(" | ")
            );
        }
        SemTypeKind::Record(fields) => {
            let f_s = format_record_fields_inline(arena, fields, &mut decl_vars);
            let _ = writeln!(
                out,
                "{kw_s} {params_prefix}{name} = {manifest_eq}{priv_kw}{{ {f_s} }}{tail}"
            );
        }
    }
}

/// Formats a [`ClassInfo`] as valid OCaml `.mli` class-type syntax (`t1 -> object ... end`).
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `info` - [`ClassInfo`].
///
/// # Returns
/// Canonical class signature string.
fn format_class_sig_inline(arena: &TypeArena, info: &ClassInfo) -> String {
    let mut cls_vars = TypeArena::seed_param_var_names(&info.type_params);
    let mut prefix = String::new();
    let mut cur = info.constructor_ty;
    while let Ok(root) = arena.repr(cur)
        && let Ok(Ty::Arrow {
            label,
            domain,
            codomain,
        }) = arena.get(root).cloned()
    {
        let dom_s = arena.format_type_seeded(domain, true, &mut cls_vars);
        match label {
            ParamLabel::Nolabel => {
                let _ = write!(prefix, "{dom_s} -> ");
            }
            ParamLabel::Labeled(l) => {
                let _ = write!(prefix, "{}:{dom_s} -> ", l.as_str());
            }
            ParamLabel::Optional(l) => {
                let _ = write!(prefix, "?{}:{dom_s} -> ", l.as_str());
            }
        }
        cur = codomain;
    }
    let mut members = Vec::new();
    for (vname, (vty, mf)) in &info.inst_vars {
        let mut_kw = if *mf == MutableFlag::Mutable {
            "mutable "
        } else {
            ""
        };
        let virt_kw = if info.virtual_members.contains(vname) {
            "virtual "
        } else {
            ""
        };
        members.push(format!(
            "val {mut_kw}{virt_kw}{vname} : {}",
            arena.format_type_seeded(*vty, false, &mut cls_vars)
        ));
    }
    for (mname, mty) in &info.public_methods {
        let virt_kw = if info.virtual_members.contains(mname) {
            "virtual "
        } else {
            ""
        };
        members.push(format!(
            "method {virt_kw}{mname} : {}",
            arena.format_type_seeded(*mty, false, &mut cls_vars)
        ));
    }
    if members.is_empty() {
        format!("{prefix}object end")
    } else {
        format!("{prefix}object {} end", members.join(" "))
    }
}

/// Formats a [`SigId`] inline (`sig ... end` or `functor (...) -> ...`).
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `sig_id` - [`SigId`].
///
/// # Returns
/// Inline OCaml module type text.
fn format_sem_sig_inline(arena: &TypeArena, sig_id: SigId) -> String {
    let Ok(sem) = arena.get_sig(sig_id) else {
        return String::from("sig end");
    };
    match sem {
        SemSig::Structure(b) => {
            let inner = format_sig_body_canonical(arena, b);
            let single_line = inner.lines().collect::<Vec<_>>().join("; ");
            if single_line.is_empty() {
                String::from("sig end")
            } else {
                format!("sig {} end", inner.trim())
            }
        }
        SemSig::Functor { param, result } => {
            let res_s = format_sem_sig_inline(arena, *result);
            match param {
                SemFunctorParam::Unit => format!("functor () -> {res_s}"),
                SemFunctorParam::Named {
                    name, sig_id: ps, ..
                } => {
                    let pname = name.as_ref().map_or("_", UpperIdent::as_str);
                    let raw_ps = format_sem_sig_inline(arena, *ps);
                    let ps_s = if pname == "_" {
                        raw_ps
                    } else {
                        raw_ps.replace(&format!("{pname}."), "")
                    };
                    format!("functor ({pname} : {ps_s}) -> {res_s}")
                }
            }
        }
    }
}

/// Extracts `(lhs_type_name, alias_or_manifest_end_byte)` when `line` is a pure type alias
/// (`type t = M.t`) or carries a type-equation manifest (`type r = M.r = { ... }`).
///
/// # Arguments
/// * `line` - Single signature line.
///
/// # Returns
/// `Some((lhs_name, max_pos))` where `<mname>.<lhs_name>` before `max_pos` must be preserved.
fn extract_lhs_manifest_guard(line: &str) -> Option<(&str, usize)> {
    let trimmed = line.trim_start();
    let rest = trimmed.strip_prefix("sig ").unwrap_or(trimmed).trim_start();
    let after_kw = rest
        .strip_prefix("type ")
        .or_else(|| rest.strip_prefix("and "))?;
    let (lhs, rhs_full) = after_kw.split_once(" = ")?;
    let lhs_name = lhs.split_whitespace().last()?;
    let rhs_offset = line.len().saturating_sub(rhs_full.len());
    if let Some((manifest_part, _)) = rhs_full.split_once(" = ") {
        return Some((lhs_name, rhs_offset.saturating_add(manifest_part.len())));
    }
    let rhs_body = rhs_full
        .trim_start()
        .strip_prefix("private ")
        .unwrap_or_else(|| rhs_full.trim_start());
    let is_pure_alias = !rhs_body.starts_with('{')
        && !rhs_body.contains(" | ")
        && !rhs_body.contains(" of ")
        && !rhs_body.contains(" : ");
    is_pure_alias.then_some((lhs_name, line.len()))
}

/// Strips standalone `<mname>.` prefixes inside inline `module M : sig ... end` signatures,
/// preserving `<mname>.<t>` on `type ... <t> = <mname>.<t>` manifest/alias equations.
///
/// # Arguments
/// * `sig_text` - Inline `sig ... end` text.
/// * `mname` - Enclosing submodule name.
///
/// # Returns
/// Canonical signature text with unqualified `<mname>.` prefixes removed.
fn strip_unqualified_self_mod_prefix(sig_text: &str, mname: &str) -> String {
    let needle = format!("{mname}.");
    let lines: Vec<String> = sig_text
        .lines()
        .map(|line| {
            let guard = extract_lhs_manifest_guard(line);
            strip_prefix_occurrences_in_line(line, &needle, guard)
        })
        .collect();
    lines.join("\n")
}

/// Strips standalone `needle` (`"<mname>."`) tokens from a single signature line unless the
/// immediately following identifier matches `preserve_guard` within the manifest byte range.
///
/// # Arguments
/// * `line` - Single signature line.
/// * `needle` - `"<mname>."` token prefix.
/// * `preserve_guard` - Optional `(lhs_name, manifest_end_byte)` guard preventing `type t = t`.
///
/// # Returns
/// Rewritten line.
fn strip_prefix_occurrences_in_line(
    line: &str,
    needle: &str,
    preserve_guard: Option<(&str, usize)>,
) -> String {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut cursor = 0;
    while let Some(rel) = line.get(cursor..).and_then(|s| s.find(needle)) {
        let pos = cursor.saturating_add(rel);
        let preceded_by_path = pos
            .checked_sub(1)
            .and_then(|prev| bytes.get(prev))
            .is_some_and(|&b| {
                b == b'.' || olang_types::compiler::is_ocaml_ident_continue(char::from(b))
            });
        let after_pos = pos.saturating_add(needle.len());
        let after_tail = line.get(after_pos..).unwrap_or_default();
        let after_len = after_tail
            .chars()
            .take_while(|&c| olang_types::compiler::is_ocaml_ident_continue(c))
            .map(char::len_utf8)
            .sum::<usize>();
        let after_ident = after_tail.get(..after_len).unwrap_or_default();
        let keep = preceded_by_path
            || preserve_guard.is_some_and(|(g, max_pos)| pos < max_pos && g == after_ident);
        out.push_str(line.get(cursor..pos).unwrap_or_default());
        if keep {
            out.push_str(needle);
        }
        cursor = after_pos;
    }
    out.push_str(line.get(cursor..).unwrap_or_default());
    out
}

/// Formats operator value names in parentheses (`( + )`).
///
/// # Arguments
/// * `name` - Raw value key.
///
/// # Returns
/// Valid OCaml `val` identifier syntax.
fn format_sig_val_name(name: &str) -> String {
    let is_ident = name
        .chars()
        .next()
        .is_some_and(olang_types::compiler::is_ocaml_lower_start)
        && name
            .chars()
            .all(olang_types::compiler::is_ocaml_ident_continue);
    if is_ident
        && !matches!(
            name,
            "mod" | "land" | "lor" | "lxor" | "lsl" | "lsr" | "asr" | "or"
        )
    {
        name.to_owned()
    } else {
        format!("( {name} )")
    }
}

/// Returns combined variance + injectivity prefix (`"+!"`, `"-!"`, `"!"`, `"+"`, `"-"`, `"+-"`, `"+-!"`, or `""`).
///
/// # Arguments
/// * `v` - [`Variance`].
/// * `inj` - [`InjectivityFlag`].
///
/// # Returns
/// Static variance/injectivity marker accepted by `olang-syntax`.
const fn param_prefix(v: Variance, inj: InjectivityFlag) -> &'static str {
    match (v, inj) {
        (Variance::Invariant, InjectivityFlag::NonInjective) => "",
        (Variance::Covariant, InjectivityFlag::NonInjective) => "+",
        (Variance::Contravariant, InjectivityFlag::NonInjective) => "-",
        (Variance::Bivariant, InjectivityFlag::NonInjective) => "+-",
        (Variance::Invariant, InjectivityFlag::Injective) => "!",
        (Variance::Covariant, InjectivityFlag::Injective) => "+!",
        (Variance::Contravariant, InjectivityFlag::Injective) => "-!",
        (Variance::Bivariant, InjectivityFlag::Injective) => "+-!",
    }
}

/// Returns the topological build rank for standard-library `.ocmi` / `.cmi` stems.
///
/// # Arguments
/// * `path` - Candidate `.ocmi` or `.cmi` path.
///
/// # Returns
/// Monotonic topological rank (`0` for `camlinternalformatbasics`, `usize::MAX` for user units).
fn ocmi_topological_rank(path: &Path) -> usize {
    const ORDER: [&str; 80] = [
        "camlinternalformatbasics",
        "camlinternalatomic",
        "camlinternallazy",
        "camlinternalmod",
        "camlinternaloo",
        "oo",
        "stdlib",
        "unit",
        "bool",
        "char",
        "uchar",
        "sys",
        "obj",
        "int",
        "int32",
        "int64",
        "nativeint",
        "float",
        "complex",
        "bytes",
        "byteslabels",
        "string",
        "stringlabels",
        "fun",
        "option",
        "result",
        "either",
        "pair",
        "list",
        "listlabels",
        "seq",
        "array",
        "arraylabels",
        "iarray",
        "dynarray",
        "pqueue",
        "repr",
        "queue",
        "stack",
        "hashtbl",
        "map",
        "set",
        "morelabels",
        "stdlabels",
        "buffer",
        "digest",
        "random",
        "lexing",
        "parsing",
        "effect",
        "atomic",
        "type",
        "mutex",
        "condition",
        "semaphore",
        "domain",
        "lazy",
        "weak",
        "ephemeron",
        "gc",
        "callback",
        "marshal",
        "printexc",
        "camlinternalformat",
        "printf",
        "format",
        "scanf",
        "in_channel",
        "out_channel",
        "filename",
        "arg",
        "bigarray",
        "unix",
        "unixlabels",
        "str",
        "runtime_events",
        "thread",
        "event",
        "dynlink",
        "std_exit",
    ];
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    ORDER
        .iter()
        .position(|&known| known == stem)
        .unwrap_or(usize::MAX)
}

/// Reports whether `path` carries a recognized `.ocmi` or `.cmi` interface extension.
///
/// # Arguments
/// * `path` - Candidate filesystem path.
///
/// # Returns
/// `true` if the extension is `"ocmi"` or `"cmi"`.
fn is_cmi_or_ocmi_path(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("ocmi" | "cmi")
    )
}

/// Visibility tier of an indexed `.cmi` / `.ocmi` artifact (`-I` visible vs `-H` hidden).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmiVisibility {
    /// Visible top-level module discovered in `-I <dir>`.
    Visible,
    /// Hidden transitive dependency module discovered in `-H <dir>`.
    Hidden,
}

/// Policy governing whether `.ocmi` / `.cmi` assumption digests are verified eagerly on load or deferred to reference activation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AssumptionVerifyPolicy {
    /// Verify `arena.record_cmi_assumption` immediately upon loading (`load_module` / `load_ocmi_module_on_demand`).
    Immediate,
    /// Register `arena.register_available_cmi` so assumption verification runs lazily on `activate_cmi_module` (`load_include_ocmi_dirs`).
    DeferToActivation,
}

/// Indexed `.cmi` / `.ocmi` artifact location and visibility inside [`PersistentSigLoader`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexedCmiArtifact {
    /// Filesystem path to the `.ocmi` or `.cmi` file.
    pub path: PathBuf,
    /// Visibility tier (`Visible` for `-I`, `Hidden` for `-H`).
    pub visibility: CmiVisibility,
}

/// `O(1)` demand-driven persistent signature loader resolving both `.ocmi` and `.cmi` artifacts
/// across `-I` (visible) and `-H` (hidden) search directories without `O(M^2)` retry cloning.
#[derive(Clone, Debug, Default)]
pub struct PersistentSigLoader {
    /// Ordered `-I <dir>` visible search directories.
    include_dirs: Vec<PathBuf>,
    /// Ordered `-H <dir>` hidden search directories.
    hidden_dirs: Vec<PathBuf>,
    /// `O(1)` map from lowercase stem (`"foo"`, `"exactcap"`) to winning [`IndexedCmiArtifact`] (first `-I` wins).
    by_lower_stem: BTreeMap<String, IndexedCmiArtifact>,
    /// Ordered visible artifact paths in deterministic topological/precedence order.
    ordered_visible: Vec<PathBuf>,
    /// Memoized canonical module names loaded from disk by this loader -> [`SigId`].
    loaded_from_disk: BTreeMap<String, SigId>,
    /// Memoized artifact paths already hydrated by this loader.
    loaded_paths: BTreeSet<PathBuf>,
}

impl PersistentSigLoader {
    /// Indexes `.ocmi` and `.cmi` artifacts across `include_dirs` (`-I`) and `hidden_dirs` (`-H`) in one scan.
    ///
    /// # Arguments
    /// * `include_dirs` - Ordered `-I <dir>` visible search directories.
    /// * `hidden_dirs` - Ordered `-H <dir>` hidden search directories.
    /// * `fs` - [`FsPort`] implementation.
    ///
    /// # Returns
    /// Indexed [`PersistentSigLoader`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on directory listing I/O errors.
    pub fn new(
        include_dirs: &[PathBuf],
        hidden_dirs: &[PathBuf],
        fs: &dyn FsPort,
    ) -> OlangResult<Self> {
        let mut loader = Self {
            include_dirs: include_dirs.to_vec(),
            hidden_dirs: hidden_dirs.to_vec(),
            by_lower_stem: BTreeMap::new(),
            ordered_visible: Vec::new(),
            loaded_from_disk: BTreeMap::new(),
            loaded_paths: BTreeSet::new(),
        };
        loader.scan_dirs(include_dirs, CmiVisibility::Visible, fs)?;
        loader.scan_dirs(hidden_dirs, CmiVisibility::Hidden, fs)?;
        Ok(loader)
    }

    /// Scans `dirs` once and populates `self.by_lower_stem` (and `self.ordered_visible` for visible dirs).
    ///
    /// # Arguments
    /// * `dirs` - Search directory slice.
    /// * `visibility` - [`CmiVisibility`] tier.
    /// * `fs` - [`FsPort`] implementation.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `fs.list_files_recursive` fails.
    fn scan_dirs(
        &mut self,
        dirs: &[PathBuf],
        visibility: CmiVisibility,
        fs: &dyn FsPort,
    ) -> OlangResult<()> {
        for dir in dirs {
            if !fs.exists(dir) {
                continue;
            }
            let mut files = fs.list_files_recursive(dir)?;
            files.retain(|p| is_cmi_or_ocmi_path(p));
            files.sort_by(|a, b| {
                let ext_rank_a: u8 =
                    u8::from(a.extension().and_then(|e| e.to_str()) != Some("ocmi"));
                let ext_rank_b: u8 =
                    u8::from(b.extension().and_then(|e| e.to_str()) != Some("ocmi"));
                ocmi_topological_rank(a)
                    .cmp(&ocmi_topological_rank(b))
                    .then_with(|| ext_rank_a.cmp(&ext_rank_b))
                    .then_with(|| a.cmp(b))
            });
            for fpath in files {
                let stem_lower = fpath
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                if self.by_lower_stem.contains_key(&stem_lower) {
                    continue;
                }
                if visibility == CmiVisibility::Visible {
                    self.ordered_visible.push(fpath.clone());
                }
                self.by_lower_stem.insert(
                    stem_lower,
                    IndexedCmiArtifact {
                        path: fpath,
                        visibility,
                    },
                );
            }
        }
        Ok(())
    }

    /// Returns the number of indexed `.ocmi` / `.cmi` artifacts across `-I` and `-H`.
    ///
    /// # Returns
    /// Count of unique indexed module stems.
    #[must_use]
    pub fn indexed_count(&self) -> usize {
        self.by_lower_stem.len()
    }

    /// Resolves `module_name` to its winning `.ocmi` or `.cmi` [`IndexedCmiArtifact`] in `O(1)`.
    ///
    /// # Arguments
    /// * `module_name` - Capitalized OCaml module name (`"Foo"`, `"ExactCap"`, `"CamlinternalFormatBasics"`).
    /// * `fs` - [`FsPort`] fallback probe if files were added after indexing.
    ///
    /// # Returns
    /// Matching [`IndexedCmiArtifact`] if found.
    #[must_use]
    pub fn find_artifact(&self, module_name: &str, fs: &dyn FsPort) -> Option<IndexedCmiArtifact> {
        let lower = module_name.to_ascii_lowercase();
        if let Some(indexed) = self.by_lower_stem.get(&lower) {
            return Some(indexed.clone());
        }
        let candidates = candidate_cmi_filenames(module_name);
        for dir in &self.include_dirs {
            for cand in &candidates {
                let joined = dir.join(cand);
                if fs.exists(&joined) {
                    return Some(IndexedCmiArtifact {
                        path: joined,
                        visibility: CmiVisibility::Visible,
                    });
                }
            }
        }
        for dir in &self.hidden_dirs {
            for cand in &candidates {
                let joined = dir.join(cand);
                if fs.exists(&joined) {
                    return Some(IndexedCmiArtifact {
                        path: joined,
                        visibility: CmiVisibility::Hidden,
                    });
                }
            }
        }
        None
    }

    /// Lazily loads `module_name` (and its transitive assumptions) on demand in `O(subgraph_size)`,
    /// verifying SHA-256 assumptions via `arena.record_cmi_assumption`.
    ///
    /// # Arguments
    /// * `module_name` - Capitalized OCaml module name.
    /// * `fs` - [`FsPort`] implementation.
    /// * `arena` - Mutable [`TypeArena`].
    /// * `env` - Mutable [`LexicalEnv`].
    ///
    /// # Returns
    /// `Ok(Some(sig_id))` if already in `env` or loaded from `.ocmi` / `.cmi`, or `Ok(None)` if absent.
    ///
    /// # Errors
    /// Returns [`OlangError::InconsistentAssumptions`] on SHA-256 conflict or [`OlangError`] on corrupt interface.
    pub fn load_module(
        &mut self,
        module_name: &str,
        fs: &dyn FsPort,
        arena: &mut TypeArena,
        env: &mut LexicalEnv,
    ) -> OlangResult<Option<SigId>> {
        if let Some(&existing) = env.root_module_sigs().get(module_name) {
            return Ok(Some(existing));
        }
        let mut visiting = BTreeSet::new();
        self.load_module_inner(
            module_name,
            fs,
            arena,
            env,
            AssumptionVerifyPolicy::Immediate,
            &mut visiting,
        )
    }

    /// Loads all indexed visible `-I` artifacts in dependency-driven topological order without retry loops.
    ///
    /// # Arguments
    /// * `fs` - [`FsPort`] implementation.
    /// * `arena` - Mutable [`TypeArena`].
    /// * `env` - Mutable [`LexicalEnv`].
    ///
    /// # Returns
    /// Number of visible `.ocmi` / `.cmi` modules hydrated into `env`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if any visible artifact is corrupted or has unresolvable signature references.
    fn preload_all_visible(
        &mut self,
        fs: &dyn FsPort,
        arena: &mut TypeArena,
        env: &mut LexicalEnv,
    ) -> OlangResult<usize> {
        let paths = self.ordered_visible.clone();
        let mut visiting = BTreeSet::new();
        for path in paths {
            if self.loaded_paths.contains(&path) {
                continue;
            }
            let _ = self.load_artifact_at_path(
                &path,
                CmiVisibility::Visible,
                fs,
                arena,
                env,
                (AssumptionVerifyPolicy::DeferToActivation, &mut visiting),
            )?;
        }
        Ok(self.loaded_paths.len())
    }

    /// Cycle-guarded recursive worker resolving `module_name` via [`Self::find_artifact`].
    ///
    /// # Arguments
    /// * `module_name` - Capitalized module name.
    /// * `fs` - [`FsPort`] implementation.
    /// * `arena` - Mutable [`TypeArena`].
    /// * `env` - Mutable [`LexicalEnv`].
    /// * `policy` - [`AssumptionVerifyPolicy`].
    /// * `visiting` - Active cycle-detection set.
    ///
    /// # Returns
    /// Optional loaded [`SigId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on inconsistent assumptions or corrupt `.ocmi` / `.cmi`.
    fn load_module_inner(
        &mut self,
        module_name: &str,
        fs: &dyn FsPort,
        arena: &mut TypeArena,
        env: &mut LexicalEnv,
        policy: AssumptionVerifyPolicy,
        visiting: &mut BTreeSet<String>,
    ) -> OlangResult<Option<SigId>> {
        if let Some(&loaded_sig) = self.loaded_from_disk.get(module_name) {
            return Ok(Some(loaded_sig));
        }
        if policy == AssumptionVerifyPolicy::Immediate
            && let Some(&existing) = env.root_module_sigs().get(module_name)
        {
            return Ok(Some(existing));
        }
        let Some(artifact) = self.find_artifact(module_name, fs) else {
            return Ok(env
                .root_module_sigs()
                .get(module_name)
                .copied()
                .or_else(|| env.hidden_module_sigs().get(module_name).map(|&(_, s)| s)));
        };
        if !visiting.insert(module_name.to_owned()) {
            return Ok(None);
        }
        let res = self.load_artifact_at_path(
            &artifact.path,
            artifact.visibility,
            fs,
            arena,
            env,
            (policy, visiting),
        );
        visiting.remove(module_name);
        res.map(Some)
    }

    /// Reads, verifies, demand-loads dependencies for, and hydrates a single `.ocmi` / `.cmi` file at `path`.
    ///
    /// # Arguments
    /// * `path` - `.ocmi` or `.cmi` path.
    /// * `visibility` - [`CmiVisibility`] tier (`Visible` or `Hidden`).
    /// * `fs` - [`FsPort`] implementation.
    /// * `arena` - Mutable [`TypeArena`].
    /// * `env` - Mutable [`LexicalEnv`].
    /// * `policy_and_visiting` - Pair `(AssumptionVerifyPolicy, &mut BTreeSet<String>)`.
    ///
    /// # Returns
    /// Hydrated [`SigId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on checksum, assumption, or elaboration failure.
    fn load_artifact_at_path(
        &mut self,
        path: &Path,
        visibility: CmiVisibility,
        fs: &dyn FsPort,
        arena: &mut TypeArena,
        env: &mut LexicalEnv,
        policy_and_visiting: (AssumptionVerifyPolicy, &mut BTreeSet<String>),
    ) -> OlangResult<SigId> {
        let (policy, visiting) = policy_and_visiting;
        let raw = fs.read_bytes(path)?;
        let verified = RawCmiEnvelope::new(path, &raw).verify_checksum()?;
        let mod_name = verified.interface().module_name.clone();
        if let Some(&already) = self.loaded_from_disk.get(&mod_name) {
            self.loaded_paths.insert(path.to_path_buf());
            return Ok(already);
        }
        visiting.insert(mod_name.clone());

        let self_digest = verified.interface().interface_digest();
        let deps: Vec<CmiAssumptionEntry> = verified.assumptions().to_vec();
        match policy {
            AssumptionVerifyPolicy::Immediate => {
                arena.record_cmi_assumption(&mod_name, &mod_name, self_digest, path)?;
                for (dep_mod, dep_digest) in &deps {
                    let _ = self.load_module_inner(dep_mod, fs, arena, env, policy, visiting)?;
                    arena.record_cmi_assumption(&mod_name, dep_mod, *dep_digest, path)?;
                }
            }
            AssumptionVerifyPolicy::DeferToActivation => {
                arena.register_available_cmi(
                    &mod_name,
                    self_digest,
                    path.to_path_buf(),
                    deps.clone(),
                );
                for (dep_mod, _) in &deps {
                    let _ = self.load_module_inner(dep_mod, fs, arena, env, policy, visiting)?;
                }
            }
        }

        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        let sig_id = if let Some(graph) = verified.binary_graph {
            let mut hook =
                |ext_root: &str, a: &mut TypeArena, e: &mut LexicalEnv| -> OlangResult<()> {
                    let _ = self.load_module_inner(ext_root, fs, a, e, policy, visiting)?;
                    Ok(())
                };
            let sid = graph.hydrate_with_demand_hook(path, arena, env, &mut hook)?;
            let mstamp = arena.fresh_stamp();
            bind_hydrated_module(env, visibility, &mod_name, mstamp, sid);
            sid
        } else {
            self.elaborate_legacy_v1_on_demand(
                path,
                &verified.cmi,
                visibility,
                fs,
                arena,
                (env, policy, visiting),
            )?
        };
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        let sig_id = {
            let _ = verified.binary_graph;
            self.elaborate_legacy_v1_on_demand(
                path,
                &verified.cmi,
                visibility,
                fs,
                arena,
                (env, policy, visiting),
            )?
        };

        self.loaded_from_disk.insert(mod_name, sig_id);
        self.loaded_paths.insert(path.to_path_buf());
        Ok(sig_id)
    }

    /// Elaborates a legacy `OLANGCMI\x01` text signature, demand-loading any unindexed forward module
    /// references in `O(1)` without cloning [`LexicalEnv`].
    ///
    /// # Arguments
    /// * `path` - `.ocmi` / `.cmi` path.
    /// * `cmi` - Decoded [`CompiledInterface`].
    /// * `visibility` - [`CmiVisibility`].
    /// * `fs` - [`FsPort`].
    /// * `arena` - Mutable [`TypeArena`].
    /// * `env_policy_visiting` - Triple `(&mut LexicalEnv, AssumptionVerifyPolicy, &mut BTreeSet<String>)`.
    ///
    /// # Returns
    /// Elaborated [`SigId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if parsing or elaboration fails.
    fn elaborate_legacy_v1_on_demand(
        &mut self,
        path: &Path,
        cmi: &CompiledInterface,
        visibility: CmiVisibility,
        fs: &dyn FsPort,
        arena: &mut TypeArena,
        env_policy_visiting: (
            &mut LexicalEnv,
            AssumptionVerifyPolicy,
            &mut BTreeSet<String>,
        ),
    ) -> OlangResult<SigId> {
        let (env, policy, visiting) = env_policy_visiting;
        let (iface_unit, smap) = parse_interface_with_source_map(path, &cmi.canonical_signature)?;
        loop {
            match elaborate_sig_only_scoped(&iface_unit, &smap, arena, env) {
                Ok(sig_id) => {
                    let mstamp = arena.fresh_stamp();
                    bind_hydrated_module(env, visibility, &cmi.module_name, mstamp, sig_id);
                    return Ok(sig_id);
                }
                Err(err) => {
                    if let OlangError::NameResolution {
                        namespace: "module",
                        ref symbol,
                        ..
                    } = err
                        && self
                            .load_module_inner(symbol, fs, arena, env, policy, visiting)?
                            .is_some()
                    {
                        continue;
                    }
                    return Err(err);
                }
            }
        }
    }
}

/// Binds a hydrated module into `env` according to its [`CmiVisibility`] (`Visible` vs `Hidden`).
///
/// # Arguments
/// * `env` - Mutable [`LexicalEnv`].
/// * `visibility` - [`CmiVisibility`] tier.
/// * `module_name` - Capitalized module name.
/// * `mstamp` - Minted module [`StampId`].
/// * `sig_id` - Hydrated [`SigId`].
fn bind_hydrated_module(
    env: &mut LexicalEnv,
    visibility: CmiVisibility,
    module_name: &str,
    mstamp: StampId,
    sig_id: SigId,
) {
    match visibility {
        CmiVisibility::Visible => env.insert_module(module_name, mstamp, sig_id, None),
        CmiVisibility::Hidden => env.insert_hidden_module(module_name, mstamp, sig_id),
    }
}

/// Builds the 6 candidate `.ocmi` and `.cmi` filenames for `module_name` (`<uncap>`, `<lower>`, `<Exact>`).
///
/// # Arguments
/// * `module_name` - Capitalized OCaml module name.
///
/// # Returns
/// Ordered candidate filename array preferring `.ocmi` then `.cmi`.
fn candidate_cmi_filenames(module_name: &str) -> [String; 6] {
    let mut uncap = String::with_capacity(module_name.len());
    for (idx, ch) in module_name.chars().enumerate() {
        uncap.push(if idx == 0 {
            ch.to_ascii_lowercase()
        } else {
            ch
        });
    }
    let lower = module_name.to_ascii_lowercase();
    [
        format!("{uncap}.ocmi"),
        format!("{uncap}.cmi"),
        format!("{lower}.ocmi"),
        format!("{lower}.cmi"),
        format!("{module_name}.ocmi"),
        format!("{module_name}.cmi"),
    ]
}

/// Elaborates a pre-parsed [`olang_syntax::ast::InterfaceUnit`] inside a temporary `env` scope frame.
///
/// # Arguments
/// * `iface_unit` - Pre-parsed [`olang_syntax::ast::InterfaceUnit`].
/// * `smap` - Companion [`olang_syntax::source_map::SourceMap`].
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
///
/// # Returns
/// Allocated [`SigId`].
///
/// # Errors
/// Returns [`OlangError`] if signature elaboration fails.
fn elaborate_sig_only_scoped(
    iface_unit: &olang_syntax::ast::InterfaceUnit,
    smap: &olang_syntax::source_map::SourceMap,
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
) -> OlangResult<SigId> {
    let mut scratch_syms = SymbolTable::new();
    env.push_scope();
    let res = {
        let mut tc = TypeChecker::new(&iface_unit.arena, smap, arena, env, &mut scratch_syms);
        tc.alias_deps = crate::SemaAliasDepsMode::NoAliasDeps;
        check_sig_items(&mut tc, &iface_unit.items)
    };
    env.pop_scope();
    let body = res?;
    Ok(arena.alloc_sig(SemSig::Structure(Box::new(body))))
}

/// Elaborates a pre-parsed interface AST inside a scoped frame and binds `module_name` into `env`.
///
/// # Arguments
/// * `module_name` - Capitalized module name.
/// * `iface_unit` - Pre-parsed [`olang_syntax::ast::InterfaceUnit`].
/// * `smap` - Companion [`olang_syntax::source_map::SourceMap`].
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
///
/// # Returns
/// Pair `(module_stamp, sig_id)`.
///
/// # Errors
/// Returns [`OlangError`] if signature elaboration fails.
fn elaborate_parsed_cmi_scoped(
    module_name: &str,
    iface_unit: &olang_syntax::ast::InterfaceUnit,
    smap: &olang_syntax::source_map::SourceMap,
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
) -> OlangResult<(StampId, SigId)> {
    let sig_id = elaborate_sig_only_scoped(iface_unit, smap, arena, env)?;
    let mstamp = arena.fresh_stamp();
    env.insert_module(module_name, mstamp, sig_id, None);
    Ok((mstamp, sig_id))
}

/// Scans `include_dirs` (`-I <dir>`) via [`PersistentSigLoader`] and hydrates visible `.ocmi` / `.cmi` interfaces.
///
/// # Arguments
/// * `include_dirs` - Ordered `-I <dir>` search directories.
/// * `fs` - [`FsPort`] implementation.
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
///
/// # Returns
/// Number of `.ocmi` / `.cmi` interfaces loaded into `env`.
///
/// # Errors
/// Returns [`OlangError`] if any `.ocmi` / `.cmi` file is corrupted or contains an unresolvable signature.
pub fn load_include_ocmi_dirs(
    include_dirs: &[PathBuf],
    fs: &dyn FsPort,
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
) -> OlangResult<usize> {
    let mut loader = PersistentSigLoader::new(include_dirs, &[], fs)?;
    loader.preload_all_visible(fs, arena, env)
}

/// Parses and registers a decoded [`CompiledInterface`] into `arena` and `env`.
///
/// # Arguments
/// * `cmi_path` - Path of the `.ocmi` / `.cmi` file.
/// * `cmi` - Decoded [`CompiledInterface`].
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
///
/// # Errors
/// Returns [`OlangError`] if `canonical_signature` fails parsing or elaboration.
pub fn register_decoded_cmi(
    cmi_path: &Path,
    cmi: &CompiledInterface,
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
) -> OlangResult<()> {
    let (iface_unit, smap) = parse_interface_with_source_map(cmi_path, &cmi.canonical_signature)?;
    arena.record_cmi_assumption(
        &cmi.module_name,
        &cmi.module_name,
        cmi.interface_digest(),
        cmi_path,
    )?;
    let _ = elaborate_parsed_cmi_scoped(&cmi.module_name, &iface_unit, &smap, arena, env)?;
    Ok(())
}

/// Lazily locates, assumption-verifies, and hydrates `<module_name>.{ocmi,cmi}` on demand from `include_dirs`.
///
/// Recursively resolves transitive `.ocmi` / `.cmi` module dependencies via [`PersistentSigLoader`]
/// and hydrates `OLANGCMI\x02` binary subgraphs in `O(subgraph_size)` without `.mli` re-parsing.
///
/// # Arguments
/// * `module_name` - Capitalized OCaml module name (`"Foo"`, `"Counter"`).
/// * `include_dirs` - Ordered `-I <dir>` search directories.
/// * `fs` - [`FsPort`] implementation.
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
///
/// # Returns
/// `Ok(Some(sig_id))` if found or already loaded, or `Ok(None)` if no matching `.ocmi` / `.cmi` exists.
///
/// # Errors
/// Returns [`OlangError::InconsistentAssumptions`] on SHA-256 digest mismatch or [`OlangError`] on corrupt artifact.
pub fn load_ocmi_module_on_demand(
    module_name: &str,
    include_dirs: &[PathBuf],
    fs: &dyn FsPort,
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
) -> OlangResult<Option<SigId>> {
    if let Some(&existing) = env.root_module_sigs().get(module_name) {
        return Ok(Some(existing));
    }
    let mut loader = PersistentSigLoader::new(include_dirs, &[], fs)?;
    loader.load_module(module_name, fs, arena, env)
}

/// Span-indexed inferred expression or pattern type entry inside a `.cmt` / `.ocmt` v2 [`CompiledTypedArtifact`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OcmtTypedSpanEntry {
    /// Inclusive 0-based start byte offset in the preprocessed source buffer.
    pub start_byte: u64,
    /// Exclusive 0-based end byte offset in the preprocessed source buffer.
    pub end_byte: u64,
    /// Canonical formatted OCaml 5.5.2 type string (`"int -> string"`, `"'a list"`).
    pub formatted_ocaml_type: String,
}

/// Cross-unit or local symbol reference site `(use_file, use_line, use_col)` inside [`OcmtSymbolOccurrence`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct OcmtRefSite {
    /// Logical source file path containing the reference site.
    pub use_file: String,
    /// 1-based logical line number of the reference site.
    pub use_line: u32,
    /// 1-based UTF-8 column number of the reference site.
    pub use_col: u32,
}

/// Cross-unit `DEF` and `REF` symbol entry inside a `.cmt` / `.ocmt` v2 [`CompiledTypedArtifact`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OcmtSymbolOccurrence {
    /// Deterministic 0-based symbol identifier within the compilation unit.
    pub symbol_id: u32,
    /// Canonical OCaml namespace tag (`"val"`, `"type"`, `"ctor"`, `"field"`, `"module"`, `"modtype"`, `"class"`, `"classtype"`, `"ivar"`).
    pub namespace: String,
    /// Source-level symbol identifier.
    pub name: String,
    /// Logical definition file path.
    pub def_file: String,
    /// 1-based logical definition line number.
    pub def_line: u32,
    /// 1-based UTF-8 definition column number.
    pub def_col: u32,
    /// Optional formatted generalized OCaml [`TypeScheme`] string.
    pub scheme_str: Option<String>,
    /// Ordered reference sites targeting this definition.
    pub ref_sites: Vec<OcmtRefSite>,
}

/// Span-indexed lexical scope snapshot entry inside a `.cmt` / `.ocmt` v2 [`CompiledTypedArtifact`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OcmtScopeEntry {
    /// Inclusive 0-based start byte offset of the lexical scope.
    pub start_byte: u64,
    /// Exclusive 0-based end byte offset of the lexical scope.
    pub end_byte: u64,
    /// Visible value bindings `(name, formatted_ocaml_type)` in deterministic key order.
    pub values: Vec<(String, String)>,
    /// Visible module identifiers in scope.
    pub modules: Vec<String>,
}

impl OcmtScopeEntry {
    /// Converts a [`LexicalScopeSnapshot`] into an [`OcmtScopeEntry`].
    ///
    /// # Arguments
    /// * `snap` - Source [`LexicalScopeSnapshot`].
    ///
    /// # Returns
    /// Span-indexed [`OcmtScopeEntry`].
    #[must_use]
    pub fn from_snapshot(snap: &LexicalScopeSnapshot) -> Self {
        Self {
            start_byte: u64::try_from(snap.span.start().get()).unwrap_or(u64::MAX),
            end_byte: u64::try_from(snap.span.end().get()).unwrap_or(u64::MAX),
            values: snap
                .values
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            modules: snap.modules.clone(),
        }
    }

    /// Reconstructs a [`LexicalScopeSnapshot`] from this [`OcmtScopeEntry`].
    ///
    /// # Returns
    /// Reconstructed [`LexicalScopeSnapshot`].
    #[must_use]
    pub fn to_snapshot(&self) -> LexicalScopeSnapshot {
        let s = usize::try_from(self.start_byte).unwrap_or(usize::MAX);
        let e = usize::try_from(self.end_byte).unwrap_or(usize::MAX);
        LexicalScopeSnapshot {
            span: SourceSpan::from_ordered(ByteOffset::new(s), e.saturating_sub(s)),
            values: self.values.iter().cloned().collect(),
            modules: self.modules.clone(),
        }
    }
}

/// Span-indexed extracted `(** ... *)` docstring entry inside a `.cmt` / `.ocmt` v2 [`CompiledTypedArtifact`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OcmtDocEntry {
    /// Inclusive 0-based start byte offset of the documented item.
    pub start_byte: u64,
    /// Exclusive 0-based end byte offset of the documented item.
    pub end_byte: u64,
    /// Optional attached declaration identifier (`Some("foo")`, `None` for floating text).
    pub item_name: Option<String>,
    /// Cleaned docstring text body.
    pub body: String,
}

impl OcmtDocEntry {
    /// Converts an [`ExtractedDocstring`] into an [`OcmtDocEntry`].
    ///
    /// # Arguments
    /// * `doc` - Source [`ExtractedDocstring`].
    ///
    /// # Returns
    /// Span-indexed [`OcmtDocEntry`].
    #[must_use]
    pub fn from_extracted(doc: &ExtractedDocstring) -> Self {
        Self {
            start_byte: u64::try_from(doc.span.start().get()).unwrap_or(u64::MAX),
            end_byte: u64::try_from(doc.span.end().get()).unwrap_or(u64::MAX),
            item_name: doc.item_name.clone(),
            body: doc.body.clone(),
        }
    }

    /// Reconstructs an [`ExtractedDocstring`] from this [`OcmtDocEntry`].
    ///
    /// # Returns
    /// Reconstructed [`ExtractedDocstring`].
    #[must_use]
    pub fn to_extracted(&self) -> ExtractedDocstring {
        let s = usize::try_from(self.start_byte).unwrap_or(usize::MAX);
        let e = usize::try_from(self.end_byte).unwrap_or(usize::MAX);
        ExtractedDocstring {
            span: SourceSpan::from_ordered(ByteOffset::new(s), e.saturating_sub(s)),
            item_name: self.item_name.clone(),
            body: self.body.clone(),
        }
    }
}

/// Span-indexed `.cmt` / `.ocmt` v2 binary typed-tree artifact (`OLANGCMT\x02`) powering
/// `olang-lsp` hover/definition/references/completion and `olang-doc` typed API extraction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledTypedArtifact {
    /// Capitalized OCaml compilation unit name (`"Demo"`).
    pub unit_name: String,
    /// Logical source `.ml` or `.mli` file path string.
    pub source_path: String,
    /// Canonical OCaml 5.5.2 signature text of the compilation unit.
    pub canonical_signature: String,
    /// Span-indexed inferred expression types sorted by `(start_byte, end_byte)`.
    pub expr_types: Vec<OcmtTypedSpanEntry>,
    /// Span-indexed inferred pattern types sorted by `(start_byte, end_byte)`.
    pub pat_types: Vec<OcmtTypedSpanEntry>,
    /// Cross-unit `DEF` and `REF` symbol table entries.
    pub symbols: Vec<OcmtSymbolOccurrence>,
    /// Span-indexed lexical scope snapshots for `olang-lsp` completion.
    pub scope_snapshots: Vec<OcmtScopeEntry>,
    /// Span-indexed extracted `(** ... *)` docstrings.
    pub docstrings: Vec<OcmtDocEntry>,
}

impl CompiledTypedArtifact {
    /// Builds a complete span-indexed [`CompiledTypedArtifact`] from an elaborated [`crate::TypedModule`].
    ///
    /// # Arguments
    /// * `typed` - Elaborated [`crate::TypedModule`].
    /// * `source_path` - Source `.ml` or `.mli` path.
    ///
    /// # Returns
    /// Populated [`CompiledTypedArtifact`] ready for deterministic `OLANGCMT\x02` encoding.
    #[must_use]
    pub fn from_typed_module(typed: &crate::TypedModule, source_path: &Path) -> Self {
        let src_str = source_path.to_string_lossy().into_owned();
        let canonical_signature = format_sig_body_canonical(&typed.arena, &typed.sig_body);
        let mut expr_types = Vec::new();
        let mut pat_types = Vec::new();
        if let Some(unit) = &typed.ast_unit {
            for (&expr_id, &ty_id) in &typed.expr_types {
                if let Ok(node) = unit.arena.get(expr_id) {
                    expr_types.push(OcmtTypedSpanEntry {
                        start_byte: u64::try_from(node.span.start().get()).unwrap_or(u64::MAX),
                        end_byte: u64::try_from(node.span.end().get()).unwrap_or(u64::MAX),
                        formatted_ocaml_type: typed.arena.format_type(ty_id),
                    });
                }
            }
            for (&pat_id, &ty_id) in &typed.pat_types {
                if let Ok(node) = unit.arena.get(pat_id) {
                    pat_types.push(OcmtTypedSpanEntry {
                        start_byte: u64::try_from(node.span.start().get()).unwrap_or(u64::MAX),
                        end_byte: u64::try_from(node.span.end().get()).unwrap_or(u64::MAX),
                        formatted_ocaml_type: typed.arena.format_type(ty_id),
                    });
                }
            }
        }
        expr_types.sort_by(|a, b| {
            (a.start_byte, a.end_byte, a.formatted_ocaml_type.as_str()).cmp(&(
                b.start_byte,
                b.end_byte,
                b.formatted_ocaml_type.as_str(),
            ))
        });
        pat_types.sort_by(|a, b| {
            (a.start_byte, a.end_byte, a.formatted_ocaml_type.as_str()).cmp(&(
                b.start_byte,
                b.end_byte,
                b.formatted_ocaml_type.as_str(),
            ))
        });

        let symbols = extract_symbol_occurrences(typed, &src_str);
        let scope_snapshots = typed
            .scope_snapshots
            .iter()
            .map(OcmtScopeEntry::from_snapshot)
            .collect();
        let docstrings = extract_ocmt_doc_entries(typed);

        Self {
            unit_name: typed.unit_name.clone(),
            source_path: src_str,
            canonical_signature,
            expr_types,
            pat_types,
            symbols,
            scope_snapshots,
            docstrings,
        }
    }

    /// Queries the innermost expression type entry whose byte span `[start_byte, end_byte)` encloses `byte_offset`.
    ///
    /// # Arguments
    /// * `byte_offset` - 0-based cursor byte offset.
    ///
    /// # Returns
    /// Smallest enclosing [`OcmtTypedSpanEntry`], if any.
    #[must_use]
    pub fn innermost_expr_type_at(&self, byte_offset: u64) -> Option<&OcmtTypedSpanEntry> {
        find_innermost_typed_span(&self.expr_types, byte_offset)
    }

    /// Queries the innermost pattern type entry whose byte span `[start_byte, end_byte)` encloses `byte_offset`.
    ///
    /// # Arguments
    /// * `byte_offset` - 0-based cursor byte offset.
    ///
    /// # Returns
    /// Smallest enclosing [`OcmtTypedSpanEntry`], if any.
    #[must_use]
    pub fn innermost_pat_type_at(&self, byte_offset: u64) -> Option<&OcmtTypedSpanEntry> {
        find_innermost_typed_span(&self.pat_types, byte_offset)
    }

    /// Queries the innermost lexical scope snapshot enclosing `byte_offset`.
    ///
    /// # Arguments
    /// * `byte_offset` - 0-based cursor byte offset.
    ///
    /// # Returns
    /// Smallest enclosing [`OcmtScopeEntry`], if any.
    #[must_use]
    pub fn innermost_scope_at(&self, byte_offset: u64) -> Option<&OcmtScopeEntry> {
        self.scope_snapshots
            .iter()
            .filter(|s| s.start_byte <= byte_offset && byte_offset <= s.end_byte)
            .min_by_key(|s| s.end_byte.saturating_sub(s.start_byte))
    }

    /// Encodes this [`CompiledTypedArtifact`] into deterministic `OLANGCMT\x02` binary bytes
    /// protected by a 32-byte outer SHA-256 integrity digest.
    ///
    /// # Returns
    /// Framed `OLANGCMT\x02` byte vector.
    #[must_use]
    pub fn encode_bytes(&self) -> Vec<u8> {
        let mut w = BinWriter::with_capacity(256);
        w.put_str(&self.unit_name);
        w.put_str(&self.source_path);
        w.put_str(&self.canonical_signature);
        write_typed_span_table(&mut w, &self.expr_types);
        write_typed_span_table(&mut w, &self.pat_types);

        w.put_len(self.symbols.len());
        for sym in &self.symbols {
            w.put_u32(sym.symbol_id);
            w.put_str(&sym.namespace);
            w.put_str(&sym.name);
            w.put_str(&sym.def_file);
            w.put_u32(sym.def_line);
            w.put_u32(sym.def_col);
            w.put_opt_str(sym.scheme_str.as_deref());
            w.put_len(sym.ref_sites.len());
            for rs in &sym.ref_sites {
                w.put_str(&rs.use_file);
                w.put_u32(rs.use_line);
                w.put_u32(rs.use_col);
            }
        }

        w.put_len(self.scope_snapshots.len());
        for sc in &self.scope_snapshots {
            w.put_u64(sc.start_byte);
            w.put_u64(sc.end_byte);
            w.put_len(sc.values.len());
            for (k, v) in &sc.values {
                w.put_str(k);
                w.put_str(v);
            }
            w.put_len(sc.modules.len());
            for m in &sc.modules {
                w.put_str(m);
            }
        }

        w.put_len(self.docstrings.len());
        for doc in &self.docstrings {
            w.put_u64(doc.start_byte);
            w.put_u64(doc.end_byte);
            w.put_opt_str(doc.item_name.as_deref());
            w.put_str(&doc.body);
        }

        frame_envelope(OCMT_V2_MAGIC, &w.into_bytes())
    }

    /// Decodes and SHA-256-verifies an `OLANGCMT\x02` binary buffer into a [`CompiledTypedArtifact`].
    ///
    /// # Arguments
    /// * `path` - `.cmt` / `.ocmt` artifact path for diagnostics.
    /// * `bytes` - Raw `.cmt` / `.ocmt` byte slice.
    ///
    /// # Returns
    /// Verified [`CompiledTypedArtifact`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on bad magic, truncation, SHA-256 mismatch, or trailing bytes.
    pub fn decode_bytes(path: &Path, bytes: &[u8]) -> OlangResult<Self> {
        let Some((magic, after_magic)) = bytes.split_at_checked(9) else {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("truncated .ocmt v2 header (< 9 bytes)"),
            });
        };
        if magic != OCMT_V2_MAGIC {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("invalid .ocmt v2 magic header"),
            });
        }
        let payload = verify_sha256_body(path, after_magic, ".ocmt")?;
        let mut r = BinReader::new(path, payload);
        let unit_name = r.read_str("ocmt.unit_name")?;
        let source_path = r.read_str("ocmt.source_path")?;
        let canonical_signature = r.read_str("ocmt.canonical_signature")?;
        let expr_types = read_typed_span_table(&mut r, "ocmt.expr_types")?;
        let pat_types = read_typed_span_table(&mut r, "ocmt.pat_types")?;
        let symbols = read_ocmt_symbols(&mut r)?;
        let scope_snapshots = read_ocmt_scopes(&mut r)?;
        let docstrings = read_ocmt_docs(&mut r)?;
        r.finish(".ocmt v2 payload")?;
        Ok(Self {
            unit_name,
            source_path,
            canonical_signature,
            expr_types,
            pat_types,
            symbols,
            scope_snapshots,
            docstrings,
        })
    }
}

/// Finds the smallest-span [`OcmtTypedSpanEntry`] enclosing `byte_offset`.
///
/// # Arguments
/// * `entries` - Sorted [`OcmtTypedSpanEntry`] slice.
/// * `byte_offset` - 0-based target byte offset.
///
/// # Returns
/// Optional innermost [`OcmtTypedSpanEntry`].
fn find_innermost_typed_span(
    entries: &[OcmtTypedSpanEntry],
    byte_offset: u64,
) -> Option<&OcmtTypedSpanEntry> {
    entries
        .iter()
        .filter(|e| {
            e.start_byte <= byte_offset
                && byte_offset < e.end_byte.max(e.start_byte.saturating_add(1))
        })
        .min_by_key(|e| e.end_byte.saturating_sub(e.start_byte))
}

/// Writes a slice of [`OcmtTypedSpanEntry`] records into `w`.
///
/// # Arguments
/// * `w` - Destination [`BinWriter`].
/// * `entries` - [`OcmtTypedSpanEntry`] slice.
fn write_typed_span_table(w: &mut BinWriter, entries: &[OcmtTypedSpanEntry]) {
    w.put_len(entries.len());
    for entry in entries {
        w.put_u64(entry.start_byte);
        w.put_u64(entry.end_byte);
        w.put_str(&entry.formatted_ocaml_type);
    }
}

/// Reads a vector of [`OcmtTypedSpanEntry`] records from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
/// * `label` - Diagnostic field label.
///
/// # Returns
/// Decoded [`OcmtTypedSpanEntry`] vector.
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on malformed wire bytes.
fn read_typed_span_table(
    r: &mut BinReader<'_>,
    label: &'static str,
) -> OlangResult<Vec<OcmtTypedSpanEntry>> {
    let count = r.read_count(label)?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(OcmtTypedSpanEntry {
            start_byte: r.read_u64("span.start")?,
            end_byte: r.read_u64("span.end")?,
            formatted_ocaml_type: r.read_str("span.ty")?,
        });
    }
    Ok(out)
}

/// Reads the `symbols` table of [`CompiledTypedArtifact`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
///
/// # Returns
/// Decoded [`OcmtSymbolOccurrence`] vector.
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on malformed wire bytes.
fn read_ocmt_symbols(r: &mut BinReader<'_>) -> OlangResult<Vec<OcmtSymbolOccurrence>> {
    let count = r.read_count("ocmt.symbols")?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let symbol_id = r.read_u32("sym.id")?;
        let namespace = r.read_str("sym.ns")?;
        let name = r.read_str("sym.name")?;
        let def_file = r.read_str("sym.def_file")?;
        let def_line = r.read_u32("sym.def_line")?;
        let def_col = r.read_u32("sym.def_col")?;
        let scheme_str = r.read_opt_str("sym.scheme")?;
        let ref_n = r.read_count("sym.refs")?;
        let mut ref_sites = Vec::with_capacity(ref_n);
        for _ in 0..ref_n {
            ref_sites.push(OcmtRefSite {
                use_file: r.read_str("ref.file")?,
                use_line: r.read_u32("ref.line")?,
                use_col: r.read_u32("ref.col")?,
            });
        }
        out.push(OcmtSymbolOccurrence {
            symbol_id,
            namespace,
            name,
            def_file,
            def_line,
            def_col,
            scheme_str,
            ref_sites,
        });
    }
    Ok(out)
}

/// Reads the `scope_snapshots` table of [`CompiledTypedArtifact`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
///
/// # Returns
/// Decoded [`OcmtScopeEntry`] vector.
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on malformed wire bytes.
fn read_ocmt_scopes(r: &mut BinReader<'_>) -> OlangResult<Vec<OcmtScopeEntry>> {
    let count = r.read_count("ocmt.scopes")?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let start_byte = r.read_u64("scope.start")?;
        let end_byte = r.read_u64("scope.end")?;
        let val_n = r.read_count("scope.values")?;
        let mut values = Vec::with_capacity(val_n);
        for _ in 0..val_n {
            values.push((r.read_str("scope.vk")?, r.read_str("scope.vt")?));
        }
        let mod_n = r.read_count("scope.modules")?;
        let mut modules = Vec::with_capacity(mod_n);
        for _ in 0..mod_n {
            modules.push(r.read_str("scope.mod")?);
        }
        out.push(OcmtScopeEntry {
            start_byte,
            end_byte,
            values,
            modules,
        });
    }
    Ok(out)
}

/// Reads the `docstrings` table of [`CompiledTypedArtifact`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
///
/// # Returns
/// Decoded [`OcmtDocEntry`] vector.
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on malformed wire bytes.
fn read_ocmt_docs(r: &mut BinReader<'_>) -> OlangResult<Vec<OcmtDocEntry>> {
    let count = r.read_count("ocmt.docs")?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(OcmtDocEntry {
            start_byte: r.read_u64("doc.start")?,
            end_byte: r.read_u64("doc.end")?,
            item_name: r.read_opt_str("doc.item")?,
            body: r.read_str("doc.body")?,
        });
    }
    Ok(out)
}

/// Extracts structured [`OcmtSymbolOccurrence`] (`DEF` + `REF`) entries from `typed`.
///
/// # Arguments
/// * `typed` - Elaborated [`crate::TypedModule`].
/// * `default_file` - Logical source file path string.
///
/// # Returns
/// Ordered [`OcmtSymbolOccurrence`] vector.
fn extract_symbol_occurrences(
    typed: &crate::TypedModule,
    default_file: &str,
) -> Vec<OcmtSymbolOccurrence> {
    let mut refs_by_def: BTreeMap<SymbolId, Vec<OcmtRefSite>> = BTreeMap::new();
    for sym_ref in typed.symbols.refs() {
        refs_by_def
            .entry(sym_ref.def_id)
            .or_default()
            .push(OcmtRefSite {
                use_file: default_file.to_owned(),
                use_line: u32::try_from(sym_ref.use_loc.line.get()).unwrap_or(u32::MAX),
                use_col: u32::try_from(sym_ref.use_loc.column.get()).unwrap_or(u32::MAX),
            });
    }

    let mut occurrences: Vec<OcmtSymbolOccurrence> = Vec::new();
    for def in typed.symbols.defs() {
        let Some(loc) = &def.loc else {
            continue;
        };
        let def_line = u32::try_from(loc.line.get()).unwrap_or(u32::MAX);
        let def_col = u32::try_from(loc.column.get()).unwrap_or(u32::MAX);
        let ns = def.namespace.as_str().to_owned();
        let scheme_str = def
            .scheme
            .as_ref()
            .map(|sch| typed.arena.format_scheme(sch));
        let known_sym_id = if def.namespace == Namespace::Value {
            typed
                .sig_body
                .values
                .get(&def.name)
                .and_then(|v| v.symbol_id)
                .map(SymbolId::raw)
        } else {
            None
        };
        let idx = occurrences.len();
        let symbol_id = known_sym_id.unwrap_or_else(|| u32::try_from(idx).unwrap_or(u32::MAX));
        let ref_sites = refs_by_def.remove(&def.id).unwrap_or_default();
        occurrences.push(OcmtSymbolOccurrence {
            symbol_id,
            namespace: ns,
            name: def.name.clone(),
            def_file: default_file.to_owned(),
            def_line,
            def_col,
            scheme_str,
            ref_sites,
        });
    }
    occurrences
}

/// Extracts deduplicated [`OcmtDocEntry`] records from `typed.docstrings` and `typed.sig_body.item_docs`.
///
/// # Arguments
/// * `typed` - Elaborated [`crate::TypedModule`].
///
/// # Returns
/// Ordered [`OcmtDocEntry`] vector.
fn extract_ocmt_doc_entries(typed: &crate::TypedModule) -> Vec<OcmtDocEntry> {
    let mut out: Vec<OcmtDocEntry> = typed
        .docstrings
        .iter()
        .map(OcmtDocEntry::from_extracted)
        .collect();
    let mut seen_items: BTreeSet<(Option<String>, String)> = out
        .iter()
        .map(|d| (d.item_name.clone(), d.body.clone()))
        .collect();
    for ((ns, name), doc_body) in &typed.sig_body.item_docs {
        let item_opt = if name.is_empty() {
            None
        } else {
            Some(name.clone())
        };
        if !seen_items.insert((item_opt.clone(), doc_body.clone())) {
            continue;
        }
        let (sb, eb) =
            typed
                .sig_body
                .item_spans
                .get(&(*ns, name.clone()))
                .map_or((0_u64, 0_u64), |sp| {
                    (
                        u64::try_from(sp.start().get()).unwrap_or(u64::MAX),
                        u64::try_from(sp.end().get()).unwrap_or(u64::MAX),
                    )
                });
        out.push(OcmtDocEntry {
            start_byte: sb,
            end_byte: eb,
            item_name: item_opt,
            body: doc_body.clone(),
        });
    }
    out
}
