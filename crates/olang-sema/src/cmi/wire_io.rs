// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Bounds-checked binary reader/writer, SHA-256 envelope framing, and CompiledInterface codecs.

use super::canonical_text::{format_sem_sig_inline, format_sig_body_canonical};
use super::decode_bin::{
    read_binary_obj_row, read_binary_poly_row, read_binary_sig_body, read_binary_stamp_entry,
    read_binary_ty, write_binary_obj_row, write_binary_poly_row, write_binary_sig_body,
    write_binary_ty,
};
use super::wire_schema::{
    BinaryFunctorParam, BinarySemSig, BinarySemSigGraph, BinarySkolemEntry, BinaryStampEntry,
    BinaryTypeVarState, SubgraphCollector, write_binary_stamp_entry,
};
use super::{CmiAssumptionEntry, OCMI_MAGIC, OCMI_V2_MAGIC};
use crate::types::SemSig;
use crate::types::SigId;
use crate::types::SkolemOrigin;
use crate::types::TypeArena;
use crate::types::WeakFlag;
use olang_error::OlangError;
use olang_error::OlangResult;
use sha2::Digest;
use sha2::Sha256;
use std::collections::BTreeMap;
use std::path::Path;

/// Checked little-endian binary writer for `.ocmi` v2 and `.ocmt` v2 payloads.
pub(super) struct BinWriter {
    /// Accumulated payload bytes.
    pub(super) buf: Vec<u8>,
}

impl BinWriter {
    /// Creates a new [`BinWriter`] pre-allocated with `capacity` bytes.
    ///
    /// # Arguments
    /// * `capacity` - Initial byte capacity.
    ///
    /// # Returns
    /// Empty [`BinWriter`].
    pub(super) fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity),
        }
    }

    /// Consumes the writer and returns the encoded byte buffer.
    ///
    /// # Returns
    /// Owned payload byte vector.
    pub(super) fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    /// Appends a single `u8` tag or flag byte.
    ///
    /// # Arguments
    /// * `val` - Byte value to write.
    pub(super) fn put_u8(&mut self, val: u8) {
        self.buf.push(val);
    }

    /// Appends a little-endian `u16`.
    ///
    /// # Arguments
    /// * `val` - 16-bit unsigned integer to write.
    pub(super) fn put_u16(&mut self, val: u16) {
        self.buf.extend_from_slice(&val.to_le_bytes());
    }

    /// Appends a little-endian `u32`.
    ///
    /// # Arguments
    /// * `val` - 32-bit unsigned integer to write.
    pub(super) fn put_u32(&mut self, val: u32) {
        self.buf.extend_from_slice(&val.to_le_bytes());
    }

    /// Appends a little-endian `u64`.
    ///
    /// # Arguments
    /// * `val` - 64-bit unsigned integer to write.
    pub(super) fn put_u64(&mut self, val: u64) {
        self.buf.extend_from_slice(&val.to_le_bytes());
    }

    /// Appends a `usize` count or length saturated into a little-endian `u32`.
    ///
    /// # Arguments
    /// * `val` - Length or count value.
    pub(super) fn put_len(&mut self, val: usize) {
        self.put_u32(u32::try_from(val).unwrap_or(u32::MAX));
    }

    /// Appends a length-prefixed UTF-8 string (`u32_le` byte length followed by UTF-8 bytes).
    ///
    /// # Arguments
    /// * `text` - UTF-8 string slice.
    pub(super) fn put_str(&mut self, text: &str) {
        let bytes = text.as_bytes();
        self.put_len(bytes.len());
        self.buf.extend_from_slice(bytes);
    }

    /// Appends an optional UTF-8 string (`0` for `None`, `1` + length-prefixed string for `Some`).
    ///
    /// # Arguments
    /// * `opt` - Optional string slice.
    pub(super) fn put_opt_str(&mut self, opt: Option<&str>) {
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
    pub(super) fn put_opt_u32(&mut self, opt: Option<u32>) {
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
    pub(super) fn put_fixed_32(&mut self, digest: &[u8; 32]) {
        self.buf.extend_from_slice(digest);
    }
}

/// Bounds-checked binary cursor for decoding `.ocmi` v2 and `.ocmt` v2 payloads without panics or indexing.
pub(super) struct BinReader<'a> {
    /// Source artifact path for diagnostic reporting.
    pub(super) path: &'a Path,
    /// Remaining unread payload slice.
    pub(super) rest: &'a [u8],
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
    pub(super) const fn new(path: &'a Path, bytes: &'a [u8]) -> Self {
        Self { path, rest: bytes }
    }

    /// Constructs an [`OlangError::CmiSerialization`] diagnostic for `self.path`.
    ///
    /// # Arguments
    /// * `reason` - Human-readable failure explanation.
    ///
    /// # Returns
    /// Serialization error value.
    pub(super) fn err(&self, reason: impl Into<String>) -> OlangError {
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
    pub(super) fn take_exact(&mut self, len: usize, field: &'static str) -> OlangResult<&'a [u8]> {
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
    pub(super) fn read_u8(&mut self, field: &'static str) -> OlangResult<u8> {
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
    pub(super) fn read_u16(&mut self, field: &'static str) -> OlangResult<u16> {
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
    pub(super) fn read_u32(&mut self, field: &'static str) -> OlangResult<u32> {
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
    pub(super) fn read_u64(&mut self, field: &'static str) -> OlangResult<u64> {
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
    pub(super) fn read_count(&mut self, field: &'static str) -> OlangResult<usize> {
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
    pub(super) fn read_str(&mut self, field: &'static str) -> OlangResult<String> {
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
    pub(super) fn read_opt_str(&mut self, field: &'static str) -> OlangResult<Option<String>> {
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
    pub(super) fn read_opt_u32(&mut self, field: &'static str) -> OlangResult<Option<u32>> {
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
    pub(super) fn read_fixed_32(&mut self, field: &'static str) -> OlangResult<[u8; 32]> {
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
    pub(super) fn finish(self, context: &'static str) -> OlangResult<()> {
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
pub(super) fn frame_envelope(magic: &[u8; 9], payload: &[u8]) -> Vec<u8> {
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
pub(super) fn verify_sha256_body<'a>(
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

impl BinarySemSigGraph {
    /// Extracts the minimal reachable [`BinarySemSigGraph`] from an elaborated [`crate::TypedModule`].
    ///
    /// Uses `typed.external_modules` to preserve exact cross-module nominal [`olang_types::compiler::StampId`] provenance.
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
    pub(super) fn write_into(&self, w: &mut BinWriter) {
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
    pub(super) fn read_from(r: &mut BinReader<'_>) -> OlangResult<Self> {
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
    pub(super) fn read_rows_tys_and_sigs(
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
    pub(super) fn from_arena_sig_owned(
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
pub(super) fn decode_v1_cmi_wasm_only(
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
pub(super) fn decode_v1_payload(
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
