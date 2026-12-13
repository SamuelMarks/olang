// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Deterministic `.ocmi` compiled module interface codec, `-I <dir>` loader, and canonical unparser.
//!
//! Serializes and deserializes compiled OCaml 5.5.2 module signatures (`OLANGCMI\x01` binary
//! envelope with SHA-256 payload integrity digest), loads separate-compilation `.ocmi` units from
//! `-I <dir>` search paths, and renders canonical OCaml signature text for `olang-fc1 -emit-cmi`.

use std::fmt::Write as _;
use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;
use olang_syntax::{
    ast::{InjectivityFlag, MutableFlag, PrivateFlag, Variance},
    parser::parse_interface_with_source_map,
};
use olang_types::compiler::UpperIdent;
use sha2::{Digest, Sha256};

use crate::{
    checker::TypeChecker,
    modules::check_sig_items,
    resolve::{LexicalEnv, SymbolTable},
    types::{
        CtorPayload, ModuleSigBody, SemFunctorParam, SemSig, SemTypeKind, SigId, SigOrderedItem,
        TypeArena, UnboxedFlag,
    },
};

/// 9-byte binary header magic identifying a clean-room `olang` `.ocmi` v1 interface file.
pub const OCMI_MAGIC: &[u8; 9] = b"OLANGCMI\x01";

/// Serialized canonical `.ocmi` module interface descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledInterface {
    /// Capitalized OCaml compilation unit module name (`"Counter"`, `"Foo"`).
    pub module_name: String,
    /// Canonical multi-line OCaml 5.5.2 signature text (valid `.mli` syntax).
    pub canonical_signature: String,
}

/// Imported interface assumption entry `(module_name, sha256_digest)` recorded in `.ocmi` artifacts.
pub type CmiAssumptionEntry = (String, [u8; 32]);

impl CompiledInterface {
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

    /// Encodes this [`CompiledInterface`] into deterministic `.ocmi` binary bytes (without trailing assumptions).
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
    /// When `assumptions` is empty, emits the exact v1 payload layout; when non-empty, appends the
    /// deterministic assumption table `[count u32_le | (name_len u32_le | name_utf8 | sha256 [32B])*]`.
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
        let mod_len = u32::try_from(mod_bytes.len()).unwrap_or(u32::MAX);
        let sig_len = u32::try_from(sig_bytes.len()).unwrap_or(u32::MAX);

        let mut payload = Vec::with_capacity(
            8_usize
                .saturating_add(mod_bytes.len())
                .saturating_add(sig_bytes.len()),
        );
        payload.extend_from_slice(&mod_len.to_le_bytes());
        payload.extend_from_slice(mod_bytes);
        payload.extend_from_slice(&sig_len.to_le_bytes());
        payload.extend_from_slice(sig_bytes);

        if !assumptions.is_empty() {
            let count = u32::try_from(assumptions.len()).unwrap_or(u32::MAX);
            payload.extend_from_slice(&count.to_le_bytes());
            for (dep_name, dep_digest) in assumptions {
                let dbytes = dep_name.as_bytes();
                let dlen = u32::try_from(dbytes.len()).unwrap_or(u32::MAX);
                payload.extend_from_slice(&dlen.to_le_bytes());
                payload.extend_from_slice(dbytes);
                payload.extend_from_slice(dep_digest);
            }
        }

        let digest = Sha256::digest(&payload);
        let mut out = Vec::with_capacity(
            OCMI_MAGIC
                .len()
                .saturating_add(32)
                .saturating_add(payload.len()),
        );
        out.extend_from_slice(OCMI_MAGIC);
        out.extend_from_slice(&digest);
        out.extend_from_slice(&payload);
        out
    }

    /// Decodes and SHA-256-verifies `.ocmi` binary bytes back into a [`CompiledInterface`].
    ///
    /// # Arguments
    /// * `path` - `.ocmi` artifact path for error reporting.
    /// * `bytes` - Raw `.ocmi` byte slice.
    ///
    /// # Returns
    /// Verified [`CompiledInterface`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on bad magic, truncated headers, SHA-256 mismatch, or invalid UTF-8.
    pub fn decode_bytes(path: &Path, bytes: &[u8]) -> OlangResult<Self> {
        Self::decode_bytes_with_assumptions(path, bytes).map(|(cmi, _)| cmi)
    }

    /// Decodes and SHA-256-verifies `.ocmi` binary bytes, returning both [`CompiledInterface`] and any embedded assumptions.
    ///
    /// # Arguments
    /// * `path` - `.ocmi` artifact path for error reporting.
    /// * `bytes` - Raw `.ocmi` byte slice.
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
        let Some(magic) = bytes.get(..9) else {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("truncated .ocmi header (< 9 bytes)"),
            });
        };
        if magic != OCMI_MAGIC {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("invalid .ocmi magic header"),
            });
        }
        let Some(expected_sha) = bytes.get(9..41) else {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("truncated .ocmi SHA-256 digest"),
            });
        };
        let payload = bytes.get(41..).unwrap_or(&[]);
        let actual_sha = Sha256::digest(payload);
        if actual_sha.as_slice() != expected_sha {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from(".ocmi SHA-256 integrity checksum mismatch"),
            });
        }

        let mod_len = read_u32_le(path, payload, 0)?;
        let mod_end = 4_usize.saturating_add(mod_len);
        let Some(mod_slice) = payload.get(4..mod_end) else {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("truncated .ocmi module name"),
            });
        };
        let sig_len = read_u32_le(path, payload, mod_end)?;
        let sig_start = mod_end.saturating_add(4);
        let sig_end = sig_start.saturating_add(sig_len);
        let Some(sig_slice) = payload.get(sig_start..sig_end) else {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("truncated .ocmi signature body"),
            });
        };

        let module_name = std::str::from_utf8(mod_slice)
            .map_err(|_| OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("invalid UTF-8 in .ocmi module name"),
            })?
            .to_owned();
        let canonical_signature = std::str::from_utf8(sig_slice)
            .map_err(|_| OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("invalid UTF-8 in .ocmi signature"),
            })?
            .to_owned();

        let assumptions = decode_assumption_trailer(path, payload, sig_end)?;
        Ok((
            Self {
                module_name,
                canonical_signature,
            },
            assumptions,
        ))
    }
}

/// Decodes the optional trailing SHA-256 assumption table starting at `offset` inside `payload`.
///
/// # Arguments
/// * `path` - `.ocmi` artifact path for diagnostics.
/// * `payload` - Inner `.ocmi` payload slice.
/// * `offset` - Byte offset immediately after `canonical_signature`.
///
/// # Returns
/// Decoded `(module_name, sha256_digest)` pairs.
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on truncated or malformed assumption entries.
fn decode_assumption_trailer(
    path: &Path,
    payload: &[u8],
    offset: usize,
) -> OlangResult<Vec<(String, [u8; 32])>> {
    if offset >= payload.len() {
        return Ok(Vec::new());
    }
    let count = read_u32_le(path, payload, offset)?;
    let mut cur = offset.saturating_add(4);
    let mut out = Vec::with_capacity(count.min(256));
    for _ in 0..count {
        let name_len = read_u32_le(path, payload, cur)?;
        let name_start = cur.saturating_add(4);
        let name_end = name_start.saturating_add(name_len);
        let digest_end = name_end.saturating_add(32);
        let Some(entry_bytes) = payload.get(name_start..digest_end) else {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("truncated .ocmi assumption table entry"),
            });
        };
        let name_bytes = entry_bytes.get(..name_len).unwrap_or(&[]);
        let digest_bytes = entry_bytes.get(name_len..).unwrap_or(&[]);
        let dep_name = std::str::from_utf8(name_bytes)
            .map_err(|_| OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("invalid UTF-8 in .ocmi assumption module name"),
            })?
            .to_owned();
        let mut arr = [0_u8; 32];
        arr.copy_from_slice(digest_bytes);
        out.push((dep_name, arr));
        cur = digest_end;
    }
    if cur != payload.len() {
        return Err(OlangError::CmiSerialization {
            path: path.to_path_buf(),
            reason: String::from("unexpected trailing bytes in .ocmi assumption trailer"),
        });
    }
    Ok(out)
}

/// Reads a little-endian `u32` length at `offset` inside `buf`.
///
/// # Arguments
/// * `path` - `.ocmi` path for diagnostics.
/// * `buf` - Payload slice.
/// * `offset` - Byte offset.
///
/// # Returns
/// Decoded `usize` length.
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] if fewer than 4 bytes remain.
fn read_u32_le(path: &Path, buf: &[u8], offset: usize) -> OlangResult<usize> {
    let Some(s) = buf.get(offset..offset.saturating_add(4)) else {
        return Err(OlangError::CmiSerialization {
            path: path.to_path_buf(),
            reason: String::from("truncated .ocmi u32 length field"),
        });
    };
    let arr: [u8; 4] = [
        s.first().copied().unwrap_or(0),
        s.get(1).copied().unwrap_or(0),
        s.get(2).copied().unwrap_or(0),
        s.get(3).copied().unwrap_or(0),
    ];
    let val = u32::from_le_bytes(arr);
    Ok(usize::try_from(val).unwrap_or(usize::MAX))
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
    for item in &body.ordered_items {
        match item {
            SigOrderedItem::Type(name, stamp) => {
                format_type_decl_sig(arena, name, *stamp, &mut out);
            }
            SigOrderedItem::Value(name) => {
                if let Some(v) = body.values.get(name) {
                    let display_key = format_sig_val_name(name);
                    let _ = writeln!(
                        out,
                        "val {display_key} : {}",
                        arena.format_scheme(&v.scheme)
                    );
                }
            }
            SigOrderedItem::Exception(name) => {
                if let Some(c) = body.ctors.get(name) {
                    format_exception_sig(arena, name, c, &mut out);
                }
            }
            SigOrderedItem::Module(mname) => {
                if let Some(m) = body.modules.get(mname) {
                    let raw_sig = format_sem_sig_inline(arena, m.sig_id);
                    let sig_s = strip_unqualified_self_mod_prefix(&raw_sig, mname);
                    let _ = writeln!(out, "module {mname} : {sig_s}");
                }
            }
            SigOrderedItem::ModuleType(mtname, sid_opt) => {
                if let Some(sid) = sid_opt {
                    let sig_s = format_sem_sig_inline(arena, *sid);
                    let _ = writeln!(out, "module type {mtname} = {sig_s}");
                } else {
                    let _ = writeln!(out, "module type {mtname}");
                }
            }
            SigOrderedItem::Class(cname) => {
                if let Some(c) = body.classes.get(cname) {
                    let tp = format_class_params_prefix(&c.type_params);
                    let virt = if c.virtual_flag == olang_syntax::ast::VirtualFlag::Virtual {
                        "virtual "
                    } else {
                        ""
                    };
                    let _ = writeln!(
                        out,
                        "class {virt}{tp}{cname} : {}",
                        format_class_sig_inline(arena, c)
                    );
                }
            }
            SigOrderedItem::ClassType(ctname) => {
                if let Some(ct) = body.class_types.get(ctname) {
                    let tp = format_class_params_prefix(&ct.type_params);
                    let virt = if ct.virtual_flag == olang_syntax::ast::VirtualFlag::Virtual {
                        "virtual "
                    } else {
                        ""
                    };
                    let _ = writeln!(
                        out,
                        "class type {virt}{tp}{ctname} = {}",
                        format_class_sig_inline(arena, ct)
                    );
                }
            }
        }
    }
    out
}

/// Formats an `exception` specification line into `out`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `name` - Exception constructor name.
/// * `c` - [`crate::types::CtorInfo`].
/// * `out` - Destination string buffer.
fn format_exception_sig(
    arena: &TypeArena,
    name: &str,
    c: &crate::types::CtorInfo,
    out: &mut String,
) {
    let mut vars = std::collections::BTreeMap::new();
    match &c.payload {
        CtorPayload::Nullary => {
            let _ = writeln!(out, "exception {name}");
        }
        CtorPayload::Tuple(tys) => {
            let parts: Vec<String> = tys
                .iter()
                .map(|&t| arena.format_type_seeded(t, true, &mut vars))
                .collect();
            let _ = writeln!(out, "exception {name} of {}", parts.join(" * "));
        }
        CtorPayload::InlineRecord(fields) => {
            let f_s = format_record_fields_inline(arena, fields, &mut vars);
            let _ = writeln!(out, "exception {name} of {{ {f_s} }}");
        }
    }
}

/// Formats bracketed `['a, 'b] ` class type parameters when non-empty.
///
/// # Arguments
/// * `type_params` - Formal class [`olang_types::compiler::TypeVarId`]s.
///
/// # Returns
/// Bracketed parameter prefix string with trailing space, or empty string when nullary.
fn format_class_params_prefix(type_params: &[olang_types::compiler::TypeVarId]) -> String {
    if type_params.is_empty() {
        return String::new();
    }
    let seeded = TypeArena::seed_param_var_names(type_params);
    let parts: Vec<String> = type_params
        .iter()
        .filter_map(|v| seeded.get(v).cloned())
        .collect();
    format!("[{}] ", parts.join(", "))
}

/// Formats the `+'a ` or `('a, 'b) ` type parameter prefix of a [`crate::types::TypeDeclInfo`].
///
/// # Arguments
/// * `decl` - [`crate::types::TypeDeclInfo`].
///
/// # Returns
/// Trailing-space parameter prefix string (empty when nullary).
fn format_type_params_prefix(decl: &crate::types::TypeDeclInfo) -> String {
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
        let ps: Vec<String> = decl
            .param_vars
            .iter()
            .enumerate()
            .map(|(i, _)| {
                let v_str = p_marker(i);
                let ch = char::from(b'a'.saturating_add(u8::try_from(i % 26).unwrap_or(0)));
                format!("{v_str}'{ch}")
            })
            .collect();
        format!("({}) ", ps.join(", "))
    }
}

/// Formats a semicolon-separated `{ [mutable] name : ty; ... }` record field list body.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `fields` - [`crate::types::FieldInfo`] slice.
/// * `var_names` - Shared variable alpha-renaming map.
///
/// # Returns
/// Formatted field specification list without surrounding braces.
fn format_record_fields_inline(
    arena: &TypeArena,
    fields: &[crate::types::FieldInfo],
    var_names: &mut std::collections::BTreeMap<olang_types::compiler::TypeVarId, String>,
) -> String {
    fields
        .iter()
        .map(|f| {
            let m = if f.mutability == MutableFlag::Mutable {
                "mutable "
            } else {
                ""
            };
            format!(
                "{m}{} : {}",
                f.name,
                arena.format_type_seeded(f.field_ty, false, var_names)
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// Formats one variant or GADT constructor clause inside `type ... = ...`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `type_name` - Enclosing type name (used for GADT return types).
/// * `c` - [`crate::types::CtorInfo`].
/// * `decl_vars` - Declaration-level seeded variable map for standard ADTs.
///
/// # Returns
/// Canonical constructor declaration clause.
fn format_variant_ctor_sig(
    arena: &TypeArena,
    type_name: &str,
    c: &crate::types::CtorInfo,
    decl_vars: &mut std::collections::BTreeMap<olang_types::compiler::TypeVarId, String>,
) -> String {
    if c.gadt_flag == crate::types::GadtFlag::GeneralizedGadt {
        let mut gvars = std::collections::BTreeMap::new();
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

/// Formats a single `type` specification line into `out`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `name` - Unqualified type name.
/// * `stamp` - Type [`olang_types::compiler::StampId`].
/// * `out` - Destination string buffer.
fn format_type_decl_sig(
    arena: &TypeArena,
    name: &str,
    stamp: olang_types::compiler::StampId,
    out: &mut String,
) {
    let Some(decl) = arena.get_type_decl(stamp) else {
        let _ = writeln!(out, "type {name}");
        return;
    };
    let params_prefix = format_type_params_prefix(decl);
    let mut decl_vars = TypeArena::seed_param_var_names(&decl.param_vars);
    let priv_kw = if decl.private_flag == PrivateFlag::Private {
        "private "
    } else {
        ""
    };
    let unboxed_suffix = if decl.unboxed == UnboxedFlag::Unboxed {
        " [@@unboxed]"
    } else {
        ""
    };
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
                    "type {params_prefix}{name} = {priv_kw}{}{unboxed_suffix}",
                    arena.format_type_seeded(m, false, &mut decl_vars)
                );
            } else {
                let _ = writeln!(out, "type {params_prefix}{name}");
            }
        }
        SemTypeKind::Alias(t) => {
            let _ = writeln!(
                out,
                "type {params_prefix}{name} = {priv_kw}{}{unboxed_suffix}",
                arena.format_type_seeded(*t, false, &mut decl_vars)
            );
        }
        SemTypeKind::Open => {
            let _ = writeln!(out, "type {params_prefix}{name} = {manifest_eq}..");
        }
        SemTypeKind::External(ext_tag) => {
            let _ = writeln!(
                out,
                "type {params_prefix}{name} = external {:?}",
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
                "type {params_prefix}{name} = {manifest_eq}{priv_kw}{}{unboxed_suffix}",
                parts.join(" | ")
            );
        }
        SemTypeKind::Record(fields) => {
            let f_s = format_record_fields_inline(arena, fields, &mut decl_vars);
            let _ = writeln!(
                out,
                "type {params_prefix}{name} = {manifest_eq}{priv_kw}{{ {f_s} }}{unboxed_suffix}"
            );
        }
    }
}

/// Formats a [`crate::types::ClassInfo`] as valid OCaml `.mli` class-type syntax (`t1 -> object ... end`).
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `info` - [`crate::types::ClassInfo`].
///
/// # Returns
/// Canonical class signature string.
fn format_class_sig_inline(arena: &TypeArena, info: &crate::types::ClassInfo) -> String {
    let mut cls_vars = TypeArena::seed_param_var_names(&info.type_params);
    let mut prefix = String::new();
    let mut cur = info.constructor_ty;
    while let Ok(root) = arena.repr(cur)
        && let Ok(crate::types::Ty::Arrow {
            label,
            domain,
            codomain,
        }) = arena.get(root).cloned()
    {
        let dom_s = arena.format_type_seeded(domain, true, &mut cls_vars);
        match label {
            olang_syntax::ast::ParamLabel::Nolabel => {
                let _ = write!(prefix, "{dom_s} -> ");
            }
            olang_syntax::ast::ParamLabel::Labeled(l) => {
                let _ = write!(prefix, "{}:{dom_s} -> ", l.as_str());
            }
            olang_syntax::ast::ParamLabel::Optional(l) => {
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
        members.push(format!(
            "val {mut_kw}{vname} : {}",
            arena.format_type_seeded(*vty, false, &mut cls_vars)
        ));
    }
    for (mname, mty) in &info.public_methods {
        members.push(format!(
            "method {mname} : {}",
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

/// Strips standalone `<mname>.` prefixes not preceded by `.` or an identifier character so
/// types declared inside `module M : sig ... end` unparse as `t` rather than unbound `M.t`
/// while preserving outer paths such as `Atomic.Loc.t`.
///
/// # Arguments
/// * `sig_text` - Inline `sig ... end` text.
/// * `mname` - Enclosing submodule name.
///
/// # Returns
/// Canonical signature text with unqualified `<mname>.` prefixes removed.
fn strip_unqualified_self_mod_prefix(sig_text: &str, mname: &str) -> String {
    let needle = format!("{mname}.");
    let bytes = sig_text.as_bytes();
    let mut out = String::with_capacity(sig_text.len());
    let mut cursor = 0;
    while let Some(rel) = sig_text.get(cursor..).and_then(|s| s.find(&needle)) {
        let pos = cursor.saturating_add(rel);
        let preceded_by_path = pos
            .checked_sub(1)
            .and_then(|prev| bytes.get(prev))
            .is_some_and(|&b| {
                b == b'.' || olang_types::compiler::is_ocaml_ident_continue(char::from(b))
            });
        out.push_str(sig_text.get(cursor..pos).unwrap_or_default());
        if preceded_by_path {
            out.push_str(&needle);
        }
        cursor = pos.saturating_add(needle.len());
    }
    out.push_str(sig_text.get(cursor..).unwrap_or_default());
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

/// Returns combined variance + injectivity prefix (`"+!"`, `"-!"`, `"!"`, `"+"`, `"-"`, or `""`).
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
        (Variance::Invariant, InjectivityFlag::Injective) => "!",
        (Variance::Covariant, InjectivityFlag::Injective) => "+!",
        (Variance::Contravariant, InjectivityFlag::Injective) => "-!",
    }
}

/// Returns the topological build rank for standard-library `.ocmi` stems so single-pass
/// interface registration resolves upstream modules (`stdlib`, `uchar`, `sys`, `seq`, etc.) first.
///
/// # Arguments
/// * `path` - Candidate `.ocmi` path.
///
/// # Returns
/// Monotonic topological rank (`0` for `stdlib.ocmi`, `1..` for ordered stdlib stems, `usize::MAX` for user units).
fn ocmi_topological_rank(path: &Path) -> usize {
    const ORDER: [&str; 65] = [
        "stdlib",
        "camlinternalformatbasics",
        "camlinternalatomic",
        "sys",
        "obj",
        "repr",
        "uchar",
        "bool",
        "unit",
        "char",
        "int",
        "option",
        "result",
        "either",
        "pair",
        "fun",
        "seq",
        "list",
        "listlabels",
        "bytes",
        "byteslabels",
        "string",
        "stringlabels",
        "float",
        "int32",
        "int64",
        "nativeint",
        "array",
        "arraylabels",
        "iarray",
        "dynarray",
        "buffer",
        "camlinternallazy",
        "lazy",
        "effect",
        "atomic",
        "mutex",
        "condition",
        "semaphore",
        "domain",
        "gc",
        "weak",
        "ephemeron",
        "hashtbl",
        "map",
        "set",
        "queue",
        "stack",
        "pqueue",
        "digest",
        "random",
        "camlinternalmod",
        "camlinternaloo",
        "oo",
        "callback",
        "marshal",
        "printexc",
        "in_channel",
        "out_channel",
        "camlinternalformat",
        "printf",
        "format",
        "scanf",
        "filename",
        "arg",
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

/// Scans `include_dirs` (`-I <dir>`) for `*.ocmi` files, decoding and registering each module in `env`!
///
/// # Arguments
/// * `include_dirs` - Ordered `-I <dir>` search directories.
/// * `fs` - [`FsPort`] implementation.
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
///
/// # Returns
/// Number of `.ocmi` interfaces loaded into `env`.
///
/// # Errors
/// Returns [`OlangError`] if any `.ocmi` file is corrupted or contains an invalid signature.
pub fn load_include_ocmi_dirs(
    include_dirs: &[std::path::PathBuf],
    fs: &dyn FsPort,
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
) -> OlangResult<usize> {
    let mut loaded: usize = 0;
    for dir in include_dirs {
        if !fs.exists(dir) {
            continue;
        }
        let mut files = fs.list_files_recursive(dir)?;
        files.sort_by(|a, b| {
            ocmi_topological_rank(a)
                .cmp(&ocmi_topological_rank(b))
                .then_with(|| a.cmp(b))
        });
        let mut pending = Vec::new();
        for fpath in files {
            if fpath.extension().and_then(|e| e.to_str()) != Some("ocmi") {
                continue;
            }
            let raw = fs.read_bytes(&fpath)?;
            let (cmi, assumptions) =
                CompiledInterface::decode_bytes_with_assumptions(&fpath, &raw)?;
            arena.register_available_cmi(
                &cmi.module_name,
                cmi.interface_digest(),
                fpath.clone(),
                assumptions,
            );
            let parsed = parse_interface_with_source_map(&fpath, &cmi.canonical_signature)?;
            pending.push((cmi, parsed));
        }
        while !pending.is_empty() {
            let mut deferred = Vec::new();
            let mut progressed = false;
            let mut first_err: Option<OlangError> = None;
            for (cmi, parsed) in pending {
                match register_parsed_cmi(&cmi.module_name, &parsed.0, &parsed.1, arena, env) {
                    Ok(()) => {
                        loaded = loaded.saturating_add(1);
                        progressed = true;
                    }
                    Err(err) => {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                        deferred.push((cmi, parsed));
                    }
                }
            }
            if let Some(err) = first_err
                && !progressed
            {
                return Err(err);
            }
            pending = deferred;
        }
    }
    Ok(loaded)
}

/// Parses and registers a decoded [`CompiledInterface`] into `arena` and `env`.
///
/// # Arguments
/// * `cmi_path` - Path of the `.ocmi` file.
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
    register_parsed_cmi(&cmi.module_name, &iface_unit, &smap, arena, env)
}

/// Lazily locates, assumption-verifies, and loads `<module_name>.ocmi` on demand from `include_dirs`.
///
/// Recursively resolves transitive `.ocmi` module dependencies before elaborating `module_name`.
///
/// # Arguments
/// * `module_name` - Capitalized OCaml module name (`"Foo"`, `"Counter"`).
/// * `include_dirs` - Ordered `-I <dir>` search directories.
/// * `fs` - [`FsPort`] implementation.
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
///
/// # Returns
/// `Ok(Some(sig_id))` if found or already loaded, or `Ok(None)` if no matching `.ocmi` exists.
///
/// # Errors
/// Returns [`OlangError::InconsistentAssumptions`] on SHA-256 digest mismatch or [`OlangError`] on corrupt `.ocmi`.
pub fn load_ocmi_module_on_demand(
    module_name: &str,
    include_dirs: &[std::path::PathBuf],
    fs: &dyn FsPort,
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
) -> OlangResult<Option<SigId>> {
    let mut visiting = std::collections::BTreeSet::new();
    load_ocmi_on_demand_inner(module_name, include_dirs, fs, arena, env, &mut visiting)
}

/// Recursive cycle-guarded worker for [`load_ocmi_module_on_demand`].
///
/// # Arguments
/// * `module_name` - Capitalized OCaml module name.
/// * `include_dirs` - Ordered `-I <dir>` search directories.
/// * `fs` - [`FsPort`].
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `visiting` - Cycle guard over actively loading module names.
///
/// # Returns
/// Optional loaded [`SigId`].
///
/// # Errors
/// Returns [`OlangError`] on SHA-256 assumption mismatch or `.ocmi` decoding/parsing failure.
fn load_ocmi_on_demand_inner(
    module_name: &str,
    include_dirs: &[std::path::PathBuf],
    fs: &dyn FsPort,
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    visiting: &mut std::collections::BTreeSet<String>,
) -> OlangResult<Option<SigId>> {
    if let Some(&existing) = env.root_module_sigs().get(module_name) {
        return Ok(Some(existing));
    }
    if !visiting.insert(module_name.to_owned()) {
        return Ok(None);
    }
    let mut uncap = String::with_capacity(module_name.len());
    for (idx, ch) in module_name.chars().enumerate() {
        uncap.push(if idx == 0 {
            ch.to_ascii_lowercase()
        } else {
            ch
        });
    }
    let uncap_file = format!("{uncap}.ocmi");
    let lower_file = format!("{}.ocmi", module_name.to_ascii_lowercase());
    let exact_file = format!("{module_name}.ocmi");
    let candidates = [&uncap_file, &lower_file, &exact_file];
    let found_path = include_dirs
        .iter()
        .flat_map(|dir| candidates.into_iter().map(move |name| dir.join(name)))
        .find(|cand| fs.exists(cand));
    let Some(cmi_path) = found_path else {
        visiting.remove(module_name);
        return Ok(None);
    };
    let raw = fs.read_bytes(&cmi_path)?;
    let (cmi, assumptions) = CompiledInterface::decode_bytes_with_assumptions(&cmi_path, &raw)?;
    arena.record_cmi_assumption(
        &cmi.module_name,
        &cmi.module_name,
        cmi.interface_digest(),
        &cmi_path,
    )?;
    for (dep_mod, dep_digest) in &assumptions {
        let _ = load_ocmi_on_demand_inner(dep_mod, include_dirs, fs, arena, env, visiting)?;
        arena.record_cmi_assumption(&cmi.module_name, dep_mod, *dep_digest, &cmi_path)?;
    }
    let (iface_unit, smap) = parse_interface_with_source_map(&cmi_path, &cmi.canonical_signature)?;
    while let Err(err) = register_parsed_cmi(&cmi.module_name, &iface_unit, &smap, arena, env) {
        if let OlangError::NameResolution {
            namespace: "module",
            ref symbol,
            ..
        } = err
            && load_ocmi_on_demand_inner(symbol, include_dirs, fs, arena, env, visiting)?.is_some()
        {
            continue;
        }
        visiting.remove(module_name);
        return Err(err);
    }
    visiting.remove(module_name);
    Ok(env.root_module_sigs().get(&cmi.module_name).copied())
}

/// Elaborates a pre-parsed interface AST and registers `module_name` into `arena` and `env`.
///
/// # Arguments
/// * `module_name` - Capitalized module name (`"List"`, `"Effect"`, etc.).
/// * `iface_unit` - Pre-parsed [`olang_syntax::ast::InterfaceUnit`].
/// * `smap` - Companion [`olang_syntax::source_map::SourceMap`].
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
///
/// # Errors
/// Returns [`OlangError`] if signature elaboration fails (e.g. forward module dependency).
fn register_parsed_cmi(
    module_name: &str,
    iface_unit: &olang_syntax::ast::InterfaceUnit,
    smap: &olang_syntax::source_map::SourceMap,
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
) -> OlangResult<()> {
    let mut scratch_syms = SymbolTable::new();
    let mut local_env = env.clone();
    let body = {
        let mut tc = TypeChecker::new(
            &iface_unit.arena,
            smap,
            arena,
            &mut local_env,
            &mut scratch_syms,
        );
        check_sig_items(&mut tc, &iface_unit.items)?
    };
    let sig_id = arena.alloc_sig(SemSig::Structure(Box::new(body)));
    let mstamp = arena.fresh_stamp();
    env.insert_module(module_name, mstamp, sig_id, None);
    Ok(())
}
