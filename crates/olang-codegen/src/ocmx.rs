// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Deterministic `.ocmx` cross-module native optimization summary codec and roundtrip verifier.
//!
//! Serializes and deserializes clean-room `olang` `.ocmx` v1 optimization artifacts
//! (`OLANGCMX\x01` binary envelope protected by a 256-bit FIPS 180-4 SHA-256 digest),
//! capturing exported function arities, direct uncurried entry symbols, statically allocated
//! constant closures, and small inlineable LLVM IR bodies across separate compilation units.

use std::num::NonZeroU16;
use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;
use olang_types::{
    compiler::{OptimizationLevel, TargetTriple, UpperIdent},
    paths::NonEmptyText,
    provenance::Sha256Digest,
};

/// 9-byte binary header magic identifying a clean-room `olang` `.ocmx` v1 summary file.
pub const OCMX_MAGIC: &[u8; 9] = b"OLANGCMX\x01";

/// NIST FIPS 180-4 SHA-256 initial hash state words (`H0..H7`).
const SHA256_INIT: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

/// NIST FIPS 180-4 SHA-256 round constants (`K0..K63`).
const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// Computes the 256-bit NIST FIPS 180-4 SHA-256 digest of `data`.
///
/// # Arguments
/// * `data` - Arbitrary payload byte slice to hash.
///
/// # Returns
/// Validated [`Sha256Digest`] over `data`.
#[must_use]
pub fn sha256_payload(data: &[u8]) -> Sha256Digest {
    let bit_len = u64::try_from(data.len())
        .unwrap_or(u64::MAX)
        .wrapping_mul(8);
    let rem = data.len().saturating_add(1) % 64;
    let zero_pad = if rem <= 56 {
        56_usize.saturating_sub(rem)
    } else {
        120_usize.saturating_sub(rem)
    };

    let mut padded = Vec::with_capacity(
        data.len()
            .saturating_add(1)
            .saturating_add(zero_pad)
            .saturating_add(8),
    );
    padded.extend_from_slice(data);
    padded.push(0x80_u8);
    padded.resize(padded.len().saturating_add(zero_pad), 0_u8);
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let [
        mut h0,
        mut h1,
        mut h2,
        mut h3,
        mut h4,
        mut h5,
        mut h6,
        mut h7,
    ] = SHA256_INIT;
    let (blocks, _) = padded.as_chunks::<64>();

    for block in blocks {
        let mut schedule = Vec::with_capacity(64);
        let (words16, _) = block.as_chunks::<4>();
        for chunk4 in words16 {
            schedule.push(u32::from_be_bytes(*chunk4));
        }
        for idx in 16_usize..64_usize {
            let w_m15 = schedule.get(idx.wrapping_sub(15)).copied().unwrap_or(0);
            let w_m2 = schedule.get(idx.wrapping_sub(2)).copied().unwrap_or(0);
            let w_m16 = schedule.get(idx.wrapping_sub(16)).copied().unwrap_or(0);
            let w_m7 = schedule.get(idx.wrapping_sub(7)).copied().unwrap_or(0);
            let s0 = w_m15.rotate_right(7) ^ w_m15.rotate_right(18) ^ (w_m15 >> 3);
            let s1 = w_m2.rotate_right(17) ^ w_m2.rotate_right(19) ^ (w_m2 >> 10);
            schedule.push(w_m16.wrapping_add(s0).wrapping_add(w_m7).wrapping_add(s1));
        }

        let (mut st_a, mut st_b, mut st_c, mut st_d, mut st_e, mut st_f, mut st_g, mut st_h) =
            (h0, h1, h2, h3, h4, h5, h6, h7);

        for (&word_i, &round_k) in schedule.iter().zip(&SHA256_K) {
            let sum1 = st_e.rotate_right(6) ^ st_e.rotate_right(11) ^ st_e.rotate_right(25);
            let choose = (st_e & st_f) ^ ((!st_e) & st_g);
            let temp1 = st_h
                .wrapping_add(sum1)
                .wrapping_add(choose)
                .wrapping_add(round_k)
                .wrapping_add(word_i);
            let sum0 = st_a.rotate_right(2) ^ st_a.rotate_right(13) ^ st_a.rotate_right(22);
            let maj = (st_a & st_b) ^ (st_a & st_c) ^ (st_b & st_c);
            let temp2 = sum0.wrapping_add(maj);

            st_h = st_g;
            st_g = st_f;
            st_f = st_e;
            st_e = st_d.wrapping_add(temp1);
            st_d = st_c;
            st_c = st_b;
            st_b = st_a;
            st_a = temp1.wrapping_add(temp2);
        }

        h0 = h0.wrapping_add(st_a);
        h1 = h1.wrapping_add(st_b);
        h2 = h2.wrapping_add(st_c);
        h3 = h3.wrapping_add(st_d);
        h4 = h4.wrapping_add(st_e);
        h5 = h5.wrapping_add(st_f);
        h6 = h6.wrapping_add(st_g);
        h7 = h7.wrapping_add(st_h);
    }

    let mut digest = [0_u8; 32];
    let (slots, _) = digest.as_chunks_mut::<4>();
    for (slot, word) in slots.iter_mut().zip([h0, h1, h2, h3, h4, h5, h6, h7]) {
        *slot = word.to_be_bytes();
    }
    Sha256Digest::from_bytes(digest)
}

/// Validated non-zero OCaml function or closure parameter arity (`>= 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SymbolArity(NonZeroU16);

impl SymbolArity {
    /// Validates that `arity >= 1`.
    ///
    /// # Arguments
    /// * `arity` - Candidate parameter count (`>= 1`).
    ///
    /// # Returns
    /// Validated [`SymbolArity`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `arity == 0`.
    pub fn new(arity: u16) -> OlangResult<Self> {
        NonZeroU16::new(arity)
            .map(Self)
            .ok_or_else(|| OlangError::InvalidDomainValue {
                type_name: "SymbolArity",
                rejected_value: String::from("0"),
                constraint: "OCaml function arity must be >= 1",
            })
    }

    /// Returns the raw non-zero `u16` arity count.
    ///
    /// # Returns
    /// Underlying `u16` parameter count (`>= 1`).
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0.get()
    }
}

/// Cross-module direct-call descriptor for an exported OCaml function symbol.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportedSymbolSummary {
    /// Exported OCaml value or operator identifier (e.g. `"add"`, `"(+)"`).
    pub ocaml_name: NonEmptyText,
    /// Statically known uncurried parameter arity.
    pub arity: SymbolArity,
    /// Native linker symbol for direct uncurried calls (e.g. `"camlCounter__add_2"`).
    pub direct_entry_symbol: NonEmptyText,
}

/// Cross-module static constant closure descriptor avoiding heap closure allocation at call sites.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConstantClosureSummary {
    /// Linker symbol of the statically allocated closure block (`Closure_tag = 247`).
    pub closure_symbol: NonEmptyText,
    /// Code-pointer entry symbol stored in field `0` of `closure_symbol`.
    pub code_pointer_symbol: NonEmptyText,
    /// Arity encoded in the static closure info header word.
    pub arity: SymbolArity,
    /// Tagged immediate environment words captured inside the static closure block.
    pub captured_immediates: Vec<i64>,
}

/// Small inlineable function body exported for cross-module specialization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InlineableFunctionSummary {
    /// Direct-call native symbol of the inlineable function.
    pub direct_entry_symbol: NonEmptyText,
    /// Function parameter arity.
    pub arity: SymbolArity,
    /// Estimated IR instruction count for inliner cost-model thresholding.
    pub instruction_cost: u32,
    /// Canonical textual IR body used for cross-module import.
    pub ir_body: NonEmptyText,
}

/// Complete `.ocmx` cross-module native optimization summary for one OCaml compilation unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OcmxSummary {
    /// Capitalized OCaml compilation unit name (e.g. `"Counter"`).
    pub unit_name: UpperIdent,
    /// Target triple for which the native object and summary were compiled.
    pub target_triple: TargetTriple,
    /// Optimization level used when compiling the unit.
    pub opt_level: OptimizationLevel,
    /// Exported value arity and direct-entry symbol table.
    pub exported_symbols: Vec<ExportedSymbolSummary>,
    /// Statically allocated constant closures exported by the unit.
    pub constant_closures: Vec<ConstantClosureSummary>,
    /// Small inlineable functions eligible for cross-module inlining.
    pub inlineable_functions: Vec<InlineableFunctionSummary>,
}

impl OcmxSummary {
    /// Serializes only the inner `.ocmx` payload bytes (excluding `OCMX_MAGIC` and SHA-256 header).
    ///
    /// # Returns
    /// Deterministic little-endian payload byte vector.
    #[must_use]
    pub fn encode_payload_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        write_len_str(&mut buf, self.unit_name.as_str());
        write_len_str(&mut buf, self.target_triple.as_str());
        buf.push(encode_opt_level_tag(self.opt_level));

        write_u32_le(&mut buf, len_u32(self.exported_symbols.len()));
        for sym in &self.exported_symbols {
            write_len_str(&mut buf, sym.ocaml_name.as_str());
            buf.extend_from_slice(&sym.arity.get().to_le_bytes());
            write_len_str(&mut buf, sym.direct_entry_symbol.as_str());
        }

        write_u32_le(&mut buf, len_u32(self.constant_closures.len()));
        for clos in &self.constant_closures {
            write_len_str(&mut buf, clos.closure_symbol.as_str());
            write_len_str(&mut buf, clos.code_pointer_symbol.as_str());
            buf.extend_from_slice(&clos.arity.get().to_le_bytes());
            write_u32_le(&mut buf, len_u32(clos.captured_immediates.len()));
            for &imm in &clos.captured_immediates {
                buf.extend_from_slice(&imm.to_le_bytes());
            }
        }

        write_u32_le(&mut buf, len_u32(self.inlineable_functions.len()));
        for func in &self.inlineable_functions {
            write_len_str(&mut buf, func.direct_entry_symbol.as_str());
            buf.extend_from_slice(&func.arity.get().to_le_bytes());
            write_u32_le(&mut buf, func.instruction_cost);
            write_len_str(&mut buf, func.ir_body.as_str());
        }

        buf
    }

    /// Wraps `payload` in the `[OCMX_MAGIC (9B) | sha256 (32B) | payload]` binary envelope.
    ///
    /// # Arguments
    /// * `payload` - Raw inner `.ocmx` payload bytes.
    ///
    /// # Returns
    /// Complete `.ocmx` envelope bytes.
    #[must_use]
    pub fn wrap_payload_with_header(payload: &[u8]) -> Vec<u8> {
        let digest = sha256_payload(payload);
        let mut out = Vec::with_capacity(
            OCMX_MAGIC
                .len()
                .saturating_add(32)
                .saturating_add(payload.len()),
        );
        out.extend_from_slice(OCMX_MAGIC);
        out.extend_from_slice(digest.as_bytes());
        out.extend_from_slice(payload);
        out
    }

    /// Encodes this [`OcmxSummary`] into deterministic `.ocmx` v1 binary bytes.
    ///
    /// # Returns
    /// Deterministic `.ocmx` envelope byte vector.
    #[must_use]
    pub fn encode_bytes(&self) -> Vec<u8> {
        let payload = self.encode_payload_bytes();
        Self::wrap_payload_with_header(&payload)
    }

    /// Decodes and SHA-256-verifies `.ocmx` binary bytes back into an [`OcmxSummary`].
    ///
    /// # Arguments
    /// * `path` - `.ocmx` artifact path for error reporting.
    /// * `bytes` - Raw `.ocmx` file byte slice.
    ///
    /// # Returns
    /// Validated [`OcmxSummary`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on bad magic, truncated input, SHA-256 mismatch,
    /// invalid UTF-8, domain validation failure, or trailing unparsed bytes.
    pub fn decode_bytes(path: &Path, bytes: &[u8]) -> OlangResult<Self> {
        let Some(magic) = bytes.get(..9) else {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("truncated .ocmx header (< 9 bytes)"),
            });
        };
        if magic != OCMX_MAGIC {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("invalid .ocmx magic header"),
            });
        }
        let Some(expected_sha) = bytes.get(9..41) else {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("truncated .ocmx SHA-256 digest"),
            });
        };
        let payload = bytes.get(41..).unwrap_or(&[]);
        let actual_sha = sha256_payload(payload);
        if actual_sha.as_bytes().as_slice() != expected_sha {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from(".ocmx SHA-256 integrity checksum mismatch"),
            });
        }

        let mut cursor = OcmxCursor {
            path,
            buf: payload,
            pos: 0,
        };

        let unit_raw = cursor.read_str()?;
        let unit_name = UpperIdent::new(unit_raw).map_err(|err| map_domain_to_cmi(path, &err))?;

        let triple_raw = cursor.read_str()?;
        let target_triple =
            TargetTriple::new(triple_raw).map_err(|err| map_domain_to_cmi(path, &err))?;

        let opt_tag = cursor.read_u8()?;
        let opt_level = decode_opt_level_tag(path, opt_tag)?;

        let sym_count = cursor.read_count()?;
        let mut exported_symbols = Vec::with_capacity(sym_count);
        for _ in 0..sym_count {
            let ocaml_name = cursor.read_non_empty_text()?;
            let arity = cursor.read_arity()?;
            let direct_entry_symbol = cursor.read_non_empty_text()?;
            exported_symbols.push(ExportedSymbolSummary {
                ocaml_name,
                arity,
                direct_entry_symbol,
            });
        }

        let clos_count = cursor.read_count()?;
        let mut constant_closures = Vec::with_capacity(clos_count);
        for _ in 0..clos_count {
            let closure_symbol = cursor.read_non_empty_text()?;
            let code_pointer_symbol = cursor.read_non_empty_text()?;
            let arity = cursor.read_arity()?;
            let imm_count = cursor.read_count()?;
            let mut captured_immediates = Vec::with_capacity(imm_count);
            for _ in 0..imm_count {
                captured_immediates.push(cursor.read_i64_le()?);
            }
            constant_closures.push(ConstantClosureSummary {
                closure_symbol,
                code_pointer_symbol,
                arity,
                captured_immediates,
            });
        }

        let inline_count = cursor.read_count()?;
        let mut inlineable_functions = Vec::with_capacity(inline_count);
        for _ in 0..inline_count {
            let direct_entry_symbol = cursor.read_non_empty_text()?;
            let arity = cursor.read_arity()?;
            let instruction_cost = cursor.read_u32_le()?;
            let ir_body = cursor.read_non_empty_text()?;
            inlineable_functions.push(InlineableFunctionSummary {
                direct_entry_symbol,
                arity,
                instruction_cost,
                ir_body,
            });
        }

        if cursor.pos != payload.len() {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: format!(
                    "trailing {} unparsed bytes in .ocmx payload",
                    payload.len().saturating_sub(cursor.pos)
                ),
            });
        }

        Ok(Self {
            unit_name,
            target_triple,
            opt_level,
            exported_symbols,
            constant_closures,
            inlineable_functions,
        })
    }

    /// Verifies that `decoded` is structurally identical to `self`.
    ///
    /// # Arguments
    /// * `decoded` - Decoded [`OcmxSummary`] candidate to compare against `self`.
    /// * `artifact` - `.ocmx` filename or label for error reporting.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmCodegen`] if `decoded != *self`.
    pub fn verify_roundtrip_equality(&self, decoded: &Self, artifact: &str) -> OlangResult<()> {
        if self == decoded {
            Ok(())
        } else {
            Err(OlangError::LlvmCodegen {
                target_triple: self.target_triple.as_str().to_owned(),
                artifact: artifact.to_owned(),
                reason: String::from(".ocmx roundtrip structural verification mismatch"),
            })
        }
    }

    /// Decodes `encoded_bytes` and verifies lossless structural equality against `self`.
    ///
    /// # Arguments
    /// * `path` - Logical `.ocmx` artifact path for diagnostic reporting.
    /// * `encoded_bytes` - Serialized `.ocmx` envelope bytes to decode and compare.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on wire corruption or [`OlangError::LlvmCodegen`] on mismatch.
    pub fn verify_encoded_roundtrip(&self, path: &Path, encoded_bytes: &[u8]) -> OlangResult<()> {
        let decoded = Self::decode_bytes(path, encoded_bytes)?;
        let artifact = path.to_string_lossy();
        self.verify_roundtrip_equality(&decoded, &artifact)
    }

    /// Encodes and writes this [`OcmxSummary`] to `path` via `fs`.
    ///
    /// # Arguments
    /// * `fs` - Hexagonal [`FsPort`] filesystem adapter.
    /// * `path` - Destination `.ocmx` file path.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if writing to `path` fails.
    pub fn write_to_fs(&self, fs: &dyn FsPort, path: &Path) -> OlangResult<()> {
        let bytes = self.encode_bytes();
        fs.write_bytes(path, &bytes)
    }

    /// Reads and validates an [`OcmxSummary`] from `path` via `fs`.
    ///
    /// # Arguments
    /// * `fs` - Hexagonal [`FsPort`] filesystem adapter.
    /// * `path` - Source `.ocmx` file path.
    ///
    /// # Returns
    /// Decoded [`OcmxSummary`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] or [`OlangError::CmiSerialization`] on read or decode failure.
    pub fn read_from_fs(fs: &dyn FsPort, path: &Path) -> OlangResult<Self> {
        let bytes = fs.read_bytes(path)?;
        Self::decode_bytes(path, &bytes)
    }
}

/// Converts a `usize` collection length to `u32` saturating at `u32::MAX`.
///
/// # Arguments
/// * `len` - Slice or vector length.
///
/// # Returns
/// Saturating `u32` length.
fn len_u32(len: usize) -> u32 {
    u32::try_from(len).unwrap_or(u32::MAX)
}

/// Appends a little-endian `u32` word to `buf`.
///
/// # Arguments
/// * `buf` - Output byte buffer.
/// * `val` - `u32` value to write.
fn write_u32_le(buf: &mut Vec<u8>, val: u32) {
    buf.extend_from_slice(&val.to_le_bytes());
}

/// Appends a `u32`-length-prefixed UTF-8 string slice to `buf`.
///
/// # Arguments
/// * `buf` - Output byte buffer.
/// * `s` - UTF-8 string to serialize.
fn write_len_str(buf: &mut Vec<u8>, s: &str) {
    write_u32_le(buf, len_u32(s.len()));
    buf.extend_from_slice(s.as_bytes());
}

/// Encodes [`OptimizationLevel`] as a 1-byte wire tag (`0..=3`).
///
/// # Arguments
/// * `opt_level` - [`OptimizationLevel`] to serialize.
///
/// # Returns
/// Wire tag byte (`0..=3`).
const fn encode_opt_level_tag(opt_level: OptimizationLevel) -> u8 {
    match opt_level {
        OptimizationLevel::O0 => 0,
        OptimizationLevel::O1 => 1,
        OptimizationLevel::O2 => 2,
        OptimizationLevel::O3 => 3,
    }
}

/// Decodes a 1-byte wire tag back into [`OptimizationLevel`].
///
/// # Arguments
/// * `path` - `.ocmx` path for error context.
/// * `tag` - Wire tag byte.
///
/// # Returns
/// Matching [`OptimizationLevel`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] if `tag > 3`.
fn decode_opt_level_tag(path: &Path, tag: u8) -> OlangResult<OptimizationLevel> {
    match tag {
        0 => Ok(OptimizationLevel::O0),
        1 => Ok(OptimizationLevel::O1),
        2 => Ok(OptimizationLevel::O2),
        3 => Ok(OptimizationLevel::O3),
        other => Err(OlangError::CmiSerialization {
            path: path.to_path_buf(),
            reason: format!("invalid .ocmx optimization level tag {other}"),
        }),
    }
}

/// Maps a domain primitive validation error into [`OlangError::CmiSerialization`].
///
/// # Arguments
/// * `path` - `.ocmx` artifact path.
/// * `err` - Underlying [`OlangError`].
///
/// # Returns
/// Contextualized [`OlangError::CmiSerialization`].
fn map_domain_to_cmi(path: &Path, err: &OlangError) -> OlangError {
    OlangError::CmiSerialization {
        path: path.to_path_buf(),
        reason: err.to_string(),
    }
}

/// Stateful bounds-checked cursor over an `.ocmx` binary payload slice.
struct OcmxCursor<'a> {
    /// Artifact path for error reporting.
    path: &'a Path,
    /// Borrowed `.ocmx` payload bytes.
    buf: &'a [u8],
    /// Current byte read offset within `buf`.
    pos: usize,
}

impl<'a> OcmxCursor<'a> {
    /// Reads `len` contiguous bytes advancing `self.pos`.
    ///
    /// # Arguments
    /// * `len` - Exact byte count to consume.
    ///
    /// # Returns
    /// Borrowed subslice of length `len`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] if fewer than `len` bytes remain.
    fn read_exact(&mut self, len: usize) -> OlangResult<&'a [u8]> {
        let end = self.pos.saturating_add(len);
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| OlangError::CmiSerialization {
                path: self.path.to_path_buf(),
                reason: format!(
                    "truncated .ocmx payload at byte {} (needed {} bytes, total {})",
                    self.pos,
                    len,
                    self.buf.len()
                ),
            })?;
        self.pos = end;
        Ok(slice)
    }

    /// Reads a single byte.
    ///
    /// # Returns
    /// Next `u8` byte.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on premature EOF.
    fn read_u8(&mut self) -> OlangResult<u8> {
        let slice = self.read_exact(1)?;
        Ok(slice.first().copied().unwrap_or(0))
    }

    /// Reads a 2-byte little-endian `u16`.
    ///
    /// # Returns
    /// Decoded `u16`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on premature EOF.
    fn read_u16_le(&mut self) -> OlangResult<u16> {
        let slice = self.read_exact(2)?;
        let (pairs, _) = slice.as_chunks::<2>();
        let arr = pairs.first().copied().unwrap_or([0_u8; 2]);
        Ok(u16::from_le_bytes(arr))
    }

    /// Reads a 4-byte little-endian `u32`.
    ///
    /// # Returns
    /// Decoded `u32`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on premature EOF.
    fn read_u32_le(&mut self) -> OlangResult<u32> {
        let slice = self.read_exact(4)?;
        let (quads, _) = slice.as_chunks::<4>();
        let arr = quads.first().copied().unwrap_or([0_u8; 4]);
        Ok(u32::from_le_bytes(arr))
    }

    /// Reads an 8-byte little-endian `i64`.
    ///
    /// # Returns
    /// Decoded `i64`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on premature EOF.
    fn read_i64_le(&mut self) -> OlangResult<i64> {
        let slice = self.read_exact(8)?;
        let (octets, _) = slice.as_chunks::<8>();
        let arr = octets.first().copied().unwrap_or([0_u8; 8]);
        Ok(i64::from_le_bytes(arr))
    }

    /// Reads a `u32` element count bounded by remaining payload bytes to prevent bogus preallocation.
    ///
    /// # Returns
    /// Validated `usize` count.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on premature EOF or count exceeding remaining bytes.
    fn read_count(&mut self) -> OlangResult<usize> {
        let raw = self.read_u32_le()?;
        let count = usize::try_from(raw).unwrap_or(usize::MAX);
        let remaining = self.buf.len().saturating_sub(self.pos);
        if count > remaining {
            return Err(OlangError::CmiSerialization {
                path: self.path.to_path_buf(),
                reason: format!(".ocmx count {count} exceeds remaining {remaining} payload bytes"),
            });
        }
        Ok(count)
    }

    /// Reads a `u32`-length-prefixed UTF-8 string slice.
    ///
    /// # Returns
    /// Validated `&str`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on premature EOF or invalid UTF-8.
    fn read_str(&mut self) -> OlangResult<&'a str> {
        let byte_len = usize::try_from(self.read_u32_le()?).unwrap_or(usize::MAX);
        let bytes = self.read_exact(byte_len)?;
        std::str::from_utf8(bytes).map_err(|_| OlangError::CmiSerialization {
            path: self.path.to_path_buf(),
            reason: String::from("invalid UTF-8 string in .ocmx payload"),
        })
    }

    /// Reads a length-prefixed [`NonEmptyText`].
    ///
    /// # Returns
    /// Validated [`NonEmptyText`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on EOF, bad UTF-8, or blank text.
    fn read_non_empty_text(&mut self) -> OlangResult<NonEmptyText> {
        let raw = self.read_str()?;
        NonEmptyText::new(raw).map_err(|err| map_domain_to_cmi(self.path, &err))
    }

    /// Reads a 2-byte little-endian [`SymbolArity`].
    ///
    /// # Returns
    /// Validated [`SymbolArity`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on EOF or zero arity.
    fn read_arity(&mut self) -> OlangResult<SymbolArity> {
        let raw = self.read_u16_le()?;
        SymbolArity::new(raw).map_err(|err| map_domain_to_cmi(self.path, &err))
    }
}
