// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Cryptographic SHA-256 digests, Git commit revisions, and permissive SPDX license IDs.

use std::fmt::Write as _;

use olang_error::{OlangError, OlangResult};

/// Decodes a single lowercase ASCII hexadecimal digit (`0..=9` or `a..=f`).
///
/// # Arguments
/// * `byte` - Single ASCII byte to decode.
///
/// # Returns
/// `Some(0..=15)` for valid lowercase hex digits, or `None` otherwise.
const fn decode_lower_hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte.saturating_sub(b'0')),
        b'a'..=b'f' => Some(byte.saturating_sub(b'a').saturating_add(10)),
        _ => None,
    }
}

/// Decodes an exact-length lowercase hexadecimal string into a fixed byte array.
///
/// # Arguments
/// * `hex` - Input lowercase hexadecimal string.
/// * `type_name` - Domain type label for error reporting.
/// * `constraint` - Expected format description for error reporting.
///
/// # Returns
/// Fixed-size `[u8; N]` byte array.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] if `hex.len() != N * 2` or contains non-lowercase-hex bytes.
fn decode_fixed_lower_hex<const N: usize>(
    hex: &str,
    type_name: &'static str,
    constraint: &'static str,
) -> OlangResult<[u8; N]> {
    let raw = hex.as_bytes();
    if raw.len() != N.saturating_mul(2) {
        return Err(OlangError::InvalidDomainValue {
            type_name,
            rejected_value: hex.to_owned(),
            constraint,
        });
    }
    let mut out = [0_u8; N];
    let (pairs, _) = raw.as_chunks::<2>();
    for (slot, &[hi_char, lo_char]) in out.iter_mut().zip(pairs) {
        let hi =
            decode_lower_hex_nibble(hi_char).ok_or_else(|| OlangError::InvalidDomainValue {
                type_name,
                rejected_value: hex.to_owned(),
                constraint,
            })?;
        let lo =
            decode_lower_hex_nibble(lo_char).ok_or_else(|| OlangError::InvalidDomainValue {
                type_name,
                rejected_value: hex.to_owned(),
                constraint,
            })?;
        *slot = (hi << 4) | lo;
    }
    Ok(out)
}

/// Encodes a byte slice as lowercase hexadecimal text.
///
/// # Arguments
/// * `bytes` - Raw digest bytes to format.
///
/// # Returns
/// Lowercase hexadecimal string of length `bytes.len() * 2`.
fn encode_lower_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for &byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Validated 256-bit SHA-256 digest (`[u8; 32]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sha256Digest([u8; 32]);

impl Sha256Digest {
    /// Wraps a raw 32-byte SHA-256 digest.
    ///
    /// # Arguments
    /// * `bytes` - 32-byte digest array.
    ///
    /// # Returns
    /// [`Sha256Digest`] instance.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Parses a strict 64-character lowercase hexadecimal SHA-256 string.
    ///
    /// # Arguments
    /// * `hex` - 64-character lowercase hex digest string.
    ///
    /// # Returns
    /// Validated [`Sha256Digest`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `hex` is not 64 lowercase hex characters.
    pub fn parse_hex(hex: &str) -> OlangResult<Self> {
        decode_fixed_lower_hex::<32>(
            hex,
            "Sha256Digest",
            "must be exactly 64 lowercase ASCII hexadecimal characters",
        )
        .map(Self)
    }

    /// Borrows the raw 32-byte SHA-256 array.
    ///
    /// # Returns
    /// Reference to `[u8; 32]`.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Formats the digest as a 64-character lowercase hexadecimal string.
    ///
    /// # Returns
    /// Lowercase hex representation.
    #[must_use]
    pub fn to_hex_string(&self) -> String {
        encode_lower_hex(&self.0)
    }
}

/// Validated 160-bit Git commit SHA-1 revision (`[u8; 20]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GitCommitRevision([u8; 20]);

impl GitCommitRevision {
    /// Parses a strict 40-character lowercase hexadecimal Git commit SHA.
    ///
    /// # Arguments
    /// * `hex` - 40-character lowercase hex commit identifier.
    ///
    /// # Returns
    /// Validated [`GitCommitRevision`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `hex` is not 40 lowercase hex characters.
    pub fn parse_hex(hex: &str) -> OlangResult<Self> {
        decode_fixed_lower_hex::<20>(
            hex,
            "GitCommitRevision",
            "must be exactly 40 lowercase ASCII hexadecimal characters",
        )
        .map(Self)
    }

    /// Formats the Git revision as a 40-character lowercase hexadecimal string.
    ///
    /// # Returns
    /// 40-character lowercase hex commit string.
    #[must_use]
    pub fn to_hex_string(&self) -> String {
        encode_lower_hex(&self.0)
    }
}

/// Explicitly allowlisted permissive SPDX license identifiers for `olang` and external corpora.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpdxLicenseId {
    /// `Apache-2.0 WITH LLVM-exception` (mandatory for all tracked repository files).
    Apache2WithLlvmException,
    /// `Apache-2.0`.
    Apache2,
    /// `MIT`.
    Mit,
    /// `BSD-2-Clause`.
    Bsd2Clause,
    /// `BSD-3-Clause`.
    Bsd3Clause,
    /// `ISC`.
    Isc,
    /// `Unlicense`.
    Unlicense,
    /// `0BSD`.
    ZeroBsd,
    /// `CC0-1.0`.
    Cc0_1_0,
}

impl SpdxLicenseId {
    /// Parses an exact allowlisted SPDX identifier string.
    ///
    /// # Arguments
    /// * `spdx` - Candidate SPDX expression string.
    ///
    /// # Returns
    /// Matching [`SpdxLicenseId`] variant.
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `spdx` is not in the permissive allowlist.
    pub fn parse_spdx(spdx: &str) -> OlangResult<Self> {
        match spdx.trim() {
            "Apache-2.0 WITH LLVM-exception" => Ok(Self::Apache2WithLlvmException),
            "Apache-2.0" => Ok(Self::Apache2),
            "MIT" => Ok(Self::Mit),
            "BSD-2-Clause" => Ok(Self::Bsd2Clause),
            "BSD-3-Clause" => Ok(Self::Bsd3Clause),
            "ISC" => Ok(Self::Isc),
            "Unlicense" => Ok(Self::Unlicense),
            "0BSD" => Ok(Self::ZeroBsd),
            "CC0-1.0" => Ok(Self::Cc0_1_0),
            other => Err(OlangError::InvalidDomainValue {
                type_name: "SpdxLicenseId",
                rejected_value: other.to_owned(),
                constraint: "must be an allowlisted permissive SPDX license identifier",
            }),
        }
    }

    /// Returns the canonical SPDX identifier string for this variant.
    ///
    /// # Returns
    /// Static SPDX identifier string.
    #[must_use]
    pub const fn as_spdx_str(self) -> &'static str {
        match self {
            Self::Apache2WithLlvmException => "Apache-2.0 WITH LLVM-exception",
            Self::Apache2 => "Apache-2.0",
            Self::Mit => "MIT",
            Self::Bsd2Clause => "BSD-2-Clause",
            Self::Bsd3Clause => "BSD-3-Clause",
            Self::Isc => "ISC",
            Self::Unlicense => "Unlicense",
            Self::ZeroBsd => "0BSD",
            Self::Cc0_1_0 => "CC0-1.0",
        }
    }
}
