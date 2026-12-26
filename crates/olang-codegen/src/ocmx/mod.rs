// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Deterministic `.ocmx` cross-module optimization codec and symbol resolver.
//!
//! Serializes and deserializes clean-room `olang` `.ocmx` v1 optimization artifacts
//! (`OLANGCMX\x01` binary envelope protected by a 256-bit FIPS 180-4 SHA-256 digest),
//! capturing exported function arities ([`ExactArity`]), direct uncurried entry symbols
//! ([`UncurriedSymbolName`]), calling convention ([`DirectCallAbi`]), effect purity ([`PurityFlag`]),
//! cost-bounded `hloml` IR bodies ([`InlinableHlomlSnippet`]), statically allocated constant closures,
//! and LLVM IR summaries across separate compilation units.

/// Inlinable `hloml` snippet validation, purity classification, and `OcmxSummary` top-level container APIs.
mod snippet;
/// Deterministic `.ocmx` v1 binary wire encoder and bounds-checked `OcmxCursor` decoder.
mod wire_codec;

use olang_error::OlangError;
use olang_error::OlangResult;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::SsaVal;
use olang_ports::fs::FsPort;
use olang_types::compiler::OptimizationLevel;
use olang_types::compiler::TargetTriple;
use olang_types::paths::NonEmptyText;
use olang_types::provenance::Sha256Digest;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::num::NonZeroU16;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::PoisonError;

pub use self::snippet::{
    DirectCallAbi, InlinableHlomlSnippet, OcmxSummary, PurityFlag, classify_hloml_fn_purity,
};

/// 9-byte binary header magic identifying a clean-room `olang` `.ocmx` v1 summary file.
pub const OCMX_MAGIC: &[u8; 9] = b"OLANGCMX\x01";

/// Maximum `hloml` operation count eligible for cross-module `.ocmx` function inlining.
pub const MAX_INLINEABLE_HLOML_OPS: u16 = 24;

/// Maximum `hloml` operation count eligible for cross-module `.ocmx` functor body template inlining.
pub const MAX_FUNCTOR_INLINEABLE_HLOML_OPS: u16 = 64;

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

/// Validated non-zero OCaml uncurried function or closure parameter arity (`>= 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExactArity(NonZeroU16);

/// Compatibility alias for [`ExactArity`].
pub type SymbolArity = ExactArity;

impl ExactArity {
    /// Validates that `arity >= 1`.
    ///
    /// # Arguments
    /// * `arity` - Candidate parameter count (`>= 1`).
    ///
    /// # Returns
    /// Validated [`ExactArity`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `arity == 0`.
    pub fn new(arity: u16) -> OlangResult<Self> {
        NonZeroU16::new(arity)
            .map(Self)
            .ok_or_else(|| OlangError::InvalidDomainValue {
                type_name: "ExactArity",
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

/// Validated native linker symbol name for an uncurried OCaml direct entrypoint (`<Unit>__<fn>`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UncurriedSymbolName(String);

impl UncurriedSymbolName {
    /// Validates a non-empty native linker symbol identifier (stripping an optional leading `'@'`).
    ///
    /// # Arguments
    /// * `raw` - Candidate symbol name (e.g. `"Hashtbl__find_opt"` or `"@Hashtbl__find_opt"`).
    ///
    /// # Returns
    /// Validated [`UncurriedSymbolName`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw` is empty or contains whitespace.
    pub fn new(raw: impl Into<String>) -> OlangResult<Self> {
        let owned = raw.into();
        let stripped = owned.strip_prefix('@').unwrap_or(owned.as_str());
        if stripped.is_empty() || stripped.chars().any(char::is_whitespace) {
            return Err(OlangError::InvalidDomainValue {
                type_name: "UncurriedSymbolName",
                rejected_value: owned,
                constraint: "uncurried symbol name must be non-empty without whitespace",
            });
        }
        Ok(Self(stripped.to_owned()))
    }

    /// Borrows the canonical uncurried symbol name without leading `'@'`.
    ///
    /// # Returns
    /// Native linker symbol slice.
    #[must_use]
    pub const fn as_str(&self) -> &str {
        self.0.as_str()
    }
}

/// Scalar slot representation used by an unboxed cross-module `@<Unit>__<fn>$unboxed` worker entrypoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OcmxScalarAbi {
    /// Uniform 64-bit tagged/boxed OCaml runtime word (`!oml.value`).
    #[default]
    TaggedVal,
    /// Unboxed IEEE-754 binary64 floating-point register (`f64`).
    Float64,
    /// Unboxed 32-bit integer register (`i32`).
    Int32,
    /// Unboxed 64-bit integer register (`i64`).
    Int64,
    /// Unboxed word-sized `nativeint` register (`i64`).
    NativeInt,
}

impl OcmxScalarAbi {
    /// Classifies an `hloml` [`MlirType`] into its [`OcmxScalarAbi`] worker slot kind.
    ///
    /// # Arguments
    /// * `ty` - Source `hloml` parameter or return [`MlirType`].
    ///
    /// # Returns
    /// Matching [`OcmxScalarAbi`].
    #[must_use]
    pub const fn from_hloml_type(ty: MlirType) -> Self {
        use olang_mlir::builder::HlomlType;
        match ty {
            MlirType::Hloml(HlomlType::Float) => Self::Float64,
            MlirType::Hloml(HlomlType::Int32) => Self::Int32,
            MlirType::Hloml(HlomlType::Int64) => Self::Int64,
            MlirType::Hloml(HlomlType::Nativeint) => Self::NativeInt,
            MlirType::Hloml(_) | MlirType::Oml(_) | MlirType::Builtin(_) => Self::TaggedVal,
        }
    }

    /// Maps this [`OcmxScalarAbi`] back to its concrete `hloml` [`MlirType`].
    ///
    /// # Returns
    /// Concrete `hloml` [`MlirType`].
    #[must_use]
    pub const fn to_hloml_type(self) -> MlirType {
        use olang_mlir::builder::HlomlType;
        match self {
            Self::TaggedVal => MlirType::Hloml(HlomlType::Val),
            Self::Float64 => MlirType::Hloml(HlomlType::Float),
            Self::Int32 => MlirType::Hloml(HlomlType::Int32),
            Self::Int64 => MlirType::Hloml(HlomlType::Int64),
            Self::NativeInt => MlirType::Hloml(HlomlType::Nativeint),
        }
    }

    /// Returns `true` when this slot avoids heap boxing (`Float64`, `Int32`, `Int64`, or `NativeInt`).
    ///
    /// # Returns
    /// `true` for unboxed scalar slots.
    #[must_use]
    pub const fn is_unboxed_scalar(self) -> bool {
        !matches!(self, Self::TaggedVal)
    }

    /// Canonical short ABI tag (`"val"`, `"f64"`, `"i32"`, `"i64"`, `"nat"`).
    ///
    /// # Returns
    /// Static tag slice.
    #[must_use]
    pub const fn as_tag(self) -> &'static str {
        match self {
            Self::TaggedVal => "val",
            Self::Float64 => "f64",
            Self::Int32 => "i32",
            Self::Int64 => "i64",
            Self::NativeInt => "nat",
        }
    }

    /// Parses a short ABI tag (`"val"`, `"f64"`, `"i32"`, `"i64"`, `"nat"`) into [`OcmxScalarAbi`].
    ///
    /// # Arguments
    /// * `tag` - Candidate ABI tag slice.
    ///
    /// # Returns
    /// `Some(OcmxScalarAbi)` if recognized, else `None`.
    #[must_use]
    pub fn from_tag(tag: &str) -> Option<Self> {
        match tag {
            "val" => Some(Self::TaggedVal),
            "f64" => Some(Self::Float64),
            "i32" => Some(Self::Int32),
            "i64" => Some(Self::Int64),
            "nat" => Some(Self::NativeInt),
            _ => None,
        }
    }

    /// Encodes this [`OcmxScalarAbi`] as a 1-byte `.ocmx` wire tag (`0..=4`).
    ///
    /// # Returns
    /// Wire tag byte.
    #[must_use]
    pub const fn encode_byte(self) -> u8 {
        match self {
            Self::TaggedVal => 0,
            Self::Float64 => 1,
            Self::Int32 => 2,
            Self::Int64 => 3,
            Self::NativeInt => 4,
        }
    }

    /// Decodes a 1-byte `.ocmx` wire tag back into [`OcmxScalarAbi`].
    ///
    /// # Arguments
    /// * `path` - `.ocmx` path for error diagnostics.
    /// * `byte` - Raw wire byte.
    ///
    /// # Returns
    /// Decoded [`OcmxScalarAbi`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] if `byte > 4`.
    pub fn decode_byte(path: &Path, byte: u8) -> OlangResult<Self> {
        match byte {
            0 => Ok(Self::TaggedVal),
            1 => Ok(Self::Float64),
            2 => Ok(Self::Int32),
            3 => Ok(Self::Int64),
            4 => Ok(Self::NativeInt),
            other => Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: format!("invalid OcmxScalarAbi wire tag {other}"),
            }),
        }
    }
}

/// Exported unboxed scalar worker signature (`@<Unit>__<fn>$unboxed`) paired with a boxed `.ocmx` symbol.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OcmxUnboxedWorkerSig {
    /// Public native linker symbol of the unboxed scalar worker (`<Unit>__<fn>$unboxed`).
    pub worker_symbol: UncurriedSymbolName,
    /// Per-parameter [`OcmxScalarAbi`] representations (`len == arity`).
    pub param_abis: Vec<OcmxScalarAbi>,
    /// Return value [`OcmxScalarAbi`] representation.
    pub ret_abi: OcmxScalarAbi,
}

/// Exported class method descriptor stored in [`OcmxClassLayout`] for cross-module `inherit`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OcmxClassMethod {
    /// Public or alias-qualified method name (`"get_x"`, `"super#get_x"`).
    pub method_name: NonEmptyText,
    /// Unbound method arity (`1 + num_method_runtime_params`, with `self_obj` at index `0`).
    pub arity: ExactArity,
    /// Public native linker symbol of the 0-capture method (`<Unit>__cmeth_<Class>_<Method>`).
    pub method_symbol: UncurriedSymbolName,
    /// Self-contained `hloml` [`FunctionSpec`] supporting multi-inheritance ivar slot remapping.
    pub method_ir: FunctionSpec,
}

/// Exported class field, capture, method, and initializer layout for cross-module `inherit OtherMod.cls`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OcmxClassLayout {
    /// Number of declared runtime constructor parameters (`0` for parameterless `class c = object ... end`).
    pub runtime_param_count: u16,
    /// Ordered instance-variable names occupying `Object_tag` slots `2 .. 2 + ivar_names.len()`.
    pub ivar_names: Vec<String>,
    /// Number of hidden lexical capture slots occupying `2 + ivar_names.len() ..`.
    pub hidden_capture_count: u16,
    /// Public field-preparation helper symbol `@<Unit>__cprep_<Class>(self_obj, slot_delta, args...)`.
    pub prep_symbol: UncurriedSymbolName,
    /// Optional public `initializer` helper symbol `@<Unit>__cinit_<Class>(self_obj, slot_delta, args...)`.
    pub init_symbol: Option<UncurriedSymbolName>,
    /// Ordered public and inherited method descriptors.
    pub methods: Vec<OcmxClassMethod>,
}

impl OcmxUnboxedWorkerSig {
    /// Formats the compact `"p0,p1,...->ret"` attribute descriptor attached to `hloml.direct_call`.
    ///
    /// # Returns
    /// Canonical `"p0,p1->ret"` descriptor string.
    #[must_use]
    pub fn format_abi_sig(&self) -> String {
        let params: Vec<&str> = self.param_abis.iter().map(|a| a.as_tag()).collect();
        format!("{}->{}", params.join(","), self.ret_abi.as_tag())
    }

    /// Parses a `"p0,p1,...->ret"` attribute descriptor back into `(param_abis, ret_abi)`.
    ///
    /// # Arguments
    /// * `sig` - Encoded `"p0,p1->ret"` descriptor string.
    ///
    /// # Returns
    /// `Some((param_abis, ret_abi))` when valid, else `None`.
    #[must_use]
    pub fn parse_abi_sig(sig: &str) -> Option<(Vec<OcmxScalarAbi>, OcmxScalarAbi)> {
        let (p_str, r_str) = sig.split_once("->")?;
        let ret_abi = OcmxScalarAbi::from_tag(r_str)?;
        let param_abis = if p_str.is_empty() {
            Vec::new()
        } else {
            p_str
                .split(',')
                .map(OcmxScalarAbi::from_tag)
                .collect::<Option<Vec<_>>>()?
        };
        Some((param_abis, ret_abi))
    }
}

/// Formats the compact `"p0,p1,...->ret"` `unboxed_abi` attribute string from `hloml` call operand
/// [`SsaVal`]s and `ret_ty` when rewriting `@*$unboxed` calls into `hloml.direct_call`.
///
/// # Arguments
/// * `args` - Call operand [`SsaVal`] slice.
/// * `ret_ty` - Call result [`MlirType`].
///
/// # Returns
/// Canonical `"p0,p1->ret"` scalar ABI descriptor string.
#[must_use]
pub fn format_unboxed_call_abi_attr(args: &[SsaVal], ret_ty: MlirType) -> String {
    let params: Vec<&str> = args
        .iter()
        .map(|a| OcmxScalarAbi::from_hloml_type(a.ty).as_tag())
        .collect();
    let ret = OcmxScalarAbi::from_hloml_type(ret_ty).as_tag();
    format!("{}->{ret}", params.join(","))
}

/// Cross-module direct-call and inlining descriptor for an exported OCaml function symbol.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OcmxExportSymbol {
    /// Exported OCaml value or operator identifier (e.g. `"find_opt"`, `"(+)"`).
    pub ocaml_name: NonEmptyText,
    /// Statically known uncurried parameter arity (`>= 1`).
    pub arity: ExactArity,
    /// Native linker symbol for direct uncurried calls (`<Unit>__<fn>`).
    pub direct_entry_symbol: UncurriedSymbolName,
    /// Native direct-call ABI (`PassesDomainStateFirst`).
    pub call_abi: DirectCallAbi,
    /// Side-effect / algebraic-effect purity summary.
    pub purity: PurityFlag,
    /// Optional cost-bounded `hloml` body for cross-module inlining or functor specialization.
    pub inline_snippet: Option<InlinableHlomlSnippet>,
    /// Optional unboxed scalar `@<Unit>__<fn>$unboxed` worker signature eliminating `Double_tag` / `Custom_tag` heap boxing.
    pub unboxed_worker: Option<OcmxUnboxedWorkerSig>,
    /// Optional class field/method/initializer layout when this symbol exports an OCaml `class`.
    pub class_layout: Option<OcmxClassLayout>,
}

/// Compatibility alias for [`OcmxExportSymbol`].
pub type ExportedSymbolSummary = OcmxExportSymbol;

impl OcmxExportSymbol {
    /// Constructs an [`OcmxExportSymbol`] with [`DirectCallAbi::PassesDomainStateFirst`] and default conservative purity.
    ///
    /// # Arguments
    /// * `ocaml_name` - Exported OCaml value or operator identifier.
    /// * `arity` - Validated [`ExactArity`].
    /// * `direct_entry_symbol` - Validated [`UncurriedSymbolName`].
    ///
    /// # Returns
    /// Initialized [`OcmxExportSymbol`].
    #[must_use]
    pub const fn new(
        ocaml_name: NonEmptyText,
        arity: ExactArity,
        direct_entry_symbol: UncurriedSymbolName,
    ) -> Self {
        Self {
            ocaml_name,
            arity,
            direct_entry_symbol,
            call_abi: DirectCallAbi::PassesDomainStateFirst,
            purity: PurityFlag::MayPerformEffects,
            inline_snippet: None,
            unboxed_worker: None,
            class_layout: None,
        }
    }

    /// Attaches an explicit [`PurityFlag`] to this export descriptor.
    ///
    /// # Arguments
    /// * `purity` - [`PurityFlag`] classification.
    ///
    /// # Returns
    /// Updated [`OcmxExportSymbol`].
    #[must_use]
    pub const fn with_purity(mut self, purity: PurityFlag) -> Self {
        self.purity = purity;
        self
    }

    /// Attaches an optional [`InlinableHlomlSnippet`] to this export descriptor.
    ///
    /// # Arguments
    /// * `snippet` - Optional cost-bounded `hloml` snippet.
    ///
    /// # Returns
    /// Updated [`OcmxExportSymbol`].
    #[must_use]
    pub fn with_inline_snippet(mut self, snippet: Option<InlinableHlomlSnippet>) -> Self {
        self.inline_snippet = snippet;
        self
    }

    /// Attaches an optional [`OcmxUnboxedWorkerSig`] (`@<Unit>__<fn>$unboxed`) to this export descriptor.
    ///
    /// # Arguments
    /// * `worker` - Optional unboxed scalar worker signature.
    ///
    /// # Returns
    /// Updated [`OcmxExportSymbol`].
    #[must_use]
    pub fn with_unboxed_worker(mut self, worker: Option<OcmxUnboxedWorkerSig>) -> Self {
        self.unboxed_worker = worker;
        self
    }

    /// Attaches an optional [`OcmxClassLayout`] for cross-module `inherit OtherMod.cls` resolution.
    ///
    /// # Arguments
    /// * `layout` - Optional serialized [`OcmxClassLayout`].
    ///
    /// # Returns
    /// Updated [`OcmxExportSymbol`].
    #[must_use]
    pub fn with_class_layout(mut self, layout: Option<OcmxClassLayout>) -> Self {
        self.class_layout = layout;
        self
    }
}

/// Cross-module static constant closure descriptor avoiding heap closure allocation at call sites.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConstantClosureSummary {
    /// Linker symbol of the statically allocated closure block (`Closure_tag = 247`).
    pub closure_symbol: NonEmptyText,
    /// Code-pointer entry symbol stored in field `0` of `closure_symbol`.
    pub code_pointer_symbol: NonEmptyText,
    /// Arity encoded in the static closure info header word.
    pub arity: ExactArity,
    /// Tagged immediate environment words captured inside the static closure block.
    pub captured_immediates: Vec<i64>,
}

/// Small inlineable function body exported for cross-module specialization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InlineableFunctionSummary {
    /// Direct-call native symbol of the inlineable function.
    pub direct_entry_symbol: NonEmptyText,
    /// Function parameter arity.
    pub arity: ExactArity,
    /// Estimated IR instruction count for inliner cost-model thresholding.
    pub instruction_cost: u32,
    /// Canonical textual IR body used for cross-module import.
    pub ir_body: NonEmptyText,
}

/// Policy controlling whether `hloml` snippets from [`ImportedOcmxTable`] are inlined at call sites.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CrossModuleInlineMode {
    /// Emit `hloml.direct_call` without cross-module body inlining (`-O0` / `-O1`).
    #[default]
    Disabled,
    /// Inline eligible `<= 24`-op non-recursive `hloml` bodies across modules (`-O2` / `-O3`).
    Enabled,
}

impl CrossModuleInlineMode {
    /// Selects [`CrossModuleInlineMode`] from the active compiler [`OptimizationLevel`].
    ///
    /// # Arguments
    /// * `opt_level` - Active [`OptimizationLevel`].
    ///
    /// # Returns
    /// [`Self::Enabled`] at `O2`/`O3`, or [`Self::Disabled`] at `O0`/`O1`.
    #[must_use]
    pub const fn from_opt_level(opt_level: OptimizationLevel) -> Self {
        match opt_level {
            OptimizationLevel::O0 | OptimizationLevel::O1 => Self::Disabled,
            OptimizationLevel::O2 | OptimizationLevel::O3 => Self::Enabled,
        }
    }
}

/// Lookup table of imported cross-module `.ocmx` direct-entry symbols and inlineable `hloml` snippets.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImportedOcmxTable {
    /// Map `(unit_name, ocaml_name) -> OcmxExportSymbol`.
    entries: BTreeMap<(String, String), OcmxExportSymbol>,
    /// Active cross-module `hloml` inlining policy.
    inline_mode: CrossModuleInlineMode,
}

impl ImportedOcmxTable {
    /// Creates an empty [`ImportedOcmxTable`] configured with `inline_mode`.
    ///
    /// # Arguments
    /// * `inline_mode` - [`CrossModuleInlineMode`] policy.
    ///
    /// # Returns
    /// Empty [`ImportedOcmxTable`].
    #[must_use]
    pub const fn new(inline_mode: CrossModuleInlineMode) -> Self {
        Self {
            entries: BTreeMap::new(),
            inline_mode,
        }
    }

    /// Registers all [`OcmxExportSymbol`] entries from `summary` under an explicit `unit_key`.
    ///
    /// # Arguments
    /// * `unit_key` - Module key used by callers (e.g. `"Child"` or `"Pack__Child"`).
    /// * `summary` - Decoded [`OcmxSummary`] for an imported compilation unit.
    pub fn insert_summary_under_unit(&mut self, unit_key: &str, summary: &OcmxSummary) {
        for sym in &summary.exported_symbols {
            self.entries.insert(
                (unit_key.to_owned(), sym.ocaml_name.as_str().to_owned()),
                sym.clone(),
            );
        }
    }

    /// Registers all [`OcmxExportSymbol`] entries from `summary` into this table.
    ///
    /// # Arguments
    /// * `summary` - Decoded [`OcmxSummary`] for an imported compilation unit.
    pub fn insert_summary(&mut self, summary: &OcmxSummary) {
        self.insert_summary_under_unit(summary.unit_name.as_str(), summary);
    }

    /// Scans `include_dirs` (`-I <dir>` and `stdlib` cache directories) for `*.ocmx` / `*.cmx` files,
    /// loading every valid summary matching `expected_triple` (when `Some`).
    ///
    /// # Arguments
    /// * `include_dirs` - Ordered `-I <dir>` search directories.
    /// * `fs` - Hexagonal [`FsPort`].
    /// * `expected_triple` - Optional host/target [`TargetTriple`] filter.
    /// * `inline_mode` - [`CrossModuleInlineMode`] policy (`Disabled` vs `Enabled`).
    ///
    /// # Returns
    /// Populated [`ImportedOcmxTable`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if listing directories or reading/decoding a present `.ocmx`/`.cmx` fails.
    pub fn load_from_include_dirs(
        include_dirs: &[PathBuf],
        fs: &dyn FsPort,
        expected_triple: Option<&TargetTriple>,
        inline_mode: CrossModuleInlineMode,
    ) -> OlangResult<Self> {
        let mut table = Self::new(inline_mode);
        for dir in include_dirs {
            if !fs.exists(dir) {
                continue;
            }
            let mut files = fs.list_files_recursive(dir)?;
            files.sort();
            for fpath in files {
                let ext = fpath.extension().and_then(|e| e.to_str());
                if !matches!(ext, Some("ocmx" | "cmx")) {
                    continue;
                }
                let summary = OcmxSummary::read_from_fs(fs, &fpath)?;
                if expected_triple.is_none_or(|exp| &summary.target_triple == exp) {
                    table.insert_summary(&summary);
                }
            }
        }
        Ok(table)
    }

    /// Looks up `(unit_name, ocaml_name)` in this table.
    ///
    /// # Arguments
    /// * `unit_name` - Capitalized OCaml unit name (e.g. `"Hashtbl"`).
    /// * `ocaml_name` - Exported value or operator identifier (e.g. `"find_opt"`).
    ///
    /// # Returns
    /// `Some(&OcmxExportSymbol)` if present, else `None`.
    #[must_use]
    pub fn lookup(&self, unit_name: &str, ocaml_name: &str) -> Option<&OcmxExportSymbol> {
        self.entries
            .get(&(unit_name.to_owned(), ocaml_name.to_owned()))
    }

    /// Returns the configured [`CrossModuleInlineMode`].
    ///
    /// # Returns
    /// Active [`CrossModuleInlineMode`].
    #[must_use]
    pub const fn inline_mode(&self) -> CrossModuleInlineMode {
        self.inline_mode
    }

    /// Returns the total number of `(unit, symbol)` entries registered.
    ///
    /// # Returns
    /// Entry count.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` iff zero symbols are registered in this table.
    ///
    /// # Returns
    /// `true` when empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Builds the 6 ordered candidate `.ocmx` and `.cmx` filenames for `unit_name` (`<uncap>`, `<lower>`, `<Exact>`).
///
/// # Arguments
/// * `unit_name` - Capitalized OCaml unit name (e.g. `"BytesLabels"`).
///
/// # Returns
/// Ordered candidate filename array preferring `.ocmx` then `.cmx`.
#[must_use]
pub fn candidate_ocmx_filenames(unit_name: &str) -> [String; 6] {
    let mut chars = unit_name.chars();
    let uncap = chars.next().map_or_else(String::new, |first| {
        let mut s = String::with_capacity(unit_name.len());
        s.push(first.to_ascii_lowercase());
        s.push_str(chars.as_str());
        s
    });
    let lower = unit_name.to_ascii_lowercase();
    [
        format!("{uncap}.ocmx"),
        format!("{lower}.ocmx"),
        format!("{unit_name}.ocmx"),
        format!("{uncap}.cmx"),
        format!("{lower}.cmx"),
        format!("{unit_name}.cmx"),
    ]
}

/// Thread-safe `O(1)` lazy `.ocmx` / `.cmx` summary cache shared across parallel compilation units.
#[derive(Debug, Default)]
pub struct OcmxArtifactCache {
    /// Decoded and SHA-256-verified [`OcmxSummary`] instances keyed by artifact path.
    by_path: Mutex<BTreeMap<PathBuf, Arc<OcmxSummary>>>,
}

impl OcmxArtifactCache {
    /// Creates an empty [`OcmxArtifactCache`].
    ///
    /// # Returns
    /// Empty [`OcmxArtifactCache`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a reference-counted [`OcmxArtifactCache`] suitable for sharing across worker threads.
    ///
    /// # Returns
    /// Shared `Arc<OcmxArtifactCache>`.
    #[must_use]
    pub fn shared() -> Arc<Self> {
        Arc::new(Self::new())
    }

    /// Returns the number of cached [`OcmxSummary`] artifacts currently held in memory.
    ///
    /// # Returns
    /// Cached summary count.
    #[must_use]
    pub fn cached_count(&self) -> usize {
        self.by_path
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    /// Pre-registers an already-constructed [`OcmxSummary`] at `path` without touching disk.
    ///
    /// # Arguments
    /// * `path` - Logical `.ocmx` or `.cmx` artifact path.
    /// * `summary` - Shared [`OcmxSummary`].
    pub fn insert_cached(&self, path: PathBuf, summary: Arc<OcmxSummary>) {
        let _ = self
            .by_path
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(path, summary);
    }

    /// Loads and caches the `.ocmx` / `.cmx` [`OcmxSummary`] at `path`, reading and SHA-256-verifying at most once.
    ///
    /// # Arguments
    /// * `path` - `.ocmx` or `.cmx` filesystem path.
    /// * `fs` - [`FsPort`] implementation.
    ///
    /// # Returns
    /// Cached `Arc<OcmxSummary>`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if reading or SHA-256 decoding `path` fails.
    pub fn load_summary_at(&self, path: &Path, fs: &dyn FsPort) -> OlangResult<Arc<OcmxSummary>> {
        let cached = self
            .by_path
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(path)
            .cloned();
        if let Some(hit) = cached {
            return Ok(hit);
        }
        let decoded = Arc::new(OcmxSummary::read_from_fs(fs, path)?);
        let _ = self
            .by_path
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(path.to_path_buf(), Arc::clone(&decoded));
        Ok(decoded)
    }

    /// Demand-loads only the `.ocmx` / `.cmx` summaries for `referenced_units` across `include_dirs`.
    ///
    /// # Arguments
    /// * `include_dirs` - Ordered `-I <dir>` search directories.
    /// * `referenced_units` - Capitalized external module names actually referenced by the compiling unit.
    /// * `fs` - [`FsPort`] implementation.
    /// * `expected_triple` - Optional target [`TargetTriple`] filter.
    /// * `inline_mode` - [`CrossModuleInlineMode`] policy (`Disabled` vs `Enabled`).
    ///
    /// # Returns
    /// Populated [`ImportedOcmxTable`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if a matching `.ocmx` / `.cmx` file is corrupted.
    pub fn load_referenced_units(
        &self,
        include_dirs: &[PathBuf],
        referenced_units: &BTreeSet<String>,
        fs: &dyn FsPort,
        expected_triple: Option<&TargetTriple>,
        inline_mode: CrossModuleInlineMode,
    ) -> OlangResult<ImportedOcmxTable> {
        let mut table = ImportedOcmxTable::new(inline_mode);
        for unit_name in referenced_units {
            let cands = candidate_ocmx_filenames(unit_name);
            let mut found_path: Option<PathBuf> = None;
            for dir in include_dirs {
                for fname in &cands {
                    let cand = dir.join(fname);
                    if fs.exists(&cand) {
                        found_path = Some(cand);
                        break;
                    }
                }
                if found_path.is_some() {
                    break;
                }
            }
            if let Some(path) = found_path {
                let summary = self.load_summary_at(&path, fs)?;
                if expected_triple.is_none_or(|exp| &summary.target_triple == exp) {
                    table.insert_summary_under_unit(unit_name, &summary);
                    if summary.unit_name.as_str() != unit_name {
                        table.insert_summary(&summary);
                    }
                }
            }
        }
        Ok(table)
    }
}
