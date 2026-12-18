// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Deterministic `.ocmx` cross-module optimization codec and symbol resolver.
//!
//! Serializes and deserializes clean-room `olang` `.ocmx` v1 optimization artifacts
//! (`OLANGCMX\x01` binary envelope protected by a 256-bit FIPS 180-4 SHA-256 digest),
//! capturing exported function arities ([`ExactArity`]), direct uncurried entry symbols
//! ([`UncurriedSymbolName`]), calling convention ([`DirectCallAbi`]), effect purity ([`PurityFlag`]),
//! cost-bounded `hloml` IR bodies ([`InlinableHlomlSnippet`]), statically allocated constant closures,
//! and LLVM IR summaries across separate compilation units.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU16;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use olang_error::{OlangError, OlangResult};
use olang_mlir::builder::{
    AttrFlag, BlockId, BlockSpec, FunctionSpec, MlirAttr, MlirType, OpKind, SsaVal,
    SymbolVisibility,
};
use olang_ports::fs::FsPort;
use olang_types::{
    compiler::{LlvmCallingConv, OptimizationLevel, TargetTriple, UpperIdent},
    paths::NonEmptyText,
    provenance::Sha256Digest,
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

/// Direct-call native ABI convention used by exported `.ocmx` entrypoints.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DirectCallAbi {
    /// Passes `%domain: !llvm.ptr` (`*mut CamlDomainState`) as argument `0` followed by `N` `i64` values under [`LlvmCallingConv::TailCc`].
    #[default]
    PassesDomainStateFirst,
}

impl DirectCallAbi {
    /// Returns the MLIR `llvm`-dialect [`LlvmCallingConv`] used at `@<Unit>__<fn>` definitions and `oml.direct_call` sites.
    ///
    /// # Returns
    /// [`LlvmCallingConv::TailCc`] for [`Self::PassesDomainStateFirst`].
    #[must_use]
    pub const fn llvm_calling_conv(self) -> LlvmCallingConv {
        match self {
            Self::PassesDomainStateFirst => LlvmCallingConv::TailCc,
        }
    }
}

/// Side-effect and algebraic-effect purity classification of an exported `.ocmx` function.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PurityFlag {
    /// Provably free of mutations, exceptions, I/O, and algebraic `Effect.perform` fiber switches.
    PureNoEffects,
    /// May mutate memory, raise exceptions, perform I/O, or suspend fibers.
    #[default]
    MayPerformEffects,
}

/// Cost-bounded (`<= 24` ops, non-recursive) `hloml` function body eligible for cross-module inlining.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InlinableHlomlSnippet {
    /// Verified `hloml` operation count (`1..=MAX_INLINEABLE_HLOML_OPS`).
    op_count: u16,
    /// Self-contained `hloml` [`FunctionSpec`] whose intra-unit calls use `hloml.direct_call`.
    func_spec: FunctionSpec,
}

impl InlinableHlomlSnippet {
    /// Validates an [`InlinableHlomlSnippet`] from an explicit `op_count` and `func_spec`.
    ///
    /// # Arguments
    /// * `op_count` - Counted `hloml` operations (`1..=24`).
    /// * `func_spec` - Self-contained `hloml` [`FunctionSpec`].
    ///
    /// # Returns
    /// Validated [`InlinableHlomlSnippet`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `op_count == 0`, `op_count > 24`, or `func_spec.blocks.is_empty()`.
    pub fn new(op_count: u16, func_spec: FunctionSpec) -> OlangResult<Self> {
        if op_count == 0 || op_count > MAX_INLINEABLE_HLOML_OPS || func_spec.blocks.is_empty() {
            return Err(OlangError::InvalidDomainValue {
                type_name: "InlinableHlomlSnippet",
                rejected_value: format!("op_count={op_count}, blocks={}", func_spec.blocks.len()),
                constraint: "inlineable hloml snippet must have 1..=24 ops and >= 1 block",
            });
        }
        Ok(Self {
            op_count,
            func_spec,
        })
    }

    /// Attempts to extract a cost-bounded (`<= 24` ops), non-recursive, public-symbol-only
    /// [`InlinableHlomlSnippet`] from `func_spec`.
    ///
    /// Rewrites any intra-unit `OpKind::FuncCall` targeting a `public_syms` function into
    /// `hloml.direct_call` so importing units need no local `func.func` stub declarations.
    ///
    /// # Arguments
    /// * `func_spec` - Candidate optimized `hloml` [`FunctionSpec`].
    /// * `public_syms` - Exported `SymbolVisibility::Public` function symbols in the defining unit.
    ///
    /// # Returns
    /// `Some(InlinableHlomlSnippet)` when eligible for cross-module inlining, else `None`.
    #[must_use]
    pub fn try_from_module_fn(
        func_spec: &FunctionSpec,
        public_syms: &BTreeSet<String>,
    ) -> Option<Self> {
        if func_spec.debug.inline_policy == olang_mlir::builder::FunctionInlinePolicy::Never {
            return None;
        }
        let mut rewritten = func_spec.clone();
        let mut total_ops: u16 = 0;

        for blk in &mut rewritten.blocks {
            for op in &mut blk.ops {
                total_ops = total_ops.saturating_add(1);
                if total_ops > MAX_INLINEABLE_HLOML_OPS
                    || !rewrite_and_validate_snippet_op(&rewritten.sym_name, op, public_syms)
                {
                    return None;
                }
            }
        }
        Self::new(total_ops, rewritten).ok()
    }

    /// Attempts to extract a cost-bounded [`InlinableHlomlSnippet`] supporting multi-block
    /// base-case-guarded tail-recursive functions (`<= 24` ops) and functor body templates (`<= 64` ops).
    ///
    /// # Arguments
    /// * `func_spec` - Candidate optimized `hloml` [`FunctionSpec`].
    /// * `public_syms` - Exported `SymbolVisibility::Public` function symbols in the defining unit.
    ///
    /// # Returns
    /// `Some(InlinableHlomlSnippet)` when eligible for cross-module inlining, else `None`.
    #[must_use]
    pub fn try_from_export_or_functor_fn(
        func_spec: &FunctionSpec,
        public_syms: &BTreeSet<String>,
    ) -> Option<Self> {
        use olang_mlir::builder::{FunctionInlinePolicy, HlomlType};
        if func_spec.debug.inline_policy == FunctionInlinePolicy::Never {
            return None;
        }
        if let Some(non_rec) = Self::try_from_module_fn(func_spec, public_syms) {
            return Some(non_rec);
        }
        let is_functor_template = func_spec.arg_types == [MlirType::Hloml(HlomlType::Module)]
            && func_spec.ret_types == [MlirType::Hloml(HlomlType::Module)];
        let allow_guarded_self_rec =
            func_spec.blocks.len() >= 2 && public_syms.contains(func_spec.sym_name.as_str());
        if !is_functor_template && !allow_guarded_self_rec {
            return None;
        }
        let cap = if is_functor_template {
            MAX_FUNCTOR_INLINEABLE_HLOML_OPS
        } else {
            MAX_INLINEABLE_HLOML_OPS
        };
        let mut rewritten = func_spec.clone();
        let mut total_ops: u16 = 0;
        for blk in &mut rewritten.blocks {
            for op in &mut blk.ops {
                total_ops = total_ops.saturating_add(1);
                if total_ops > cap
                    || !rewrite_and_validate_snippet_op_ext(
                        &rewritten.sym_name,
                        op,
                        public_syms,
                        allow_guarded_self_rec,
                    )
                {
                    return None;
                }
            }
        }
        if total_ops == 0 {
            return None;
        }
        Some(Self {
            op_count: total_ops,
            func_spec: rewritten,
        })
    }

    /// Returns the verified `hloml` operation count (`1..=24` for functions, `1..=64` for functor templates).
    ///
    /// # Returns
    /// Operation count.
    #[must_use]
    pub const fn op_count(&self) -> u16 {
        self.op_count
    }

    /// Borrows the underlying self-contained `hloml` [`FunctionSpec`].
    ///
    /// # Returns
    /// Reference to [`FunctionSpec`].
    #[must_use]
    pub const fn func_spec(&self) -> &FunctionSpec {
        &self.func_spec
    }
}

/// Validates that `op` inside a candidate snippet is non-recursive and references no private symbols,
/// rewriting public `OpKind::FuncCall`s into `hloml.direct_call`.
///
/// # Arguments
/// * `self_sym` - Enclosing function symbol name.
/// * `op` - Mutable [`OpKind`] to inspect and normalize.
/// * `public_syms` - Public symbols exported by the defining compilation unit.
///
/// # Returns
/// `true` iff `op` is safe to inline across compilation units.
fn rewrite_and_validate_snippet_op(
    self_sym: &str,
    op: &mut OpKind,
    public_syms: &BTreeSet<String>,
) -> bool {
    rewrite_and_validate_snippet_op_ext(self_sym, op, public_syms, false)
}

/// Validates and normalizes `op` inside a candidate snippet, optionally rewriting guarded self-recursive
/// calls into `hloml.direct_call { callee = @self_sym }`.
///
/// # Arguments
/// * `self_sym` - Enclosing function symbol name.
/// * `op` - Mutable [`OpKind`] to inspect and normalize.
/// * `public_syms` - Public symbols exported by the defining compilation unit.
/// * `allow_self_direct` - Whether guarded self-recursion (`callee == self_sym`) is permitted.
///
/// # Returns
/// `true` iff `op` is safe to inline across compilation units.
fn rewrite_and_validate_snippet_op_ext(
    self_sym: &str,
    op: &mut OpKind,
    public_syms: &BTreeSet<String>,
    allow_self_direct: bool,
) -> bool {
    match op {
        OpKind::FuncCall {
            callee,
            args,
            results,
        } => {
            if (!allow_self_direct && callee == self_sym) || !public_syms.contains(callee.as_str())
            {
                return false;
            }
            let Some(&res) = results.first() else {
                return false;
            };
            let sym = callee.clone();
            let operands = args.clone();
            let mut attrs = vec![(String::from("callee"), MlirAttr::SymRef(sym.clone()))];
            if sym.ends_with("$unboxed") {
                attrs.push((
                    String::from("unboxed_abi"),
                    MlirAttr::Str(format_unboxed_call_abi_attr(&operands, res.ty)),
                ));
            }
            *op = OpKind::Generic {
                op_name: String::from("hloml.direct_call"),
                operands,
                results: vec![res],
                attrs,
            };
            true
        }
        OpKind::Generic { op_name, attrs, .. } => {
            if op_name == "hloml.make_rec_closures" {
                return false;
            }
            let is_direct_call = op_name == "hloml.direct_call";
            for (_, attr) in attrs {
                if let MlirAttr::SymRef(target) = attr
                    && ((!allow_self_direct && target == self_sym)
                        || (!is_direct_call && !public_syms.contains(target.as_str())))
                {
                    return false;
                }
            }
            true
        }
        OpKind::CfBr { .. }
        | OpKind::CfCondBr { .. }
        | OpKind::CfSwitch { .. }
        | OpKind::FuncReturn { .. } => true,
    }
}

/// Classifies whether an optimized `hloml` [`FunctionSpec`] is provably [`PurityFlag::PureNoEffects`].
///
/// # Arguments
/// * `func_spec` - Inspected `hloml` [`FunctionSpec`].
///
/// # Returns
/// [`PurityFlag::PureNoEffects`] when free of mutations, raises, effects, and impure calls.
#[must_use]
pub fn classify_hloml_fn_purity(func_spec: &FunctionSpec) -> PurityFlag {
    if func_spec.blocks.is_empty() {
        return PurityFlag::MayPerformEffects;
    }
    for blk in &func_spec.blocks {
        for op in &blk.ops {
            match op {
                OpKind::FuncCall { .. } => return PurityFlag::MayPerformEffects,
                OpKind::Generic { op_name, .. } => {
                    if !matches!(
                        op_name.as_str(),
                        "arith.constant"
                            | "hloml.const_unit"
                            | "hloml.const_bool"
                            | "hloml.const_char"
                            | "hloml.const_int"
                            | "hloml.const_float"
                            | "hloml.const_string"
                            | "hloml.int_neg"
                            | "hloml.int_add"
                            | "hloml.int_sub"
                            | "hloml.int_mul"
                            | "hloml.int_and"
                            | "hloml.int_or"
                            | "hloml.int_xor"
                            | "hloml.int_shl"
                            | "hloml.int_lshr"
                            | "hloml.int_ashr"
                            | "hloml.float_neg"
                            | "hloml.float_add"
                            | "hloml.float_sub"
                            | "hloml.float_mul"
                            | "hloml.float_div"
                            | "hloml.box_int32"
                            | "hloml.box_int64"
                            | "hloml.box_nativeint"
                            | "hloml.cmp"
                            | "hloml.construct_tuple"
                            | "hloml.construct_adt"
                            | "hloml.construct_record"
                            | "hloml.project_field"
                            | "hloml.read_tag"
                            | "hloml.read_exn_tag"
                            | "hloml.poly_var_make"
                            | "hloml.poly_var_hash"
                            | "hloml.make_closure"
                            | "hloml.pack_module"
                            | "hloml.unpack_module"
                            | "hloml.array_len"
                            | "hloml.box_val"
                            | "hloml.unbox_val"
                            | "hloml.switch_int"
                    ) {
                        return PurityFlag::MayPerformEffects;
                    }
                }
                OpKind::CfBr { .. }
                | OpKind::CfCondBr { .. }
                | OpKind::CfSwitch { .. }
                | OpKind::FuncReturn { .. } => {}
            }
        }
    }
    PurityFlag::PureNoEffects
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
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` iff zero symbols are registered in this table.
    ///
    /// # Returns
    /// `true` when empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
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

/// Complete `.ocmx` cross-module native optimization summary for one OCaml compilation unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OcmxSummary {
    /// Capitalized OCaml compilation unit name (e.g. `"Counter"`).
    pub unit_name: UpperIdent,
    /// Target triple for which the native object and summary were compiled.
    pub target_triple: TargetTriple,
    /// Optimization level used when compiling the unit.
    pub opt_level: OptimizationLevel,
    /// Exported value arity, ABI, purity, and optional `hloml` snippet table.
    pub exported_symbols: Vec<OcmxExportSymbol>,
    /// Statically allocated constant closures exported by the unit.
    pub constant_closures: Vec<ConstantClosureSummary>,
    /// Small inlineable functions eligible for cross-module inlining.
    pub inlineable_functions: Vec<InlineableFunctionSummary>,
}

impl OcmxSummary {
    /// Constructs an [`OcmxSummary`] from `exported_symbols`, automatically deriving
    /// [`ConstantClosureSummary`] descriptors and [`InlineableFunctionSummary`] entries.
    ///
    /// # Arguments
    /// * `unit_name` - Capitalized OCaml compilation unit name.
    /// * `target_triple` - Target triple.
    /// * `opt_level` - Active [`OptimizationLevel`].
    /// * `exported_symbols` - Exported symbol descriptors.
    ///
    /// # Returns
    /// Complete [`OcmxSummary`] with populated `constant_closures` and `inlineable_functions`.
    #[must_use]
    pub fn from_exports(
        unit_name: UpperIdent,
        target_triple: TargetTriple,
        opt_level: OptimizationLevel,
        exported_symbols: Vec<OcmxExportSymbol>,
    ) -> Self {
        let mut constant_closures = Vec::new();
        let mut inlineable_functions = Vec::new();
        for sym in &exported_symbols {
            let entry_str = sym.direct_entry_symbol.as_str();
            let fb_clos = sym.ocaml_name.clone();
            let clos_sym =
                NonEmptyText::new(format!("__olang_sclos_{entry_str}")).unwrap_or(fb_clos);
            let fb_code = sym.ocaml_name.clone();
            let code_sym = NonEmptyText::new(entry_str).unwrap_or(fb_code);
            constant_closures.push(ConstantClosureSummary {
                closure_symbol: clos_sym,
                code_pointer_symbol: code_sym.clone(),
                arity: sym.arity,
                captured_immediates: Vec::new(),
            });
            if let Some(snip) = &sym.inline_snippet {
                let fb_ir = sym.ocaml_name.clone();
                let ir_body = NonEmptyText::new(format!(
                    "hloml.func @{} ({} blocks, {} ops)",
                    snip.func_spec().sym_name,
                    snip.func_spec().blocks.len(),
                    snip.op_count()
                ))
                .unwrap_or(fb_ir);
                inlineable_functions.push(InlineableFunctionSummary {
                    direct_entry_symbol: code_sym,
                    arity: sym.arity,
                    instruction_cost: u32::from(snip.op_count()),
                    ir_body,
                });
            }
        }
        Self {
            unit_name,
            target_triple,
            opt_level,
            exported_symbols,
            constant_closures,
            inlineable_functions,
        }
    }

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
            buf.push(encode_call_abi_tag(sym.call_abi));
            buf.push(encode_purity_tag(sym.purity));
            let mut extras_mask = 0_u8;
            if sym.inline_snippet.is_some() {
                extras_mask |= 1_u8;
            }
            if sym.unboxed_worker.is_some() {
                extras_mask |= 2_u8;
            }
            if sym.class_layout.is_some() {
                extras_mask |= 4_u8;
            }
            buf.push(extras_mask);
            if let Some(snippet) = &sym.inline_snippet {
                buf.extend_from_slice(&snippet.op_count.to_le_bytes());
                encode_function_spec(&mut buf, &snippet.func_spec);
            }
            if let Some(uw) = &sym.unboxed_worker {
                encode_unboxed_worker_sig(&mut buf, uw);
            }
            if let Some(cls) = &sym.class_layout {
                encode_class_layout(&mut buf, cls);
            }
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

        let exported_symbols = cursor.read_exported_symbols()?;
        let constant_closures = cursor.read_constant_closures()?;
        let inlineable_functions = cursor.read_inlineable_functions()?;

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

/// Encodes [`DirectCallAbi`] as a 1-byte wire tag.
///
/// # Arguments
/// * `abi` - [`DirectCallAbi`] to serialize.
///
/// # Returns
/// Wire tag byte (`0`).
const fn encode_call_abi_tag(abi: DirectCallAbi) -> u8 {
    match abi {
        DirectCallAbi::PassesDomainStateFirst => 0,
    }
}

/// Decodes a 1-byte wire tag back into [`DirectCallAbi`].
///
/// # Arguments
/// * `path` - `.ocmx` path for error context.
/// * `tag` - Wire tag byte.
///
/// # Returns
/// Matching [`DirectCallAbi`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] if `tag != 0`.
fn decode_call_abi_tag(path: &Path, tag: u8) -> OlangResult<DirectCallAbi> {
    match tag {
        0 => Ok(DirectCallAbi::PassesDomainStateFirst),
        other => Err(OlangError::CmiSerialization {
            path: path.to_path_buf(),
            reason: format!("invalid .ocmx direct-call ABI tag {other}"),
        }),
    }
}

/// Serializes an [`OcmxUnboxedWorkerSig`] into `buf`.
///
/// # Arguments
/// * `buf` - Output byte buffer.
/// * `uw` - [`OcmxUnboxedWorkerSig`] to serialize.
fn encode_unboxed_worker_sig(buf: &mut Vec<u8>, uw: &OcmxUnboxedWorkerSig) {
    write_len_str(buf, uw.worker_symbol.as_str());
    write_u32_le(buf, len_u32(uw.param_abis.len()));
    for &pa in &uw.param_abis {
        buf.push(pa.encode_byte());
    }
    buf.push(uw.ret_abi.encode_byte());
}

/// Encodes [`PurityFlag`] as a 1-byte wire tag (`0` or `1`).
///
/// # Arguments
/// * `purity` - [`PurityFlag`] to serialize.
///
/// # Returns
/// Wire tag byte (`0` for `MayPerformEffects`, `1` for `PureNoEffects`).
const fn encode_purity_tag(purity: PurityFlag) -> u8 {
    match purity {
        PurityFlag::MayPerformEffects => 0,
        PurityFlag::PureNoEffects => 1,
    }
}

/// Decodes a 1-byte wire tag back into [`PurityFlag`].
///
/// # Arguments
/// * `path` - `.ocmx` path for error context.
/// * `tag` - Wire tag byte.
///
/// # Returns
/// Matching [`PurityFlag`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] if `tag > 1`.
fn decode_purity_tag(path: &Path, tag: u8) -> OlangResult<PurityFlag> {
    match tag {
        0 => Ok(PurityFlag::MayPerformEffects),
        1 => Ok(PurityFlag::PureNoEffects),
        other => Err(OlangError::CmiSerialization {
            path: path.to_path_buf(),
            reason: format!("invalid .ocmx purity tag {other}"),
        }),
    }
}

/// Serializes an [`SsaVal`] slice into `buf`.
///
/// # Arguments
/// * `buf` - Output byte buffer.
/// * `vals` - Slice of [`SsaVal`]s to write.
fn encode_ssa_slice(buf: &mut Vec<u8>, vals: &[SsaVal]) {
    write_u32_le(buf, len_u32(vals.len()));
    for v in vals {
        write_u32_le(buf, v.id);
        write_len_str(buf, v.ty.mlir_syntax());
    }
}

/// Serializes an [`MlirAttr`] into `buf`.
///
/// # Arguments
/// * `buf` - Output byte buffer.
/// * `attr` - [`MlirAttr`] to write.
fn encode_mlir_attr(buf: &mut Vec<u8>, attr: &MlirAttr) {
    match attr {
        MlirAttr::Flag(flag) => {
            buf.push(0_u8);
            let b = match flag {
                AttrFlag::Disabled => 0_u8,
                AttrFlag::Enabled => 1_u8,
            };
            buf.push(b);
        }
        MlirAttr::I8(v) => {
            buf.push(1_u8);
            let [b] = v.to_le_bytes();
            buf.push(b);
        }
        MlirAttr::I32(v) => {
            buf.push(2_u8);
            buf.extend_from_slice(&v.to_le_bytes());
        }
        MlirAttr::I64(v) => {
            buf.push(3_u8);
            buf.extend_from_slice(&v.to_le_bytes());
        }
        MlirAttr::F64Bits(bits) => {
            buf.push(4_u8);
            buf.extend_from_slice(&bits.to_le_bytes());
        }
        MlirAttr::Str(s) => {
            buf.push(5_u8);
            write_len_str(buf, s);
        }
        MlirAttr::SymRef(sym) => {
            buf.push(6_u8);
            write_len_str(buf, sym);
        }
        MlirAttr::DenseI64Array(items) => {
            buf.push(7_u8);
            write_u32_le(buf, len_u32(items.len()));
            for &x in items {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
}

/// Serializes a single [`OpKind`] into `buf`.
///
/// # Arguments
/// * `buf` - Output byte buffer.
/// * `op` - [`OpKind`] to write.
fn encode_op_kind(buf: &mut Vec<u8>, op: &OpKind) {
    match op {
        OpKind::Generic {
            op_name,
            operands,
            results,
            attrs,
        } => {
            buf.push(0_u8);
            write_len_str(buf, op_name);
            encode_ssa_slice(buf, operands);
            encode_ssa_slice(buf, results);
            write_u32_le(buf, len_u32(attrs.len()));
            for (k, v) in attrs {
                write_len_str(buf, k);
                encode_mlir_attr(buf, v);
            }
        }
        OpKind::CfBr { dest, args } => {
            buf.push(1_u8);
            write_u32_le(buf, dest.raw());
            encode_ssa_slice(buf, args);
        }
        OpKind::CfCondBr {
            cond,
            true_dest,
            true_args,
            false_dest,
            false_args,
        } => {
            buf.push(2_u8);
            write_u32_le(buf, cond.id);
            write_len_str(buf, cond.ty.mlir_syntax());
            write_u32_le(buf, true_dest.raw());
            encode_ssa_slice(buf, true_args);
            write_u32_le(buf, false_dest.raw());
            encode_ssa_slice(buf, false_args);
        }
        OpKind::FuncCall {
            callee,
            args,
            results,
        } => {
            buf.push(3_u8);
            write_len_str(buf, callee);
            encode_ssa_slice(buf, args);
            encode_ssa_slice(buf, results);
        }
        OpKind::FuncReturn { operands } => {
            buf.push(4_u8);
            encode_ssa_slice(buf, operands);
        }
        OpKind::CfSwitch {
            flag,
            default_dest,
            default_args,
            cases,
        } => {
            buf.push(5_u8);
            write_u32_le(buf, flag.id);
            write_len_str(buf, flag.ty.mlir_syntax());
            write_u32_le(buf, default_dest.raw());
            encode_ssa_slice(buf, default_args);
            write_u32_le(buf, len_u32(cases.len()));
            for (cv, c_dest, c_args) in cases {
                buf.extend_from_slice(&cv.to_le_bytes());
                write_u32_le(buf, c_dest.raw());
                encode_ssa_slice(buf, c_args);
            }
        }
    }
}

/// Serializes an [`OcmxClassLayout`] into `buf`.
///
/// # Arguments
/// * `buf` - Output byte buffer.
/// * `cls` - [`OcmxClassLayout`] to write.
fn encode_class_layout(buf: &mut Vec<u8>, cls: &OcmxClassLayout) {
    buf.extend_from_slice(&cls.runtime_param_count.to_le_bytes());
    write_u32_le(buf, len_u32(cls.ivar_names.len()));
    for ivar in &cls.ivar_names {
        write_len_str(buf, ivar);
    }
    buf.extend_from_slice(&cls.hidden_capture_count.to_le_bytes());
    write_len_str(buf, cls.prep_symbol.as_str());
    match &cls.init_symbol {
        None => buf.push(0_u8),
        Some(isym) => {
            buf.push(1_u8);
            write_len_str(buf, isym.as_str());
        }
    }
    write_u32_le(buf, len_u32(cls.methods.len()));
    for m in &cls.methods {
        write_len_str(buf, m.method_name.as_str());
        buf.extend_from_slice(&m.arity.get().to_le_bytes());
        write_len_str(buf, m.method_symbol.as_str());
        encode_function_spec(buf, &m.method_ir);
    }
}

/// Serializes a [`FunctionSpec`] into `buf`.
///
/// # Arguments
/// * `buf` - Output byte buffer.
/// * `spec` - [`FunctionSpec`] to write.
fn encode_function_spec(buf: &mut Vec<u8>, spec: &FunctionSpec) {
    write_len_str(buf, &spec.sym_name);
    let vis_tag = match spec.visibility {
        SymbolVisibility::Public => 0_u8,
        SymbolVisibility::Private => 1_u8,
    };
    buf.push(vis_tag);
    write_u32_le(buf, len_u32(spec.arg_types.len()));
    for &t in &spec.arg_types {
        write_len_str(buf, t.mlir_syntax());
    }
    write_u32_le(buf, len_u32(spec.ret_types.len()));
    for &t in &spec.ret_types {
        write_len_str(buf, t.mlir_syntax());
    }
    write_u32_le(buf, spec.num_ssa_vals);
    write_u32_le(buf, len_u32(spec.blocks.len()));
    for blk in &spec.blocks {
        encode_ssa_slice(buf, &blk.args);
        write_u32_le(buf, len_u32(blk.ops.len()));
        for op in &blk.ops {
            encode_op_kind(buf, op);
        }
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

    /// Reads a 4-byte little-endian `i32`.
    ///
    /// # Returns
    /// Decoded `i32`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on premature EOF.
    fn read_i32_le(&mut self) -> OlangResult<i32> {
        let slice = self.read_exact(4)?;
        let (quads, _) = slice.as_chunks::<4>();
        let arr = quads.first().copied().unwrap_or([0_u8; 4]);
        Ok(i32::from_le_bytes(arr))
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

    /// Reads an 8-byte little-endian `u64`.
    ///
    /// # Returns
    /// Decoded `u64`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on premature EOF.
    fn read_u64_le(&mut self) -> OlangResult<u64> {
        let slice = self.read_exact(8)?;
        let (octets, _) = slice.as_chunks::<8>();
        let arr = octets.first().copied().unwrap_or([0_u8; 8]);
        Ok(u64::from_le_bytes(arr))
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

    /// Reads a length-prefixed [`UncurriedSymbolName`].
    ///
    /// # Returns
    /// Validated [`UncurriedSymbolName`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on EOF, bad UTF-8, or invalid symbol text.
    fn read_uncurried_symbol(&mut self) -> OlangResult<UncurriedSymbolName> {
        let raw = self.read_str()?;
        UncurriedSymbolName::new(raw).map_err(|err| map_domain_to_cmi(self.path, &err))
    }

    /// Reads a 2-byte little-endian [`ExactArity`].
    ///
    /// # Returns
    /// Validated [`ExactArity`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on EOF or zero arity.
    fn read_arity(&mut self) -> OlangResult<ExactArity> {
        let raw = self.read_u16_le()?;
        ExactArity::new(raw).map_err(|err| map_domain_to_cmi(self.path, &err))
    }

    /// Reads a length-prefixed canonical [`MlirType`].
    ///
    /// # Returns
    /// Decoded [`MlirType`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on EOF, invalid UTF-8, or unknown MLIR type.
    fn read_mlir_type(&mut self) -> OlangResult<MlirType> {
        let raw = self.read_str()?;
        MlirType::from_mlir_syntax(raw).ok_or_else(|| OlangError::CmiSerialization {
            path: self.path.to_path_buf(),
            reason: format!("unknown MLIR type '{raw}' in .ocmx snippet"),
        })
    }

    /// Reads an [`SsaVal`] vector.
    ///
    /// # Returns
    /// Decoded [`SsaVal`] vector.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on truncation or invalid [`MlirType`].
    fn read_ssa_vec(&mut self) -> OlangResult<Vec<SsaVal>> {
        let count = self.read_count()?;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let id = self.read_u32_le()?;
            let ty = self.read_mlir_type()?;
            out.push(SsaVal { id, ty });
        }
        Ok(out)
    }

    /// Reads a single [`MlirAttr`].
    ///
    /// # Returns
    /// Decoded [`MlirAttr`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on truncation or unknown attribute tag.
    fn read_mlir_attr(&mut self) -> OlangResult<MlirAttr> {
        let tag = self.read_u8()?;
        match tag {
            0 => {
                let raw_flag = self.read_u8()?;
                let flag = match raw_flag {
                    0 => AttrFlag::Disabled,
                    1 => AttrFlag::Enabled,
                    other => {
                        return Err(OlangError::CmiSerialization {
                            path: self.path.to_path_buf(),
                            reason: format!("invalid AttrFlag wire byte {other}"),
                        });
                    }
                };
                Ok(MlirAttr::Flag(flag))
            }
            1 => Ok(MlirAttr::I8(i8::from_le_bytes([self.read_u8()?]))),
            2 => Ok(MlirAttr::I32(self.read_i32_le()?)),
            3 => Ok(MlirAttr::I64(self.read_i64_le()?)),
            4 => Ok(MlirAttr::F64Bits(self.read_u64_le()?)),
            5 => Ok(MlirAttr::Str(self.read_str()?.to_owned())),
            6 => Ok(MlirAttr::SymRef(self.read_str()?.to_owned())),
            7 => {
                let count = self.read_count()?;
                let mut items = Vec::with_capacity(count);
                for _ in 0..count {
                    items.push(self.read_i64_le()?);
                }
                Ok(MlirAttr::DenseI64Array(items))
            }
            other => Err(OlangError::CmiSerialization {
                path: self.path.to_path_buf(),
                reason: format!("invalid MlirAttr wire tag {other} in .ocmx snippet"),
            }),
        }
    }

    /// Reads a single [`OpKind`].
    ///
    /// # Returns
    /// Decoded [`OpKind`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on truncation or unknown opcode tag.
    fn read_op_kind(&mut self) -> OlangResult<OpKind> {
        let tag = self.read_u8()?;
        match tag {
            0 => {
                let op_name = self.read_str()?.to_owned();
                let operands = self.read_ssa_vec()?;
                let results = self.read_ssa_vec()?;
                let attr_count = self.read_count()?;
                let mut attrs = Vec::with_capacity(attr_count);
                for _ in 0..attr_count {
                    let key = self.read_str()?.to_owned();
                    let val = self.read_mlir_attr()?;
                    attrs.push((key, val));
                }
                Ok(OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    attrs,
                })
            }
            1 => {
                let dest = BlockId::new(self.read_u32_le()?);
                let args = self.read_ssa_vec()?;
                Ok(OpKind::CfBr { dest, args })
            }
            2 => {
                let cond_id = self.read_u32_le()?;
                let cond_ty = self.read_mlir_type()?;
                let true_dest = BlockId::new(self.read_u32_le()?);
                let true_args = self.read_ssa_vec()?;
                let false_dest = BlockId::new(self.read_u32_le()?);
                let false_args = self.read_ssa_vec()?;
                Ok(OpKind::CfCondBr {
                    cond: SsaVal {
                        id: cond_id,
                        ty: cond_ty,
                    },
                    true_dest,
                    true_args,
                    false_dest,
                    false_args,
                })
            }
            3 => {
                let callee = self.read_str()?.to_owned();
                let args = self.read_ssa_vec()?;
                let results = self.read_ssa_vec()?;
                Ok(OpKind::FuncCall {
                    callee,
                    args,
                    results,
                })
            }
            4 => {
                let operands = self.read_ssa_vec()?;
                Ok(OpKind::FuncReturn { operands })
            }
            5 => {
                let flag_id = self.read_u32_le()?;
                let flag_ty = self.read_mlir_type()?;
                let default_dest = BlockId::new(self.read_u32_le()?);
                let default_args = self.read_ssa_vec()?;
                let case_count = self.read_count()?;
                let mut cases = Vec::with_capacity(case_count);
                for _ in 0..case_count {
                    let cv = self.read_i64_le()?;
                    let c_dest = BlockId::new(self.read_u32_le()?);
                    let c_args = self.read_ssa_vec()?;
                    cases.push((cv, c_dest, c_args));
                }
                Ok(OpKind::CfSwitch {
                    flag: SsaVal {
                        id: flag_id,
                        ty: flag_ty,
                    },
                    default_dest,
                    default_args,
                    cases,
                })
            }
            other => Err(OlangError::CmiSerialization {
                path: self.path.to_path_buf(),
                reason: format!("invalid OpKind wire tag {other} in .ocmx snippet"),
            }),
        }
    }

    /// Reads an inlineable [`FunctionSpec`] from the binary `.ocmx` cursor.
    ///
    /// # Returns
    /// Decoded [`FunctionSpec`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on truncation or invalid visibility/type/opcode tags.
    fn read_function_spec(&mut self) -> OlangResult<FunctionSpec> {
        let sym_name = self.read_str()?.to_owned();
        let vis_raw = self.read_u8()?;
        let visibility = match vis_raw {
            0 => SymbolVisibility::Public,
            1 => SymbolVisibility::Private,
            other => {
                return Err(OlangError::CmiSerialization {
                    path: self.path.to_path_buf(),
                    reason: format!("invalid SymbolVisibility wire tag {other}"),
                });
            }
        };
        let arg_count = self.read_count()?;
        let mut arg_types = Vec::with_capacity(arg_count);
        for _ in 0..arg_count {
            arg_types.push(self.read_mlir_type()?);
        }
        let ret_count = self.read_count()?;
        let mut ret_types = Vec::with_capacity(ret_count);
        for _ in 0..ret_count {
            ret_types.push(self.read_mlir_type()?);
        }
        let num_ssa_vals = self.read_u32_le()?;
        let blk_count = self.read_count()?;
        let mut blocks = Vec::with_capacity(blk_count);
        for _ in 0..blk_count {
            let args = self.read_ssa_vec()?;
            let op_count = self.read_count()?;
            let mut ops = Vec::with_capacity(op_count);
            for _ in 0..op_count {
                ops.push(self.read_op_kind()?);
            }
            blocks.push(BlockSpec { args, ops });
        }
        Ok(FunctionSpec {
            sym_name,
            visibility,
            arg_types,
            ret_types,
            blocks,
            num_ssa_vals,
            debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        })
    }

    /// Reads the `exported_symbols` section from the `.ocmx` payload.
    ///
    /// # Returns
    /// Decoded [`OcmxExportSymbol`] vector.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on truncation or invalid fields.
    fn read_exported_symbols(&mut self) -> OlangResult<Vec<OcmxExportSymbol>> {
        let sym_count = self.read_count()?;
        let mut exported_symbols = Vec::with_capacity(sym_count);
        for _ in 0..sym_count {
            let ocaml_name = self.read_non_empty_text()?;
            let arity = self.read_arity()?;
            let direct_entry_symbol = self.read_uncurried_symbol()?;
            let abi_tag = self.read_u8()?;
            let call_abi = decode_call_abi_tag(self.path, abi_tag)?;
            let purity_tag = self.read_u8()?;
            let purity = decode_purity_tag(self.path, purity_tag)?;
            let extras_mask = self.read_u8()?;
            if extras_mask > 7 {
                return Err(OlangError::CmiSerialization {
                    path: self.path.to_path_buf(),
                    reason: format!("invalid .ocmx snippet presence tag {extras_mask}"),
                });
            }
            let inline_snippet = if (extras_mask & 1) != 0 {
                Some(self.read_inline_snippet()?)
            } else {
                None
            };
            let unboxed_worker = if (extras_mask & 2) != 0 {
                Some(self.read_unboxed_worker_sig()?)
            } else {
                None
            };
            let class_layout = if (extras_mask & 4) != 0 {
                Some(self.read_class_layout()?)
            } else {
                None
            };
            exported_symbols.push(OcmxExportSymbol {
                ocaml_name,
                arity,
                direct_entry_symbol,
                call_abi,
                purity,
                inline_snippet,
                unboxed_worker,
                class_layout,
            });
        }
        Ok(exported_symbols)
    }

    /// Reads an [`InlinableHlomlSnippet`] (`op_count` + `FunctionSpec`) from the `.ocmx` payload.
    ///
    /// # Returns
    /// Decoded [`InlinableHlomlSnippet`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on truncation or invalid snippet bounds.
    fn read_inline_snippet(&mut self) -> OlangResult<InlinableHlomlSnippet> {
        use olang_mlir::builder::HlomlType;
        let op_count = self.read_u16_le()?;
        let func_spec = self.read_function_spec()?;
        let is_functor = func_spec.arg_types == [MlirType::Hloml(HlomlType::Module)]
            && func_spec.ret_types == [MlirType::Hloml(HlomlType::Module)];
        let max_ops = if is_functor {
            MAX_FUNCTOR_INLINEABLE_HLOML_OPS
        } else {
            MAX_INLINEABLE_HLOML_OPS
        };
        if op_count == 0 || op_count > max_ops || func_spec.blocks.is_empty() {
            return Err(OlangError::CmiSerialization {
                path: self.path.to_path_buf(),
                reason: format!(
                    "invalid .ocmx snippet bounds op_count={op_count}, blocks={}",
                    func_spec.blocks.len()
                ),
            });
        }
        Ok(InlinableHlomlSnippet {
            op_count,
            func_spec,
        })
    }

    /// Reads an [`OcmxUnboxedWorkerSig`] from the `.ocmx` payload.
    ///
    /// # Returns
    /// Decoded [`OcmxUnboxedWorkerSig`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on truncation or invalid scalar ABI tags.
    fn read_unboxed_worker_sig(&mut self) -> OlangResult<OcmxUnboxedWorkerSig> {
        let worker_symbol = self.read_uncurried_symbol()?;
        let p_cnt = self.read_count()?;
        let mut param_abis = Vec::with_capacity(p_cnt);
        for _ in 0..p_cnt {
            let b = self.read_u8()?;
            param_abis.push(OcmxScalarAbi::decode_byte(self.path, b)?);
        }
        let r_b = self.read_u8()?;
        let ret_abi = OcmxScalarAbi::decode_byte(self.path, r_b)?;
        Ok(OcmxUnboxedWorkerSig {
            worker_symbol,
            param_abis,
            ret_abi,
        })
    }

    /// Reads an [`OcmxClassLayout`] from the `.ocmx` payload.
    ///
    /// # Returns
    /// Decoded [`OcmxClassLayout`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on truncation or invalid class layout fields.
    fn read_class_layout(&mut self) -> OlangResult<OcmxClassLayout> {
        let runtime_param_count = self.read_u16_le()?;
        let ivar_cnt = self.read_count()?;
        let mut ivar_names = Vec::with_capacity(ivar_cnt);
        for _ in 0..ivar_cnt {
            ivar_names.push(self.read_str()?.to_owned());
        }
        let hidden_capture_count = self.read_u16_le()?;
        let prep_symbol = self.read_uncurried_symbol()?;
        let init_flag = self.read_u8()?;
        let init_symbol = match init_flag {
            0 => None,
            1 => Some(self.read_uncurried_symbol()?),
            other => {
                return Err(OlangError::CmiSerialization {
                    path: self.path.to_path_buf(),
                    reason: format!("invalid .ocmx class init_symbol flag {other}"),
                });
            }
        };
        let meth_cnt = self.read_count()?;
        let mut methods = Vec::with_capacity(meth_cnt);
        for _ in 0..meth_cnt {
            let method_name = self.read_non_empty_text()?;
            let arity = self.read_arity()?;
            let method_symbol = self.read_uncurried_symbol()?;
            let method_ir = self.read_function_spec()?;
            methods.push(OcmxClassMethod {
                method_name,
                arity,
                method_symbol,
                method_ir,
            });
        }
        Ok(OcmxClassLayout {
            runtime_param_count,
            ivar_names,
            hidden_capture_count,
            prep_symbol,
            init_symbol,
            methods,
        })
    }

    /// Reads the `constant_closures` section from the `.ocmx` payload.
    ///
    /// # Returns
    /// Decoded [`ConstantClosureSummary`] vector.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on truncation or invalid fields.
    fn read_constant_closures(&mut self) -> OlangResult<Vec<ConstantClosureSummary>> {
        let clos_count = self.read_count()?;
        let mut constant_closures = Vec::with_capacity(clos_count);
        for _ in 0..clos_count {
            let closure_symbol = self.read_non_empty_text()?;
            let code_pointer_symbol = self.read_non_empty_text()?;
            let arity = self.read_arity()?;
            let imm_count = self.read_count()?;
            let mut captured_immediates = Vec::with_capacity(imm_count);
            for _ in 0..imm_count {
                captured_immediates.push(self.read_i64_le()?);
            }
            constant_closures.push(ConstantClosureSummary {
                closure_symbol,
                code_pointer_symbol,
                arity,
                captured_immediates,
            });
        }
        Ok(constant_closures)
    }

    /// Reads the `inlineable_functions` section from the `.ocmx` payload.
    ///
    /// # Returns
    /// Decoded [`InlineableFunctionSummary`] vector.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on truncation or invalid fields.
    fn read_inlineable_functions(&mut self) -> OlangResult<Vec<InlineableFunctionSummary>> {
        let inline_count = self.read_count()?;
        let mut inlineable_functions = Vec::with_capacity(inline_count);
        for _ in 0..inline_count {
            let direct_entry_symbol = self.read_non_empty_text()?;
            let arity = self.read_arity()?;
            let instruction_cost = self.read_u32_le()?;
            let ir_body = self.read_non_empty_text()?;
            inlineable_functions.push(InlineableFunctionSummary {
                direct_entry_symbol,
                arity,
                instruction_cost,
                ir_body,
            });
        }
        Ok(inlineable_functions)
    }
}
