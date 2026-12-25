// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Deterministic `.ocmx` v1 binary wire encoder and bounds-checked `OcmxCursor` decoder.

use super::snippet::{DirectCallAbi, InlinableHlomlSnippet, PurityFlag};
use super::{
    ConstantClosureSummary, ExactArity, InlineableFunctionSummary,
    MAX_FUNCTOR_INLINEABLE_HLOML_OPS, MAX_INLINEABLE_HLOML_OPS, OcmxClassLayout, OcmxClassMethod,
    OcmxExportSymbol, OcmxScalarAbi, OcmxUnboxedWorkerSig, UncurriedSymbolName,
};
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::BlockId;
use olang_mlir::builder::BlockSpec;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;
use olang_types::compiler::OptimizationLevel;
use olang_types::paths::NonEmptyText;
use std::path::Path;

/// Converts a `usize` collection length to `u32` saturating at `u32::MAX`.
///
/// # Arguments
/// * `len` - Slice or vector length.
///
/// # Returns
/// Saturating `u32` length.
pub(super) fn len_u32(len: usize) -> u32 {
    u32::try_from(len).unwrap_or(u32::MAX)
}

/// Appends a little-endian `u32` word to `buf`.
///
/// # Arguments
/// * `buf` - Output byte buffer.
/// * `val` - `u32` value to write.
pub(super) fn write_u32_le(buf: &mut Vec<u8>, val: u32) {
    buf.extend_from_slice(&val.to_le_bytes());
}

/// Appends a `u32`-length-prefixed UTF-8 string slice to `buf`.
///
/// # Arguments
/// * `buf` - Output byte buffer.
/// * `s` - UTF-8 string to serialize.
pub(super) fn write_len_str(buf: &mut Vec<u8>, s: &str) {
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
pub(super) const fn encode_opt_level_tag(opt_level: OptimizationLevel) -> u8 {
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
pub(super) fn decode_opt_level_tag(path: &Path, tag: u8) -> OlangResult<OptimizationLevel> {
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
pub(super) const fn encode_call_abi_tag(abi: DirectCallAbi) -> u8 {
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
pub(super) fn decode_call_abi_tag(path: &Path, tag: u8) -> OlangResult<DirectCallAbi> {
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
pub(super) fn encode_unboxed_worker_sig(buf: &mut Vec<u8>, uw: &OcmxUnboxedWorkerSig) {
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
pub(super) const fn encode_purity_tag(purity: PurityFlag) -> u8 {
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
pub(super) fn decode_purity_tag(path: &Path, tag: u8) -> OlangResult<PurityFlag> {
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
pub(super) fn encode_ssa_slice(buf: &mut Vec<u8>, vals: &[SsaVal]) {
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
pub(super) fn encode_mlir_attr(buf: &mut Vec<u8>, attr: &MlirAttr) {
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
pub(super) fn encode_op_kind(buf: &mut Vec<u8>, op: &OpKind) {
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
pub(super) fn encode_class_layout(buf: &mut Vec<u8>, cls: &OcmxClassLayout) {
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
pub(super) fn encode_function_spec(buf: &mut Vec<u8>, spec: &FunctionSpec) {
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
pub(super) fn map_domain_to_cmi(path: &Path, err: &OlangError) -> OlangError {
    OlangError::CmiSerialization {
        path: path.to_path_buf(),
        reason: err.to_string(),
    }
}

/// Stateful bounds-checked cursor over an `.ocmx` binary payload slice.
pub(super) struct OcmxCursor<'a> {
    /// Artifact path for error reporting.
    pub(super) path: &'a Path,
    /// Borrowed `.ocmx` payload bytes.
    pub(super) buf: &'a [u8],
    /// Current byte read offset within `buf`.
    pub(super) pos: usize,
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
    pub(super) fn read_exact(&mut self, len: usize) -> OlangResult<&'a [u8]> {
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
    pub(super) fn read_u8(&mut self) -> OlangResult<u8> {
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
    pub(super) fn read_u16_le(&mut self) -> OlangResult<u16> {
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
    pub(super) fn read_i32_le(&mut self) -> OlangResult<i32> {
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
    pub(super) fn read_u32_le(&mut self) -> OlangResult<u32> {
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
    pub(super) fn read_u64_le(&mut self) -> OlangResult<u64> {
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
    pub(super) fn read_i64_le(&mut self) -> OlangResult<i64> {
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
    pub(super) fn read_count(&mut self) -> OlangResult<usize> {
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
    pub(super) fn read_str(&mut self) -> OlangResult<&'a str> {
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
    pub(super) fn read_non_empty_text(&mut self) -> OlangResult<NonEmptyText> {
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
    pub(super) fn read_uncurried_symbol(&mut self) -> OlangResult<UncurriedSymbolName> {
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
    pub(super) fn read_arity(&mut self) -> OlangResult<ExactArity> {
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
    pub(super) fn read_mlir_type(&mut self) -> OlangResult<MlirType> {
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
    pub(super) fn read_ssa_vec(&mut self) -> OlangResult<Vec<SsaVal>> {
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
    pub(super) fn read_mlir_attr(&mut self) -> OlangResult<MlirAttr> {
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
    pub(super) fn read_op_kind(&mut self) -> OlangResult<OpKind> {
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
    pub(super) fn read_function_spec(&mut self) -> OlangResult<FunctionSpec> {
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
    pub(super) fn read_exported_symbols(&mut self) -> OlangResult<Vec<OcmxExportSymbol>> {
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
    pub(super) fn read_inline_snippet(&mut self) -> OlangResult<InlinableHlomlSnippet> {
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
    pub(super) fn read_unboxed_worker_sig(&mut self) -> OlangResult<OcmxUnboxedWorkerSig> {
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
    pub(super) fn read_class_layout(&mut self) -> OlangResult<OcmxClassLayout> {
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
    pub(super) fn read_constant_closures(&mut self) -> OlangResult<Vec<ConstantClosureSummary>> {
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
    pub(super) fn read_inlineable_functions(
        &mut self,
    ) -> OlangResult<Vec<InlineableFunctionSummary>> {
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
