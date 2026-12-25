// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Binary `OLANGBC\x01` wire serializer and bounds-checked reader for bytecode units.

use olang_error::{OlangError, OlangResult};

use super::{BcConst, BcFunction, BcPattern, BinaryOp, BytecodeUnit, Instr, UnaryOp, bc_err};

/// Strips an optional `#!...` first line before `OLANGBC\x01`.
///
/// # Arguments
/// * `bytes` - Input byte slice.
///
/// # Returns
/// Byte slice beginning after the `#!...` newline if present, otherwise `bytes`.
pub(super) fn strip_optional_shebang_bytes(bytes: &[u8]) -> &[u8] {
    if bytes.starts_with(b"#!")
        && let Some(nl_pos) = bytes.iter().position(|&b| b == b'\n')
    {
        return bytes.get(nl_pos.saturating_add(1)..).unwrap_or(&[]);
    }
    bytes
}

/// Converts a `usize` length into `u32` saturating at `u32::MAX`.
///
/// # Arguments
/// * `len` - Length value.
///
/// # Returns
/// Saturated `u32`.
pub(super) fn len_to_u32(len: usize) -> u32 {
    u32::try_from(len).unwrap_or(u32::MAX)
}

/// Appends a little-endian `u16` to `buf`.
///
/// # Arguments
/// * `buf` - Destination buffer.
/// * `val` - Value to write.
fn write_u16(buf: &mut Vec<u8>, val: u16) {
    buf.extend_from_slice(&val.to_le_bytes());
}

/// Appends a little-endian `u32` to `buf`.
///
/// # Arguments
/// * `buf` - Destination buffer.
/// * `val` - Value to write.
pub(super) fn write_u32(buf: &mut Vec<u8>, val: u32) {
    buf.extend_from_slice(&val.to_le_bytes());
}

/// Appends a length-prefixed UTF-8 string to `buf`.
///
/// # Arguments
/// * `buf` - Destination buffer.
/// * `s` - String slice to write.
fn write_str(buf: &mut Vec<u8>, s: &str) {
    write_u32(buf, len_to_u32(s.len()));
    buf.extend_from_slice(s.as_bytes());
}

/// Encodes a [`BytecodeUnit`] into `buf`.
///
/// # Arguments
/// * `buf` - Destination buffer.
/// * `unit` - Unit to serialize.
pub(super) fn encode_unit(buf: &mut Vec<u8>, unit: &BytecodeUnit) {
    write_str(buf, &unit.unit_name);
    write_str(buf, &unit.source_file);
    write_str(buf, &unit.canonical_signature);
    write_u32(buf, len_to_u32(unit.assumptions.len()));
    for (mname, digest) in &unit.assumptions {
        write_str(buf, mname);
        buf.extend_from_slice(digest);
    }
    write_u32(buf, len_to_u32(unit.exports.len()));
    for (sname, arity) in &unit.exports {
        write_str(buf, sname);
        write_u16(buf, *arity);
    }
    write_u32(buf, len_to_u32(unit.constants.len()));
    for c in &unit.constants {
        encode_const(buf, c);
    }
    write_u32(buf, len_to_u32(unit.functions.len()));
    for f in &unit.functions {
        encode_function(buf, f);
    }
}

/// Encodes a [`BcConst`] into `buf`.
///
/// # Arguments
/// * `buf` - Destination buffer.
/// * `c` - Constant entry.
fn encode_const(buf: &mut Vec<u8>, c: &BcConst) {
    match c {
        BcConst::Unit => buf.push(0),
        BcConst::Bool(b) => {
            buf.push(1);
            buf.push(u8::from(*b));
        }
        BcConst::Int(n) => {
            buf.push(2);
            buf.extend_from_slice(&n.to_le_bytes());
        }
        BcConst::FloatBits(bits) => {
            buf.push(3);
            buf.extend_from_slice(&bits.to_le_bytes());
        }
        BcConst::Char(ch) => {
            buf.push(4);
            buf.push(*ch);
        }
        BcConst::String(s) => {
            buf.push(5);
            write_str(buf, s);
        }
        BcConst::Int32(n) => {
            buf.push(6);
            buf.extend_from_slice(&n.to_le_bytes());
        }
        BcConst::Int64(n) => {
            buf.push(7);
            buf.extend_from_slice(&n.to_le_bytes());
        }
        BcConst::Nativeint(n) => {
            buf.push(8);
            buf.extend_from_slice(&n.to_le_bytes());
        }
    }
}

/// Encodes an optional sub-pattern (`0` for `None`, `1` + encoded pattern for `Some`).
///
/// # Arguments
/// * `buf` - Destination buffer.
/// * `payload` - Optional sub-pattern.
fn encode_opt_pattern(buf: &mut Vec<u8>, payload: Option<&BcPattern>) {
    match payload {
        None => buf.push(0),
        Some(inner) => {
            buf.push(1);
            encode_pattern(buf, inner);
        }
    }
}

/// Encodes a [`BcPattern`] recursively into `buf`.
///
/// # Arguments
/// * `buf` - Destination buffer.
/// * `pat` - Pattern tree.
fn encode_pattern(buf: &mut Vec<u8>, pat: &BcPattern) {
    match pat {
        BcPattern::Wildcard => buf.push(0),
        BcPattern::Bind(slot) => {
            buf.push(1);
            write_u16(buf, *slot);
        }
        BcPattern::Alias(inner, slot) => {
            buf.push(2);
            encode_pattern(buf, inner);
            write_u16(buf, *slot);
        }
        BcPattern::Const(c) => {
            buf.push(3);
            encode_const(buf, c);
        }
        BcPattern::Interval(lo, hi) => {
            buf.push(4);
            encode_const(buf, lo);
            encode_const(buf, hi);
        }
        BcPattern::Tuple(items) => {
            buf.push(5);
            write_u32(buf, len_to_u32(items.len()));
            for p in items {
                encode_pattern(buf, p);
            }
        }
        BcPattern::Variant { tag, payload } => {
            buf.push(6);
            write_str(buf, tag);
            encode_opt_pattern(buf, payload.as_deref());
        }
        BcPattern::Record(fields) => {
            buf.push(7);
            write_u32(buf, len_to_u32(fields.len()));
            for (fname, fpat) in fields {
                write_str(buf, fname);
                encode_pattern(buf, fpat);
            }
        }
        BcPattern::Array(elems) => {
            buf.push(8);
            write_u32(buf, len_to_u32(elems.len()));
            for p in elems {
                encode_pattern(buf, p);
            }
        }
        BcPattern::Or(left, right) => {
            buf.push(9);
            encode_pattern(buf, left);
            encode_pattern(buf, right);
        }
        BcPattern::ExtVariant {
            tag,
            ctor_slot,
            payload,
        } => {
            buf.push(10);
            write_str(buf, tag);
            write_u16(buf, *ctor_slot);
            encode_opt_pattern(buf, payload.as_deref());
        }
    }
}

/// Encodes a [`BcFunction`] into `buf`.
///
/// # Arguments
/// * `buf` - Destination buffer.
/// * `func` - Compiled function.
fn encode_function(buf: &mut Vec<u8>, func: &BcFunction) {
    write_str(buf, &func.name);
    write_u16(buf, func.arity);
    write_u32(buf, len_to_u32(func.code.len()));
    for &instr in &func.code {
        encode_instr(buf, instr);
    }
    write_u32(buf, len_to_u32(func.line_table.len()));
    for &ln in &func.line_table {
        write_u32(buf, ln);
    }
    write_u32(buf, len_to_u32(func.patterns.len()));
    for pat in &func.patterns {
        encode_pattern(buf, pat);
    }
    write_u32(buf, len_to_u32(func.local_names.len()));
    for (slot, name) in &func.local_names {
        write_u16(buf, *slot);
        write_str(buf, name);
    }
}

/// Wire payload shape of an encoded [`Instr`].
#[derive(Clone, Copy)]
enum InstrWire {
    /// Opcode with no immediate operand.
    Op(u8),
    /// Opcode followed by a 1-byte sub-opcode tag.
    OpU8(u8, u8),
    /// Opcode followed by a `u16` little-endian operand.
    OpU16(u8, u16),
    /// Opcode followed by a `u32` little-endian operand.
    OpU32(u8, u32),
    /// Opcode followed by a `u32` and a `u16` little-endian operand.
    OpU32U16(u8, u32, u16),
    /// Opcode followed by two `u32` little-endian operands.
    OpU32U32(u8, u32, u32),
}

/// Maps an [`Instr`] to its wire representation.
///
/// # Arguments
/// * `instr` - Instruction to classify.
///
/// # Returns
/// [`InstrWire`] descriptor.
const fn instr_to_wire(instr: Instr) -> InstrWire {
    match instr {
        Instr::Const(idx) => InstrWire::OpU32(0, idx),
        Instr::Pop => InstrWire::Op(1),
        Instr::Dup => InstrWire::Op(2),
        Instr::LoadLocal(s) => InstrWire::OpU16(3, s),
        Instr::StoreLocal(s) => InstrWire::OpU16(4, s),
        Instr::LoadCapture(s) => InstrWire::OpU16(5, s),
        Instr::LoadGlobal(idx) => InstrWire::OpU32(6, idx),
        Instr::StoreGlobal(idx) => InstrWire::OpU32(7, idx),
        Instr::MakeClosure {
            func_id,
            capture_count,
        } => InstrWire::OpU32U16(8, func_id, capture_count),
        Instr::Call(argc) => InstrWire::OpU16(9, argc),
        Instr::Return => InstrWire::Op(10),
        Instr::Jump(pc) => InstrWire::OpU32(11, pc),
        Instr::JumpIfFalse(pc) => InstrWire::OpU32(12, pc),
        Instr::UnaryOp(op) => InstrWire::OpU8(13, op.to_tag()),
        Instr::BinaryOp(op) => InstrWire::OpU8(14, op.to_tag()),
        Instr::MakeTuple(n) => InstrWire::OpU16(15, n),
        Instr::MakeVariantNullary(idx) => InstrWire::OpU32(16, idx),
        Instr::MakeVariantUnary(idx) => InstrWire::OpU32(17, idx),
        Instr::MakeRecord(n) => InstrWire::OpU16(18, n),
        Instr::UpdateRecord(n) => InstrWire::OpU16(19, n),
        Instr::GetField(idx) => InstrWire::OpU32(20, idx),
        Instr::SetField(idx) => InstrWire::OpU32(21, idx),
        Instr::MakeArray(n) => InstrWire::OpU16(22, n),
        Instr::ArrayGet => InstrWire::Op(23),
        Instr::ArraySet => InstrWire::Op(24),
        Instr::MakeModule(n) => InstrWire::OpU16(25, n),
        Instr::OpenModule => InstrWire::Op(26),
        Instr::MakeLazy => InstrWire::Op(27),
        Instr::ForceLazy => InstrWire::Op(28),
        Instr::TryMatch { pat_idx, fail_pc } => InstrWire::OpU32U32(29, pat_idx, fail_pc),
        Instr::PushTrap(pc) => InstrWire::OpU32(30, pc),
        Instr::PopTrap => InstrWire::Op(31),
        Instr::Raise => InstrWire::Op(32),
        Instr::HandleEffects => InstrWire::Op(33),
        Instr::PerformEffect => InstrWire::Op(34),
        Instr::TailCall(argc) => InstrWire::OpU16(35, argc),
        Instr::TailCallMethod {
            method_const,
            arg_count,
        } => InstrWire::OpU32U16(36, method_const, arg_count),
        Instr::SendMethod {
            method_const,
            arg_count,
        } => InstrWire::OpU32U16(37, method_const, arg_count),
        Instr::SuperSendMethod {
            method_const,
            arg_count,
        } => InstrWire::OpU32U16(38, method_const, arg_count),
        Instr::MakeObject(cid) => InstrWire::OpU32(39, cid),
        Instr::MergeParentObject => InstrWire::Op(40),
        Instr::MakeSuperView => InstrWire::Op(41),
        Instr::SetObjMethod(idx) => InstrWire::OpU32(42, idx),
        Instr::GetObjField(idx) => InstrWire::OpU32(43, idx),
        Instr::SetObjField(idx) => InstrWire::OpU32(44, idx),
        Instr::LoadObjFieldOrGlobal(idx) => InstrWire::OpU32(45, idx),
        Instr::CloneObject(n) => InstrWire::OpU16(46, n),
        Instr::InstantiateClass => InstrWire::Op(47),
        Instr::AllocExtCtor(idx) => InstrWire::OpU32(48, idx),
        Instr::LoadExtCtor(idx) => InstrWire::OpU32(49, idx),
        Instr::LoadExtCtorFromModule(idx) => InstrWire::OpU32(50, idx),
        Instr::LoadScopedExtCtor(idx) => InstrWire::OpU32(51, idx),
        Instr::MakeExtVariantNullary => InstrWire::Op(52),
        Instr::MakeExtVariantUnary => InstrWire::Op(53),
        Instr::MergeModules => InstrWire::Op(54),
        Instr::SealModule(n) => InstrWire::OpU16(55, n),
        Instr::LoadScopedGlobal(idx) => InstrWire::OpU32(56, idx),
        Instr::ResolveExternal { sym_const, arity } => InstrWire::OpU32U16(57, sym_const, arity),
    }
}

/// Encodes a single [`Instr`] into `buf`.
///
/// # Arguments
/// * `buf` - Destination buffer.
/// * `instr` - Instruction to encode.
fn encode_instr(buf: &mut Vec<u8>, instr: Instr) {
    match instr_to_wire(instr) {
        InstrWire::Op(op) => buf.push(op),
        InstrWire::OpU8(op, sub) => {
            buf.push(op);
            buf.push(sub);
        }
        InstrWire::OpU16(op, v) => {
            buf.push(op);
            write_u16(buf, v);
        }
        InstrWire::OpU32(op, v) => {
            buf.push(op);
            write_u32(buf, v);
        }
        InstrWire::OpU32U16(op, a, b) => {
            buf.push(op);
            write_u32(buf, a);
            write_u16(buf, b);
        }
        InstrWire::OpU32U32(op, a, b) => {
            buf.push(op);
            write_u32(buf, a);
            write_u32(buf, b);
        }
    }
}

/// Bounds-checked binary cursor for decoding `OLANGBC\x01` payloads without panicking or slicing.
pub(super) struct ByteReader<'a> {
    /// Underlying payload slice.
    data: &'a [u8],
    /// Current read offset.
    pos: usize,
    /// Artifact name for error reporting.
    label: &'a str,
}

impl<'a> ByteReader<'a> {
    /// Creates a new [`ByteReader`] positioned at byte `0`.
    ///
    /// # Arguments
    /// * `data` - Payload bytes.
    /// * `label` - Artifact label for diagnostics.
    ///
    /// # Returns
    /// Initialized [`ByteReader`].
    pub(super) const fn new(data: &'a [u8], label: &'a str) -> Self {
        Self {
            data,
            pos: 0,
            label,
        }
    }

    /// Reports whether all bytes in `data` have been consumed.
    ///
    /// # Returns
    /// `true` at exact end-of-buffer.
    pub(super) const fn is_eof(&self) -> bool {
        self.pos == self.data.len()
    }

    /// Reads `len` bytes, advancing `pos`.
    ///
    /// # Arguments
    /// * `len` - Byte count to read.
    ///
    /// # Returns
    /// Borrowed sub-slice of length `len`.
    ///
    /// # Errors
    /// Returns [`OlangError::BytecodeExecution`] on unexpected EOF.
    fn read_exact(&mut self, len: usize) -> OlangResult<&'a [u8]> {
        let end = self.pos.saturating_add(len);
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| bc_err(self.label, "unexpected EOF in OLANGBC payload"))?;
        self.pos = end;
        Ok(slice)
    }

    /// Reads a single `u8`.
    ///
    /// # Returns
    /// Next byte.
    ///
    /// # Errors
    /// Returns [`OlangError::BytecodeExecution`] on unexpected EOF.
    pub(super) fn read_u8(&mut self) -> OlangResult<u8> {
        let s = self.read_exact(1)?;
        Ok(s.first().copied().unwrap_or(0))
    }

    /// Reads a little-endian `u16`.
    ///
    /// # Returns
    /// Decoded `u16`.
    ///
    /// # Errors
    /// Returns [`OlangError::BytecodeExecution`] on unexpected EOF.
    fn read_u16(&mut self) -> OlangResult<u16> {
        let s = self.read_exact(2)?;
        let arr: [u8; 2] = s.try_into().unwrap_or([0; 2]);
        Ok(u16::from_le_bytes(arr))
    }

    /// Reads a little-endian `u32`.
    ///
    /// # Returns
    /// Decoded `u32`.
    ///
    /// # Errors
    /// Returns [`OlangError::BytecodeExecution`] on unexpected EOF.
    pub(super) fn read_u32(&mut self) -> OlangResult<u32> {
        let s = self.read_exact(4)?;
        let arr: [u8; 4] = s.try_into().unwrap_or([0; 4]);
        Ok(u32::from_le_bytes(arr))
    }

    /// Reads a little-endian `i32`.
    ///
    /// # Returns
    /// Decoded `i32`.
    ///
    /// # Errors
    /// Returns [`OlangError::BytecodeExecution`] on unexpected EOF.
    fn read_i32(&mut self) -> OlangResult<i32> {
        let s = self.read_exact(4)?;
        let arr: [u8; 4] = s.try_into().unwrap_or([0; 4]);
        Ok(i32::from_le_bytes(arr))
    }

    /// Reads a little-endian `u64`.
    ///
    /// # Returns
    /// Decoded `u64`.
    ///
    /// # Errors
    /// Returns [`OlangError::BytecodeExecution`] on unexpected EOF.
    fn read_u64(&mut self) -> OlangResult<u64> {
        let s = self.read_exact(8)?;
        let arr: [u8; 8] = s.try_into().unwrap_or([0; 8]);
        Ok(u64::from_le_bytes(arr))
    }

    /// Reads a little-endian `i64`.
    ///
    /// # Returns
    /// Decoded `i64`.
    ///
    /// # Errors
    /// Returns [`OlangError::BytecodeExecution`] on unexpected EOF.
    fn read_i64(&mut self) -> OlangResult<i64> {
        let s = self.read_exact(8)?;
        let arr: [u8; 8] = s.try_into().unwrap_or([0; 8]);
        Ok(i64::from_le_bytes(arr))
    }

    /// Reads a length-prefixed UTF-8 string.
    ///
    /// # Returns
    /// Decoded `String`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on EOF or invalid UTF-8.
    fn read_str(&mut self) -> OlangResult<String> {
        let len = usize::try_from(self.read_u32()?).unwrap_or(0);
        let bytes = self.read_exact(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|e| OlangError::utf8_slice(self.label, e))
    }
}

/// Decodes a [`BytecodeUnit`] from `cur`.
///
/// # Arguments
/// * `cur` - Active [`ByteReader`].
///
/// # Returns
/// Decoded [`BytecodeUnit`].
///
/// # Errors
/// Returns [`OlangError`] on malformed data.
pub(super) fn decode_unit(cur: &mut ByteReader<'_>) -> OlangResult<BytecodeUnit> {
    let unit_name = cur.read_str()?;
    let source_file = cur.read_str()?;
    let canonical_signature = cur.read_str()?;
    let assump_count = usize::try_from(cur.read_u32()?).unwrap_or(0);
    let mut assumptions = Vec::with_capacity(assump_count.min(1024));
    for _ in 0..assump_count {
        let mname = cur.read_str()?;
        let raw_d = cur.read_exact(32)?;
        let digest: [u8; 32] = raw_d.try_into().unwrap_or([0; 32]);
        assumptions.push((mname, digest));
    }
    let exp_count = usize::try_from(cur.read_u32()?).unwrap_or(0);
    let mut exports = Vec::with_capacity(exp_count.min(1024));
    for _ in 0..exp_count {
        exports.push((cur.read_str()?, cur.read_u16()?));
    }
    let const_count = usize::try_from(cur.read_u32()?).unwrap_or(0);
    let mut constants = Vec::with_capacity(const_count.min(4096));
    for _ in 0..const_count {
        constants.push(decode_const(cur)?);
    }
    let fn_count = usize::try_from(cur.read_u32()?).unwrap_or(0);
    let mut functions = Vec::with_capacity(fn_count.min(4096));
    for _ in 0..fn_count {
        functions.push(decode_function(cur)?);
    }
    Ok(BytecodeUnit {
        unit_name,
        source_file,
        canonical_signature,
        assumptions,
        exports,
        constants,
        functions,
    })
}

/// Decodes a [`BcConst`] from `cur`.
///
/// # Arguments
/// * `cur` - Active [`ByteReader`].
///
/// # Returns
/// Decoded [`BcConst`].
///
/// # Errors
/// Returns [`OlangError`] on unknown tag or EOF.
fn decode_const(cur: &mut ByteReader<'_>) -> OlangResult<BcConst> {
    match cur.read_u8()? {
        0 => Ok(BcConst::Unit),
        1 => Ok(BcConst::Bool(cur.read_u8()? != 0)),
        2 => Ok(BcConst::Int(cur.read_i64()?)),
        3 => Ok(BcConst::FloatBits(cur.read_u64()?)),
        4 => Ok(BcConst::Char(cur.read_u8()?)),
        5 => Ok(BcConst::String(cur.read_str()?)),
        6 => Ok(BcConst::Int32(cur.read_i32()?)),
        7 => Ok(BcConst::Int64(cur.read_i64()?)),
        8 => Ok(BcConst::Nativeint(cur.read_i64()?)),
        tag => Err(bc_err(cur.label, format!("invalid BcConst tag {tag}"))),
    }
}

/// Decodes an optional boxed [`BcPattern`] from `cur`.
///
/// # Arguments
/// * `cur` - Active [`ByteReader`].
///
/// # Returns
/// `Ok(None)` when prefix byte is `0`, else `Ok(Some(Box<BcPattern>))`.
///
/// # Errors
/// Returns [`OlangError`] on EOF or malformed inner pattern.
fn decode_opt_pattern(cur: &mut ByteReader<'_>) -> OlangResult<Option<Box<BcPattern>>> {
    if cur.read_u8()? == 0 {
        Ok(None)
    } else {
        Ok(Some(Box::new(decode_pattern(cur)?)))
    }
}

/// Decodes a [`BcPattern`] recursively from `cur`.
///
/// # Arguments
/// * `cur` - Active [`ByteReader`].
///
/// # Returns
/// Decoded [`BcPattern`].
///
/// # Errors
/// Returns [`OlangError`] on unknown tag or EOF.
fn decode_pattern(cur: &mut ByteReader<'_>) -> OlangResult<BcPattern> {
    match cur.read_u8()? {
        0 => Ok(BcPattern::Wildcard),
        1 => Ok(BcPattern::Bind(cur.read_u16()?)),
        2 => {
            let inner = decode_pattern(cur)?;
            Ok(BcPattern::Alias(Box::new(inner), cur.read_u16()?))
        }
        3 => Ok(BcPattern::Const(decode_const(cur)?)),
        4 => Ok(BcPattern::Interval(decode_const(cur)?, decode_const(cur)?)),
        5 => {
            let n = usize::try_from(cur.read_u32()?).unwrap_or(0);
            let mut items = Vec::with_capacity(n.min(256));
            for _ in 0..n {
                items.push(decode_pattern(cur)?);
            }
            Ok(BcPattern::Tuple(items))
        }
        6 => Ok(BcPattern::Variant {
            tag: cur.read_str()?,
            payload: decode_opt_pattern(cur)?,
        }),
        7 => {
            let n = usize::try_from(cur.read_u32()?).unwrap_or(0);
            let mut fields = Vec::with_capacity(n.min(256));
            for _ in 0..n {
                fields.push((cur.read_str()?, decode_pattern(cur)?));
            }
            Ok(BcPattern::Record(fields))
        }
        8 => {
            let n = usize::try_from(cur.read_u32()?).unwrap_or(0);
            let mut elems = Vec::with_capacity(n.min(256));
            for _ in 0..n {
                elems.push(decode_pattern(cur)?);
            }
            Ok(BcPattern::Array(elems))
        }
        9 => {
            let left = decode_pattern(cur)?;
            let right = decode_pattern(cur)?;
            Ok(BcPattern::Or(Box::new(left), Box::new(right)))
        }
        10 => Ok(BcPattern::ExtVariant {
            tag: cur.read_str()?,
            ctor_slot: cur.read_u16()?,
            payload: decode_opt_pattern(cur)?,
        }),
        tag => Err(bc_err(cur.label, format!("invalid BcPattern tag {tag}"))),
    }
}

/// Decodes a [`BcFunction`] from `cur`.
///
/// # Arguments
/// * `cur` - Active [`ByteReader`].
///
/// # Returns
/// Decoded [`BcFunction`].
///
/// # Errors
/// Returns [`OlangError`] on malformed instructions or EOF.
fn decode_function(cur: &mut ByteReader<'_>) -> OlangResult<BcFunction> {
    let name = cur.read_str()?;
    let arity = cur.read_u16()?;
    let code_count = usize::try_from(cur.read_u32()?).unwrap_or(0);
    let mut code = Vec::with_capacity(code_count.min(8192));
    for _ in 0..code_count {
        code.push(decode_instr(cur)?);
    }
    let line_count = usize::try_from(cur.read_u32()?).unwrap_or(0);
    let mut line_table = Vec::with_capacity(line_count.min(8192));
    for _ in 0..line_count {
        line_table.push(cur.read_u32()?);
    }
    let pat_count = usize::try_from(cur.read_u32()?).unwrap_or(0);
    let mut patterns = Vec::with_capacity(pat_count.min(1024));
    for _ in 0..pat_count {
        patterns.push(decode_pattern(cur)?);
    }
    let local_count = usize::try_from(cur.read_u32()?).unwrap_or(0);
    let mut local_names = Vec::with_capacity(local_count.min(1024));
    for _ in 0..local_count {
        local_names.push((cur.read_u16()?, cur.read_str()?));
    }
    Ok(BcFunction {
        name,
        arity,
        code,
        line_table,
        patterns,
        local_names,
    })
}

/// Decodes core v1 opcodes `0..=34` from `cur`.
///
/// # Arguments
/// * `op` - Opcode byte (`<= 34`).
/// * `cur` - Active [`ByteReader`].
///
/// # Returns
/// Decoded [`Instr`].
///
/// # Errors
/// Returns [`OlangError`] on invalid sub-tag or EOF.
fn decode_core_instr(op: u8, cur: &mut ByteReader<'_>) -> OlangResult<Instr> {
    match op {
        0 => Ok(Instr::Const(cur.read_u32()?)),
        1 => Ok(Instr::Pop),
        2 => Ok(Instr::Dup),
        3 => Ok(Instr::LoadLocal(cur.read_u16()?)),
        4 => Ok(Instr::StoreLocal(cur.read_u16()?)),
        5 => Ok(Instr::LoadCapture(cur.read_u16()?)),
        6 => Ok(Instr::LoadGlobal(cur.read_u32()?)),
        7 => Ok(Instr::StoreGlobal(cur.read_u32()?)),
        8 => Ok(Instr::MakeClosure {
            func_id: cur.read_u32()?,
            capture_count: cur.read_u16()?,
        }),
        9 => Ok(Instr::Call(cur.read_u16()?)),
        10 => Ok(Instr::Return),
        11 => Ok(Instr::Jump(cur.read_u32()?)),
        12 => Ok(Instr::JumpIfFalse(cur.read_u32()?)),
        13 => Ok(Instr::UnaryOp(UnaryOp::from_tag(
            cur.read_u8()?,
            cur.label,
        )?)),
        14 => Ok(Instr::BinaryOp(BinaryOp::from_tag(
            cur.read_u8()?,
            cur.label,
        )?)),
        15 => Ok(Instr::MakeTuple(cur.read_u16()?)),
        16 => Ok(Instr::MakeVariantNullary(cur.read_u32()?)),
        17 => Ok(Instr::MakeVariantUnary(cur.read_u32()?)),
        18 => Ok(Instr::MakeRecord(cur.read_u16()?)),
        19 => Ok(Instr::UpdateRecord(cur.read_u16()?)),
        20 => Ok(Instr::GetField(cur.read_u32()?)),
        21 => Ok(Instr::SetField(cur.read_u32()?)),
        22 => Ok(Instr::MakeArray(cur.read_u16()?)),
        23 => Ok(Instr::ArrayGet),
        24 => Ok(Instr::ArraySet),
        25 => Ok(Instr::MakeModule(cur.read_u16()?)),
        26 => Ok(Instr::OpenModule),
        27 => Ok(Instr::MakeLazy),
        28 => Ok(Instr::ForceLazy),
        29 => Ok(Instr::TryMatch {
            pat_idx: cur.read_u32()?,
            fail_pc: cur.read_u32()?,
        }),
        30 => Ok(Instr::PushTrap(cur.read_u32()?)),
        31 => Ok(Instr::PopTrap),
        32 => Ok(Instr::Raise),
        33 => Ok(Instr::HandleEffects),
        _ => Ok(Instr::PerformEffect),
    }
}

/// Decodes extended Phase 4B opcodes `35..=57` from `cur`.
///
/// # Arguments
/// * `op` - Opcode byte (`>= 35`).
/// * `cur` - Active [`ByteReader`].
///
/// # Returns
/// Decoded [`Instr`].
///
/// # Errors
/// Returns [`OlangError`] on unknown opcode byte or EOF.
fn decode_extended_instr(op: u8, cur: &mut ByteReader<'_>) -> OlangResult<Instr> {
    match op {
        35 => Ok(Instr::TailCall(cur.read_u16()?)),
        36 => Ok(Instr::TailCallMethod {
            method_const: cur.read_u32()?,
            arg_count: cur.read_u16()?,
        }),
        37 => Ok(Instr::SendMethod {
            method_const: cur.read_u32()?,
            arg_count: cur.read_u16()?,
        }),
        38 => Ok(Instr::SuperSendMethod {
            method_const: cur.read_u32()?,
            arg_count: cur.read_u16()?,
        }),
        39 => Ok(Instr::MakeObject(cur.read_u32()?)),
        40 => Ok(Instr::MergeParentObject),
        41 => Ok(Instr::MakeSuperView),
        42 => Ok(Instr::SetObjMethod(cur.read_u32()?)),
        43 => Ok(Instr::GetObjField(cur.read_u32()?)),
        44 => Ok(Instr::SetObjField(cur.read_u32()?)),
        45 => Ok(Instr::LoadObjFieldOrGlobal(cur.read_u32()?)),
        46 => Ok(Instr::CloneObject(cur.read_u16()?)),
        47 => Ok(Instr::InstantiateClass),
        48 => Ok(Instr::AllocExtCtor(cur.read_u32()?)),
        49 => Ok(Instr::LoadExtCtor(cur.read_u32()?)),
        50 => Ok(Instr::LoadExtCtorFromModule(cur.read_u32()?)),
        51 => Ok(Instr::LoadScopedExtCtor(cur.read_u32()?)),
        52 => Ok(Instr::MakeExtVariantNullary),
        53 => Ok(Instr::MakeExtVariantUnary),
        54 => Ok(Instr::MergeModules),
        55 => Ok(Instr::SealModule(cur.read_u16()?)),
        56 => Ok(Instr::LoadScopedGlobal(cur.read_u32()?)),
        57 => Ok(Instr::ResolveExternal {
            sym_const: cur.read_u32()?,
            arity: cur.read_u16()?,
        }),
        _ => Err(bc_err(cur.label, format!("invalid opcode byte {op}"))),
    }
}

/// Decodes a single [`Instr`] from `cur`.
///
/// # Arguments
/// * `cur` - Active [`ByteReader`].
///
/// # Returns
/// Decoded [`Instr`].
///
/// # Errors
/// Returns [`OlangError`] on invalid opcode tag or EOF.
fn decode_instr(cur: &mut ByteReader<'_>) -> OlangResult<Instr> {
    let op = cur.read_u8()?;
    if op <= 34 {
        decode_core_instr(op, cur)
    } else {
        decode_extended_instr(op, cur)
    }
}
