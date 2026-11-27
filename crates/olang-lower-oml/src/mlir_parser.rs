// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Canonical verified MLIR text lifter producing [`MlirModuleSpec`] for `olang-opt` pass pipelines.
//!
//! Parses canonical MLIR 23 `module { func.func ... }` text already validated by
//! [`olang_mlir::MlirBackendPort::parse_and_verify`] into strongly typed [`MlirModuleSpec`]
//! representations shared with `olang-fc1` lowering passes.

use std::collections::BTreeMap;

use olang_error::{OlangError, OlangResult};
use olang_mlir::{
    VerifiedMlirText,
    builder::{
        AttrFlag, BlockId, BlockSpec, BuiltinScalarType, FunctionSpec, HlomlType, MlirAttr,
        MlirModuleSpec, MlirType, OmlType, OpKind, SsaVal, SymbolVisibility,
    },
};

/// ASCII backslash character (`0x5C`).
const CH_BACKSLASH: char = match char::from_u32(92) {
    Some(c) => c,
    None => '/',
};

/// ASCII line-feed character (`0x0A`).
const CH_LF: char = match char::from_u32(10) {
    Some(c) => c,
    None => ' ',
};

/// ASCII horizontal-tab character (`0x09`).
const CH_TAB: char = match char::from_u32(9) {
    Some(c) => c,
    None => ' ',
};

/// ASCII double-quote character (`0x22`).
const CH_QUOTE: char = match char::from_u32(34) {
    Some(c) => c,
    None => ' ',
};

/// Parses a single canonical MLIR type token into [`MlirType`].
///
/// # Arguments
/// * `artifact` - Diagnostic artifact label.
/// * `raw` - Trimmed MLIR type string (e.g. `"!hloml.int"`, `"!oml.value"`, `"i64"`, `"!llvm.ptr"`).
///
/// # Returns
/// Resolved [`MlirType`].
///
/// # Errors
/// Returns [`OlangError::MlirParse`] if `raw` is not a recognized `hloml`, `oml`, builtin, or `!llvm.ptr` type.
pub fn parse_mlir_type(artifact: &str, raw: &str) -> OlangResult<MlirType> {
    match raw.trim() {
        "i1" => Ok(MlirType::Builtin(BuiltinScalarType::I1)),
        "i8" => Ok(MlirType::Builtin(BuiltinScalarType::I8)),
        "i32" => Ok(MlirType::Builtin(BuiltinScalarType::I32)),
        "i64" => Ok(MlirType::Builtin(BuiltinScalarType::I64)),
        "f64" => Ok(MlirType::Builtin(BuiltinScalarType::F64)),
        "!llvm.ptr" => Ok(MlirType::Builtin(BuiltinScalarType::LlvmPtr)),
        "!oml.value" => Ok(MlirType::Oml(OmlType::Value)),
        "!oml.header" => Ok(MlirType::Oml(OmlType::Header)),
        "!oml.domain_state" => Ok(MlirType::Oml(OmlType::DomainState)),
        "!oml.fiber" => Ok(MlirType::Oml(OmlType::Fiber)),
        "!oml.c_ptr" => Ok(MlirType::Oml(OmlType::CPtr)),
        "!hloml.unit" => Ok(MlirType::Hloml(HlomlType::Unit)),
        "!hloml.bool" => Ok(MlirType::Hloml(HlomlType::Bool)),
        "!hloml.char" => Ok(MlirType::Hloml(HlomlType::Char)),
        "!hloml.int" => Ok(MlirType::Hloml(HlomlType::Int)),
        "!hloml.int32" => Ok(MlirType::Hloml(HlomlType::Int32)),
        "!hloml.int64" => Ok(MlirType::Hloml(HlomlType::Int64)),
        "!hloml.nativeint" => Ok(MlirType::Hloml(HlomlType::Nativeint)),
        "!hloml.float" => Ok(MlirType::Hloml(HlomlType::Float)),
        "!hloml.string" => Ok(MlirType::Hloml(HlomlType::String)),
        "!hloml.bytes" => Ok(MlirType::Hloml(HlomlType::Bytes)),
        "!hloml.tuple" => Ok(MlirType::Hloml(HlomlType::Tuple)),
        "!hloml.record" => Ok(MlirType::Hloml(HlomlType::Record)),
        "!hloml.adt" => Ok(MlirType::Hloml(HlomlType::Adt)),
        "!hloml.poly_var" => Ok(MlirType::Hloml(HlomlType::PolyVar)),
        "!hloml.array" => Ok(MlirType::Hloml(HlomlType::Array)),
        "!hloml.iarray" => Ok(MlirType::Hloml(HlomlType::Iarray)),
        "!hloml.float_array" => Ok(MlirType::Hloml(HlomlType::FloatArray)),
        "!hloml.closure" => Ok(MlirType::Hloml(HlomlType::Closure)),
        "!hloml.module" => Ok(MlirType::Hloml(HlomlType::Module)),
        "!hloml.object" => Ok(MlirType::Hloml(HlomlType::Object)),
        "!hloml.lazy" => Ok(MlirType::Hloml(HlomlType::Lazy)),
        "!hloml.effect" => Ok(MlirType::Hloml(HlomlType::Effect)),
        "!hloml.cont_deep" => Ok(MlirType::Hloml(HlomlType::ContDeep)),
        "!hloml.cont_shallow" => Ok(MlirType::Hloml(HlomlType::ContShallow)),
        "!hloml.domain" => Ok(MlirType::Hloml(HlomlType::Domain)),
        "!hloml.atomic" => Ok(MlirType::Hloml(HlomlType::Atomic)),
        "!hloml.atomic_loc" => Ok(MlirType::Hloml(HlomlType::AtomicLoc)),
        "!hloml.dls_key" => Ok(MlirType::Hloml(HlomlType::DlsKey)),
        "!hloml.val" => Ok(MlirType::Hloml(HlomlType::Val)),
        other => Err(OlangError::MlirParse {
            artifact: artifact.to_owned(),
            diagnostic: format!("unsupported MLIR type '{other}'"),
        }),
    }
}

/// Splits top-level comma-separated items while respecting nested parentheses, brackets, and quotes.
///
/// # Arguments
/// * `text` - Input comma-separated text.
///
/// # Returns
/// Vector of trimmed non-empty segments.
fn split_top_level_commas(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth: u32 = 0;
    let mut in_quotes = false;
    let mut escaped = false;

    for ch in text.chars() {
        if in_quotes {
            cur.push(ch);
            if escaped {
                escaped = false;
            } else if ch == CH_BACKSLASH {
                escaped = true;
            } else if ch == CH_QUOTE {
                in_quotes = false;
            }
        } else if ch == CH_QUOTE {
            in_quotes = true;
            cur.push(ch);
        } else if matches!(ch, '(' | '[' | '{' | '<') {
            depth = depth.saturating_add(1);
            cur.push(ch);
        } else if matches!(ch, ')' | ']' | '}' | '>') {
            depth = depth.saturating_sub(1);
            cur.push(ch);
        } else if ch == ',' && depth == 0 {
            let trimmed = cur.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_owned());
            }
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    let tail = cur.trim();
    if !tail.is_empty() {
        out.push(tail.to_owned());
    }
    out
}

/// Parses a parenthesized or bare MLIR type list (`()` / `(t1, t2)` / `t1`) into [`MlirType`]s.
///
/// # Arguments
/// * `artifact` - Diagnostic artifact label.
/// * `raw` - Trimmed type list string.
///
/// # Returns
/// Parsed [`MlirType`] vector.
///
/// # Errors
/// Returns [`OlangError::MlirParse`] on unrecognized type tokens.
fn parse_type_list(artifact: &str, raw: &str) -> OlangResult<Vec<MlirType>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "()" {
        return Ok(Vec::new());
    }
    let inner = trimmed
        .strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or(trimmed);
    let mut tys = Vec::new();
    for part in split_top_level_commas(inner) {
        tys.push(parse_mlir_type(artifact, &part)?);
    }
    Ok(tys)
}

/// Unescapes a double-quoted MLIR string literal.
///
/// # Arguments
/// * `quoted` - String literal with surrounding double quotes removed.
///
/// # Returns
/// Unescaped Rust [`String`].
fn unescape_mlir_str(quoted: &str) -> String {
    let mut out = String::new();
    let mut chars = quoted.chars();
    while let Some(ch) = chars.next() {
        if ch == CH_BACKSLASH {
            match chars.next() {
                Some('n') => out.push(CH_LF),
                Some('t') => out.push(CH_TAB),
                Some(other) => out.push(other),
                None => out.push(CH_BACKSLASH),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

/// Parses a single MLIR attribute value right-hand side into [`MlirAttr`].
///
/// # Arguments
/// * `artifact` - Diagnostic artifact label.
/// * `raw_val` - Trimmed attribute value string.
///
/// # Returns
/// Parsed [`MlirAttr`].
///
/// # Errors
/// Returns [`OlangError::MlirParse`] if the attribute syntax is unsupported.
fn parse_attr_value(artifact: &str, raw_val: &str) -> OlangResult<MlirAttr> {
    let v = raw_val.trim();
    if v == "true" {
        return Ok(MlirAttr::Flag(AttrFlag::Enabled));
    }
    if v == "false" {
        return Ok(MlirAttr::Flag(AttrFlag::Disabled));
    }
    if let Some(sym) = v.strip_prefix('@') {
        let clean = sym
            .strip_prefix(CH_QUOTE)
            .and_then(|s| s.strip_suffix(CH_QUOTE))
            .unwrap_or(sym);
        return Ok(MlirAttr::SymRef(clean.to_owned()));
    }
    if let Some(inner) = v
        .strip_prefix(CH_QUOTE)
        .and_then(|s| s.strip_suffix(CH_QUOTE))
    {
        return Ok(MlirAttr::Str(unescape_mlir_str(inner)));
    }
    if let Some(after_arr) = v.strip_prefix("array<i64:")
        && let Some(inside) = after_arr.strip_suffix('>')
    {
        return parse_csv_i64_array(artifact, inside);
    }
    if let Some(after_dense) = v.strip_prefix("dense<")
        && let Some((inside, _)) = after_dense.split_once('>')
    {
        let trimmed_in = inside.trim();
        let bracket_stripped = trimmed_in
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(trimmed_in);
        return parse_csv_i64_array(artifact, bracket_stripped);
    }
    if let Some((num_part, ty_part)) = v.rsplit_once(':') {
        let num_s = num_part.trim();
        let ty_s = ty_part.trim();
        return match ty_s {
            "i1" => {
                let flag = if num_s == "0" || num_s == "false" {
                    AttrFlag::Disabled
                } else {
                    AttrFlag::Enabled
                };
                Ok(MlirAttr::Flag(flag))
            }
            "i8" => Ok(MlirAttr::I8(num_s.parse::<i8>().map_err(|_| {
                OlangError::MlirParse {
                    artifact: artifact.to_owned(),
                    diagnostic: format!("invalid i8 constant '{num_s}'"),
                }
            })?)),
            "i32" => Ok(MlirAttr::I32(num_s.parse::<i32>().map_err(|_| {
                OlangError::MlirParse {
                    artifact: artifact.to_owned(),
                    diagnostic: format!("invalid i32 constant '{num_s}'"),
                }
            })?)),
            "i64" => Ok(MlirAttr::I64(num_s.parse::<i64>().map_err(|_| {
                OlangError::MlirParse {
                    artifact: artifact.to_owned(),
                    diagnostic: format!("invalid i64 constant '{num_s}'"),
                }
            })?)),
            "f64" => {
                let bits = if let Some(hex) = num_s.strip_prefix("0x") {
                    u64::from_str_radix(hex, 16).map_err(|_| OlangError::MlirParse {
                        artifact: artifact.to_owned(),
                        diagnostic: format!("invalid hex f64 '{num_s}'"),
                    })?
                } else {
                    num_s
                        .parse::<f64>()
                        .map_err(|_| OlangError::MlirParse {
                            artifact: artifact.to_owned(),
                            diagnostic: format!("invalid f64 constant '{num_s}'"),
                        })?
                        .to_bits()
                };
                Ok(MlirAttr::F64Bits(bits))
            }
            other => Err(OlangError::MlirParse {
                artifact: artifact.to_owned(),
                diagnostic: format!("unsupported typed attribute '{other}'"),
            }),
        };
    }
    Err(OlangError::MlirParse {
        artifact: artifact.to_owned(),
        diagnostic: format!("unsupported attribute value '{v}'"),
    })
}

/// Parses comma-separated `i64` integer literals into [`MlirAttr::DenseI64Array`].
///
/// # Arguments
/// * `artifact` - Diagnostic artifact label.
/// * `csv` - Comma-separated `i64` body text.
///
/// # Returns
/// [`MlirAttr::DenseI64Array`].
///
/// # Errors
/// Returns [`OlangError::MlirParse`] if any element fails `i64` parsing.
fn parse_csv_i64_array(artifact: &str, csv: &str) -> OlangResult<MlirAttr> {
    let mut vals = Vec::new();
    if !csv.trim().is_empty() {
        for item in csv.split(',') {
            let parsed = item
                .trim()
                .parse::<i64>()
                .map_err(|_| OlangError::MlirParse {
                    artifact: artifact.to_owned(),
                    diagnostic: format!("invalid dense i64 element '{}'", item.trim()),
                })?;
            vals.push(parsed);
        }
    }
    Ok(MlirAttr::DenseI64Array(vals))
}

/// Parses an attribute dictionary body (`k1 = v1, k2 = v2`) into `(String, MlirAttr)` pairs.
///
/// # Arguments
/// * `artifact` - Diagnostic artifact label.
/// * `dict_body` - Attribute entries inside `{...}` or `<{...}>`.
///
/// # Returns
/// Ordered `(name, MlirAttr)` vector.
///
/// # Errors
/// Returns [`OlangError::MlirParse`] on malformed `key = value` entries.
fn parse_attr_dict(artifact: &str, dict_body: &str) -> OlangResult<Vec<(String, MlirAttr)>> {
    let mut attrs = Vec::new();
    for entry in split_top_level_commas(dict_body) {
        let (k, v) = entry.split_once('=').ok_or_else(|| OlangError::MlirParse {
            artifact: artifact.to_owned(),
            diagnostic: format!("malformed attribute entry '{entry}'"),
        })?;
        attrs.push((k.trim().to_owned(), parse_attr_value(artifact, v)?));
    }
    Ok(attrs)
}

/// Mutable function-local state tracking SSA names and basic block labels while parsing a `func.func`.
struct FnParseState {
    /// Mapping from textual SSA token (e.g. `"%arg0"`, `"%0"`, `"%x#1"`) to [`SsaVal`].
    ssa_map: BTreeMap<String, SsaVal>,
    /// Mapping from textual block label (e.g. `"^bb1"`) to [`BlockId`].
    block_map: BTreeMap<String, BlockId>,
    /// Next fresh 0-based SSA value slot counter.
    next_ssa: u32,
}

impl FnParseState {
    /// Allocates a fresh [`SsaVal`] and binds it to `name`.
    ///
    /// # Arguments
    /// * `name` - Textual `%name` token.
    /// * `ty` - Static [`MlirType`] of the SSA definition.
    ///
    /// # Returns
    /// Minted [`SsaVal`].
    fn define(&mut self, name: &str, ty: MlirType) -> SsaVal {
        let val = SsaVal {
            id: self.next_ssa,
            ty,
        };
        self.next_ssa = self.next_ssa.saturating_add(1);
        self.ssa_map.insert(name.trim().to_owned(), val);
        val
    }

    /// Resolves a previously defined textual `%name` token to its [`SsaVal`].
    ///
    /// # Arguments
    /// * `artifact` - Diagnostic artifact label.
    /// * `name` - Textual `%name` token.
    ///
    /// # Returns
    /// Bound [`SsaVal`].
    ///
    /// # Errors
    /// Returns [`OlangError::MlirParse`] if `name` has not been defined.
    fn lookup(&self, artifact: &str, name: &str) -> OlangResult<SsaVal> {
        self.ssa_map
            .get(name.trim())
            .copied()
            .ok_or_else(|| OlangError::MlirParse {
                artifact: artifact.to_owned(),
                diagnostic: format!("undefined SSA value '{}'", name.trim()),
            })
    }

    /// Resolves or allocates a [`BlockId`] for textual label `label` (e.g. `"^bb1"`).
    ///
    /// # Arguments
    /// * `label` - Block label token starting with `^`.
    ///
    /// # Returns
    /// Assigned [`BlockId`].
    fn resolve_block(&mut self, label: &str) -> BlockId {
        let clean = label.trim();
        if let Some(&id) = self.block_map.get(clean) {
            id
        } else {
            let next_idx = u32::try_from(self.block_map.len()).unwrap_or(0);
            let id = BlockId::new(next_idx);
            self.block_map.insert(clean.to_owned(), id);
            id
        }
    }
}

/// Parses a branch target specification `^bbN` or `^bbN(%a, %b : t0, t1)` into `(BlockId, Vec<SsaVal>)`.
///
/// # Arguments
/// * `artifact` - Diagnostic artifact label.
/// * `state` - Mutable [`FnParseState`].
/// * `spec` - Trimmed branch target text.
///
/// # Returns
/// Pair `(BlockId, forwarded_args)`.
///
/// # Errors
/// Returns [`OlangError::MlirParse`] if any forwarded SSA argument is undefined.
fn parse_branch_target(
    artifact: &str,
    state: &mut FnParseState,
    spec: &str,
) -> OlangResult<(BlockId, Vec<SsaVal>)> {
    let trimmed = spec.trim();
    if let Some((lbl, rest)) = trimmed.split_once('(') {
        let blk_id = state.resolve_block(lbl);
        let rest_tr = rest.trim();
        let inside = rest_tr.strip_suffix(')').unwrap_or(rest_tr);
        let val_part = inside
            .split_once(':')
            .map_or(inside, |(vals, _)| vals)
            .trim();
        let mut args = Vec::new();
        for tok in split_top_level_commas(val_part) {
            args.push(state.lookup(artifact, &tok)?);
        }
        Ok((blk_id, args))
    } else {
        Ok((state.resolve_block(trimmed), Vec::new()))
    }
}

/// Parses result LHS tokens (`"%0"` or `"%0:2"` or `"%a, %b"`) and binds each to `res_tys`.
///
/// # Arguments
/// * `lhs` - Optional textual LHS before `=`.
/// * `res_tys` - Result [`MlirType`] slice.
/// * `state` - Mutable [`FnParseState`].
///
/// # Returns
/// Defined result [`SsaVal`] vector.
fn bind_lhs_results(
    lhs: Option<&str>,
    res_tys: &[MlirType],
    state: &mut FnParseState,
) -> Vec<SsaVal> {
    let Some(lhs_raw) = lhs else {
        return Vec::new();
    };
    let trimmed = lhs_raw.trim();
    if let Some((pack_base, _count_str)) = trimmed.split_once(':') {
        let base = pack_base.trim();
        let mut out = Vec::with_capacity(res_tys.len());
        for (idx, &ty) in res_tys.iter().enumerate() {
            let indexed_name = format!("{base}#{idx}");
            out.push(state.define(&indexed_name, ty));
        }
        if let Some(&first) = out.first() {
            state.ssa_map.insert(base.to_owned(), first);
        }
        return out;
    }
    let names = split_top_level_commas(trimmed);
    let mut out = Vec::with_capacity(res_tys.len());
    for (name, &ty) in names.iter().zip(res_tys.iter()) {
        out.push(state.define(name, ty));
    }
    out
}

/// Parses a single canonical MLIR operation statement inside a `func.func` block.
///
/// # Arguments
/// * `artifact` - Diagnostic artifact label.
/// * `line` - Single trimmed operation line.
/// * `state` - Mutable [`FnParseState`].
///
/// # Returns
/// Parsed [`OpKind`].
///
/// # Errors
/// Returns [`OlangError::MlirParse`] on unrecognized operation syntax.
fn parse_op_line(artifact: &str, line: &str, state: &mut FnParseState) -> OlangResult<OpKind> {
    let (lhs, rhs) = match find_top_level_eq(line) {
        Some((l, r)) => (Some(l), r.trim()),
        None => (None, line.trim()),
    };

    if rhs == "return" || rhs == "func.return" {
        return Ok(OpKind::FuncReturn {
            operands: Vec::new(),
        });
    }
    if let Some(ret_tail) = rhs
        .strip_prefix("return ")
        .or_else(|| rhs.strip_prefix("func.return "))
    {
        let val_part = ret_tail
            .split_once(':')
            .map_or(ret_tail, |(vals, _)| vals)
            .trim();
        let mut operands = Vec::new();
        for tok in split_top_level_commas(val_part) {
            operands.push(state.lookup(artifact, &tok)?);
        }
        return Ok(OpKind::FuncReturn { operands });
    }

    if let Some(br_tail) = rhs.strip_prefix("cf.br ") {
        let (dest, args) = parse_branch_target(artifact, state, br_tail)?;
        return Ok(OpKind::CfBr { dest, args });
    }

    if let Some(cbr_tail) = rhs.strip_prefix("cf.cond_br ") {
        let parts = split_top_level_commas(cbr_tail);
        let cond_tok = parts.first().ok_or_else(|| OlangError::MlirParse {
            artifact: artifact.to_owned(),
            diagnostic: format!("missing condition in '{rhs}'"),
        })?;
        let t_spec = parts.get(1).ok_or_else(|| OlangError::MlirParse {
            artifact: artifact.to_owned(),
            diagnostic: format!("missing true branch in '{rhs}'"),
        })?;
        let f_spec = parts.get(2).ok_or_else(|| OlangError::MlirParse {
            artifact: artifact.to_owned(),
            diagnostic: format!("missing false branch in '{rhs}'"),
        })?;
        let cond = state.lookup(artifact, cond_tok)?;
        let (true_dest, true_args) = parse_branch_target(artifact, state, t_spec)?;
        let (false_dest, false_args) = parse_branch_target(artifact, state, f_spec)?;
        return Ok(OpKind::CfCondBr {
            cond,
            true_dest,
            true_args,
            false_dest,
            false_args,
        });
    }

    if let Some(const_tail) = rhs.strip_prefix("arith.constant ") {
        let attr = parse_attr_value(artifact, const_tail)?;
        let ty = match &attr {
            MlirAttr::Flag(_) => MlirType::Builtin(BuiltinScalarType::I1),
            MlirAttr::I8(_) => MlirType::Builtin(BuiltinScalarType::I8),
            MlirAttr::I32(_) => MlirType::Builtin(BuiltinScalarType::I32),
            MlirAttr::I64(_) => MlirType::Builtin(BuiltinScalarType::I64),
            MlirAttr::F64Bits(_) => MlirType::Builtin(BuiltinScalarType::F64),
            MlirAttr::Str(_) | MlirAttr::SymRef(_) | MlirAttr::DenseI64Array(_) => {
                return Err(OlangError::MlirParse {
                    artifact: artifact.to_owned(),
                    diagnostic: format!("unsupported arith.constant '{const_tail}'"),
                });
            }
        };
        let results = bind_lhs_results(lhs, &[ty], state);
        return Ok(OpKind::Generic {
            op_name: String::from("arith.constant"),
            operands: Vec::new(),
            results,
            attrs: vec![(String::from("value"), attr)],
        });
    }

    if let Some(call_tail) = rhs
        .strip_prefix("call @")
        .or_else(|| rhs.strip_prefix("func.call @"))
    {
        return parse_func_call_op(artifact, lhs, rhs, call_tail, state);
    }

    if rhs.starts_with(CH_QUOTE) {
        return parse_generic_quoted_op(artifact, lhs, rhs, state);
    }

    parse_pretty_llvm_op(artifact, lhs, rhs, state)
}

/// Parses a `call @callee(args...) : (tys) -> ret` operation into [`OpKind::FuncCall`].
///
/// # Arguments
/// * `artifact` - Diagnostic artifact label.
/// * `lhs` - Optional LHS result string.
/// * `rhs` - Full RHS operation string.
/// * `call_tail` - Suffix following `call @` or `func.call @`.
/// * `state` - Mutable [`FnParseState`].
///
/// # Returns
/// [`OpKind::FuncCall`].
///
/// # Errors
/// Returns [`OlangError::MlirParse`] on malformed call syntax.
fn parse_func_call_op(
    artifact: &str,
    lhs: Option<&str>,
    rhs: &str,
    call_tail: &str,
    state: &mut FnParseState,
) -> OlangResult<OpKind> {
    let (callee_raw, after_callee) =
        call_tail
            .split_once('(')
            .ok_or_else(|| OlangError::MlirParse {
                artifact: artifact.to_owned(),
                diagnostic: format!("malformed func.call '{rhs}'"),
            })?;
    let (args_raw, sig_raw) =
        after_callee
            .rsplit_once(':')
            .ok_or_else(|| OlangError::MlirParse {
                artifact: artifact.to_owned(),
                diagnostic: format!("missing call signature in '{rhs}'"),
            })?;
    let args_tr = args_raw.trim();
    let args_inner = args_tr.strip_suffix(')').unwrap_or(args_tr);
    let mut args = Vec::new();
    for tok in split_top_level_commas(args_inner) {
        args.push(state.lookup(artifact, &tok)?);
    }
    let ret_part = sig_raw.split_once("->").map_or("", |(_, r)| r);
    let res_tys = parse_type_list(artifact, ret_part)?;
    let results = bind_lhs_results(lhs, &res_tys, state);
    let c_tr = callee_raw.trim();
    let callee = c_tr
        .strip_prefix(CH_QUOTE)
        .and_then(|s| s.strip_suffix(CH_QUOTE))
        .unwrap_or(c_tr)
        .to_owned();
    Ok(OpKind::FuncCall {
        callee,
        args,
        results,
    })
}

/// Finds a top-level ` = ` assignment split `(lhs, rhs)` when `line` begins with `%`.
///
/// # Arguments
/// * `line` - Trimmed MLIR operation line.
///
/// # Returns
/// Optional `(lhs, rhs)` slices.
fn find_top_level_eq(line: &str) -> Option<(&str, &str)> {
    if !line.trim_start().starts_with('%') {
        return None;
    }
    line.split_once(" = ")
}

/// Parses a generic quoted MLIR operation `"dialect.op"(operands...) [<attrs>] [{attrs}] : (arg_tys) -> ret_tys`.
///
/// # Arguments
/// * `artifact` - Diagnostic artifact label.
/// * `lhs` - Optional result LHS string.
/// * `rhs` - Quoted operation RHS string.
/// * `state` - Mutable [`FnParseState`].
///
/// # Returns
/// [`OpKind::Generic`].
///
/// # Errors
/// Returns [`OlangError::MlirParse`] on malformed generic operation syntax.
fn parse_generic_quoted_op(
    artifact: &str,
    lhs: Option<&str>,
    rhs: &str,
    state: &mut FnParseState,
) -> OlangResult<OpKind> {
    let after_q = rhs.strip_prefix(CH_QUOTE).unwrap_or(rhs);
    let (op_name, rest) = after_q
        .split_once(CH_QUOTE)
        .ok_or_else(|| OlangError::MlirParse {
            artifact: artifact.to_owned(),
            diagnostic: format!("unterminated op name in '{rhs}'"),
        })?;
    let after_lparen =
        rest.trim_start()
            .strip_prefix('(')
            .ok_or_else(|| OlangError::MlirParse {
                artifact: artifact.to_owned(),
                diagnostic: format!("missing '(' after '{op_name}'"),
            })?;
    let (ops_raw, after_ops) =
        after_lparen
            .split_once(')')
            .ok_or_else(|| OlangError::MlirParse {
                artifact: artifact.to_owned(),
                diagnostic: format!("missing ')' in '{op_name}'"),
            })?;
    let mut operands = Vec::new();
    for tok in split_top_level_commas(ops_raw) {
        operands.push(state.lookup(artifact, &tok)?);
    }

    let (mid_attrs, sig_part) =
        split_last_top_level_colon(after_ops).ok_or_else(|| OlangError::MlirParse {
            artifact: artifact.to_owned(),
            diagnostic: format!("missing ': (...) -> ...' signature on '{op_name}'"),
        })?;

    let mut attrs = Vec::new();
    let mut rem = mid_attrs.trim();
    while !rem.is_empty() {
        if let Some(prop_rest) = rem.strip_prefix("<{") {
            if let Some((body, tail)) = prop_rest.split_once("}>") {
                attrs.extend(parse_attr_dict(artifact, body)?);
                rem = tail.trim();
            } else {
                break;
            }
        } else if let Some(dict_rest) = rem.strip_prefix('{') {
            if let Some((body, tail)) = dict_rest.split_once('}') {
                attrs.extend(parse_attr_dict(artifact, body)?);
                rem = tail.trim();
            } else {
                break;
            }
        } else {
            break;
        }
    }

    let ret_part =
        sig_part
            .split_once("->")
            .map(|(_, r)| r)
            .ok_or_else(|| OlangError::MlirParse {
                artifact: artifact.to_owned(),
                diagnostic: format!("missing '->' in signature of '{op_name}'"),
            })?;
    let res_tys = parse_type_list(artifact, ret_part)?;
    let results = bind_lhs_results(lhs, &res_tys, state);

    Ok(OpKind::Generic {
        op_name: op_name.to_owned(),
        operands,
        results,
        attrs,
    })
}

/// Parses pretty-printed `llvm.*` or `builtin.unrealized_conversion_cast` operations inside `func.func`.
///
/// # Arguments
/// * `artifact` - Diagnostic artifact label.
/// * `lhs` - Optional result LHS string.
/// * `rhs` - Operation RHS text.
/// * `state` - Mutable [`FnParseState`].
///
/// # Returns
/// [`OpKind::Generic`].
///
/// # Errors
/// Returns [`OlangError::MlirParse`] if `rhs` is not a recognized pretty-printed op.
fn parse_pretty_llvm_op(
    artifact: &str,
    lhs: Option<&str>,
    rhs: &str,
    state: &mut FnParseState,
) -> OlangResult<OpKind> {
    if let Some(cast_tail) = rhs.strip_prefix("builtin.unrealized_conversion_cast ") {
        let (val_s, tys_s) = cast_tail
            .split_once(':')
            .ok_or_else(|| OlangError::MlirParse {
                artifact: artifact.to_owned(),
                diagnostic: format!("malformed cast '{rhs}'"),
            })?;
        let dst_s = tys_s.split_once(" to ").map_or(tys_s, |(_, d)| d);
        let dst_ty = parse_mlir_type(artifact, dst_s)?;
        let src = state.lookup(artifact, val_s)?;
        let results = bind_lhs_results(lhs, &[dst_ty], state);
        return Ok(OpKind::Generic {
            op_name: String::from("builtin.unrealized_conversion_cast"),
            operands: vec![src],
            results,
            attrs: Vec::new(),
        });
    }

    let (op_name, rest) = rhs.split_once(' ').ok_or_else(|| OlangError::MlirParse {
        artifact: artifact.to_owned(),
        diagnostic: format!("unrecognized operation '{rhs}'"),
    })?;
    if let Some((before_to, dst_s)) = rest.rsplit_once(" to ")
        && let Some((val_s, _src_s)) = before_to.rsplit_once(':')
    {
        let src = state.lookup(artifact, val_s)?;
        let dst_ty = parse_mlir_type(artifact, dst_s)?;
        let results = bind_lhs_results(lhs, &[dst_ty], state);
        return Ok(OpKind::Generic {
            op_name: op_name.trim().to_owned(),
            operands: vec![src],
            results,
            attrs: Vec::new(),
        });
    }
    let (ops_part, ty_part) =
        split_last_top_level_colon(rest).ok_or_else(|| OlangError::MlirParse {
            artifact: artifact.to_owned(),
            diagnostic: format!("missing ': <type>' in '{rhs}'"),
        })?;
    let mut operands = Vec::new();
    for tok in split_top_level_commas(&ops_part) {
        if tok.trim().starts_with('%') {
            operands.push(state.lookup(artifact, &tok)?);
        }
    }
    let res_ty = parse_mlir_type(artifact, &ty_part)?;
    let results = bind_lhs_results(lhs, &[res_ty], state);
    Ok(OpKind::Generic {
        op_name: op_name.trim().to_owned(),
        operands,
        results,
        attrs: Vec::new(),
    })
}

/// Splits `text` at the last top-level `:` outside quotes, braces, brackets, and parentheses.
///
/// # Arguments
/// * `text` - Input string containing an attribute suffix + `: signature`.
///
/// # Returns
/// Optional `(before_colon, after_colon)` owned strings.
fn split_last_top_level_colon(text: &str) -> Option<(String, String)> {
    let mut depth: u32 = 0;
    let mut in_quotes = false;
    let mut escaped = false;
    let mut last_idx: Option<usize> = None;

    for (byte_idx, ch) in text.char_indices() {
        if in_quotes {
            if escaped {
                escaped = false;
            } else if ch == CH_BACKSLASH {
                escaped = true;
            } else if ch == CH_QUOTE {
                in_quotes = false;
            }
        } else if ch == CH_QUOTE {
            in_quotes = true;
        } else if matches!(ch, '(' | '[' | '{' | '<') {
            depth = depth.saturating_add(1);
        } else if matches!(ch, ')' | ']' | '}' | '>') {
            depth = depth.saturating_sub(1);
        } else if ch == ':' && depth == 0 {
            last_idx = Some(byte_idx);
        }
    }
    let idx = last_idx?;
    let before = text.get(..idx)?.to_owned();
    let after = text.get(idx.saturating_add(1)..)?.to_owned();
    Some((before, after))
}

/// Parsed `func.func` header tuple `(sym_name, visibility, params, ret_types, has_body)`.
type ParsedFnHeader = (
    String,
    SymbolVisibility,
    Vec<(Option<String>, MlirType)>,
    Vec<MlirType>,
    AttrFlag,
);

/// Parses a `func.func` signature header line.
///
/// # Arguments
/// * `artifact` - Diagnostic artifact label.
/// * `header` - Trimmed `func.func` line.
///
/// # Returns
/// [`ParsedFnHeader`] tuple.
///
/// # Errors
/// Returns [`OlangError::MlirParse`] on invalid signature syntax.
fn parse_func_header(artifact: &str, header: &str) -> OlangResult<ParsedFnHeader> {
    let after_kw = header
        .strip_prefix("func.func ")
        .ok_or_else(|| OlangError::MlirParse {
            artifact: artifact.to_owned(),
            diagnostic: format!("expected 'func.func', got '{header}'"),
        })?
        .trim();
    let (visibility, after_vis) = after_kw
        .strip_prefix("private ")
        .map_or((SymbolVisibility::Public, after_kw), |rest| {
            (SymbolVisibility::Private, rest.trim())
        });
    let after_at = after_vis
        .strip_prefix('@')
        .ok_or_else(|| OlangError::MlirParse {
            artifact: artifact.to_owned(),
            diagnostic: format!("missing '@sym' in '{header}'"),
        })?;
    let (raw_sym, open_tail) = after_at
        .split_once('(')
        .ok_or_else(|| OlangError::MlirParse {
            artifact: artifact.to_owned(),
            diagnostic: format!("missing '(' in '{header}'"),
        })?;
    let sym_tr = raw_sym.trim();
    let sym_name = sym_tr
        .strip_prefix(CH_QUOTE)
        .and_then(|s| s.strip_suffix(CH_QUOTE))
        .unwrap_or(sym_tr)
        .to_owned();
    let (params_raw, close_tail) =
        open_tail
            .split_once(')')
            .ok_or_else(|| OlangError::MlirParse {
                artifact: artifact.to_owned(),
                diagnostic: format!("missing ')' in '{header}'"),
            })?;

    let mut params = Vec::new();
    for entry in split_top_level_commas(params_raw) {
        if let Some((pname, pty)) = entry.split_once(':') {
            params.push((
                Some(pname.trim().to_owned()),
                parse_mlir_type(artifact, pty)?,
            ));
        } else {
            params.push((None, parse_mlir_type(artifact, &entry)?));
        }
    }

    let tail = close_tail.trim();
    let (has_body, sig_tail) = tail
        .strip_suffix('{')
        .map_or((AttrFlag::Disabled, tail), |before_brace| {
            (AttrFlag::Enabled, before_brace.trim())
        });
    let sig_no_attrs = sig_tail
        .split_once("attributes")
        .map_or(sig_tail, |(b, _)| b.trim());
    let ret_types = match sig_no_attrs.strip_prefix("->") {
        Some(ret_s) => parse_type_list(artifact, ret_s)?,
        None => Vec::new(),
    };
    Ok((sym_name, visibility, params, ret_types, has_body))
}

/// Parses the body lines `[fn_start .. fn_end)` of a defined `func.func` into `(Vec<BlockSpec>, u32)`.
///
/// # Arguments
/// * `artifact` - Diagnostic artifact label.
/// * `params` - Parsed entry parameter `(name, MlirType)` list.
/// * `body_lines` - Body lines inside `{ ... }`.
///
/// # Returns
/// Pair `(blocks, num_ssa_vals)`.
///
/// # Errors
/// Returns [`OlangError::MlirParse`] if any block header or operation line is malformed.
fn parse_function_body(
    artifact: &str,
    params: &[(Option<String>, MlirType)],
    body_lines: &[&str],
) -> OlangResult<(Vec<BlockSpec>, u32)> {
    let mut state = FnParseState {
        ssa_map: BTreeMap::new(),
        block_map: BTreeMap::new(),
        next_ssa: 0,
    };
    state.block_map.insert(String::from("^bb0"), BlockId::ENTRY);

    let mut entry_args = Vec::with_capacity(params.len());
    for (p_idx, (opt_name, ty)) in params.iter().enumerate() {
        let fallback = format!("%arg{p_idx}");
        let name = opt_name.as_deref().unwrap_or(&fallback);
        entry_args.push(state.define(name, *ty));
    }

    let mut raw_blocks: Vec<(Vec<SsaVal>, Vec<&str>)> = vec![(entry_args, Vec::new())];
    let mut current_blk_idx: usize = 0;

    for &sline in body_lines {
        let st = sline.trim();
        if st.starts_with('^') {
            let before_comment = st.split_once("//").map_or(st, |(b, _)| b).trim();
            let header_core = before_comment
                .strip_suffix(':')
                .unwrap_or(before_comment)
                .trim();
            let (lbl, b_args) = if let Some((l, rest)) = header_core.split_once('(') {
                let bid = state.resolve_block(l);
                let rest_tr = rest.trim();
                let inside = rest_tr.strip_suffix(')').unwrap_or(rest_tr);
                let mut defs = Vec::new();
                for entry in split_top_level_commas(inside) {
                    if let Some((vname, vty)) = entry.split_once(':') {
                        defs.push(state.define(vname, parse_mlir_type(artifact, vty)?));
                    }
                }
                (bid, defs)
            } else {
                (state.resolve_block(header_core), Vec::new())
            };
            current_blk_idx = usize::try_from(lbl.raw()).unwrap_or(0);
            while raw_blocks.len() <= current_blk_idx {
                raw_blocks.push((Vec::new(), Vec::new()));
            }
            if let Some(slot) = raw_blocks.get_mut(current_blk_idx) {
                slot.0 = b_args;
            }
        } else if !st.is_empty()
            && !st.starts_with("//")
            && let Some(cur_blk) = raw_blocks.get_mut(current_blk_idx)
        {
            cur_blk.1.push(st);
        }
    }

    let mut blocks = Vec::with_capacity(raw_blocks.len());
    for (b_args, op_lines) in raw_blocks {
        let mut ops = Vec::with_capacity(op_lines.len());
        for op_line in op_lines {
            ops.push(parse_op_line(artifact, op_line, &mut state)?);
        }
        blocks.push(BlockSpec { args: b_args, ops });
    }
    Ok((blocks, state.next_ssa))
}

/// Parses canonical [`VerifiedMlirText`] containing `func.func` operations into [`MlirModuleSpec`].
///
/// # Arguments
/// * `artifact` - Diagnostic artifact label.
/// * `verified` - Verified MLIR text produced by [`olang_mlir::MlirBackendPort::parse_and_verify`].
///
/// # Returns
/// Reconstructed [`MlirModuleSpec`].
///
/// # Errors
/// Returns [`OlangError::MlirParse`] if `verified` contains unsupported non-`func` top-level constructs.
pub fn parse_verified_mlir_to_spec(
    artifact: &str,
    verified: &VerifiedMlirText,
) -> OlangResult<MlirModuleSpec> {
    let mut functions = Vec::new();
    let lines: Vec<&str> = verified.as_str().lines().collect();
    let mut idx: usize = 0;

    while let Some(&raw_line) = lines.get(idx) {
        let trimmed = raw_line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("//")
            || trimmed.starts_with("module")
            || trimmed == "}"
        {
            idx = idx.saturating_add(1);
            continue;
        }
        let (sym_name, visibility, params, ret_types, has_body) =
            parse_func_header(artifact, trimmed)?;
        idx = idx.saturating_add(1);

        let arg_types: Vec<MlirType> = params.iter().map(|(_, ty)| *ty).collect();
        if has_body == AttrFlag::Disabled {
            functions.push(FunctionSpec {
                sym_name,
                visibility,
                arg_types,
                ret_types,
                blocks: Vec::new(),
                num_ssa_vals: 0,
            });
            continue;
        }

        let fn_start = idx;
        let mut fn_end = idx;
        while let Some(&bline) = lines.get(fn_end) {
            if bline.trim() == "}" {
                break;
            }
            fn_end = fn_end.saturating_add(1);
        }

        let body_slice = lines.get(fn_start..fn_end).unwrap_or_default();
        let (blocks, num_ssa_vals) = parse_function_body(artifact, &params, body_slice)?;

        functions.push(FunctionSpec {
            sym_name,
            visibility,
            arg_types,
            ret_types,
            blocks,
            num_ssa_vals,
        });
        idx = fn_end.saturating_add(1);
    }

    Ok(MlirModuleSpec { functions })
}
