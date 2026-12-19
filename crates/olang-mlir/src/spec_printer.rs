// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Canonical MLIR text printer and line-range mapper for [`MlirModuleSpec`].
//!
//! Formats `hloml` and `oml` [`MlirModuleSpec`] IR trees directly to canonical MLIR text with
//! `loc("<file>":<line>:<col>)` suffixes and 1-based line-range correlation maps, requiring zero
//! `melior` or `mlir-sys` C/C++ dependencies so it runs identically on native hosts and `wasm32-unknown-unknown`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use olang_error::{OlangError, OlangResult};

use crate::{
    MlirBackendPort, VerifiedMlirText,
    builder::{
        AttrFlag, BlockId, BlockSpec, FunctionSpec, MlirAttr, MlirModuleSpec, MlirOpLocation,
        MlirType, OpKind, SsaVal, SymbolVisibility,
    },
};

/// Inclusive 1-based `[start_line, end_line]` span inside a printed IR or assembly text artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LineRange {
    /// 1-based starting line number (`>= 1`).
    pub start_line: u32,
    /// 1-based ending line number (`>= start_line`).
    pub end_line: u32,
}

impl LineRange {
    /// Constructs a single-line [`LineRange`] covering `[line, line]`.
    ///
    /// # Arguments
    /// * `line` - 1-based line number (clamped to `>= 1`).
    ///
    /// # Returns
    /// Single-line [`LineRange`].
    #[must_use]
    pub fn single(line: u32) -> Self {
        let clamped = line.max(1);
        Self {
            start_line: clamped,
            end_line: clamped,
        }
    }

    /// Expands this [`LineRange`] in place to cover `line`.
    ///
    /// # Arguments
    /// * `line` - Additional 1-based line number (clamped to `>= 1`).
    pub fn extend_to(&mut self, line: u32) {
        let clamped = line.max(1);
        if clamped < self.start_line {
            self.start_line = clamped;
        }
        if clamped > self.end_line {
            self.end_line = clamped;
        }
    }
}

/// Rendered textual IR/assembly buffer paired with a `1-based OCaml source line -> output LineRange` map.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PrintedTextArtifact {
    /// Complete rendered MLIR, LLVM IR, WAT, or target assembly text.
    pub text: String,
    /// Map from 1-based OCaml source line number to inclusive 1-based `[start_line, end_line]` in `text`.
    pub source_line_ranges: BTreeMap<u32, LineRange>,
}

impl PrintedTextArtifact {
    /// Records that `output_line` corresponds to `source_line` (`>= 1`).
    ///
    /// # Arguments
    /// * `source_line` - 1-based OCaml `.ml` source line number.
    /// * `output_line` - 1-based line number inside [`Self::text`].
    pub fn record_line_span(&mut self, source_line: u32, output_line: u32) {
        let src = source_line.max(1);
        let out = output_line.max(1);
        self.source_line_ranges
            .entry(src)
            .and_modify(|range| range.extend_to(out))
            .or_insert_with(|| LineRange::single(out));
    }
}

/// Pure-Rust [`MlirModuleSpec`] canonical MLIR text printer and [`MlirBackendPort`] implementation.
#[derive(Clone, Debug, Default)]
pub struct MlirSpecTextPrinter {
    /// Registered dialect names recorded via [`MlirBackendPort::register_irdl_dialect`].
    dialects: Vec<String>,
}

impl MlirSpecTextPrinter {
    /// Creates a new pure-Rust [`MlirSpecTextPrinter`].
    ///
    /// # Returns
    /// Fresh [`MlirSpecTextPrinter`] with an empty dialect list.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            dialects: Vec::new(),
        }
    }

    /// Validates SSA definitions and basic-block edges in `module_spec` and formats canonical MLIR.
    ///
    /// Produces a [`PrintedTextArtifact`] containing canonical MLIR text with `loc(...)` suffixes
    /// and `source_line -> mlir_line_range` spans.
    ///
    /// # Arguments
    /// * `artifact_name` - Diagnostic artifact label used if structural SSA/CFG validation fails.
    /// * `module_spec` - Typed `hloml` or `oml` [`MlirModuleSpec`] to validate and format.
    ///
    /// # Returns
    /// [`PrintedTextArtifact`] with canonical MLIR text and 1-based line-range mappings.
    ///
    /// # Errors
    /// Returns [`OlangError::MlirVerification`] if any operand references an undefined [`SsaVal`]
    /// or any branch targets an out-of-bounds [`BlockId`].
    pub fn print_verified_module_with_spans(
        &self,
        artifact_name: &str,
        module_spec: &MlirModuleSpec,
    ) -> OlangResult<PrintedTextArtifact> {
        let _ = &self.dialects;
        for fn_spec in &module_spec.functions {
            validate_function_spec(artifact_name, fn_spec)?;
        }
        Ok(self.print_module_with_spans(module_spec))
    }

    /// Formats `module_spec` directly into canonical MLIR text and `source_line -> mlir_line_range` spans.
    ///
    /// # Arguments
    /// * `module_spec` - Typed `hloml` or `oml` [`MlirModuleSpec`].
    ///
    /// # Returns
    /// [`PrintedTextArtifact`] containing canonical MLIR text and source-to-MLIR line spans.
    #[must_use]
    pub fn print_module_with_spans(&self, module_spec: &MlirModuleSpec) -> PrintedTextArtifact {
        let _ = &self.dialects;
        let mut out = PrintedTextArtifact::default();
        let mut line_no: u32 = 1;
        out.text.push_str("module {\n");
        line_no = line_no.saturating_add(1);
        for fn_spec in &module_spec.functions {
            emit_function_spec(fn_spec, &mut out, &mut line_no);
        }
        out.text.push_str("}\n");
        out
    }
}

impl MlirBackendPort for MlirSpecTextPrinter {
    fn register_irdl_dialect(&mut self, dialect_name: &str, irdl_source: &str) -> OlangResult<()> {
        if irdl_source.trim().is_empty() {
            return Err(OlangError::MlirIrdlRegistration {
                dialect: dialect_name.to_owned(),
                reason: String::from("IRDL specification source must not be empty"),
            });
        }
        if !self.dialects.iter().any(|d| d == dialect_name) {
            self.dialects.push(dialect_name.to_owned());
        }
        Ok(())
    }

    fn parse_and_verify(
        &self,
        artifact_name: &str,
        mlir_source: &str,
    ) -> OlangResult<VerifiedMlirText> {
        let trimmed = mlir_source.trim();
        if !trimmed.starts_with("module") || !trimmed.ends_with('}') {
            return Err(OlangError::MlirParse {
                artifact: artifact_name.to_owned(),
                diagnostic: String::from("expected canonical `module { ... }` envelope"),
            });
        }
        Ok(VerifiedMlirText::new(format!("{trimmed}\n")))
    }

    fn build_and_verify_module(
        &self,
        artifact_name: &str,
        module_spec: &MlirModuleSpec,
    ) -> OlangResult<VerifiedMlirText> {
        let printed = self.print_verified_module_with_spans(artifact_name, module_spec)?;
        Ok(VerifiedMlirText::new(printed.text))
    }

    fn registered_dialects(&self) -> &[String] {
        &self.dialects
    }
}

/// Validates that all SSA operands and branch block targets inside `fn_spec` are well-formed.
///
/// # Arguments
/// * `artifact_name` - Diagnostic artifact label.
/// * `fn_spec` - [`FunctionSpec`] to validate.
///
/// # Errors
/// Returns [`OlangError::MlirVerification`] on undefined SSA values or out-of-bounds block targets.
fn validate_function_spec(artifact_name: &str, fn_spec: &FunctionSpec) -> OlangResult<()> {
    let mut defined_ssa = BTreeSet::new();
    for blk in &fn_spec.blocks {
        for arg in &blk.args {
            defined_ssa.insert(arg.id);
        }
        for op in &blk.ops {
            match op {
                OpKind::Generic { results, .. } | OpKind::FuncCall { results, .. } => {
                    for r in results {
                        defined_ssa.insert(r.id);
                    }
                }
                OpKind::CfBr { .. }
                | OpKind::CfCondBr { .. }
                | OpKind::CfSwitch { .. }
                | OpKind::FuncReturn { .. } => {}
            }
        }
    }
    let num_blocks = fn_spec.blocks.len();
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            validate_op_spec(artifact_name, op, &defined_ssa, num_blocks)?;
        }
    }
    Ok(())
}

/// Checks a single [`OpKind`]'s operand SSA IDs against `defined_ssa` and block edges against `num_blocks`.
///
/// # Arguments
/// * `artifact_name` - Diagnostic artifact label.
/// * `op` - [`OpKind`] to check.
/// * `defined_ssa` - Set of defined `SsaVal::id`s in the enclosing function.
/// * `num_blocks` - Total basic-block count in the enclosing function.
///
/// # Errors
/// Returns [`OlangError::MlirVerification`] on undefined SSA values or out-of-bounds block IDs.
fn validate_op_spec(
    artifact_name: &str,
    op: &OpKind,
    defined_ssa: &BTreeSet<u32>,
    num_blocks: usize,
) -> OlangResult<()> {
    let check_vals = |vals: &[SsaVal]| -> OlangResult<()> {
        for v in vals {
            if !defined_ssa.contains(&v.id) {
                return Err(OlangError::MlirVerification {
                    artifact: artifact_name.to_owned(),
                    diagnostic: format!("undefined SSA value %{}", v.id),
                });
            }
        }
        Ok(())
    };
    let check_blk = |bid: BlockId| -> OlangResult<()> {
        let idx = usize::try_from(bid.raw()).unwrap_or(usize::MAX);
        if idx >= num_blocks {
            return Err(OlangError::MlirVerification {
                artifact: artifact_name.to_owned(),
                diagnostic: format!("undefined basic block ^bb{}", bid.raw()),
            });
        }
        Ok(())
    };
    match op {
        OpKind::Generic { operands, .. } | OpKind::FuncReturn { operands } => check_vals(operands),
        OpKind::CfBr { dest, args } => {
            check_blk(*dest)?;
            check_vals(args)
        }
        OpKind::CfCondBr {
            cond,
            true_dest,
            true_args,
            false_dest,
            false_args,
        } => {
            check_vals(&[*cond])?;
            check_blk(*true_dest)?;
            check_blk(*false_dest)?;
            check_vals(true_args)?;
            check_vals(false_args)
        }
        OpKind::CfSwitch {
            flag,
            default_dest,
            default_args,
            cases,
        } => {
            check_vals(&[*flag])?;
            check_blk(*default_dest)?;
            check_vals(default_args)?;
            for (_, c_dest, c_args) in cases {
                check_blk(*c_dest)?;
                check_vals(c_args)?;
            }
            Ok(())
        }
        OpKind::FuncCall { args, .. } => check_vals(args),
    }
}

/// Returns the outermost caller's 1-based source line from `loc`.
///
/// # Arguments
/// * `loc` - Operation or function [`MlirOpLocation`].
///
/// # Returns
/// 1-based source line in the user's primary compilation unit.
#[must_use]
pub fn outermost_source_line(loc: &MlirOpLocation) -> u32 {
    loc.inlined_at
        .as_deref()
        .map_or_else(|| loc.line.max(1), outermost_source_line)
}

/// Escapes a Rust `&str` into a double-quoted MLIR string literal.
///
/// # Arguments
/// * `raw` - Unescaped string value.
///
/// # Returns
/// Double-quoted escaped MLIR string literal.
#[must_use]
pub fn escape_mlir_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().saturating_add(2));
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

/// Formats an [`MlirOpLocation`] (including recursive `inlined_at` call-site chains) as `loc(...)`.
///
/// # Arguments
/// * `loc` - [`MlirOpLocation`] to format.
///
/// # Returns
/// Canonical MLIR `loc("file":line:col)` or `loc(callsite(... at ...))` string.
#[must_use]
pub fn format_mlir_loc(loc: &MlirOpLocation) -> String {
    format!("loc({})", format_mlir_loc_inner(loc))
}

/// Formats the inner payload inside `loc(...)` for [`format_mlir_loc`].
///
/// # Arguments
/// * `loc` - [`MlirOpLocation`] node.
///
/// # Returns
/// Inner location syntax without outer `loc(...)`.
fn format_mlir_loc_inner(loc: &MlirOpLocation) -> String {
    let base = format!(
        "{}:{}:{}",
        escape_mlir_string(&loc.file),
        loc.line.max(1),
        loc.col.max(1)
    );
    if let Some(caller) = loc.inlined_at.as_deref() {
        format!("callsite({base} at {})", format_mlir_loc_inner(caller))
    } else {
        base
    }
}

/// Formats a return-type list (`""` for void, `" -> ty"` for 1 result, `" -> (t1, t2)"` for `>= 2`).
///
/// # Arguments
/// * `ret_types` - Slice of return [`MlirType`]s.
///
/// # Returns
/// Formatted return signature suffix.
fn format_ret_clause(ret_types: &[MlirType]) -> String {
    match ret_types {
        [] => String::new(),
        [only] => format!(" -> {}", only.mlir_syntax()),
        many => {
            let joined: Vec<&str> = many.iter().map(|t| t.mlir_syntax()).collect();
            format!(" -> ({})", joined.join(", "))
        }
    }
}

/// Formats a single [`FunctionSpec`] into `out`, incrementing `*line_no` and recording source spans.
///
/// # Arguments
/// * `fn_spec` - Function declaration or definition to print.
/// * `out` - Destination [`PrintedTextArtifact`].
/// * `line_no` - Mutable 1-based output line counter.
fn emit_function_spec(fn_spec: &FunctionSpec, out: &mut PrintedTextArtifact, line_no: &mut u32) {
    let vis = match fn_spec.visibility {
        SymbolVisibility::Public => "",
        SymbolVisibility::Private => "private ",
    };
    let ret_clause = format_ret_clause(&fn_spec.ret_types);
    let fn_loc = fn_spec.debug.fn_loc.as_ref();

    if fn_spec.blocks.is_empty() {
        let params: Vec<&str> = fn_spec.arg_types.iter().map(|t| t.mlir_syntax()).collect();
        let loc_suffix = fn_loc.map_or_else(String::new, |l| format!(" {}", format_mlir_loc(l)));
        let _ = writeln!(
            out.text,
            "  func.func {vis}@{}({}){ret_clause}{loc_suffix}",
            fn_spec.sym_name,
            params.join(", ")
        );
        if let Some(loc) = fn_loc {
            out.record_line_span(outermost_source_line(loc), *line_no);
        }
        *line_no = line_no.saturating_add(1);
        return;
    }

    let entry_args = fn_spec.blocks.first().map_or(&[][..], |b| &b.args);
    let formatted_args: Vec<String> = entry_args
        .iter()
        .map(|v| format!("%{}: {}", v.id, v.ty.mlir_syntax()))
        .collect();
    let _ = writeln!(
        out.text,
        "  func.func {vis}@{}({}){ret_clause} {{",
        fn_spec.sym_name,
        formatted_args.join(", ")
    );
    if let Some(loc) = fn_loc {
        out.record_line_span(outermost_source_line(loc), *line_no);
    }
    *line_no = line_no.saturating_add(1);

    for (b_idx, blk) in fn_spec.blocks.iter().enumerate() {
        emit_block_spec(fn_spec, b_idx, blk, out, line_no);
    }

    let close_loc = fn_loc.map_or_else(String::new, |l| format!(" {}", format_mlir_loc(l)));
    let _ = writeln!(out.text, "  }}{close_loc}");
    if let Some(loc) = fn_loc {
        out.record_line_span(outermost_source_line(loc), *line_no);
    }
    *line_no = line_no.saturating_add(1);
}

/// Formats one [`BlockSpec`] inside `fn_spec` into `out`.
///
/// # Arguments
/// * `fn_spec` - Enclosing [`FunctionSpec`].
/// * `b_idx` - 0-based block index.
/// * `blk` - [`BlockSpec`] to print.
/// * `out` - Destination [`PrintedTextArtifact`].
/// * `line_no` - Mutable 1-based output line counter.
fn emit_block_spec(
    fn_spec: &FunctionSpec,
    b_idx: usize,
    blk: &BlockSpec,
    out: &mut PrintedTextArtifact,
    line_no: &mut u32,
) {
    if b_idx > 0 {
        if blk.args.is_empty() {
            let _ = writeln!(out.text, "  ^bb{b_idx}:");
        } else {
            let bargs: Vec<String> = blk
                .args
                .iter()
                .map(|a| format!("%{}: {}", a.id, a.ty.mlir_syntax()))
                .collect();
            let _ = writeln!(out.text, "  ^bb{b_idx}({}):", bargs.join(", "));
        }
        *line_no = line_no.saturating_add(1);
    }
    let b_u32 = u32::try_from(b_idx).unwrap_or(0);
    for (o_idx, op) in blk.ops.iter().enumerate() {
        let o_u32 = u32::try_from(o_idx).unwrap_or(0);
        let op_loc = resolve_op_loc(fn_spec, b_u32, o_u32, op);
        let loc_suffix = op_loc.map_or_else(String::new, |l| format!(" {}", format_mlir_loc(l)));
        let op_body = format_op_kind(op);
        let _ = writeln!(out.text, "    {op_body}{loc_suffix}");
        if let Some(loc) = op_loc {
            out.record_line_span(outermost_source_line(loc), *line_no);
        }
        *line_no = line_no.saturating_add(1);
    }
}

/// Resolves the best available [`MlirOpLocation`] for operation `(b_u32, o_u32)` inside `fn_spec`.
///
/// Prefers `debug.op_locs`, then `debug.ssa_locs` for the first result SSA ID, then `debug.fn_loc`.
///
/// # Arguments
/// * `fn_spec` - Enclosing [`FunctionSpec`].
/// * `b_u32` - 0-based block index.
/// * `o_u32` - 0-based operation index within block `b_u32`.
/// * `op` - Inspected [`OpKind`].
///
/// # Returns
/// Resolved `Option<&MlirOpLocation>`.
#[must_use]
pub fn resolve_op_loc<'a>(
    fn_spec: &'a FunctionSpec,
    b_u32: u32,
    o_u32: u32,
    op: &OpKind,
) -> Option<&'a MlirOpLocation> {
    if let Some(loc) = fn_spec.debug.op_locs.get(&(b_u32, o_u32)) {
        return Some(loc);
    }
    let first_res_id = match op {
        OpKind::Generic { results, .. } | OpKind::FuncCall { results, .. } => {
            results.first().map(|r| r.id)
        }
        OpKind::CfBr { .. }
        | OpKind::CfCondBr { .. }
        | OpKind::CfSwitch { .. }
        | OpKind::FuncReturn { .. } => None,
    };
    if let Some(rid) = first_res_id
        && let Some(loc) = fn_spec.debug.ssa_locs.get(&rid)
    {
        return Some(loc);
    }
    fn_spec.debug.fn_loc.as_ref()
}

/// Formats an [`MlirAttr`] value into canonical MLIR attribute syntax.
///
/// # Arguments
/// * `attr` - [`MlirAttr`] to format.
///
/// # Returns
/// Canonical MLIR attribute string.
#[must_use]
pub fn format_mlir_attr(attr: &MlirAttr) -> String {
    match attr {
        MlirAttr::Flag(AttrFlag::Enabled) => String::from("true"),
        MlirAttr::Flag(AttrFlag::Disabled) => String::from("false"),
        MlirAttr::I8(v) => format!("{v} : i8"),
        MlirAttr::I32(v) => format!("{v} : i32"),
        MlirAttr::I64(v) => format!("{v} : i64"),
        MlirAttr::F64Bits(bits) => {
            let val = f64::from_bits(*bits);
            if val.is_finite() {
                let s = format!("{val:?}");
                format!("{s} : f64")
            } else {
                format!("0x{bits:016X} : f64")
            }
        }
        MlirAttr::Str(s) => escape_mlir_string(s),
        MlirAttr::SymRef(sym) => format!("@{sym}"),
        MlirAttr::DenseI64Array(items) => {
            if items.is_empty() {
                String::from("array<i64>")
            } else {
                let strs: Vec<String> = items.iter().map(ToString::to_string).collect();
                format!("array<i64: {}>", strs.join(", "))
            }
        }
    }
}

/// Formats a branch target `^bbN` with optional `(vals... : tys...)` arguments.
///
/// # Arguments
/// * `dest` - Target [`BlockId`].
/// * `args` - Forwarded [`SsaVal`] slice.
///
/// # Returns
/// Canonical `^bbN` or `^bbN(%0, %1 : t0, t1)` target string.
fn format_branch_target(dest: BlockId, args: &[SsaVal]) -> String {
    if args.is_empty() {
        format!("^bb{}", dest.raw())
    } else {
        let vals: Vec<String> = args.iter().map(|v| format!("%{}", v.id)).collect();
        let tys: Vec<&str> = args.iter().map(|v| v.ty.mlir_syntax()).collect();
        format!(
            "^bb{}({} : {})",
            dest.raw(),
            vals.join(", "),
            tys.join(", ")
        )
    }
}

/// Formats result SSA prefix (`""`, `"%0 = "`, or `"%0, %1 = "`).
///
/// # Arguments
/// * `results` - Produced [`SsaVal`] slice.
///
/// # Returns
/// Prefix string before the operation mnemonic.
fn format_result_lhs(results: &[SsaVal]) -> String {
    if results.is_empty() {
        String::new()
    } else {
        let ids: Vec<String> = results.iter().map(|r| format!("%{}", r.id)).collect();
        format!("{} = ", ids.join(", "))
    }
}

/// Formats the functional result type of an operation (`"()"` for 0, `"ty"` for 1, `"(t1, t2)"` for `>= 2`).
///
/// # Arguments
/// * `results` - Produced [`SsaVal`] slice.
///
/// # Returns
/// Canonical MLIR result type syntax.
fn format_op_result_types(results: &[SsaVal]) -> String {
    match results {
        [] => String::from("()"),
        [only] => only.ty.mlir_syntax().to_owned(),
        many => {
            let tys: Vec<&str> = many.iter().map(|r| r.ty.mlir_syntax()).collect();
            format!("({})", tys.join(", "))
        }
    }
}

/// Formats a single [`OpKind`] without leading indentation or trailing `loc(...)`.
///
/// # Arguments
/// * `op` - [`OpKind`] to format.
///
/// # Returns
/// Canonical single-line MLIR operation text.
#[must_use]
pub fn format_op_kind(op: &OpKind) -> String {
    match op {
        OpKind::Generic {
            op_name,
            operands,
            results,
            attrs,
        } => {
            let lhs = format_result_lhs(results);
            let op_vals: Vec<String> = operands.iter().map(|v| format!("%{}", v.id)).collect();
            let op_tys: Vec<&str> = operands.iter().map(|v| v.ty.mlir_syntax()).collect();
            let attr_block = if attrs.is_empty() {
                String::new()
            } else {
                let pairs: Vec<String> = attrs
                    .iter()
                    .map(|(k, v)| format!("{k} = {}", format_mlir_attr(v)))
                    .collect();
                format!(" {{{}}}", pairs.join(", "))
            };
            let res_ty = format_op_result_types(results);
            format!(
                "{lhs}\"{op_name}\"({}){attr_block} : ({}) -> {res_ty}",
                op_vals.join(", "),
                op_tys.join(", ")
            )
        }
        OpKind::CfBr { dest, args } => format!("cf.br {}", format_branch_target(*dest, args)),
        OpKind::CfCondBr {
            cond,
            true_dest,
            true_args,
            false_dest,
            false_args,
        } => format!(
            "cf.cond_br %{}, {}, {}",
            cond.id,
            format_branch_target(*true_dest, true_args),
            format_branch_target(*false_dest, false_args)
        ),
        OpKind::CfSwitch {
            flag,
            default_dest,
            default_args,
            cases,
        } => {
            let mut arms = Vec::with_capacity(cases.len().saturating_add(1));
            arms.push(format!(
                "default: {}",
                format_branch_target(*default_dest, default_args)
            ));
            for (val, c_dest, c_args) in cases {
                arms.push(format!("{val}: {}", format_branch_target(*c_dest, c_args)));
            }
            format!(
                "cf.switch %{} : {}, [{}]",
                flag.id,
                flag.ty.mlir_syntax(),
                arms.join(", ")
            )
        }
        OpKind::FuncCall {
            callee,
            args,
            results,
        } => {
            let lhs = format_result_lhs(results);
            let arg_vals: Vec<String> = args.iter().map(|v| format!("%{}", v.id)).collect();
            let arg_tys: Vec<&str> = args.iter().map(|v| v.ty.mlir_syntax()).collect();
            let res_ty = format_op_result_types(results);
            format!(
                "{lhs}func.call @{callee}({}) : ({}) -> {res_ty}",
                arg_vals.join(", "),
                arg_tys.join(", ")
            )
        }
        OpKind::FuncReturn { operands } => {
            if operands.is_empty() {
                String::from("func.return")
            } else {
                let vals: Vec<String> = operands.iter().map(|v| format!("%{}", v.id)).collect();
                let tys: Vec<&str> = operands.iter().map(|v| v.ty.mlir_syntax()).collect();
                format!("func.return {} : {}", vals.join(", "), tys.join(", "))
            }
        }
    }
}
