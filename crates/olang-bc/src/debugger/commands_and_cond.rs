// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Interactive debugger command parser, conditional breakpoint evaluator, and frame formatter.

use std::fmt::Write as _;

use olang_error::{OlangError, OlangResult};
use olang_rt::compare::{FloatNanPolicy, StructuralOrdering};

use crate::{
    gc::{phys_equal_values, structural_compare},
    vm::{Vm, VmValue, lookup_unit_fn},
};

use super::{
    Breakpoint, CondAtom, CondCmpOp, CondExpr, DebugCommandOutcome, DebugLocation, DebugStopReason,
    TimeTravelDebugger,
};

impl TimeTravelDebugger {
    /// Checks whether the current VM location hits any registered [`Breakpoint`] (and satisfies its `if <expr>` condition).
    ///
    /// # Arguments
    /// * `prev_loc` - Optional location prior to this step.
    ///
    /// # Returns
    /// `Some(Breakpoint)` if triggered and condition is true.
    pub(super) fn matching_breakpoint(
        &self,
        prev_loc: Option<&DebugLocation>,
    ) -> Option<Breakpoint> {
        let cur = self.current_location()?;
        for bp in &self.breakpoints {
            let location_hit = match bp {
                Breakpoint::Function(fname) => cur.pc == 0 && &cur.func_name == fname,
                Breakpoint::Line { file, line } => {
                    cur.line == *line
                        && file.as_ref().is_none_or(|f| cur.file.ends_with(f.as_str()))
                        && prev_loc.is_none_or(|p| {
                            (&p.file, &p.func_name, p.line) != (&cur.file, &cur.func_name, cur.line)
                        })
                }
            };
            if location_hit && self.breakpoint_condition_satisfied(bp) {
                return Some(bp.clone());
            }
        }
        None
    }

    /// Evaluates the optional `if <expr>` [`CondExpr`] attached to `bp` in the innermost active frame.
    ///
    /// # Arguments
    /// * `bp` - Candidate [`Breakpoint`].
    ///
    /// # Returns
    /// `true` when unconditional or when `parsed_condition` evaluates to `true`.
    fn breakpoint_condition_satisfied(&self, bp: &Breakpoint) -> bool {
        let Some(cond) = self
            .breakpoint_meta
            .get(bp)
            .and_then(|m| m.parsed_condition.as_ref())
        else {
            return true;
        };
        self.eval_cond_expr(cond)
    }

    /// Recursively evaluates a [`CondExpr`] against live variables in the active frame and heap.
    ///
    /// # Arguments
    /// * `expr` - Parsed [`CondExpr`].
    ///
    /// # Returns
    /// Evaluated boolean result (`false` if a referenced variable is unbound).
    fn eval_cond_expr(&self, expr: &CondExpr) -> bool {
        match expr {
            CondExpr::Or(l, r) => self.eval_cond_expr(l) || self.eval_cond_expr(r),
            CondExpr::And(l, r) => self.eval_cond_expr(l) && self.eval_cond_expr(r),
            CondExpr::Not(inner) => !self.eval_cond_expr(inner),
            CondExpr::Atom(atom) => matches!(self.eval_cond_atom(atom), Some(VmValue::Bool(true))),
            CondExpr::Compare { op, lhs, rhs } => {
                let (Some(lv), Some(rv)) = (self.eval_cond_atom(lhs), self.eval_cond_atom(rhs))
                else {
                    return false;
                };
                self.eval_cond_cmp(*op, &lv, &rv)
            }
        }
    }

    /// Evaluates a [`CondCmpOp`] between two resolved [`VmValue`] operands.
    ///
    /// # Arguments
    /// * `op` - Comparison operator.
    /// * `lv` - Left value.
    /// * `rv` - Right value.
    ///
    /// # Returns
    /// Boolean comparison result.
    fn eval_cond_cmp(&self, op: CondCmpOp, lv: &VmValue, rv: &VmValue) -> bool {
        match op {
            CondCmpOp::PhysEq => phys_equal_values(lv, rv),
            CondCmpOp::PhysNe => !phys_equal_values(lv, rv),
            CondCmpOp::StructEq => matches!(
                structural_compare(lv, rv, &self.vm.state().heap, FloatNanPolicy::Ieee754),
                Ok(StructuralOrdering::Equal)
            ),
            CondCmpOp::StructNe => {
                structural_compare(lv, rv, &self.vm.state().heap, FloatNanPolicy::Ieee754)
                    .is_ok_and(|ord| ord != StructuralOrdering::Equal)
            }
            CondCmpOp::Lt => matches!(
                structural_compare(lv, rv, &self.vm.state().heap, FloatNanPolicy::Ieee754),
                Ok(StructuralOrdering::Less)
            ),
            CondCmpOp::Le => matches!(
                structural_compare(lv, rv, &self.vm.state().heap, FloatNanPolicy::Ieee754),
                Ok(StructuralOrdering::Less | StructuralOrdering::Equal)
            ),
            CondCmpOp::Gt => matches!(
                structural_compare(lv, rv, &self.vm.state().heap, FloatNanPolicy::Ieee754),
                Ok(StructuralOrdering::Greater)
            ),
            CondCmpOp::Ge => matches!(
                structural_compare(lv, rv, &self.vm.state().heap, FloatNanPolicy::Ieee754),
                Ok(StructuralOrdering::Greater | StructuralOrdering::Equal)
            ),
        }
    }

    /// Resolves a [`CondAtom`] into a runtime [`VmValue`].
    ///
    /// # Arguments
    /// * `atom` - [`CondAtom`].
    ///
    /// # Returns
    /// `Some(VmValue)` if literal or bound variable.
    fn eval_cond_atom(&self, atom: &CondAtom) -> Option<VmValue> {
        match atom {
            CondAtom::Unit => Some(VmValue::Unit),
            CondAtom::Bool(b) => Some(VmValue::Bool(*b)),
            CondAtom::Int(n) => Some(VmValue::Int(*n)),
            CondAtom::Int32(n) => Some(VmValue::Int32(*n)),
            CondAtom::Int64(n) => Some(VmValue::Int64(*n)),
            CondAtom::Nativeint(n) => Some(VmValue::Nativeint(*n)),
            CondAtom::Float(f) => Some(VmValue::Float(*f)),
            CondAtom::Char(c) => Some(VmValue::Char(*c)),
            CondAtom::Str(s) => Some(VmValue::String(s.clone())),
            CondAtom::Path(p) => self.resolve_path_value(p),
            CondAtom::DerefPath(p) => {
                let VmValue::Record(hid) = self.resolve_path_value(p)? else {
                    return None;
                };
                self.vm.heap_record(hid)?.get("contents").cloned()
            }
        }
    }

    /// Parses and executes one text debugger command line.
    ///
    /// Supports `break`, `delete`, `info`, `step`, `next`, `finish`, `backstep`, `continue`, `rc`,
    /// `goto`, `up`, `down`, `frame`, `print`, `locals`, `bt`, `stdout`, and `quit`.
    ///
    /// # Arguments
    /// * `raw_cmd` - Single command line.
    ///
    /// # Returns
    /// [`DebugCommandOutcome`] containing formatted status text or [`DebugCommandOutcome::Quit`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid command syntax or VM fuel exhaustion.
    pub fn execute_command(&mut self, raw_cmd: &str) -> OlangResult<DebugCommandOutcome> {
        let trimmed = raw_cmd.trim();
        if trimmed.is_empty() {
            return Ok(DebugCommandOutcome::Output(String::new()));
        }
        let mut parts = trimmed.split_whitespace();
        let verb = parts.next().unwrap_or("");
        let rest = trimmed.strip_prefix(verb).unwrap_or("").trim();
        match verb {
            "quit" | "q" => Ok(DebugCommandOutcome::Quit),
            "break" | "b" => self.cmd_break(rest),
            "delete" | "d" => self.cmd_delete(rest),
            "info" => self.cmd_info(rest),
            "step" | "s" => {
                let r = self.step()?;
                Ok(DebugCommandOutcome::Output(self.format_stop_summary(&r)))
            }
            "next" | "n" => {
                let r = self.step_over()?;
                Ok(DebugCommandOutcome::Output(self.format_stop_summary(&r)))
            }
            "finish" | "fin" => {
                let r = self.step_out()?;
                Ok(DebugCommandOutcome::Output(self.format_stop_summary(&r)))
            }
            "backstep" | "back" | "bs" => {
                let r = self.backstep();
                Ok(DebugCommandOutcome::Output(self.format_stop_summary(&r)))
            }
            "continue" | "c" => {
                let r = self.continue_forward()?;
                Ok(DebugCommandOutcome::Output(self.format_stop_summary(&r)))
            }
            "reverse-continue" | "rc" => {
                let r = self.reverse_continue();
                Ok(DebugCommandOutcome::Output(self.format_stop_summary(&r)))
            }
            _ => self.execute_navigation_or_inspect_cmd(verb, rest),
        }
    }

    /// Dispatches `goto`, `up`, `down`, `frame`, `print`, `locals`, `bt`, and `stdout` commands.
    ///
    /// # Arguments
    /// * `verb` - Command keyword.
    /// * `rest` - Trimmed command arguments.
    ///
    /// # Returns
    /// [`DebugCommandOutcome`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on unknown command or invalid frame/step arguments.
    fn execute_navigation_or_inspect_cmd(
        &mut self,
        verb: &str,
        rest: &str,
    ) -> OlangResult<DebugCommandOutcome> {
        match verb {
            "goto" => {
                let target = rest.parse::<u64>().map_err(|_| OlangError::CliUsage {
                    tool: "olang-debug",
                    message: format!("goto expects a non-negative step integer, got '{rest}'"),
                })?;
                let r = self.goto_step(target)?;
                Ok(DebugCommandOutcome::Output(self.format_stop_summary(&r)))
            }
            "up" => {
                let loc = self.frame_up()?;
                Ok(DebugCommandOutcome::Output(self.format_frame_summary(&loc)))
            }
            "down" => {
                let loc = self.frame_down()?;
                Ok(DebugCommandOutcome::Output(self.format_frame_summary(&loc)))
            }
            "frame" | "f" => {
                let loc = if rest.is_empty() {
                    self.select_frame(self.selected_frame)?
                } else {
                    let idx = rest.parse::<usize>().map_err(|_| OlangError::CliUsage {
                        tool: "olang-debug",
                        message: format!("frame expects a non-negative index, got '{rest}'"),
                    })?;
                    self.select_frame(idx)?
                };
                Ok(DebugCommandOutcome::Output(self.format_frame_summary(&loc)))
            }
            "print" | "p" => {
                let rendered = self
                    .inspect_value(rest)
                    .unwrap_or_else(|| format!("<unbound '{rest}'>"));
                Ok(DebugCommandOutcome::Output(format!("{rest} = {rendered}")))
            }
            "locals" => {
                let mut buf = String::new();
                for (k, v) in self.inspect_locals() {
                    let _ = writeln!(buf, "{k} = {v}");
                }
                Ok(DebugCommandOutcome::Output(buf.trim_end().to_owned()))
            }
            "backtrace" | "bt" => {
                let mut buf = String::new();
                for (idx, loc) in self.backtrace().iter().enumerate() {
                    let marker = if idx == self.selected_frame { "*" } else { " " };
                    let _ = writeln!(
                        buf,
                        "{marker}#{idx} {} ({}:{} pc={})",
                        loc.func_name, loc.file, loc.line, loc.pc
                    );
                }
                Ok(DebugCommandOutcome::Output(buf.trim_end().to_owned()))
            }
            "stdout" | "output" => Ok(DebugCommandOutcome::Output(self.stdout().to_owned())),
            _ => Err(OlangError::CliUsage {
                tool: "olang-debug",
                message: format!("unknown debugger command '{verb}'"),
            }),
        }
    }

    /// Handles `break <spec> [if <expr>]`.
    ///
    /// # Arguments
    /// * `rest` - Breakpoint spec and optional `if <expr>` clause.
    ///
    /// # Returns
    /// [`DebugCommandOutcome::Output`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] on invalid breakpoint spec or condition syntax.
    fn cmd_break(&mut self, rest: &str) -> OlangResult<DebugCommandOutcome> {
        let (spec_str, cond_opt) = if let Some((sp, cd)) = rest.split_once(" if ") {
            (sp.trim(), Some(cd.trim()))
        } else if let Some(sp) = rest.strip_suffix(" if") {
            (sp.trim(), Some(""))
        } else {
            (rest, None)
        };
        if cond_opt.is_some_and(str::is_empty) {
            return Err(OlangError::CliUsage {
                tool: "olang-debug",
                message: String::from("expected condition expression after 'if'"),
            });
        }
        let bp = parse_breakpoint_spec(spec_str)?;
        let id = self.add_conditional_breakpoint(bp.clone(), cond_opt)?;
        let msg = cond_opt.map_or_else(
            || format!("Breakpoint #{id} set: {bp:?}"),
            |c| format!("Breakpoint #{id} set: {bp:?} if {c}"),
        );
        Ok(DebugCommandOutcome::Output(msg))
    }

    /// Handles `delete <#id | spec>`.
    ///
    /// # Arguments
    /// * `rest` - Breakpoint `#id` or location specification.
    ///
    /// # Returns
    /// [`DebugCommandOutcome::Output`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] on invalid specification.
    fn cmd_delete(&mut self, rest: &str) -> OlangResult<DebugCommandOutcome> {
        if let Some(id_txt) = rest.strip_prefix('#')
            && let Ok(target_id) = id_txt.trim().parse::<u32>()
        {
            let found = self
                .breakpoint_meta
                .iter()
                .find(|(_, m)| m.id == target_id)
                .map(|(bp, _)| bp.clone());
            let removed = found.as_ref().is_some_and(|bp| self.remove_breakpoint(bp));
            return Ok(DebugCommandOutcome::Output(format!(
                "Removed={removed}: #{target_id}"
            )));
        }
        let bp = parse_breakpoint_spec(rest)?;
        let removed = self.remove_breakpoint(&bp);
        Ok(DebugCommandOutcome::Output(format!(
            "Removed={removed}: {bp:?}"
        )))
    }

    /// Handles `info breakpoints` / `info b`.
    ///
    /// # Arguments
    /// * `rest` - Subtopic (`"breakpoints"` or `"b"`).
    ///
    /// # Returns
    /// [`DebugCommandOutcome::Output`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] on unknown `info` subtopic.
    fn cmd_info(&self, rest: &str) -> OlangResult<DebugCommandOutcome> {
        match rest {
            "breakpoints" | "b" => Ok(DebugCommandOutcome::Output(self.format_breakpoints_info())),
            _ => Err(OlangError::CliUsage {
                tool: "olang-debug",
                message: format!("unknown info topic '{rest}' (expected 'breakpoints' or 'b')"),
            }),
        }
    }

    /// Formats a concise summary of the selected frame [`DebugLocation`].
    ///
    /// # Arguments
    /// * `loc` - Selected [`DebugLocation`].
    ///
    /// # Returns
    /// Formatted frame summary line.
    fn format_frame_summary(&self, loc: &DebugLocation) -> String {
        format!(
            "#{} {} at {}:{} (pc={}, step={})",
            self.selected_frame, loc.func_name, loc.file, loc.line, loc.pc, loc.step_count
        )
    }

    /// Formats a concise human-readable summary of `reason` and the current [`DebugLocation`].
    ///
    /// # Arguments
    /// * `reason` - [`DebugStopReason`].
    ///
    /// # Returns
    /// Formatted status line.
    fn format_stop_summary(&self, reason: &DebugStopReason) -> String {
        if let Some(loc) = self.current_location() {
            format!(
                "{reason:?} at {}:{} in {} (pc={}, step={})",
                loc.file, loc.line, loc.func_name, loc.pc, loc.step_count
            )
        } else {
            format!("{reason:?} (step={})", self.current_step())
        }
    }
}

/// Parses a breakpoint argument (`"<line>"`, `"<file>:<line>"`, or `"fn <name>"`).
///
/// # Arguments
/// * `spec` - Breakpoint specification text.
///
/// # Returns
/// Parsed [`Breakpoint`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `spec` is empty or has a non-numeric line.
fn parse_breakpoint_spec(spec: &str) -> OlangResult<Breakpoint> {
    if spec == "fn" || spec.starts_with("fn ") {
        let cleaned = spec.get(2..).unwrap_or("").trim();
        if cleaned.is_empty() {
            return Err(OlangError::CliUsage {
                tool: "olang-debug",
                message: String::from("empty function name in breakpoint specification"),
            });
        }
        return Ok(Breakpoint::Function(cleaned.to_owned()));
    }
    if let Some((fpart, lpart)) = spec.rsplit_once(':')
        && !fpart.trim().is_empty()
        && let Ok(line) = lpart.trim().parse::<u32>()
    {
        return Ok(Breakpoint::Line {
            file: Some(fpart.trim().to_owned()),
            line,
        });
    }
    if let Ok(line) = spec.parse::<u32>() {
        return Ok(Breakpoint::Line { file: None, line });
    }
    Err(OlangError::CliUsage {
        tool: "olang-debug",
        message: format!("invalid breakpoint specification '{spec}'"),
    })
}

/// Parses a conditional breakpoint expression (`||`, `&&`, `not`, comparisons, literals, `!ref`, variables).
///
/// # Arguments
/// * `raw` - Raw condition expression text.
///
/// # Returns
/// Parsed [`CondExpr`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on malformed expression syntax.
pub(super) fn parse_cond_expr(raw: &str) -> OlangResult<CondExpr> {
    let trimmed = strip_enclosing_parens(raw.trim());
    if trimmed.is_empty() {
        return Err(OlangError::CliUsage {
            tool: "olang-debug",
            message: String::from("breakpoint condition must not be empty"),
        });
    }
    if let Some((l, r)) = split_top_level_binary(trimmed, "||") {
        return Ok(CondExpr::Or(
            Box::new(parse_cond_expr(l)?),
            Box::new(parse_cond_expr(r)?),
        ));
    }
    if let Some((l, r)) = split_top_level_binary(trimmed, "&&") {
        return Ok(CondExpr::And(
            Box::new(parse_cond_expr(l)?),
            Box::new(parse_cond_expr(r)?),
        ));
    }
    if let Some(rest) = trimmed.strip_prefix("not ") {
        return Ok(CondExpr::Not(Box::new(parse_cond_expr(rest)?)));
    }
    for (tok, op) in [
        ("==", CondCmpOp::PhysEq),
        ("!=", CondCmpOp::PhysNe),
        ("<>", CondCmpOp::StructNe),
        ("<=", CondCmpOp::Le),
        (">=", CondCmpOp::Ge),
        ("=", CondCmpOp::StructEq),
        ("<", CondCmpOp::Lt),
        (">", CondCmpOp::Gt),
    ] {
        if let Some((l, r)) = split_top_level_binary(trimmed, tok) {
            return Ok(CondExpr::Compare {
                op,
                lhs: parse_cond_atom(l)?,
                rhs: parse_cond_atom(r)?,
            });
        }
    }
    Ok(CondExpr::Atom(parse_cond_atom(trimmed)?))
}

/// Strips matching outer parentheses `(...)` when they enclose the entire expression.
///
/// # Arguments
/// * `s` - Trimmed expression slice.
///
/// # Returns
/// Unwrapped expression slice.
fn strip_enclosing_parens(mut s: &str) -> &str {
    while s.len() > 2 && s.starts_with('(') && s.ends_with(')') {
        let inner = s
            .strip_prefix('(')
            .and_then(|t| t.strip_suffix(')'))
            .unwrap_or(s);
        let mut depth: i32 = 0;
        let mut balanced = true;
        let mut in_str = false;
        for ch in inner.chars() {
            if ch == '"' {
                in_str = !in_str;
            } else if !in_str && ch == '(' {
                depth = depth.saturating_add(1);
            } else if !in_str && ch == ')' {
                depth = depth.saturating_sub(1);
                if depth < 0 {
                    balanced = false;
                    break;
                }
            }
        }
        if balanced && depth == 0 {
            s = inner.trim();
        } else {
            break;
        }
    }
    s
}

/// Splits `s` on the first top-level (outside parentheses and `"..."` strings) occurrence of `op`.
///
/// Avoids splitting `==`, `!=`, `<=`, `>=`, or `<>` when searching for single-char `=`, `<`, or `>`.
///
/// # Arguments
/// * `s` - Expression string.
/// * `op` - Operator token.
///
/// # Returns
/// `Some((lhs, rhs))` if `op` occurs at top level.
fn split_top_level_binary<'a>(s: &'a str, op: &str) -> Option<(&'a str, &'a str)> {
    let bytes = s.as_bytes();
    let op_bytes = op.as_bytes();
    let mut depth: usize = 0;
    let mut in_str = false;
    let mut i: usize = 0;
    while let Some(&b) = bytes.get(i) {
        if in_str {
            if b == b'\\' {
                i = i.saturating_add(2);
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            i = i.saturating_add(1);
            continue;
        }
        if b == b'"' {
            in_str = true;
            i = i.saturating_add(1);
            continue;
        }
        if b == b'(' {
            depth = depth.saturating_add(1);
        } else if b == b')' {
            depth = depth.saturating_sub(1);
        } else if depth == 0
            && bytes.get(i..i.saturating_add(op_bytes.len())) == Some(op_bytes)
            && !is_part_of_longer_cmp_op(bytes, i, op_bytes)
        {
            let lhs = s.get(..i)?.trim();
            let rhs = s.get(i.saturating_add(op_bytes.len())..)?.trim();
            return Some((lhs, rhs));
        }
        i = i.saturating_add(1);
    }
    None
}

/// Checks whether a 1-byte operator match (`=`, `<`, `>`) at `idx` is actually part of `==`, `!=`, `<=`, `>=`, or `<>`.
///
/// # Arguments
/// * `bytes` - Full expression bytes.
/// * `idx` - Candidate match index.
/// * `op_bytes` - Matched operator bytes.
///
/// # Returns
/// `true` if `idx` belongs to a 2-character comparison operator.
fn is_part_of_longer_cmp_op(bytes: &[u8], idx: usize, op_bytes: &[u8]) -> bool {
    if op_bytes.len() != 1 {
        return false;
    }
    let prev = idx.checked_sub(1).and_then(|p| bytes.get(p)).copied();
    let next = bytes.get(idx.saturating_add(1)).copied();
    matches!(prev, Some(b'=' | b'!' | b'<' | b'>')) || matches!(next, Some(b'=' | b'>'))
}

/// Parses an atomic operand (`()`, `true`, `false`, `"str"`, `'c'`, `42`/`42l`/`42L`/`42n`, `3.5`, `!r`, or `M.x`).
///
/// # Arguments
/// * `raw` - Trimmed atom text.
///
/// # Returns
/// Parsed [`CondAtom`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `raw` is empty or contains invalid characters.
fn parse_cond_atom(raw: &str) -> OlangResult<CondAtom> {
    let s = strip_enclosing_parens(raw.trim());
    if s.is_empty() {
        return Err(OlangError::CliUsage {
            tool: "olang-debug",
            message: String::from("missing operand in breakpoint condition"),
        });
    }
    if s == "()" {
        return Ok(CondAtom::Unit);
    }
    if s == "true" {
        return Ok(CondAtom::Bool(true));
    }
    if s == "false" {
        return Ok(CondAtom::Bool(false));
    }
    if let Some(inner) = s.strip_prefix('"').and_then(|t| t.strip_suffix('"')) {
        return Ok(CondAtom::Str(inner.to_owned()));
    }
    if let Some(inner) = s.strip_prefix('\'').and_then(|t| t.strip_suffix('\''))
        && let [b] = inner.as_bytes()
    {
        return Ok(CondAtom::Char(*b));
    }
    if let Some(num_atom) = try_parse_numeric_cond_atom(s) {
        return Ok(num_atom);
    }
    if let Some(deref) = s.strip_prefix('!') {
        let path = deref.trim();
        validate_ident_path(path)?;
        return Ok(CondAtom::DerefPath(path.to_owned()));
    }
    validate_ident_path(s)?;
    Ok(CondAtom::Path(s.to_owned()))
}

/// Attempts to parse `s` as an OCaml integer (`42`, `-5`, `0x10`, `42l`, `42L`, `42n`) or float (`1.5`).
///
/// # Arguments
/// * `s` - Candidate numeric token.
///
/// # Returns
/// `Some(CondAtom)` if `s` is a valid numeric literal.
fn try_parse_numeric_cond_atom(s: &str) -> Option<CondAtom> {
    let cleaned = s.replace('_', "");
    if let Some(body) = cleaned.strip_suffix('l') {
        return parse_signed_radix_i64(body)
            .and_then(|v| i32::try_from(v).ok())
            .map(CondAtom::Int32);
    }
    if let Some(body) = cleaned.strip_suffix('L') {
        return parse_signed_radix_i64(body).map(CondAtom::Int64);
    }
    if let Some(body) = cleaned.strip_suffix('n') {
        return parse_signed_radix_i64(body).map(CondAtom::Nativeint);
    }
    if let Some(v) = parse_signed_radix_i64(&cleaned) {
        return Some(CondAtom::Int(v));
    }
    if cleaned.contains('.')
        && let Ok(f) = cleaned.parse::<f64>()
    {
        return Some(CondAtom::Float(f));
    }
    None
}

/// Parses a decimal, `0x` hex, `0o` octal, or `0b` binary signed integer into `i64`.
///
/// # Arguments
/// * `s` - Underscore-stripped integer text.
///
/// # Returns
/// `Some(i64)` on valid integer syntax.
fn parse_signed_radix_i64(s: &str) -> Option<i64> {
    let (neg, mag_str) = s.strip_prefix('-').map_or_else(
        || (false, s.strip_prefix('+').unwrap_or(s)),
        |rest| (true, rest),
    );
    let (radix, digits) = mag_str
        .strip_prefix("0x")
        .or_else(|| mag_str.strip_prefix("0X"))
        .map(|h| (16, h))
        .or_else(|| {
            mag_str
                .strip_prefix("0o")
                .or_else(|| mag_str.strip_prefix("0O"))
                .map(|o| (8, o))
        })
        .or_else(|| {
            mag_str
                .strip_prefix("0b")
                .or_else(|| mag_str.strip_prefix("0B"))
                .map(|b| (2, b))
        })
        .unwrap_or((10, mag_str));
    let mag = u64::from_str_radix(digits, radix).ok()?;
    if neg {
        if mag == 9_223_372_036_854_775_808 {
            Some(i64::MIN)
        } else {
            i64::try_from(mag).ok().map(i64::wrapping_neg)
        }
    } else {
        i64::try_from(mag).ok()
    }
}

/// Validates that `path` is a non-empty dotted OCaml identifier path (`x`, `M.count`, `r.contents`).
///
/// # Arguments
/// * `path` - Candidate variable path.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if any segment is empty or contains non-identifier characters.
fn validate_ident_path(path: &str) -> OlangResult<()> {
    let valid = !path.is_empty()
        && path.split('.').all(|seg| {
            let mut chars = seg.chars();
            chars
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
                && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '\'')
        });
    if valid {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "olang-debug",
            message: format!("invalid identifier or operand '{path}' in breakpoint condition"),
        })
    }
}

/// Symbolizes `(unit_idx, func_id, pc)` into a [`DebugLocation`].
///
/// # Arguments
/// * `vm` - Active [`Vm`].
/// * `unit_idx` - Unit index.
/// * `func_id` - Function index.
/// * `pc` - Instruction counter.
///
/// # Returns
/// `Some(DebugLocation)` if valid.
pub(super) fn resolve_frame_location(
    vm: &Vm,
    unit_idx: usize,
    func_id: u32,
    pc: usize,
) -> Option<DebugLocation> {
    let (unit, func) = lookup_unit_fn(vm.units(), unit_idx, func_id)?;
    let line = func.line_table.get(pc).copied().unwrap_or(1);
    Some(DebugLocation {
        unit_name: unit.unit_name.clone(),
        func_name: func.name.clone(),
        file: unit.source_file.clone(),
        line,
        pc,
        step_count: vm.state().step_count,
    })
}
