// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Checkpoint-backed time-travel bytecode debugger (`olang-debug`).
//!
//! Records exact copy-on-write [`VmState`] snapshots at instruction boundaries so [`TimeTravelDebugger`]
//! supports forward and backward stepping (`step`, `continue_forward`, `backstep`, `reverse_continue`),
//! source-line and function-entry breakpoints, and live heap/variable/stdout inspection.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use olang_error::{OlangError, OlangResult};

use crate::{
    bytecode::BytecodeUnit,
    vm::{Vm, VmState, VmStatus, VmValue, lookup_unit_fn},
};

/// Default maximum checkpoint history capacity (`65_536` steps).
pub const DEFAULT_MAX_HISTORY: usize = 65_536;

/// Source-line or function-entry breakpoint specification.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Breakpoint {
    /// Break when execution reaches `line` (optionally filtered to `file` suffix/basename).
    Line {
        /// Optional logical filename or suffix filter (`None` matches any active unit file).
        file: Option<String>,
        /// 1-based logical source line number.
        line: u32,
    },
    /// Break upon entering function `0` (`pc == 0`).
    Function(String),
}

/// Symbolized VM frame coordinate reported by [`TimeTravelDebugger`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DebugLocation {
    /// Capitalized compilation unit name.
    pub unit_name: String,
    /// Enclosing function name (`"__init"`, `"fact"`).
    pub func_name: String,
    /// Logical source filename.
    pub file: String,
    /// 1-based logical source line at `pc`.
    pub line: u32,
    /// Zero-based instruction counter within `func_name`.
    pub pc: usize,
    /// Monotonic VM step counter at this point in time.
    pub step_count: u64,
}

/// Reason why [`TimeTravelDebugger`] paused after a forward or reverse execution command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DebugStopReason {
    /// Initial paused state at step `0` prior to executing instructions.
    Initial,
    /// Paused after a single forward or backward instruction step.
    Step,
    /// Paused upon hitting a matching [`Breakpoint`].
    BreakpointHit(Breakpoint),
    /// Program finished normally with formatted result string.
    Finished(String),
    /// Program terminated with an uncaught exception string.
    UncaughtException(String),
    /// Reached step `0` at the beginning of recorded execution history.
    BeginningOfHistory,
}

/// Result of executing one interactive/scripted `olang-debug` command line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DebugCommandOutcome {
    /// Command produced human-readable output and session remains active.
    Output(String),
    /// User issued `quit` / `q` to terminate the debug session.
    Quit,
}

/// Time-traveling bytecode debugger supporting exact forward and reverse execution replay.
#[derive(Clone, Debug)]
pub struct TimeTravelDebugger {
    /// Underlying portable [`Vm`].
    vm: Vm,
    /// Chronological pre-step [`VmState`] checkpoint log.
    history: Vec<VmState>,
    /// Maximum retained history checkpoints.
    max_history: usize,
    /// Active registered [`Breakpoint`] set.
    breakpoints: BTreeSet<Breakpoint>,
    /// Most recent [`DebugStopReason`].
    last_stop: DebugStopReason,
}

impl TimeTravelDebugger {
    /// Creates a [`TimeTravelDebugger`] mounted at step `0` of `units` (`units` executed in link order).
    ///
    /// Pre-initializes `0 .. N - 1` dependency units and pauses at `pc == 0` of the final main unit.
    ///
    /// # Arguments
    /// * `units` - Non-empty compiled [`BytecodeUnit`] sequence.
    ///
    /// # Returns
    /// Paused [`TimeTravelDebugger`] ready for breakpoints and stepping.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `units` is empty or a dependency initializer fails.
    pub fn new(mut units: Vec<BytecodeUnit>) -> OlangResult<Self> {
        let Some(main_unit) = units.pop() else {
            return Err(OlangError::CliUsage {
                tool: "olang-debug",
                message: String::from("at least one bytecode unit is required"),
            });
        };
        let mut vm = Vm::new()?;
        for dep in units {
            let _ = vm.eval_unit(dep)?;
        }
        vm.restore_snapshot(VmState {
            step_count: 0,
            ..vm.snapshot()
        });
        let _ = vm.mount_unit_for_execution(main_unit);
        Ok(Self {
            vm,
            history: Vec::new(),
            max_history: DEFAULT_MAX_HISTORY,
            breakpoints: BTreeSet::new(),
            last_stop: DebugStopReason::Initial,
        })
    }

    /// Configures the maximum checkpoint history capacity (`>= 1`).
    ///
    /// # Arguments
    /// * `max_history` - Maximum retained [`VmState`] snapshots.
    pub fn set_max_history(&mut self, max_history: usize) {
        self.max_history = max_history.max(1);
    }

    /// Registers a [`Breakpoint`].
    ///
    /// # Arguments
    /// * `bp` - [`Breakpoint`] to add.
    pub fn add_breakpoint(&mut self, bp: Breakpoint) {
        self.breakpoints.insert(bp);
    }

    /// Removes a previously registered [`Breakpoint`].
    ///
    /// # Arguments
    /// * `bp` - [`Breakpoint`] to remove.
    ///
    /// # Returns
    /// `true` if `bp` was present.
    pub fn remove_breakpoint(&mut self, bp: &Breakpoint) -> bool {
        self.breakpoints.remove(bp)
    }

    /// Borrows all active [`Breakpoint`]s.
    ///
    /// # Returns
    /// Reference to active breakpoint set.
    #[must_use]
    pub const fn breakpoints(&self) -> &BTreeSet<Breakpoint> {
        &self.breakpoints
    }

    /// Returns the most recent [`DebugStopReason`].
    ///
    /// # Returns
    /// Shared reference to [`DebugStopReason`].
    #[must_use]
    pub const fn stop_reason(&self) -> &DebugStopReason {
        &self.last_stop
    }

    /// Returns the number of recorded checkpoints available for `backstep`.
    ///
    /// # Returns
    /// History length.
    #[must_use]
    pub const fn history_len(&self) -> usize {
        self.history.len()
    }

    /// Borrows the exact `stdout` emitted up to the current point in time.
    ///
    /// Automatically rolls back when `backstep` or `reverse_continue` rewinds past output calls.
    ///
    /// # Returns
    /// Current `stdout` slice.
    #[must_use]
    pub fn stdout(&self) -> &str {
        self.vm.stdout()
    }

    /// Resolves the active innermost frame's [`DebugLocation`], if still running.
    ///
    /// # Returns
    /// `Some(DebugLocation)` while frames remain active, or `None` once halted.
    #[must_use]
    pub fn current_location(&self) -> Option<DebugLocation> {
        let top = self.vm.state().frames.last()?;
        resolve_frame_location(&self.vm, top.unit_idx, top.func_id, top.pc)
    }

    /// Returns the symbolized call stack from innermost active frame to root frame.
    ///
    /// # Returns
    /// Ordered vector of [`DebugLocation`]s.
    #[must_use]
    pub fn backtrace(&self) -> Vec<DebugLocation> {
        self.vm
            .state()
            .frames
            .iter()
            .rev()
            .filter_map(|f| {
                let call_pc = if f.pc > 0 { f.pc.saturating_sub(1) } else { 0 };
                resolve_frame_location(&self.vm, f.unit_idx, f.func_id, call_pc)
            })
            .collect()
    }

    /// Inspects all named local variables initialized in the active innermost stack frame.
    ///
    /// # Returns
    /// Map `ident -> formatted_ocaml_value`.
    #[must_use]
    pub fn inspect_locals(&self) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        let _ = self
            .vm
            .state()
            .frames
            .last()
            .and_then(|top| {
                lookup_unit_fn(self.vm.units(), top.unit_idx, top.func_id)
                    .map(|(_, func)| (top, func))
            })
            .map(|(top, func)| {
                for (slot, name) in &func.local_names {
                    if let Some(val) = top.locals.get(usize::from(*slot)) {
                        out.insert(name.clone(), self.vm.format_value(val));
                    }
                }
            });
        out
    }

    /// Inspects a live variable or dotted path (`"x"`, `"r"`, `"M.count"`) in active locals or globals.
    ///
    /// # Arguments
    /// * `ident` - Variable or module-qualified value name.
    ///
    /// # Returns
    /// `Some(formatted_ocaml_value)` if found in current scope/globals, else `None`.
    #[must_use]
    pub fn inspect_value(&self, ident: &str) -> Option<String> {
        let mut parts = ident.split('.');
        let head = parts.next()?;
        let mut cur_val = self.lookup_root_value(head)?;
        for field in parts {
            if let VmValue::Module(m) = cur_val {
                cur_val = m.get(field)?.clone();
            } else if let VmValue::Record(hid) = cur_val {
                cur_val = self.vm.heap_record(hid)?.get(field)?.clone();
            } else {
                return None;
            }
        }
        Some(self.vm.format_value(&cur_val))
    }

    /// Resolves an unqualified root name in active frame locals, unit globals, or shared globals.
    ///
    /// # Arguments
    /// * `name` - Root identifier.
    ///
    /// # Returns
    /// `Some(VmValue)` if bound.
    fn lookup_root_value(&self, name: &str) -> Option<VmValue> {
        let frame_hit = self.vm.state().frames.last().and_then(|top| {
            let local_hit =
                lookup_unit_fn(self.vm.units(), top.unit_idx, top.func_id).and_then(|(_, func)| {
                    func.local_names
                        .iter()
                        .rev()
                        .find(|(_, lname)| lname == name)
                        .and_then(|(slot, _)| top.locals.get(usize::from(*slot)).cloned())
                });
            local_hit.or_else(|| {
                self.vm
                    .state()
                    .unit_globals
                    .get(top.unit_idx)
                    .and_then(|ug| ug.get(name).cloned())
            })
        });
        frame_hit
            .or_else(|| {
                self.vm
                    .state()
                    .unit_globals
                    .iter()
                    .rev()
                    .find_map(|ug| ug.get(name).cloned())
            })
            .or_else(|| self.vm.state().shared_globals.get(name).cloned())
    }

    /// Executes one bytecode instruction forward, saving a pre-step checkpoint in `history`.
    ///
    /// # Returns
    /// Resulting [`DebugStopReason`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if VM fuel is exhausted or bytecode is invalid.
    pub fn step(&mut self) -> OlangResult<DebugStopReason> {
        if let Some(done) = self.terminal_stop_reason() {
            return Ok(done);
        }
        let prev_loc = self.current_location();
        self.push_checkpoint(self.vm.snapshot());
        let _ = self.vm.step_once()?;
        let reason = match (
            self.terminal_stop_reason(),
            self.matching_breakpoint(prev_loc.as_ref()),
        ) {
            (Some(done), _) => done,
            (None, Some(bp)) => DebugStopReason::BreakpointHit(bp),
            (None, None) => DebugStopReason::Step,
        };
        self.last_stop = reason.clone();
        Ok(reason)
    }

    /// Rewinds execution by one instruction step, restoring exact prior PC, stack, heap, and stdout.
    ///
    /// # Returns
    /// [`DebugStopReason::Step`] if a prior state existed, or [`DebugStopReason::BeginningOfHistory`].
    pub fn backstep(&mut self) -> DebugStopReason {
        let reason = if let Some(prev_state) = self.history.pop() {
            self.vm.restore_snapshot(prev_state);
            DebugStopReason::Step
        } else {
            DebugStopReason::BeginningOfHistory
        };
        self.last_stop = reason.clone();
        reason
    }

    /// Runs forward until a [`Breakpoint`] triggers or execution finishes.
    ///
    /// # Returns
    /// Resulting [`DebugStopReason`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on fuel exhaustion or VM fault.
    pub fn continue_forward(&mut self) -> OlangResult<DebugStopReason> {
        if let Some(done) = self.terminal_stop_reason() {
            return Ok(done);
        }
        loop {
            let reason = self.step()?;
            if !matches!(reason, DebugStopReason::Step) {
                return Ok(reason);
            }
        }
    }

    /// Runs backward through checkpoint history until hitting a [`Breakpoint`] or step `0`.
    ///
    /// Restores the exact [`VmState`] (PC, call stack, mutable heap cells, and output streams) at the
    /// matched historical breakpoint!
    ///
    /// # Returns
    /// [`DebugStopReason::BreakpointHit`] or [`DebugStopReason::BeginningOfHistory`].
    pub fn reverse_continue(&mut self) -> DebugStopReason {
        if self.history.is_empty() {
            self.last_stop = DebugStopReason::BeginningOfHistory;
            return DebugStopReason::BeginningOfHistory;
        }
        loop {
            let Some(prev_state) = self.history.pop() else {
                self.last_stop = DebugStopReason::BeginningOfHistory;
                return DebugStopReason::BeginningOfHistory;
            };
            self.vm.restore_snapshot(prev_state);
            let prev_before = self.history.last().and_then(|earlier| {
                let top = earlier.frames.last()?;
                resolve_frame_location(&self.vm, top.unit_idx, top.func_id, top.pc)
            });
            if let Some(bp) = self.matching_breakpoint(prev_before.as_ref()) {
                let hit = DebugStopReason::BreakpointHit(bp);
                self.last_stop = hit.clone();
                return hit;
            }
        }
    }

    /// Pushes `snap` onto `self.history`, evicting the oldest entry if `max_history` is reached.
    ///
    /// # Arguments
    /// * `snap` - Pre-step [`VmState`].
    fn push_checkpoint(&mut self, snap: VmState) {
        if self.history.len() >= self.max_history {
            let _ = self.history.remove(0);
        }
        self.history.push(snap);
    }

    /// Converts terminal [`VmStatus`] (`Halted` or `UncaughtException`) into `Some(DebugStopReason)`.
    ///
    /// # Returns
    /// `Some(DebugStopReason)` when execution has terminated, `None` when still [`VmStatus::Running`].
    fn terminal_stop_reason(&self) -> Option<DebugStopReason> {
        match &self.vm.state().status {
            VmStatus::Halted(v) => Some(DebugStopReason::Finished(self.vm.format_value(v))),
            VmStatus::UncaughtException(exn) => Some(DebugStopReason::UncaughtException(
                self.vm.format_value(exn),
            )),
            VmStatus::Running => None,
        }
    }

    /// Checks whether the current VM location hits any registered [`Breakpoint`] relative to `prev_loc`.
    ///
    /// Function breakpoints trigger at `pc == 0`; line breakpoints trigger on entering a new line/frame.
    ///
    /// # Arguments
    /// * `prev_loc` - Optional location prior to this step.
    ///
    /// # Returns
    /// `Some(Breakpoint)` if triggered.
    fn matching_breakpoint(&self, prev_loc: Option<&DebugLocation>) -> Option<Breakpoint> {
        let cur = self.current_location()?;
        for bp in &self.breakpoints {
            match bp {
                Breakpoint::Function(fname) => {
                    if cur.pc == 0 && &cur.func_name == fname {
                        return Some(bp.clone());
                    }
                }
                Breakpoint::Line { file, line } => {
                    if cur.line != *line {
                        continue;
                    }
                    let file_matches = file.as_ref().is_none_or(|f| cur.file.ends_with(f.as_str()));
                    let line_changed = prev_loc.is_none_or(|p| {
                        (&p.file, &p.func_name, p.line) != (&cur.file, &cur.func_name, cur.line)
                    });
                    if file_matches && line_changed {
                        return Some(bp.clone());
                    }
                }
            }
        }
        None
    }

    /// Parses and executes one text debugger command (`break`, `step`, `backstep`, `continue`, `rc`, `print`, `locals`, `bt`, `stdout`, `quit`).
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
            "break" | "b" => {
                let bp = parse_breakpoint_spec(rest)?;
                self.add_breakpoint(bp.clone());
                Ok(DebugCommandOutcome::Output(format!(
                    "Breakpoint set: {bp:?}"
                )))
            }
            "delete" | "d" => {
                let bp = parse_breakpoint_spec(rest)?;
                let removed = self.remove_breakpoint(&bp);
                Ok(DebugCommandOutcome::Output(format!(
                    "Removed={removed}: {bp:?}"
                )))
            }
            "step" | "s" => {
                let r = self.step()?;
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
                    let _ = writeln!(
                        buf,
                        "#{idx} {} ({}:{} pc={})",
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
            format!("{reason:?} (step={})", self.vm.state().step_count)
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
    if let Some(fn_name) = spec.strip_prefix("fn ") {
        return Ok(Breakpoint::Function(fn_name.trim().to_owned()));
    }
    if let Some((fpart, lpart)) = spec.rsplit_once(':')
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
fn resolve_frame_location(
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
