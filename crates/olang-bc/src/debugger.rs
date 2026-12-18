// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Periodic-checkpoint + deterministic-replay time-travel bytecode debugger (`olang-debug` / `ocamldebug`).
//!
//! Combines `VmState`'s `Arc`-chunked persistent copy-on-write [`crate::gc::CowHeap`] with periodic
//! snapshots every [`CHECKPOINT_INTERVAL`] (`1_024`) steps (always retaining step `0`) so seeking to
//! any historical or future instruction step `S` restores the nearest checkpoint `C <= S` (`S - C < 1_024`)
//! and replays `S - C` steps in sub-millisecond time while scaling to `100,000,000+` instructions in
//! bounded memory.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use olang_error::{OlangError, OlangResult};
use olang_rt::compare::{FloatNanPolicy, StructuralOrdering};

use crate::{
    bytecode::BytecodeUnit,
    gc::{FunctionalCompareError, phys_equal_values, structural_compare},
    vm::{Vm, VmState, VmStatus, VmValue, lookup_unit_fn},
};

/// Default maximum retained periodic checkpoints (`65_536` checkpoints).
pub const DEFAULT_MAX_HISTORY: usize = 65_536;

/// Default instruction interval (`1_024` steps) between recorded [`VmState`] checkpoints.
pub const CHECKPOINT_INTERVAL: u64 = 1_024;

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

/// Reason why [`TimeTravelDebugger`] paused after a forward, reverse, or `goto` execution command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DebugStopReason {
    /// Initial paused state at step `0` prior to executing instructions.
    Initial,
    /// Paused after a single forward/backward step, `next`, `finish`, or `goto`.
    Step,
    /// Paused upon hitting a matching (and condition-satisfied) [`Breakpoint`].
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

/// Comparison operator inside a conditional breakpoint (`break <spec> if <expr>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CondCmpOp {
    /// Structural equality `=`.
    StructEq,
    /// Structural inequality `<>`.
    StructNe,
    /// Physical equality `==`.
    PhysEq,
    /// Physical inequality `!=`.
    PhysNe,
    /// Less-than `<`.
    Lt,
    /// Less-than-or-equal `<=`.
    Le,
    /// Greater-than `>`.
    Gt,
    /// Greater-than-or-equal `>=`.
    Ge,
}

/// Atomic value or variable operand inside a conditional breakpoint expression.
#[derive(Clone, Debug, PartialEq)]
enum CondAtom {
    /// `()` unit literal.
    Unit,
    /// `true` or `false`.
    Bool(bool),
    /// Standard `int` literal (`42`, `-5`).
    Int(i64),
    /// `int32` literal (`42l`).
    Int32(i32),
    /// `int64` literal (`42L`).
    Int64(i64),
    /// `nativeint` literal (`42n`).
    Nativeint(i64),
    /// Floating-point literal (`3.5`).
    Float(f64),
    /// Character literal (`'a'`).
    Char(u8),
    /// Double-quoted string literal (`"ok"`).
    Str(String),
    /// Variable or dotted record/module path (`x`, `M.count`, `r.contents`).
    Path(String),
    /// Reference dereference (`!r`, `!M.counter`).
    DerefPath(String),
}

/// Parsed boolean predicate attached to a conditional [`Breakpoint`].
#[derive(Clone, Debug, PartialEq)]
enum CondExpr {
    /// Logical disjunction `lhs || rhs`.
    Or(Box<Self>, Box<Self>),
    /// Logical conjunction `lhs && rhs`.
    And(Box<Self>, Box<Self>),
    /// Logical negation `not inner`.
    Not(Box<Self>),
    /// Binary comparison `lhs <op> rhs`.
    Compare {
        /// Comparison operator.
        op: CondCmpOp,
        /// Left operand.
        lhs: CondAtom,
        /// Right operand.
        rhs: CondAtom,
    },
    /// Bare boolean literal or variable/dereference atom (`flag`, `!enabled`, `true`).
    Atom(CondAtom),
}

/// Registered breakpoint metadata pairing a numeric ID and optional condition with a [`Breakpoint`].
#[derive(Clone, Debug)]
struct BreakpointMeta {
    /// 1-based monotonic debugger breakpoint number.
    id: u32,
    /// Optional raw condition source string (`"x == 5"`).
    raw_condition: Option<String>,
    /// Optional parsed [`CondExpr`].
    parsed_condition: Option<CondExpr>,
}

/// Time-traveling bytecode debugger backed by `Arc`-chunked COW periodic checkpoints and replay seeking.
#[derive(Clone, Debug)]
pub struct TimeTravelDebugger {
    /// Underlying portable [`Vm`].
    vm: Vm,
    /// Periodic [`VmState`] checkpoints keyed by `step_count` (step `0` is NEVER evicted).
    checkpoints: BTreeMap<u64, VmState>,
    /// Step distance between automatic periodic checkpoints (defaults to [`CHECKPOINT_INTERVAL`]).
    checkpoint_interval: u64,
    /// Maximum retained checkpoints (`>= 1`; step `0` is always preserved).
    max_history: usize,
    /// Active registered [`Breakpoint`] set.
    breakpoints: BTreeSet<Breakpoint>,
    /// Per-breakpoint ID and optional `if <expr>` condition metadata.
    breakpoint_meta: BTreeMap<Breakpoint, BreakpointMeta>,
    /// Next 1-based monotonic breakpoint identifier.
    next_breakpoint_id: u32,
    /// Selected stack frame offset from innermost frame (`0` = innermost active frame).
    selected_frame: usize,
    /// Most recent [`DebugStopReason`].
    last_stop: DebugStopReason,
}

impl TimeTravelDebugger {
    /// Creates a [`TimeTravelDebugger`] mounted at step `0` of `units` (tracing all `0..N` units in link order).
    ///
    /// Mounts every dependency and main unit from step `0` so breakpoints inside library initializers
    /// fire from the very first instruction, and records the permanent step-`0` checkpoint.
    ///
    /// # Arguments
    /// * `units` - Non-empty compiled [`BytecodeUnit`] sequence in link order.
    ///
    /// # Returns
    /// Paused [`TimeTravelDebugger`] at step `0`.
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `units` is empty or [`OlangError`] if VM bootstrap fails.
    pub fn new(units: Vec<BytecodeUnit>) -> OlangResult<Self> {
        if units.is_empty() {
            return Err(OlangError::CliUsage {
                tool: "olang-debug",
                message: String::from("at least one bytecode unit is required"),
            });
        }
        let mut vm = Vm::new()?;
        vm.restore_snapshot(VmState {
            step_count: 0,
            ..vm.snapshot()
        });
        let _ = vm.mount_units_for_execution(units);
        let mut checkpoints = BTreeMap::new();
        checkpoints.insert(0, vm.snapshot());
        Ok(Self {
            vm,
            checkpoints,
            checkpoint_interval: CHECKPOINT_INTERVAL,
            max_history: DEFAULT_MAX_HISTORY,
            breakpoints: BTreeSet::new(),
            breakpoint_meta: BTreeMap::new(),
            next_breakpoint_id: 1,
            selected_frame: 0,
            last_stop: DebugStopReason::Initial,
        })
    }

    /// Configures the maximum retained checkpoint capacity (`>= 1`; step `0` is never evicted).
    ///
    /// # Arguments
    /// * `max_history` - Maximum retained [`VmState`] checkpoints.
    pub fn set_max_history(&mut self, max_history: usize) {
        self.max_history = max_history.max(1);
        self.thin_checkpoints_if_needed();
    }

    /// Configures the instruction interval (`>= 1`) between periodic [`VmState`] checkpoints.
    ///
    /// # Arguments
    /// * `interval` - Step interval between checkpoints (default [`CHECKPOINT_INTERVAL`] = `1_024`).
    pub fn set_checkpoint_interval(&mut self, interval: u64) {
        self.checkpoint_interval = interval.max(1);
    }

    /// Returns the active instruction interval between periodic checkpoints.
    ///
    /// # Returns
    /// Checkpoint step interval (`>= 1`).
    #[must_use]
    pub const fn checkpoint_interval(&self) -> u64 {
        self.checkpoint_interval
    }

    /// Returns the current monotonic instruction step counter (`0` at initial state).
    ///
    /// # Returns
    /// Current `step_count`.
    #[must_use]
    pub const fn current_step(&self) -> u64 {
        self.vm.state().step_count
    }

    /// Returns the total number of cached checkpoints (including step `0`).
    ///
    /// # Returns
    /// Cached checkpoint count (`>= 1`).
    #[must_use]
    pub fn checkpoint_count(&self) -> usize {
        self.checkpoints.len()
    }

    /// Returns the currently selected call-stack frame index (`0` = innermost active frame).
    ///
    /// # Returns
    /// Selected frame index.
    #[must_use]
    pub const fn selected_frame(&self) -> usize {
        self.selected_frame
    }

    /// Registers an unconditional [`Breakpoint`].
    ///
    /// # Arguments
    /// * `bp` - [`Breakpoint`] to add.
    pub fn add_breakpoint(&mut self, bp: Breakpoint) {
        let _ = self.register_breakpoint_internal(bp, None, None);
    }

    /// Registers a [`Breakpoint`] with an optional OCaml boolean condition expression (`"x == 5"`).
    ///
    /// # Arguments
    /// * `bp` - [`Breakpoint`] location.
    /// * `condition` - Optional condition expression evaluated in the active frame before stopping.
    ///
    /// # Returns
    /// Assigned 1-based breakpoint ID.
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `condition` has invalid expression syntax.
    pub fn add_conditional_breakpoint(
        &mut self,
        bp: Breakpoint,
        condition: Option<&str>,
    ) -> OlangResult<u32> {
        let (raw_cond, parsed_cond) = match condition.map(str::trim).filter(|s| !s.is_empty()) {
            Some(c) => (Some(c.to_owned()), Some(parse_cond_expr(c)?)),
            None => (None, None),
        };
        Ok(self.register_breakpoint_internal(bp, raw_cond, parsed_cond))
    }

    /// Inserts or updates `bp` in `self.breakpoints` and `self.breakpoint_meta`, returning its 1-based ID.
    ///
    /// # Arguments
    /// * `bp` - [`Breakpoint`].
    /// * `raw_condition` - Optional raw condition string.
    /// * `parsed_condition` - Optional parsed [`CondExpr`].
    ///
    /// # Returns
    /// Assigned or existing 1-based breakpoint ID.
    fn register_breakpoint_internal(
        &mut self,
        bp: Breakpoint,
        raw_condition: Option<String>,
        parsed_condition: Option<CondExpr>,
    ) -> u32 {
        let id = self.breakpoint_meta.get(&bp).map_or_else(
            || {
                let assigned = self.next_breakpoint_id;
                self.next_breakpoint_id = self.next_breakpoint_id.saturating_add(1);
                assigned
            },
            |existing| existing.id,
        );
        self.breakpoints.insert(bp.clone());
        self.breakpoint_meta.insert(
            bp,
            BreakpointMeta {
                id,
                raw_condition,
                parsed_condition,
            },
        );
        id
    }

    /// Removes a previously registered [`Breakpoint`].
    ///
    /// # Arguments
    /// * `bp` - [`Breakpoint`] to remove.
    ///
    /// # Returns
    /// `true` if `bp` was present.
    pub fn remove_breakpoint(&mut self, bp: &Breakpoint) -> bool {
        let _ = self.breakpoint_meta.remove(bp);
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

    /// Formats the `info breakpoints` / `info b` summary table in ascending breakpoint ID order.
    ///
    /// # Returns
    /// Human-readable breakpoint listing.
    #[must_use]
    pub fn format_breakpoints_info(&self) -> String {
        if self.breakpoint_meta.is_empty() {
            return String::from("No breakpoints.");
        }
        let mut entries: Vec<(&Breakpoint, &BreakpointMeta)> =
            self.breakpoint_meta.iter().collect();
        entries.sort_by_key(|(_, meta)| meta.id);
        let mut out = String::new();
        for (bp, meta) in entries {
            if let Some(cond) = &meta.raw_condition {
                let _ = writeln!(out, "#{} {:?} if {cond}", meta.id, bp);
            } else {
                let _ = writeln!(out, "#{} {:?}", meta.id, bp);
            }
        }
        out.trim_end().to_owned()
    }

    /// Returns the most recent [`DebugStopReason`].
    ///
    /// # Returns
    /// Shared reference to [`DebugStopReason`].
    #[must_use]
    pub const fn stop_reason(&self) -> &DebugStopReason {
        &self.last_stop
    }

    /// Returns the number of prior checkpoints strictly before the current step (`0` at step `0`).
    ///
    /// # Returns
    /// Prior checkpoint count (`0` when at the beginning of history).
    #[must_use]
    pub fn history_len(&self) -> usize {
        let cur = self.current_step();
        if cur == 0 {
            0
        } else {
            self.checkpoints.range(..cur).count()
        }
    }

    /// Borrows the exact `stdout` emitted up to the current point in time.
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

    /// Resolves the [`DebugLocation`] of the currently selected call-stack frame (`selected_frame`).
    ///
    /// # Returns
    /// `Some(DebugLocation)` if `selected_frame` indexes a live call frame.
    #[must_use]
    pub fn selected_frame_location(&self) -> Option<DebugLocation> {
        let frame = self.active_selected_call_frame()?;
        let pc = if self.selected_frame > 0 {
            frame.pc.saturating_sub(1)
        } else {
            frame.pc
        };
        resolve_frame_location(&self.vm, frame.unit_idx, frame.func_id, pc)
    }

    /// Selects stack frame `frame_idx` (`0` = innermost active frame, `bt.len() - 1` = root frame).
    ///
    /// # Arguments
    /// * `frame_idx` - 0-based frame index in `backtrace()` order.
    ///
    /// # Returns
    /// [`DebugLocation`] of the newly selected frame.
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `frame_idx` is out of range.
    pub fn select_frame(&mut self, frame_idx: usize) -> OlangResult<DebugLocation> {
        let total = self.vm.state().frames.len();
        if frame_idx >= total {
            return Err(OlangError::CliUsage {
                tool: "olang-debug",
                message: format!("frame index {frame_idx} out of range (active frames: {total})"),
            });
        }
        self.selected_frame = frame_idx;
        self.selected_frame_location().ok_or(OlangError::CliUsage {
            tool: "olang-debug",
            message: String::new(),
        })
    }

    /// Moves frame selection one level toward outer caller frames (`up`).
    ///
    /// # Returns
    /// [`DebugLocation`] of the newly selected caller frame.
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if already at the outermost frame.
    pub fn frame_up(&mut self) -> OlangResult<DebugLocation> {
        self.select_frame(self.selected_frame.saturating_add(1))
    }

    /// Moves frame selection one level toward inner callee frames (`down`).
    ///
    /// # Returns
    /// [`DebugLocation`] of the newly selected callee frame.
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if already at innermost frame `#0` or halted.
    pub fn frame_down(&mut self) -> OlangResult<DebugLocation> {
        if self.selected_frame == 0 {
            return Err(OlangError::CliUsage {
                tool: "olang-debug",
                message: String::from("already at innermost frame #0"),
            });
        }
        self.select_frame(self.selected_frame.saturating_sub(1))
    }

    /// Returns the symbolized call stack from innermost active frame (`#0`) to root frame.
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
            .enumerate()
            .filter_map(|(rev_idx, f)| {
                let pc = if rev_idx > 0 {
                    f.pc.saturating_sub(1)
                } else {
                    f.pc
                };
                resolve_frame_location(&self.vm, f.unit_idx, f.func_id, pc)
            })
            .collect()
    }

    /// Borrows the [`crate::vm::CallFrame`] corresponding to `self.selected_frame`.
    ///
    /// # Returns
    /// `Some(&CallFrame)` if valid.
    fn active_selected_call_frame(&self) -> Option<&crate::vm::CallFrame> {
        let frames = &self.vm.state().frames;
        let idx = frames
            .len()
            .checked_sub(self.selected_frame.saturating_add(1))?;
        frames.get(idx)
    }

    /// Inspects all named local variables initialized in the currently selected stack frame.
    ///
    /// # Returns
    /// Map `ident -> formatted_ocaml_value`.
    #[must_use]
    pub fn inspect_locals(&self) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        let _ = self
            .active_selected_call_frame()
            .and_then(|frame| {
                lookup_unit_fn(self.vm.units(), frame.unit_idx, frame.func_id)
                    .map(|(_, func)| (frame, func))
            })
            .map(|(frame, func)| {
                for (slot, name) in &func.local_names {
                    if let Some(val) = frame.locals.get(usize::from(*slot)) {
                        out.insert(name.clone(), self.vm.format_value(val));
                    }
                }
            });
        out
    }

    /// Inspects a live variable or dotted path (`"x"`, `"r.contents"`, `"M.count"`) in the selected frame or globals.
    ///
    /// # Arguments
    /// * `ident` - Variable or module/record-qualified value name.
    ///
    /// # Returns
    /// `Some(formatted_ocaml_value)` if found in selected scope/globals, else `None`.
    #[must_use]
    pub fn inspect_value(&self, ident: &str) -> Option<String> {
        let val = self.resolve_path_value(ident)?;
        Some(self.vm.format_value(&val))
    }

    /// Resolves a dotted variable/module/record/object path (`"x"`, `"counter.contents"`, `"M.v"`) to a [`VmValue`].
    ///
    /// # Arguments
    /// * `ident` - Identifier or dotted path.
    ///
    /// # Returns
    /// `Some(VmValue)` if bound.
    fn resolve_path_value(&self, ident: &str) -> Option<VmValue> {
        let mut parts = ident.trim().split('.');
        let head = parts.next()?.trim();
        if head.is_empty() {
            return None;
        }
        let mut cur_val = self.lookup_root_value(head)?;
        for field in parts {
            let fname = field.trim();
            if let VmValue::Module(m) = cur_val {
                cur_val = m.get(fname)?.clone();
            } else if let VmValue::Record(hid) = cur_val {
                cur_val = self.vm.heap_record(hid)?.get(fname)?.clone();
            } else if let VmValue::Object { fields, .. } = cur_val {
                cur_val = self.vm.heap_record(fields)?.get(fname)?.clone();
            } else {
                return None;
            }
        }
        Some(cur_val)
    }

    /// Resolves an unqualified root name in the selected frame's locals, object `self` fields, unit globals, or shared globals.
    ///
    /// # Arguments
    /// * `name` - Root identifier.
    ///
    /// # Returns
    /// `Some(VmValue)` if bound.
    fn lookup_root_value(&self, name: &str) -> Option<VmValue> {
        let frame_hit = self.active_selected_call_frame().and_then(|frame| {
            let local_hit = lookup_unit_fn(self.vm.units(), frame.unit_idx, frame.func_id)
                .and_then(|(_, func)| {
                    func.local_names
                        .iter()
                        .rev()
                        .find(|(_, lname)| lname == name)
                        .and_then(|(slot, _)| frame.locals.get(usize::from(*slot)).cloned())
                });
            local_hit.or_else(|| {
                self.vm
                    .state()
                    .unit_globals
                    .get(frame.unit_idx)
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

    /// Executes one bytecode instruction forward, recording periodic checkpoints every `checkpoint_interval` steps.
    ///
    /// # Returns
    /// Resulting [`DebugStopReason`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if VM fuel is exhausted or bytecode is invalid.
    pub fn step(&mut self) -> OlangResult<DebugStopReason> {
        self.selected_frame = 0;
        if let Some(done) = self.terminal_stop_reason() {
            return Ok(done);
        }
        let prev_loc = self.current_location();
        let _ = self.vm.step_once()?;
        self.maybe_record_periodic_checkpoint();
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

    /// Steps over function calls at the current frame depth (`next` / `n`).
    ///
    /// Pauses early if a breakpoint triggers inside a nested call or execution terminates.
    ///
    /// # Returns
    /// Resulting [`DebugStopReason`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on VM fault or fuel exhaustion.
    pub fn step_over(&mut self) -> OlangResult<DebugStopReason> {
        self.selected_frame = 0;
        if let Some(done) = self.terminal_stop_reason() {
            return Ok(done);
        }
        let start_depth = self.vm.state().frames.len();
        let start_loc = self.current_location();
        let mut entered_callee = false;
        loop {
            let reason = self.step()?;
            if !matches!(reason, DebugStopReason::Step) {
                return Ok(reason);
            }
            let cur_depth = self.vm.state().frames.len();
            if cur_depth > start_depth {
                entered_callee = true;
                continue;
            }
            if cur_depth < start_depth || entered_callee {
                return Ok(DebugStopReason::Step);
            }
            let cur_loc = self.current_location();
            let same_line = start_loc
                .as_ref()
                .zip(cur_loc.as_ref())
                .is_some_and(|(s, c)| {
                    (&s.file, &s.func_name, s.line) == (&c.file, &c.func_name, c.line)
                });
            if !same_line {
                return Ok(DebugStopReason::Step);
            }
        }
    }

    /// Runs forward until the current stack frame returns to its caller (`finish` / `fin`).
    ///
    /// Pauses early if a breakpoint triggers before returning or execution terminates.
    ///
    /// # Returns
    /// Resulting [`DebugStopReason`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on VM fault or fuel exhaustion.
    pub fn step_out(&mut self) -> OlangResult<DebugStopReason> {
        self.selected_frame = 0;
        if let Some(done) = self.terminal_stop_reason() {
            return Ok(done);
        }
        let start_depth = self.vm.state().frames.len();
        loop {
            let reason = self.step()?;
            if !matches!(reason, DebugStopReason::Step) {
                return Ok(reason);
            }
            if self.vm.state().frames.len() < start_depth {
                return Ok(DebugStopReason::Step);
            }
        }
    }

    /// Time-travels forward or backward directly to exact instruction step `target_step` (`goto <step>`).
    ///
    /// Restores the nearest periodic checkpoint `C <= target_step` and deterministically replays
    /// `target_step - C` instructions.
    ///
    /// # Arguments
    /// * `target_step` - Target monotonic instruction step index (`0` rewinds to initial state).
    ///
    /// # Returns
    /// Resulting [`DebugStopReason`] at `target_step` (or earlier if execution halted before `target_step`).
    ///
    /// # Errors
    /// Returns [`OlangError`] on VM fault or fuel exhaustion during replay.
    pub fn goto_step(&mut self, target_step: u64) -> OlangResult<DebugStopReason> {
        self.selected_frame = 0;
        self.seek_to_step(target_step)?;
        let reason = self.terminal_stop_reason().unwrap_or_else(|| {
            if self.current_step() == 0 {
                DebugStopReason::BeginningOfHistory
            } else {
                DebugStopReason::Step
            }
        });
        self.last_stop = reason.clone();
        Ok(reason)
    }

    /// Rewinds execution by one instruction step via nearest-checkpoint replay, restoring exact prior PC, stack, heap, and stdout.
    ///
    /// # Returns
    /// [`DebugStopReason::Step`] if `current_step() >= 1`, or [`DebugStopReason::BeginningOfHistory`] at step `0`.
    pub fn backstep(&mut self) -> DebugStopReason {
        self.selected_frame = 0;
        let cur = self.current_step();
        if cur == 0 {
            self.last_stop = DebugStopReason::BeginningOfHistory;
            return DebugStopReason::BeginningOfHistory;
        }
        let target = cur.saturating_sub(1);
        let _ = self.seek_to_step(target);
        self.last_stop = DebugStopReason::Step;
        DebugStopReason::Step
    }

    /// Runs forward until a [`Breakpoint`] triggers or execution finishes.
    ///
    /// # Returns
    /// Resulting [`DebugStopReason`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on fuel exhaustion or VM fault.
    pub fn continue_forward(&mut self) -> OlangResult<DebugStopReason> {
        self.selected_frame = 0;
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

    /// Runs backward across periodic checkpoint windows until hitting the most recent prior [`Breakpoint`] or step `0`.
    ///
    /// Scans windows `[C_i, C_{i+1})` from newest to oldest in `O(1)` extra snapshots, replaying at
    /// most `checkpoint_interval` steps per window and restoring the exact [`VmState`] at the hit!
    ///
    /// # Returns
    /// [`DebugStopReason::BreakpointHit`] or [`DebugStopReason::BeginningOfHistory`].
    pub fn reverse_continue(&mut self) -> DebugStopReason {
        self.selected_frame = 0;
        let start_step = self.current_step();
        if start_step == 0 {
            self.last_stop = DebugStopReason::BeginningOfHistory;
            return DebugStopReason::BeginningOfHistory;
        }
        let cp_keys: Vec<u64> = self
            .checkpoints
            .range(..start_step)
            .map(|(&k, _)| k)
            .collect();
        let mut window_end = start_step;
        for &cp_start in cp_keys.iter().rev() {
            if let Some((hit_step, bp)) = self.find_last_breakpoint_in_window(cp_start, window_end)
            {
                let _ = self.seek_to_step(hit_step);
                let hit = DebugStopReason::BreakpointHit(bp);
                self.last_stop = hit.clone();
                return hit;
            }
            window_end = cp_start;
        }
        let _ = self.seek_to_step(0);
        self.last_stop = DebugStopReason::BeginningOfHistory;
        DebugStopReason::BeginningOfHistory
    }

    /// Replays `[cp_start, window_end)` forward from checkpoint `cp_start` to locate the latest
    /// step `s` (`cp_start < s < window_end`) where a [`Breakpoint`] fired.
    ///
    /// # Arguments
    /// * `cp_start` - Checkpoint step key (`< window_end`).
    /// * `window_end` - Exclusive upper step bound.
    ///
    /// # Returns
    /// `Some((hit_step, breakpoint))` for the highest matching step in `(cp_start, window_end)`, or `None`.
    fn find_last_breakpoint_in_window(
        &mut self,
        cp_start: u64,
        window_end: u64,
    ) -> Option<(u64, Breakpoint)> {
        let base_snap = self.checkpoints.get(&cp_start)?.clone();
        self.vm.restore_snapshot(base_snap);
        let mut last_hit: Option<(u64, Breakpoint)> = None;
        while self.current_step().saturating_add(1) < window_end {
            let prev_loc = self.current_location();
            let _ = self.vm.step_once();
            let now = self.current_step();
            if let Some(bp) = self.matching_breakpoint(prev_loc.as_ref()) {
                last_hit = Some((now, bp));
            }
        }
        last_hit
    }

    /// Seeks `self.vm` to `target_step` by restoring the nearest checkpoint `C <= target_step` and replaying `target_step - C` steps.
    ///
    /// # Arguments
    /// * `target_step` - Desired monotonic instruction step index.
    ///
    /// # Errors
    /// Returns [`OlangError`] if forward replay encounters a VM fault or fuel limit.
    fn seek_to_step(&mut self, target_step: u64) -> OlangResult<()> {
        let cur = self.current_step();
        if target_step == cur {
            return Ok(());
        }
        let best_cp = self
            .checkpoints
            .range(..=target_step)
            .next_back()
            .filter(|&(&cp_step, _)| target_step < cur || cp_step > cur)
            .map(|(_, st)| st.clone());
        if let Some(cp_state) = best_cp {
            self.vm.restore_snapshot(cp_state);
        }
        while self.current_step() < target_step {
            if self.terminal_stop_reason().is_some() {
                break;
            }
            let _ = self.vm.step_once()?;
            self.maybe_record_periodic_checkpoint();
        }
        Ok(())
    }

    /// Records a periodic checkpoint when `current_step()` is a multiple of `self.checkpoint_interval`.
    fn maybe_record_periodic_checkpoint(&mut self) {
        let step = self.current_step();
        let interval = self.checkpoint_interval.max(1);
        if step.checked_rem(interval) == Some(0) && !self.checkpoints.contains_key(&step) {
            self.checkpoints.insert(step, self.vm.snapshot());
            self.thin_checkpoints_if_needed();
        }
    }

    /// Evicts intermediate non-zero checkpoints when `self.checkpoints.len() > self.max_history`,
    /// ALWAYS preserving step `0` so `goto 0` and full `reverse_continue` remain exact forever.
    fn thin_checkpoints_if_needed(&mut self) {
        let cap = self.max_history.max(1);
        while self.checkpoints.len() > cap {
            let victim = self.checkpoints.keys().copied().find(|&k| k != 0);
            let _ = victim.map(|k| self.checkpoints.remove(&k));
        }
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

    /// Checks whether the current VM location hits any registered [`Breakpoint`] (and satisfies its `if <expr>` condition).
    ///
    /// # Arguments
    /// * `prev_loc` - Optional location prior to this step.
    ///
    /// # Returns
    /// `Some(Breakpoint)` if triggered and condition is true.
    fn matching_breakpoint(&self, prev_loc: Option<&DebugLocation>) -> Option<Breakpoint> {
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
            CondCmpOp::StructEq => {
                structural_compare(lv, rv, &self.vm.state().heap, FloatNanPolicy::Ieee754)
                    == Ok(StructuralOrdering::Equal)
            }
            CondCmpOp::StructNe => {
                match structural_compare(lv, rv, &self.vm.state().heap, FloatNanPolicy::Ieee754) {
                    Ok(ord) => ord != StructuralOrdering::Equal,
                    Err(FunctionalCompareError) => false,
                }
            }
            CondCmpOp::Lt => {
                structural_compare(lv, rv, &self.vm.state().heap, FloatNanPolicy::Ieee754)
                    == Ok(StructuralOrdering::Less)
            }
            CondCmpOp::Le => matches!(
                structural_compare(lv, rv, &self.vm.state().heap, FloatNanPolicy::Ieee754),
                Ok(StructuralOrdering::Less | StructuralOrdering::Equal)
            ),
            CondCmpOp::Gt => {
                structural_compare(lv, rv, &self.vm.state().heap, FloatNanPolicy::Ieee754)
                    == Ok(StructuralOrdering::Greater)
            }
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
fn parse_cond_expr(raw: &str) -> OlangResult<CondExpr> {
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
