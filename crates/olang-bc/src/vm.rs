// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Deterministic portable bytecode VM (`olangrun`).
//!
//! Provides pure value-snapshot checkpoints, `Stdlib` / `Printf` primitives, and OCaml 5.3/5.5
//! deep algebraic effect continuations.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::OnceLock;

use olang_error::OlangResult;
use olang_sema::SemaConfig;

use crate::{
    bytecode::{BcConst, BcFunction, BcPattern, BinaryOp, BytecodeUnit, Instr, UnaryOp, bc_err},
    compiler::compile_source_to_unit,
};

/// Default instruction-step fuel budget preventing unbounded loops (`5_000_000` steps).
pub const DEFAULT_VM_FUEL: u64 = 5_000_000;

/// Arena index into [`VmState::heap`] identifying mutable records, arrays, bytes, lazy cells, and continuations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HeapId(pub u32);

/// Runtime `Printf` destination mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrintfDest {
    /// Return formatted `string` (`Printf.sprintf` / `Format.sprintf`).
    ReturnString,
    /// Append to VM `stdout` and return `()` (`Printf.printf` / `Format.printf`).
    WriteStdout,
    /// Append to VM `stderr` and return `()` (`Printf.eprintf` / `Format.eprintf`).
    WriteStderr,
}

/// Parsed conversion token inside a `Printf` format string.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FmtSegment {
    /// Literal text chunk.
    Literal(String),
    /// Value conversion specifier (`%d`, `%04x`, `%.2f`, `%s`, `%S`, `%c`, `%B`).
    Spec {
        /// Conversion character (`'d'`, `'i'`, `'x'`, `'X'`, `'o'`, `'u'`, `'s'`, `'S'`, `'c'`, `'C'`, `'f'`, `'F'`, `'g'`, `'B'`, `'b'`).
        conv: char,
        /// Optional minimum field width.
        width: usize,
        /// Whether zero-padding (`'0'`) was requested.
        zero_pad: bool,
        /// Optional fractional precision after `.`.
        precision: Option<usize>,
    },
}

/// First-class runtime OCaml 5.5 value inside the portable [`Vm`].
#[derive(Clone, Debug, PartialEq)]
pub enum VmValue {
    /// Unit value `()`.
    Unit,
    /// Boolean value (`false` or `true`).
    Bool(bool),
    /// 64-bit signed integer value.
    Int(i64),
    /// IEEE-754 64-bit floating-point value.
    Float(f64),
    /// 8-bit character value.
    Char(u8),
    /// Immutable string value.
    String(String),
    /// Product tuple `(v1, ..., vN)`.
    Tuple(Vec<Self>),
    /// Variant, list (`"[]"`, `"::"`), exception, or polymorphic-variant (`` "`Tag" ``) value.
    Variant {
        /// Constructor or backtick tag name.
        tag: String,
        /// Optional payload value.
        payload: Option<Box<Self>>,
    },
    /// Heap-allocated mutable record (including `'a ref` `{ contents = v }`).
    Record(HeapId),
    /// Heap-allocated mutable array.
    Array(HeapId),
    /// Heap-allocated mutable byte buffer (`bytes`).
    Bytes(HeapId),
    /// Heap-allocated memoizing `Lazy.t` cell.
    Lazy(HeapId),
    /// Heap-allocated one-shot delimited continuation (`Effect.Deep.continuation`).
    Continuation(HeapId),
    /// Compiled bytecode closure with lexical upvalues and curried partial arguments.
    Closure {
        /// Index of defining [`BytecodeUnit`] in `Vm::units`.
        unit_idx: usize,
        /// Index of [`BcFunction`] in `unit.functions`.
        func_id: u32,
        /// Captured lexical upvalues.
        captures: Vec<Self>,
        /// Partially applied arguments accumulated so far (`len < arity`).
        applied_args: Vec<Self>,
    },
    /// Built-in native primitive with curried partial arguments.
    Builtin {
        /// Canonical primitive identifier (`"+"`, `"String.length"`, `"Effect.perform"`).
        name: String,
        /// Expected argument count.
        arity: u16,
        /// Partially applied arguments accumulated so far.
        applied_args: Vec<Self>,
    },
    /// Partially applied `Printf` curried accumulator awaiting remaining format arguments.
    PrintfAccum {
        /// Output destination (`ReturnString`, `WriteStdout`, `WriteStderr`).
        dest: PrintfDest,
        /// Remaining format segments starting at the next `FmtSegment::Spec`.
        remaining: Vec<FmtSegment>,
        /// Already-rendered prefix text.
        rendered: String,
    },
    /// Runtime module structure mapping component names to values/submodules/functors.
    Module(BTreeMap<String, Self>),
}

/// Memoized `Lazy.t` cell state stored inside [`HeapCell::Lazy`].
#[derive(Clone, Debug, PartialEq)]
pub enum LazyState {
    /// Unevaluated 0-arg thunk closure.
    Unevaluated(VmValue),
    /// Forced and memoized result value.
    Evaluated(VmValue),
}

/// Captured delimited fiber state inside [`HeapCell::Continuation`].
#[derive(Clone, Debug, PartialEq)]
pub struct CapturedContinuation {
    /// Whether this one-shot continuation has already been resumed or discontinued.
    pub resumed: bool,
    /// Captured call frames (`0`-based relative to capture base).
    pub frames: Vec<CallFrame>,
    /// Captured operand stack slice (`0`-based relative to capture base).
    pub stack: Vec<VmValue>,
    /// Captured exception and deep effect handlers (`0`-based relative to capture base).
    pub handlers: Vec<HandlerEntry>,
}

/// Mutable heap cell stored in [`VmState::heap`] so `VmState::clone()` captures exact deep snapshots.
#[derive(Clone, Debug, PartialEq)]
pub enum HeapCell {
    /// Record field map (also backing `'a ref` via `"contents"`).
    Record(BTreeMap<String, VmValue>),
    /// Mutable `'a array` vector.
    Array(Vec<VmValue>),
    /// Mutable `bytes` buffer.
    Bytes(Vec<u8>),
    /// Memoizing `Lazy.t` cell.
    Lazy(LazyState),
    /// Delimited one-shot effect continuation.
    Continuation(CapturedContinuation),
}

/// Calling convention of an installed effect handler's `effc` closure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EffcStyle {
    /// Lowered `match ... with effect` (`eff -> cont -> 'b option`).
    Direct2Arg,
    /// `Effect.Deep.match_with` / `try_with` (`eff -> (cont -> 'b) option`).
    OptionContFn,
}

/// Post-return continuation hook attached to a [`CallFrame`].
#[derive(Clone, Debug, PartialEq)]
pub enum PostReturnHook {
    /// Records `#trace` return output `<fn_name> --> <val>`.
    TraceExit(String),
    /// Stores the returned value into a [`HeapCell::Lazy`] slot.
    MemoizeLazy(HeapId),
    /// Completes a delimited effect-handler body by popping its handler and invoking `retc`.
    CompleteEffectBody,
    /// Inspects `effc`'s `Some v | None` return value, forwarding unhandled effects outward on `None`.
    UnwrapEffectResult {
        /// Performed algebraic effect value.
        eff_val: VmValue,
        /// Captured continuation [`HeapId`].
        cont_id: HeapId,
        /// Whether `Some(fn)` must still be applied to `cont_id`.
        style: EffcStyle,
    },
    /// Applies a returned higher-order function to remaining over-applied call arguments.
    ApplyRemaining(Vec<VmValue>),
}

/// Single activation frame on [`VmState::frames`].
#[derive(Clone, Debug, PartialEq)]
pub struct CallFrame {
    /// Defining unit index in `Vm::units`.
    pub unit_idx: usize,
    /// Target [`BcFunction`] index.
    pub func_id: u32,
    /// Zero-based instruction counter within `func.code`.
    pub pc: usize,
    /// Base operand-stack index owned by this frame.
    pub stack_base: usize,
    /// Indexed local variable slots.
    pub locals: Vec<VmValue>,
    /// Captured lexical upvalues of the invoked closure.
    pub captures: Vec<VmValue>,
    /// LIFO hooks processed when this frame executes [`Instr::Return`].
    pub post_return: Vec<PostReturnHook>,
}

/// Installed exception trap or deep algebraic effect handler on [`VmState::handlers`].
#[derive(Clone, Debug, PartialEq)]
pub enum HandlerEntry {
    /// `try ... with` exception trap within `frame_depth`.
    Exception {
        /// Active `frames.len()` (`>= 1`) owning the trap.
        frame_depth: usize,
        /// Operand `stack.len()` to restore on unwind.
        stack_depth: usize,
        /// Target handler PC inside `frames[frame_depth - 1]`.
        handler_pc: usize,
    },
    /// Deep algebraic effect handler wrapping frames `>= frame_depth`.
    Effect {
        /// Index in `frames` of the delimited `body_thunk` frame.
        frame_depth: usize,
        /// Base `stack.len()` prior to pushing `body_thunk`.
        stack_depth: usize,
        /// Normal value return continuation closure (`'a -> 'b`).
        retc: VmValue,
        /// Uncaught exception continuation closure (`exn -> 'b`).
        exnc: VmValue,
        /// Effect handler closure (`'eff -> cont -> 'b option` or `'eff -> (cont -> 'b) option`).
        effc: VmValue,
        /// Calling convention of `effc`.
        style: EffcStyle,
    },
}

impl HandlerEntry {
    /// Extracts `(frame_depth, stack_depth, retc, effc, style)` when `self` is [`HandlerEntry::Effect`].
    ///
    /// # Returns
    /// `Some(...)` for effect handlers, `None` for exception traps.
    fn effect_parts(&self) -> Option<(usize, usize, VmValue, VmValue, EffcStyle)> {
        match self {
            Self::Effect {
                frame_depth,
                stack_depth,
                retc,
                effc,
                style,
                ..
            } => Some((
                *frame_depth,
                *stack_depth,
                retc.clone(),
                effc.clone(),
                *style,
            )),
            Self::Exception { .. } => None,
        }
    }
}

/// Execution status of a [`VmState`].
#[derive(Clone, Debug, PartialEq)]
pub enum VmStatus {
    /// VM has active frames ready to execute.
    Running,
    /// Execution completed normally with final result value.
    Halted(VmValue),
    /// Execution terminated with an uncaught OCaml exception value.
    UncaughtException(VmValue),
}

/// Complete self-contained snapshot of VM execution state (cloned in `O(state)` for time-travel replay).
#[derive(Clone, Debug, PartialEq)]
pub struct VmState {
    /// Active call stack.
    pub frames: Vec<CallFrame>,
    /// Operand value stack.
    pub stack: Vec<VmValue>,
    /// Installed exception traps and deep effect handlers.
    pub handlers: Vec<HandlerEntry>,
    /// Arena of mutable heap cells (`Record`, `Array`, `Bytes`, `Lazy`, `Continuation`).
    pub heap: Vec<HeapCell>,
    /// Per-unit global bindings indexed by `unit_idx`.
    pub unit_globals: Vec<BTreeMap<String, VmValue>>,
    /// Shared cross-unit module bindings (`"List"`, `"Printf"`, `"Foo"`) and REPL top-level bindings.
    pub shared_globals: BTreeMap<String, VmValue>,
    /// Captured standard output text (restored on time-travel `backstep` / `reverse_continue`).
    pub stdout: String,
    /// Captured standard error text.
    pub stderr: String,
    /// Captured `#trace` call/return log lines.
    pub trace_log: String,
    /// Total bytecode instructions executed so far.
    pub step_count: u64,
    /// Current lifecycle status.
    pub status: VmStatus,
}

/// Portable register/stack OCaml 5.5 bytecode virtual machine.
#[derive(Clone, Debug)]
pub struct Vm {
    /// Loaded [`BytecodeUnit`] table (`units[0]` is the precompiled `Stdlib` higher-order prelude).
    units: Vec<BytecodeUnit>,
    /// Current checkpointable [`VmState`].
    state: VmState,
    /// Maximum allowed total step count (`DEFAULT_VM_FUEL` by default).
    fuel_limit: u64,
    /// Function names currently traced by `#trace <fn>`.
    traced_functions: BTreeSet<String>,
    /// Whether `StoreGlobal` also mirrors bindings into `shared_globals` (enabled in REPL mode).
    mirror_globals_to_shared: bool,
}

/// Clean-room OCaml 5.5 higher-order `Stdlib` prelude compiled once into `units[0]`.
const STDLIB_PRELUDE_OCAML: &str = r#"
module Fun = struct
  let id x = x
  let const c _ = c
  let flip f x y = f y x
end

module Option = struct
  let is_none = function None -> true | Some _ -> false
  let is_some = function None -> false | Some _ -> true
  let value o ~default = match o with Some v -> v | None -> default
  let get = function Some v -> v | None -> invalid_arg "Option.get"
  let map f = function None -> None | Some v -> Some (f v)
  let bind o f = match o with None -> None | Some v -> f v
end

module Result = struct
  let is_ok = function Ok _ -> true | Error _ -> false
  let is_error = function Ok _ -> false | Error _ -> true
  let map f = function Ok v -> Ok (f v) | Error e -> Error e
  let bind r f = match r with Ok v -> f v | Error e -> Error e
end

module List = struct
  let rec length = function [] -> 0 | _ :: tl -> 1 + length tl
  let hd = function x :: _ -> x | [] -> failwith "hd"
  let tl = function _ :: xs -> xs | [] -> failwith "tl"
  let rec rev_append l1 l2 = match l1 with [] -> l2 | h :: t -> rev_append t (h :: l2)
  let rev l = rev_append l []
  let rec append l1 l2 = match l1 with [] -> l2 | h :: t -> h :: append t l2
  let rec map f = function [] -> [] | h :: t -> let y = f h in y :: map f t
  let mapi f l =
    let rec loop i = function [] -> [] | h :: t -> let y = f i h in y :: loop (i + 1) t in
    loop 0 l
  let rec iter f = function [] -> () | h :: t -> f h; iter f t
  let rec fold_left f acc = function [] -> acc | h :: t -> fold_left f (f acc h) t
  let rec fold_right f l acc = match l with [] -> acc | h :: t -> f h (fold_right f t acc)
  let rec filter p = function [] -> [] | h :: t -> if p h then h :: filter p t else filter p t
  let rec filter_map f = function
    | [] -> []
    | h :: t -> (match f h with Some y -> y :: filter_map f t | None -> filter_map f t)
  let rec concat = function [] -> [] | h :: t -> append h (concat t)
  let flatten = concat
  let rec nth l n =
    if n < 0 then invalid_arg "List.nth"
    else match l with [] -> failwith "nth" | h :: t -> if n = 0 then h else nth t (n - 1)
  let rec nth_opt l n =
    if n < 0 then invalid_arg "List.nth"
    else match l with [] -> None | h :: t -> if n = 0 then Some h else nth_opt t (n - 1)
  let init len f =
    if len < 0 then invalid_arg "List.init"
    else
      let rec loop i acc = if i < 0 then acc else loop (i - 1) (f i :: acc) in
      loop (len - 1) []
  let rec exists p = function [] -> false | h :: t -> if p h then true else exists p t
  let rec for_all p = function [] -> true | h :: t -> if p h then for_all p t else false
  let rec mem x = function [] -> false | h :: t -> if x = h then true else mem x t
  let rec find_opt p = function [] -> None | h :: t -> if p h then Some h else find_opt p t
  let rec assoc_opt k = function
    | [] -> None
    | (k2, v) :: t -> if k = k2 then Some v else assoc_opt k t
end
"#;

/// Compiles [`STDLIB_PRELUDE_OCAML`] once per process and caches the resulting [`BytecodeUnit`].
///
/// # Returns
/// Reference to the cached higher-order `Stdlib` [`BytecodeUnit`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] only if internal prelude compilation fails.
fn cached_stdlib_prelude_unit() -> OlangResult<&'static BytecodeUnit> {
    /// Process-wide cache of the compiled `Stdlib` bytecode unit.
    static PRELUDE_CELL: OnceLock<BytecodeUnit> = OnceLock::new();
    if let Some(unit) = PRELUDE_CELL.get() {
        return Ok(unit);
    }
    let unit = compile_source_to_unit(
        Path::new("<stdlib_prelude>.ml"),
        STDLIB_PRELUDE_OCAML,
        &SemaConfig::default(),
        None,
    )?;
    let _ = PRELUDE_CELL.set(unit);
    PRELUDE_CELL
        .get()
        .ok_or(olang_error::OlangError::BytecodeExecution {
            artifact: String::new(),
            reason: String::new(),
        })
}

impl Vm {
    /// Creates and initializes a fresh [`Vm`] with the OCaml 5.5 `Stdlib` prelude loaded.
    ///
    /// # Returns
    /// Ready-to-run [`Vm`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if bootstrapping the `Stdlib` prelude fails.
    pub fn new() -> OlangResult<Self> {
        let mut shared_globals = BTreeMap::new();
        register_native_builtins(&mut shared_globals);
        let mut vm = Self {
            units: Vec::new(),
            state: VmState {
                frames: Vec::new(),
                stack: Vec::new(),
                handlers: Vec::new(),
                heap: Vec::new(),
                unit_globals: Vec::new(),
                shared_globals,
                stdout: String::new(),
                stderr: String::new(),
                trace_log: String::new(),
                step_count: 0,
                status: VmStatus::Halted(VmValue::Unit),
            },
            fuel_limit: DEFAULT_VM_FUEL,
            traced_functions: BTreeSet::new(),
            mirror_globals_to_shared: true,
        };
        let prelude = cached_stdlib_prelude_unit()?.clone();
        let _ = vm.eval_unit(prelude)?;
        vm.mirror_globals_to_shared = false;
        vm.state.step_count = 0;
        Ok(vm)
    }

    /// Configures the maximum instruction step budget (`fuel_limit`).
    ///
    /// # Arguments
    /// * `fuel` - Maximum steps before returning a fuel-exhausted error.
    pub const fn set_fuel_limit(&mut self, fuel: u64) {
        self.fuel_limit = fuel;
    }

    /// Enables or disables mirroring top-level `StoreGlobal` bindings into `shared_globals` (used by REPL).
    ///
    /// # Arguments
    /// * `enabled` - `true` for incremental REPL phrase evaluation.
    pub const fn set_repl_global_mirror(&mut self, enabled: bool) {
        self.mirror_globals_to_shared = enabled;
    }

    /// Registers a function name for `#trace` call/return logging.
    ///
    /// # Arguments
    /// * `fn_name` - Function identifier to trace.
    pub fn trace_function(&mut self, fn_name: impl Into<String>) {
        self.traced_functions.insert(fn_name.into());
    }

    /// Removes a function name from `#trace` logging.
    ///
    /// # Arguments
    /// * `fn_name` - Function identifier to untrace.
    ///
    /// # Returns
    /// `true` if `fn_name` was previously traced.
    pub fn untrace_function(&mut self, fn_name: &str) -> bool {
        self.traced_functions.remove(fn_name)
    }

    /// Captures an exact copy-on-write snapshot of the current [`VmState`].
    ///
    /// # Returns
    /// Cloned [`VmState`] including PC, call stack, mutable heap cells, and output streams.
    #[must_use]
    pub fn snapshot(&self) -> VmState {
        self.state.clone()
    }

    /// Restores a previously captured [`VmState`] snapshot (used by time-travel `backstep` / `reverse_continue`).
    ///
    /// # Arguments
    /// * `snap` - Snapshot to restore.
    pub fn restore_snapshot(&mut self, snap: VmState) {
        self.state = snap;
    }

    /// Borrows the current [`VmState`].
    ///
    /// # Returns
    /// Shared reference to [`VmState`].
    #[must_use]
    pub const fn state(&self) -> &VmState {
        &self.state
    }

    /// Borrows all loaded [`BytecodeUnit`]s.
    ///
    /// # Returns
    /// Slice of loaded [`BytecodeUnit`]s.
    #[must_use]
    pub fn units(&self) -> &[BytecodeUnit] {
        &self.units
    }

    /// Borrows captured standard output text.
    ///
    /// # Returns
    /// Accumulated `stdout` slice.
    #[must_use]
    pub fn stdout(&self) -> &str {
        &self.state.stdout
    }

    /// Borrows captured standard error text.
    ///
    /// # Returns
    /// Accumulated `stderr` slice.
    #[must_use]
    pub fn stderr(&self) -> &str {
        &self.state.stderr
    }

    /// Takes and clears accumulated `#trace` log text.
    ///
    /// # Returns
    /// Drained `#trace` output string.
    pub fn take_trace_log(&mut self) -> String {
        std::mem::take(&mut self.state.trace_log)
    }

    /// Loads `unit` and prepares its `"__init"` frame (`func_id == 0`) without executing steps yet.
    ///
    /// Used by [`crate::debugger::TimeTravelDebugger`] to start paused at step `0` before stepping.
    ///
    /// # Arguments
    /// * `unit` - Verified [`BytecodeUnit`] to mount.
    ///
    /// # Returns
    /// Assigned `unit_idx`.
    pub fn mount_unit_for_execution(&mut self, unit: BytecodeUnit) -> usize {
        let unit_idx = self.units.len();
        self.units.push(unit);
        self.state.unit_globals.push(BTreeMap::new());
        self.state.frames.clear();
        self.state.stack.clear();
        self.state.handlers.clear();
        self.state.frames.push(CallFrame {
            unit_idx,
            func_id: 0,
            pc: 0,
            stack_base: 0,
            locals: Vec::new(),
            captures: Vec::new(),
            post_return: Vec::new(),
        });
        self.state.status = VmStatus::Running;
        unit_idx
    }

    /// Loads `unit`, runs its `"__init"` to completion, and publishes `<UnitName>` into `shared_globals`.
    ///
    /// # Arguments
    /// * `unit` - Verified [`BytecodeUnit`] to execute.
    ///
    /// # Returns
    /// Final [`VmValue`] returned by `unit`'s `"__init"`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::BytecodeExecution`] on fuel exhaustion, uncaught exception, or fault.
    pub fn eval_unit(&mut self, unit: BytecodeUnit) -> OlangResult<VmValue> {
        let unit_name = unit.unit_name.clone();
        let unit_idx = self.mount_unit_for_execution(unit);
        let val = self.run_until_halt()?;
        if !self.mirror_globals_to_shared {
            let ug = self
                .state
                .unit_globals
                .get(unit_idx)
                .cloned()
                .unwrap_or_default();
            self.state
                .shared_globals
                .insert(unit_name, VmValue::Module(ug));
        }
        Ok(val)
    }

    /// Executes loaded units sequentially, checking imported assumption consistency and returning the last value.
    ///
    /// # Arguments
    /// * `units` - Ordered [`BytecodeUnit`]s to execute.
    ///
    /// # Returns
    /// Final [`VmValue`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on execution error.
    pub fn eval_units(&mut self, units: Vec<BytecodeUnit>) -> OlangResult<VmValue> {
        let mut last = VmValue::Unit;
        for u in units {
            last = self.eval_unit(u)?;
        }
        Ok(last)
    }

    /// Steps instructions until `self.state.status` transitions out of [`VmStatus::Running`].
    ///
    /// # Returns
    /// Final [`VmValue`] on [`VmStatus::Halted`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::BytecodeExecution`] on uncaught exception or fuel exhaustion.
    pub fn run_until_halt(&mut self) -> OlangResult<VmValue> {
        loop {
            match &self.state.status {
                VmStatus::Halted(v) => return Ok(v.clone()),
                VmStatus::UncaughtException(exn) => {
                    return Err(bc_err(
                        "olangrun",
                        format!("Uncaught exception: {}", self.format_value(exn)),
                    ));
                }
                VmStatus::Running => {
                    let _ = self.step_once()?;
                }
            }
        }
    }

    /// Executes exactly ONE bytecode instruction if `self.state.status == VmStatus::Running`.
    ///
    /// # Returns
    /// Updated [`VmStatus`] after the single step.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::BytecodeExecution`] if `step_count >= fuel_limit` or bytecode is invalid.
    pub fn step_once(&mut self) -> OlangResult<VmStatus> {
        if self.state.status != VmStatus::Running {
            return Ok(self.state.status.clone());
        }
        if self.state.step_count >= self.fuel_limit {
            return Err(bc_err(
                "olangrun",
                format!("VM step fuel exhausted ({} steps)", self.fuel_limit),
            ));
        }
        let Some(top) = self.state.frames.last() else {
            let v = self.state.stack.pop().unwrap_or(VmValue::Unit);
            self.state.status = VmStatus::Halted(v);
            return Ok(self.state.status.clone());
        };
        let unit_idx = top.unit_idx;
        let func_id = usize::try_from(top.func_id).unwrap_or(usize::MAX);
        let pc = top.pc;
        let instr = self
            .units
            .get(unit_idx)
            .and_then(|u| u.functions.get(func_id))
            .and_then(|f| f.code.get(pc))
            .copied()
            .ok_or("PC out of bounds")
            .map_err(vm_err)?;

        self.state.step_count = self.state.step_count.saturating_add(1);
        let _ = self
            .state
            .frames
            .last_mut()
            .map(|f| f.pc = f.pc.saturating_add(1));
        self.dispatch_instr(unit_idx, func_id, instr)?;
        Ok(self.state.status.clone())
    }

    /// Formats a live [`VmValue`] in canonical OCaml 5.5 toplevel syntax (dereferencing heap cells).
    ///
    /// # Arguments
    /// * `val` - Runtime value to render.
    ///
    /// # Returns
    /// Human-readable OCaml representation (`42`, `[1; 2]`, `{contents = 7}`, `<fun>`).
    #[must_use]
    pub fn format_value(&self, val: &VmValue) -> String {
        self.format_value_bounded(val, 0)
    }

    /// Formats `val` with recursion depth bounding (`<= 16`).
    ///
    /// # Arguments
    /// * `val` - Value to render.
    /// * `depth` - Current nesting depth.
    ///
    /// # Returns
    /// Formatted string.
    fn format_value_bounded(&self, val: &VmValue, depth: usize) -> String {
        if depth > 16 {
            return String::from("...");
        }
        let next_d = depth.saturating_add(1);
        match val {
            VmValue::Unit => String::from("()"),
            VmValue::Bool(b) => b.to_string(),
            VmValue::Int(n) => n.to_string(),
            VmValue::Float(f) => format_ocaml_float(*f),
            VmValue::Char(c) => format!("'{}'", escape_ocaml_char(*c)),
            VmValue::String(s) => format!("\"{}\"", escape_ocaml_str(s)),
            VmValue::Tuple(items) => {
                let parts: Vec<String> = items
                    .iter()
                    .map(|x| self.format_value_bounded(x, next_d))
                    .collect();
                format!("({})", parts.join(", "))
            }
            VmValue::Variant { tag, payload } => {
                self.format_variant(tag, payload.as_deref(), next_d)
            }
            VmValue::Record(hid) => self.format_record(*hid, next_d),
            VmValue::Array(hid) => self.format_array(*hid, next_d),
            VmValue::Bytes(hid) => self.heap_bytes(*hid).map_or_else(
                || String::from("\"<bytes>\""),
                |b| format!("\"{}\"", escape_ocaml_str(&String::from_utf8_lossy(b))),
            ),
            VmValue::Lazy(hid) => {
                if let Some(HeapCell::Lazy(LazyState::Evaluated(v))) = self.get_heap(*hid) {
                    self.format_value_bounded(v, next_d)
                } else {
                    String::from("<lazy>")
                }
            }
            VmValue::Continuation(_) => String::from("<continuation>"),
            VmValue::Closure { .. } | VmValue::Builtin { .. } | VmValue::PrintfAccum { .. } => {
                String::from("<fun>")
            }
            VmValue::Module(_) => String::from("<module>"),
        }
    }

    /// Formats variant and list (`[]` / `::`) values cleanly.
    ///
    /// # Arguments
    /// * `tag` - Constructor name.
    /// * `payload` - Optional payload.
    /// * `depth` - Recursion depth.
    ///
    /// # Returns
    /// Canonical OCaml list or constructor string.
    fn format_variant(&self, tag: &str, payload: Option<&VmValue>, depth: usize) -> String {
        if tag == "[]" && payload.is_none() {
            return String::from("[]");
        }
        if tag == "::"
            && let Some(p) = payload
            && let Some(elems) = collect_list_elements(p)
        {
            let rendered: Vec<String> = elems
                .iter()
                .map(|e| self.format_value_bounded(e, depth))
                .collect();
            return format!("[{}]", rendered.join("; "));
        }
        payload.map_or_else(
            || tag.to_owned(),
            |p| {
                let ps = self.format_value_bounded(p, depth);
                if matches!(
                    p,
                    VmValue::Variant {
                        payload: Some(_),
                        ..
                    }
                ) && !ps.starts_with('[')
                {
                    format!("{tag} ({ps})")
                } else {
                    format!("{tag} {ps}")
                }
            },
        )
    }

    /// Formats a heap record `{ f1 = v1; f2 = v2 }`.
    ///
    /// # Arguments
    /// * `hid` - Record [`HeapId`].
    /// * `depth` - Recursion depth.
    ///
    /// # Returns
    /// Canonical OCaml record string.
    fn format_record(&self, hid: HeapId, depth: usize) -> String {
        self.heap_record(hid).map_or_else(
            || String::from("{<record>}"),
            |fields| {
                let parts: Vec<String> = fields
                    .iter()
                    .map(|(k, v)| format!("{k} = {}", self.format_value_bounded(v, depth)))
                    .collect();
                format!("{{{}}}", parts.join("; "))
            },
        )
    }

    /// Formats a heap array `[| e1; e2 |]`.
    ///
    /// # Arguments
    /// * `hid` - Array [`HeapId`].
    /// * `depth` - Recursion depth.
    ///
    /// # Returns
    /// Canonical OCaml array string.
    fn format_array(&self, hid: HeapId, depth: usize) -> String {
        self.heap_array(hid).map_or_else(
            || String::from("[||]"),
            |elems| {
                let parts: Vec<String> = elems
                    .iter()
                    .map(|v| self.format_value_bounded(v, depth))
                    .collect();
                format!("[|{}|]", parts.join("; "))
            },
        )
    }

    /// Allocates `cell` on `self.state.heap` and returns its [`HeapId`].
    ///
    /// # Arguments
    /// * `cell` - [`HeapCell`] to store.
    ///
    /// # Returns
    /// Fresh [`HeapId`].
    fn alloc_heap(&mut self, cell: HeapCell) -> HeapId {
        let id = u32::try_from(self.state.heap.len()).unwrap_or(u32::MAX);
        self.state.heap.push(cell);
        HeapId(id)
    }

    /// Looks up a shared [`HeapCell`] by [`HeapId`].
    ///
    /// # Arguments
    /// * `id` - Target [`HeapId`].
    ///
    /// # Returns
    /// `Some(&HeapCell)` if valid.
    fn get_heap(&self, id: HeapId) -> Option<&HeapCell> {
        let idx = usize::try_from(id.0).unwrap_or(usize::MAX);
        self.state.heap.get(idx)
    }

    /// Looks up a mutable [`HeapCell`] by [`HeapId`].
    ///
    /// # Arguments
    /// * `id` - Target [`HeapId`].
    ///
    /// # Returns
    /// `Some(&mut HeapCell)` if valid.
    fn get_heap_mut(&mut self, id: HeapId) -> Option<&mut HeapCell> {
        let idx = usize::try_from(id.0).unwrap_or(usize::MAX);
        self.state.heap.get_mut(idx)
    }

    /// Looks up a shared record field map on `self.state.heap`.
    ///
    /// # Arguments
    /// * `id` - Record [`HeapId`].
    ///
    /// # Returns
    /// `Some(&BTreeMap)` when `id` names a [`HeapCell::Record`].
    pub(crate) fn heap_record(&self, id: HeapId) -> Option<&BTreeMap<String, VmValue>> {
        match self.get_heap(id)? {
            HeapCell::Record(m) => Some(m),
            HeapCell::Array(_)
            | HeapCell::Bytes(_)
            | HeapCell::Lazy(_)
            | HeapCell::Continuation(_) => None,
        }
    }

    /// Looks up a mutable record field map on `self.state.heap`.
    ///
    /// # Arguments
    /// * `id` - Record [`HeapId`].
    ///
    /// # Returns
    /// `Some(&mut BTreeMap)` when `id` names a [`HeapCell::Record`].
    fn heap_record_mut(&mut self, id: HeapId) -> Option<&mut BTreeMap<String, VmValue>> {
        match self.get_heap_mut(id)? {
            HeapCell::Record(m) => Some(m),
            HeapCell::Array(_)
            | HeapCell::Bytes(_)
            | HeapCell::Lazy(_)
            | HeapCell::Continuation(_) => None,
        }
    }

    /// Looks up a shared array slice on `self.state.heap`.
    ///
    /// # Arguments
    /// * `id` - Array [`HeapId`].
    ///
    /// # Returns
    /// `Some(&[VmValue])` when `id` names a [`HeapCell::Array`].
    fn heap_array(&self, id: HeapId) -> Option<&[VmValue]> {
        match self.get_heap(id)? {
            HeapCell::Array(v) => Some(v.as_slice()),
            HeapCell::Record(_)
            | HeapCell::Bytes(_)
            | HeapCell::Lazy(_)
            | HeapCell::Continuation(_) => None,
        }
    }

    /// Looks up a mutable array vector on `self.state.heap`.
    ///
    /// # Arguments
    /// * `id` - Array [`HeapId`].
    ///
    /// # Returns
    /// `Some(&mut Vec<VmValue>)` when `id` names a [`HeapCell::Array`].
    fn heap_array_mut(&mut self, id: HeapId) -> Option<&mut Vec<VmValue>> {
        match self.get_heap_mut(id)? {
            HeapCell::Array(v) => Some(v),
            HeapCell::Record(_)
            | HeapCell::Bytes(_)
            | HeapCell::Lazy(_)
            | HeapCell::Continuation(_) => None,
        }
    }

    /// Looks up a shared byte buffer slice on `self.state.heap`.
    ///
    /// # Arguments
    /// * `id` - Bytes [`HeapId`].
    ///
    /// # Returns
    /// `Some(&[u8])` when `id` names a [`HeapCell::Bytes`].
    fn heap_bytes(&self, id: HeapId) -> Option<&[u8]> {
        match self.get_heap(id)? {
            HeapCell::Bytes(b) => Some(b.as_slice()),
            HeapCell::Record(_)
            | HeapCell::Array(_)
            | HeapCell::Lazy(_)
            | HeapCell::Continuation(_) => None,
        }
    }

    /// Looks up a mutable byte buffer on `self.state.heap`.
    ///
    /// # Arguments
    /// * `id` - Bytes [`HeapId`].
    ///
    /// # Returns
    /// `Some(&mut Vec<u8>)` when `id` names a [`HeapCell::Bytes`].
    fn heap_bytes_mut(&mut self, id: HeapId) -> Option<&mut Vec<u8>> {
        match self.get_heap_mut(id)? {
            HeapCell::Bytes(b) => Some(b),
            HeapCell::Record(_)
            | HeapCell::Array(_)
            | HeapCell::Lazy(_)
            | HeapCell::Continuation(_) => None,
        }
    }

    /// Looks up a mutable captured continuation on `self.state.heap`.
    ///
    /// # Arguments
    /// * `id` - Continuation [`HeapId`].
    ///
    /// # Returns
    /// `Some(&mut CapturedContinuation)` when `id` names a [`HeapCell::Continuation`].
    fn heap_continuation_mut(&mut self, id: HeapId) -> Option<&mut CapturedContinuation> {
        match self.get_heap_mut(id)? {
            HeapCell::Continuation(c) => Some(c),
            HeapCell::Record(_) | HeapCell::Array(_) | HeapCell::Bytes(_) | HeapCell::Lazy(_) => {
                None
            }
        }
    }

    /// Pops one value from the operand stack.
    ///
    /// # Returns
    /// Popped [`VmValue`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::BytecodeExecution`] on stack underflow.
    fn pop_val(&mut self) -> OlangResult<VmValue> {
        self.state
            .stack
            .pop()
            .ok_or("VM operand stack underflow")
            .map_err(vm_err)
    }

    /// Reads a string entry from `units[unit_idx].constants[c_idx]`.
    ///
    /// # Arguments
    /// * `unit_idx` - Defining unit index.
    /// * `c_idx` - Constant pool index.
    ///
    /// # Returns
    /// Owned string constant.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::BytecodeExecution`] if missing or non-string.
    fn const_str(&self, unit_idx: usize, c_idx: u32) -> OlangResult<String> {
        let idx = usize::try_from(c_idx).unwrap_or(usize::MAX);
        if let Some(BcConst::String(s)) =
            self.units.get(unit_idx).and_then(|u| u.constants.get(idx))
        {
            Ok(s.clone())
        } else {
            Err(bc_err("olangrun", "expected string constant in pool"))
        }
    }

    /// Dispatches a single fetched [`Instr`].
    ///
    /// # Arguments
    /// * `unit_idx` - Active frame's unit index.
    /// * `func_id` - Active frame's function index.
    /// * `instr` - Fetched instruction.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on VM invariant violation.
    fn dispatch_instr(&mut self, unit_idx: usize, func_id: usize, instr: Instr) -> OlangResult<()> {
        match instr {
            Instr::Const(idx) => self.exec_const(unit_idx, idx)?,
            Instr::Pop => {
                let _ = self.pop_val()?;
            }
            Instr::Dup => self.exec_dup()?,
            Instr::LoadLocal(slot) => self.exec_load_local(slot)?,
            Instr::StoreLocal(slot) => self.exec_store_local(slot)?,
            Instr::LoadCapture(idx) => self.exec_load_capture(idx)?,
            Instr::LoadGlobal(c_idx) => self.exec_load_global(unit_idx, c_idx)?,
            Instr::StoreGlobal(c_idx) => self.exec_store_global(unit_idx, c_idx)?,
            Instr::MakeClosure {
                func_id: child_fid,
                capture_count,
            } => self.exec_make_closure(unit_idx, child_fid, capture_count)?,
            Instr::Call(arg_count) => {
                let call_args = self.pop_n_ordered(usize::from(arg_count))?;
                let callee = self.pop_val()?;
                self.apply_callable(callee, call_args)?;
            }
            Instr::Return => self.exec_return()?,
            Instr::Jump(target_pc) => {
                let _ = self
                    .state
                    .frames
                    .last_mut()
                    .map(|f| f.pc = usize::try_from(target_pc).unwrap_or(0));
            }
            Instr::JumpIfFalse(target_pc) => self.exec_jump_if_false(target_pc)?,
            Instr::UnaryOp(uop) => {
                let v = self.pop_val()?;
                self.state.stack.push(eval_unary_op(uop, &v)?);
            }
            Instr::BinaryOp(bop) => {
                let rhs = self.pop_val()?;
                let lhs = self.pop_val()?;
                self.exec_binary_op(bop, &lhs, &rhs)?;
            }
            Instr::MakeTuple(n) => {
                let items = self.pop_n_ordered(usize::from(n))?;
                self.state.stack.push(VmValue::Tuple(items));
            }
            Instr::MakeVariantNullary(c_idx) => {
                let tag = self.const_str(unit_idx, c_idx)?;
                self.state
                    .stack
                    .push(VmValue::Variant { tag, payload: None });
            }
            Instr::MakeVariantUnary(c_idx) => self.exec_make_variant_unary(unit_idx, c_idx)?,
            Instr::MakeRecord(n) => {
                let fields = self.pop_name_value_map(usize::from(n))?;
                let hid = self.alloc_heap(HeapCell::Record(fields));
                self.state.stack.push(VmValue::Record(hid));
            }
            Instr::UpdateRecord(n) => self.exec_update_record(n)?,
            Instr::GetField(c_idx) => self.exec_get_field(unit_idx, c_idx)?,
            Instr::SetField(c_idx) => self.exec_set_field(unit_idx, c_idx)?,
            Instr::MakeArray(n) => {
                let elems = self.pop_n_ordered(usize::from(n))?;
                let hid = self.alloc_heap(HeapCell::Array(elems));
                self.state.stack.push(VmValue::Array(hid));
            }
            Instr::ArrayGet => self.exec_array_get()?,
            Instr::ArraySet => self.exec_array_set()?,
            Instr::MakeModule(n) => {
                let entries = self.pop_name_value_map(usize::from(n))?;
                self.state.stack.push(VmValue::Module(entries));
            }
            Instr::OpenModule => self.exec_open_module(unit_idx)?,
            Instr::MakeLazy => {
                let thunk = self.pop_val()?;
                let hid = self.alloc_heap(HeapCell::Lazy(LazyState::Unevaluated(thunk)));
                self.state.stack.push(VmValue::Lazy(hid));
            }
            Instr::ForceLazy => self.exec_force_lazy()?,
            Instr::TryMatch { pat_idx, fail_pc } => {
                self.exec_try_match(unit_idx, func_id, pat_idx, fail_pc)?;
            }
            Instr::PushTrap(handler_pc) => self.exec_push_trap(handler_pc),
            Instr::PopTrap => self.exec_pop_trap(),
            Instr::Raise => {
                let exn = self.pop_val()?;
                self.raise_exception(exn)?;
            }
            Instr::HandleEffects => self.exec_handle_effects()?,
            Instr::PerformEffect => {
                let eff = self.pop_val()?;
                self.perform_effect(eff, None)?;
            }
        }
        Ok(())
    }

    /// Executes [`Instr::MakeClosure`], capturing `capture_count` values from the stack.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `child_fid` - Function index.
    /// * `capture_count` - Number of upvalues.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack underflow.
    fn exec_make_closure(
        &mut self,
        unit_idx: usize,
        child_fid: u32,
        capture_count: u16,
    ) -> OlangResult<()> {
        let captures = self.pop_n_ordered(usize::from(capture_count))?;
        self.state.stack.push(VmValue::Closure {
            unit_idx,
            func_id: child_fid,
            captures,
            applied_args: Vec::new(),
        });
        Ok(())
    }

    /// Executes [`Instr::JumpIfFalse`].
    ///
    /// # Arguments
    /// * `target_pc` - Branch PC when top of stack is `Bool(false)`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack underflow.
    fn exec_jump_if_false(&mut self, target_pc: u32) -> OlangResult<()> {
        if self.pop_val()? == VmValue::Bool(false) {
            let _ = self
                .state
                .frames
                .last_mut()
                .map(|f| f.pc = usize::try_from(target_pc).unwrap_or(0));
        }
        Ok(())
    }

    /// Executes [`Instr::MakeVariantUnary`].
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - Constructor name constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack underflow or invalid constant.
    fn exec_make_variant_unary(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let tag = self.const_str(unit_idx, c_idx)?;
        let payload = self.pop_val()?;
        self.state.stack.push(VmValue::Variant {
            tag,
            payload: Some(Box::new(payload)),
        });
        Ok(())
    }

    /// Executes [`Instr::PushTrap`], installing an exception handler frame.
    ///
    /// # Arguments
    /// * `handler_pc` - Handler PC in active frame.
    fn exec_push_trap(&mut self, handler_pc: u32) {
        self.state.handlers.push(HandlerEntry::Exception {
            frame_depth: self.state.frames.len(),
            stack_depth: self.state.stack.len(),
            handler_pc: usize::try_from(handler_pc).unwrap_or(0),
        });
    }

    /// Executes [`Instr::Const`], pushing `units[unit_idx].constants[idx]`.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `idx` - Constant pool index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `idx` is out of bounds.
    fn exec_const(&mut self, unit_idx: usize, idx: u32) -> OlangResult<()> {
        let ci = usize::try_from(idx).unwrap_or(usize::MAX);
        let c = self
            .units
            .get(unit_idx)
            .and_then(|u| u.constants.get(ci))
            .ok_or("constant index out of bounds")
            .map_err(vm_err)?;
        self.state.stack.push(const_to_value(c));
        Ok(())
    }

    /// Executes [`Instr::Dup`], duplicating the top operand stack entry.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on empty stack.
    fn exec_dup(&mut self) -> OlangResult<()> {
        let v = self
            .state
            .stack
            .last()
            .cloned()
            .ok_or("Dup on empty stack")
            .map_err(vm_err)?;
        self.state.stack.push(v);
        Ok(())
    }

    /// Executes [`Instr::LoadCapture`], pushing `frame.captures[idx]`.
    ///
    /// # Arguments
    /// * `idx` - Capture slot index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `idx` is out of bounds.
    fn exec_load_capture(&mut self, idx: u16) -> OlangResult<()> {
        let ci = usize::from(idx);
        let val = self
            .state
            .frames
            .last()
            .and_then(|f| f.captures.get(ci))
            .cloned()
            .ok_or("capture index out of bounds")
            .map_err(vm_err)?;
        self.state.stack.push(val);
        Ok(())
    }

    /// Pushes `frame.locals[slot]` onto the operand stack.
    ///
    /// # Arguments
    /// * `slot` - Local slot index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `slot` is uninitialized.
    fn exec_load_local(&mut self, slot: u16) -> OlangResult<()> {
        let si = usize::from(slot);
        let val = self
            .state
            .frames
            .last()
            .and_then(|f| f.locals.get(si))
            .cloned()
            .ok_or("uninitialized local slot")
            .map_err(vm_err)?;
        self.state.stack.push(val);
        Ok(())
    }

    /// Pops top of stack into `frame.locals[slot]`.
    ///
    /// # Arguments
    /// * `slot` - Local slot index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack underflow.
    fn exec_store_local(&mut self, slot: u16) -> OlangResult<()> {
        let val = self.pop_val()?;
        let si = usize::from(slot);
        let _ = self.state.frames.last_mut().map(|frame| {
            if frame.locals.len() <= si {
                frame.locals.resize(si.saturating_add(1), VmValue::Unit);
            }
            let _ = frame.locals.get_mut(si).map(|dst| *dst = val);
        });
        Ok(())
    }

    /// Loads a global binding from unit globals or `shared_globals`.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - String constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if unbound.
    fn exec_load_global(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let name = self.const_str(unit_idx, c_idx)?;
        let val = self
            .state
            .unit_globals
            .get(unit_idx)
            .and_then(|ug| ug.get(&name))
            .or_else(|| self.state.shared_globals.get(&name))
            .cloned()
            .ok_or("unbound global")
            .map_err(vm_err)?;
        self.state.stack.push(val);
        Ok(())
    }

    /// Stores top of stack into unit globals (and `shared_globals` when REPL mirror is enabled).
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - String constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack underflow.
    fn exec_store_global(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let name = self.const_str(unit_idx, c_idx)?;
        let val = self.pop_val()?;
        let _ = self
            .state
            .unit_globals
            .get_mut(unit_idx)
            .map(|ug| ug.insert(name.clone(), val.clone()));
        if self.mirror_globals_to_shared {
            self.state.shared_globals.insert(name, val);
        }
        Ok(())
    }

    /// Executes [`Instr::UpdateRecord`], cloning a base record and applying `n` field updates.
    ///
    /// # Arguments
    /// * `n` - Field update count.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if base is not a valid record.
    fn exec_update_record(&mut self, n: u16) -> OlangResult<()> {
        let updates = self.pop_name_value_map(usize::from(n))?;
        let base_val = self.pop_val()?;
        let VmValue::Record(base_id) = base_val else {
            return Err(bc_err("olangrun", "UpdateRecord expected Record"));
        };
        let mut merged = self
            .heap_record(base_id)
            .cloned()
            .ok_or("dangling record HeapId")
            .map_err(vm_err)?;
        merged.extend(updates);
        let hid = self.alloc_heap(HeapCell::Record(merged));
        self.state.stack.push(VmValue::Record(hid));
        Ok(())
    }

    /// Executes [`Instr::GetField`] on a record or module value.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - Field name constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the field is missing.
    fn exec_get_field(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let fname = self.const_str(unit_idx, c_idx)?;
        let base = self.pop_val()?;
        let found = match base {
            VmValue::Record(hid) => self.heap_record(hid).and_then(|m| m.get(&fname).cloned()),
            VmValue::Module(m) => m.get(&fname).cloned(),
            VmValue::Unit
            | VmValue::Bool(_)
            | VmValue::Int(_)
            | VmValue::Float(_)
            | VmValue::Char(_)
            | VmValue::String(_)
            | VmValue::Tuple(_)
            | VmValue::Variant { .. }
            | VmValue::Array(_)
            | VmValue::Bytes(_)
            | VmValue::Lazy(_)
            | VmValue::Continuation(_)
            | VmValue::Closure { .. }
            | VmValue::Builtin { .. }
            | VmValue::PrintfAccum { .. } => None,
        };
        let val = found.ok_or("missing field").map_err(vm_err)?;
        self.state.stack.push(val);
        Ok(())
    }

    /// Executes [`Instr::SetField`] on a mutable record cell.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - Field name constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if target is not a record.
    fn exec_set_field(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let fname = self.const_str(unit_idx, c_idx)?;
        let new_val = self.pop_val()?;
        let base = self.pop_val()?;
        let VmValue::Record(hid) = base else {
            return Err(bc_err("olangrun", "SetField expected Record"));
        };
        let _ = self.heap_record_mut(hid).map(|m| m.insert(fname, new_val));
        self.state.stack.push(VmValue::Unit);
        Ok(())
    }

    /// Executes [`Instr::OpenModule`], merging module bindings into `unit_globals` (and `shared_globals` in REPL mode).
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack underflow.
    fn exec_open_module(&mut self, unit_idx: usize) -> OlangResult<()> {
        if let VmValue::Module(entries) = self.pop_val()? {
            let _ = self.state.unit_globals.get_mut(unit_idx).map(|ug| {
                for (k, v) in &entries {
                    ug.insert(k.clone(), v.clone());
                }
            });
            if self.mirror_globals_to_shared {
                self.state.shared_globals.extend(entries);
            }
        }
        Ok(())
    }

    /// Executes [`Instr::PopTrap`], removing the innermost exception trap handler.
    fn exec_pop_trap(&mut self) {
        let pos_opt = self
            .state
            .handlers
            .iter()
            .rposition(|h| matches!(h, HandlerEntry::Exception { .. }));
        let _ = pos_opt.map(|pos| self.state.handlers.remove(pos));
    }

    /// Pops `n` values preserving push order (`[first_pushed, ..., last_pushed]`).
    ///
    /// # Arguments
    /// * `n` - Count of items to pop.
    ///
    /// # Returns
    /// Ordered `Vec<VmValue>`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::BytecodeExecution`] on stack underflow.
    fn pop_n_ordered(&mut self, n: usize) -> OlangResult<Vec<VmValue>> {
        let len = self.state.stack.len();
        let start = len
            .checked_sub(n)
            .ok_or("operand stack underflow")
            .map_err(vm_err)?;
        Ok(self.state.stack.drain(start..).collect())
    }

    /// Pops `pair_count` `(String, VmValue)` pairs from the operand stack into a [`BTreeMap`].
    ///
    /// # Arguments
    /// * `pair_count` - Number of `(key, val)` pairs.
    ///
    /// # Returns
    /// Populated [`BTreeMap`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::BytecodeExecution`] on stack underflow or non-string keys.
    fn pop_name_value_map(&mut self, pair_count: usize) -> OlangResult<BTreeMap<String, VmValue>> {
        let mut pairs = Vec::with_capacity(pair_count);
        for _ in 0..pair_count {
            let val = self.pop_val()?;
            let VmValue::String(k) = self.pop_val()? else {
                return Err(bc_err("olangrun", "expected string field/module key"));
            };
            pairs.push((k, val));
        }
        pairs.reverse();
        Ok(pairs.into_iter().collect())
    }

    /// Executes [`Instr::Return`], processing all [`PostReturnHook`]s on the completed frame.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack/hook errors.
    fn exec_return(&mut self) -> OlangResult<()> {
        let ret_val = self.pop_val()?;
        let (stack_base, post_return) = self
            .state
            .frames
            .pop()
            .map_or((0, Vec::new()), |f| (f.stack_base, f.post_return));
        self.state.stack.truncate(stack_base);
        self.process_post_return_hooks(ret_val, &post_return)
    }

    /// Processes [`PostReturnHook`]s attached to a returning [`CallFrame`].
    ///
    /// # Arguments
    /// * `val` - Returned [`VmValue`].
    /// * `hooks` - Ordered hooks attached to the frame.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on call/effect dispatch errors.
    fn process_post_return_hooks(
        &mut self,
        mut val: VmValue,
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        for (idx, hook) in hooks.iter().enumerate() {
            match hook {
                PostReturnHook::TraceExit(fname) => {
                    let formatted = self.format_value(&val);
                    let _ = writeln!(self.state.trace_log, "{fname} --> {formatted}");
                }
                PostReturnHook::MemoizeLazy(hid) => {
                    let _ = self.get_heap_mut(*hid).map(|cell| {
                        *cell = HeapCell::Lazy(LazyState::Evaluated(val.clone()));
                    });
                }
                PostReturnHook::CompleteEffectBody => {
                    let remaining: Vec<PostReturnHook> =
                        hooks.get(idx.saturating_add(1)..).unwrap_or(&[]).to_vec();
                    let pos = self
                        .state
                        .handlers
                        .iter()
                        .rposition(|h| h.effect_parts().is_some())
                        .ok_or("missing Effect handler entry")
                        .map_err(vm_err)?;
                    let (_, _, retc, _, _) = self
                        .state
                        .handlers
                        .remove(pos)
                        .effect_parts()
                        .ok_or("missing Effect handler entry")
                        .map_err(vm_err)?;
                    return self.apply_callable_with_hooks(retc, vec![val], remaining);
                }
                PostReturnHook::UnwrapEffectResult {
                    eff_val,
                    cont_id,
                    style,
                } => {
                    if let VmValue::Variant {
                        tag,
                        payload: Some(inner),
                    } = &val
                        && tag == "Some"
                    {
                        match style {
                            EffcStyle::Direct2Arg => {
                                val = (**inner).clone();
                            }
                            EffcStyle::OptionContFn => {
                                let remaining: Vec<PostReturnHook> =
                                    hooks.get(idx.saturating_add(1)..).unwrap_or(&[]).to_vec();
                                return self.apply_callable_with_hooks(
                                    (**inner).clone(),
                                    vec![VmValue::Continuation(*cont_id)],
                                    remaining,
                                );
                            }
                        }
                    } else {
                        return self.perform_effect(eff_val.clone(), Some(*cont_id));
                    }
                }
                PostReturnHook::ApplyRemaining(extra) => {
                    let remaining: Vec<PostReturnHook> =
                        hooks.get(idx.saturating_add(1)..).unwrap_or(&[]).to_vec();
                    return self.apply_callable_with_hooks(val, extra.clone(), remaining);
                }
            }
        }
        if self.state.frames.is_empty() {
            self.state.status = VmStatus::Halted(val);
        } else {
            self.state.stack.push(val);
        }
        Ok(())
    }

    /// Applies `callee` to `new_args` (supporting curried partial, exact, and over-application).
    ///
    /// # Arguments
    /// * `callee` - Callable [`VmValue`] (`Closure`, `Builtin`, or `PrintfAccum`).
    /// * `new_args` - Non-empty or empty argument vector.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `callee` is non-callable or raises an error.
    fn apply_callable(&mut self, callee: VmValue, new_args: Vec<VmValue>) -> OlangResult<()> {
        self.apply_callable_with_hooks(callee, new_args, Vec::new())
    }

    /// Applies `callee` to `new_args`, chaining `inherited_hooks` onto the resulting frame or value.
    ///
    /// # Arguments
    /// * `callee` - Callable [`VmValue`].
    /// * `new_args` - Arguments to apply.
    /// * `inherited_hooks` - Post-return hooks to run once the application completes.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid callable or runtime failure.
    fn apply_callable_with_hooks(
        &mut self,
        callee: VmValue,
        new_args: Vec<VmValue>,
        inherited_hooks: Vec<PostReturnHook>,
    ) -> OlangResult<()> {
        match callee {
            VmValue::Closure {
                unit_idx,
                func_id,
                captures,
                mut applied_args,
            } => {
                let fi = usize::try_from(func_id).unwrap_or(usize::MAX);
                let (arity, fname) = self
                    .units
                    .get(unit_idx)
                    .and_then(|u| u.functions.get(fi))
                    .map(|f| (usize::from(f.arity), f.name.clone()))
                    .ok_or("closure targets invalid function")
                    .map_err(vm_err)?;
                applied_args.extend(new_args);
                if arity > 0 && applied_args.len() < arity {
                    let partial = VmValue::Closure {
                        unit_idx,
                        func_id,
                        captures,
                        applied_args,
                    };
                    return self.process_post_return_hooks(partial, &inherited_hooks);
                }
                let take_n = arity;
                let extra: Vec<VmValue> = applied_args.get(take_n..).unwrap_or(&[]).to_vec();
                applied_args.truncate(take_n);

                let mut hooks = Vec::new();
                if self.traced_functions.contains(&fname) {
                    let args_str: Vec<String> =
                        applied_args.iter().map(|a| self.format_value(a)).collect();
                    let _ = writeln!(self.state.trace_log, "{fname} <-- {}", args_str.join(", "));
                    hooks.push(PostReturnHook::TraceExit(fname));
                }
                if !extra.is_empty() {
                    hooks.push(PostReturnHook::ApplyRemaining(extra));
                }
                hooks.extend(inherited_hooks);

                self.state.frames.push(CallFrame {
                    unit_idx,
                    func_id,
                    pc: 0,
                    stack_base: self.state.stack.len(),
                    locals: applied_args,
                    captures,
                    post_return: hooks,
                });
                Ok(())
            }
            VmValue::Builtin {
                name,
                arity,
                mut applied_args,
            } => {
                let req = usize::from(arity);
                applied_args.extend(new_args);
                if applied_args.len() < req {
                    let partial = VmValue::Builtin {
                        name,
                        arity,
                        applied_args,
                    };
                    return self.process_post_return_hooks(partial, &inherited_hooks);
                }
                let extra: Vec<VmValue> = applied_args.get(req..).unwrap_or(&[]).to_vec();
                applied_args.truncate(req);
                let mut hooks = Vec::new();
                if !extra.is_empty() {
                    hooks.push(PostReturnHook::ApplyRemaining(extra));
                }
                hooks.extend(inherited_hooks);
                self.invoke_builtin(&name, applied_args, hooks)
            }
            VmValue::PrintfAccum {
                dest,
                remaining,
                rendered,
            } => self.advance_printf(dest, &remaining, rendered, &new_args, &inherited_hooks),
            VmValue::Unit
            | VmValue::Bool(_)
            | VmValue::Int(_)
            | VmValue::Float(_)
            | VmValue::Char(_)
            | VmValue::String(_)
            | VmValue::Tuple(_)
            | VmValue::Variant { .. }
            | VmValue::Record(_)
            | VmValue::Array(_)
            | VmValue::Bytes(_)
            | VmValue::Lazy(_)
            | VmValue::Continuation(_)
            | VmValue::Module(_) => Err(bc_err("olangrun", "attempted to call non-function value")),
        }
    }

    /// Evaluates a [`BinaryOp`], raising OCaml `Division_by_zero` on integer `/ 0` or `mod 0`.
    ///
    /// # Arguments
    /// * `bop` - Binary operator.
    /// * `lhs` - Left operand.
    /// * `rhs` - Right operand.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on type error.
    fn exec_binary_op(&mut self, bop: BinaryOp, lhs: &VmValue, rhs: &VmValue) -> OlangResult<()> {
        if matches!(bop, BinaryOp::DivInt | BinaryOp::ModInt) && matches!(rhs, VmValue::Int(0)) {
            return self.raise_exception(make_nullary_exn("Division_by_zero"));
        }
        let res = eval_binary_op_pure(bop, lhs, rhs, &self.state.heap)?;
        self.state.stack.push(res);
        Ok(())
    }

    /// Executes [`Instr::ArrayGet`] on `Array`, `String`, or `Bytes` (raising `Invalid_argument` on OOB).
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on non-indexable container.
    fn exec_array_get(&mut self) -> OlangResult<()> {
        let VmValue::Int(raw_idx) = self.pop_val()? else {
            return Err(bc_err("olangrun", "ArrayGet expected int index"));
        };
        let container = self.pop_val()?;
        let Ok(idx) = usize::try_from(raw_idx) else {
            return self.raise_invalid_arg("index out of bounds");
        };
        if let VmValue::Array(hid) = container {
            if let Some(v) = self.heap_array(hid).and_then(|a| a.get(idx)).cloned() {
                self.state.stack.push(v);
            } else {
                self.raise_invalid_arg("index out of bounds")?;
            }
        } else if let VmValue::String(s) = container {
            if let Some(&b) = s.as_bytes().get(idx) {
                self.state.stack.push(VmValue::Char(b));
            } else {
                self.raise_invalid_arg("index out of bounds")?;
            }
        } else if let VmValue::Bytes(hid) = container {
            if let Some(b) = self.heap_bytes(hid).and_then(|bs| bs.get(idx)).copied() {
                self.state.stack.push(VmValue::Char(b));
            } else {
                self.raise_invalid_arg("index out of bounds")?;
            }
        } else {
            return Err(bc_err(
                "olangrun",
                "ArrayGet expected array, string, or bytes",
            ));
        }
        Ok(())
    }

    /// Executes [`Instr::ArraySet`] on `Array` or `Bytes` (raising `Invalid_argument` on OOB).
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on non-mutable container.
    fn exec_array_set(&mut self) -> OlangResult<()> {
        let new_val = self.pop_val()?;
        let VmValue::Int(raw_idx) = self.pop_val()? else {
            return Err(bc_err("olangrun", "ArraySet expected int index"));
        };
        let container = self.pop_val()?;
        let Ok(idx) = usize::try_from(raw_idx) else {
            return self.raise_invalid_arg("index out of bounds");
        };
        if let VmValue::Array(hid) = container {
            if let Some(slot) = self.heap_array_mut(hid).and_then(|v| v.get_mut(idx)) {
                *slot = new_val;
                self.state.stack.push(VmValue::Unit);
                return Ok(());
            }
            self.raise_invalid_arg("index out of bounds")
        } else if let VmValue::Bytes(hid) = container {
            let VmValue::Char(ch) = new_val else {
                return Err(bc_err("olangrun", "Bytes.set expected char"));
            };
            if let Some(slot) = self.heap_bytes_mut(hid).and_then(|b| b.get_mut(idx)) {
                *slot = ch;
                self.state.stack.push(VmValue::Unit);
                return Ok(());
            }
            self.raise_invalid_arg("index out of bounds")
        } else {
            Err(bc_err("olangrun", "ArraySet expected array or bytes"))
        }
    }

    /// Forces a [`VmValue::Lazy`] thunk on top of the stack (memoizing its result via [`PostReturnHook::MemoizeLazy`]).
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid thunk.
    fn exec_force_lazy(&mut self) -> OlangResult<()> {
        let val = self.pop_val()?;
        let VmValue::Lazy(hid) = val else {
            self.state.stack.push(val);
            return Ok(());
        };
        let Some(HeapCell::Lazy(lstate)) = self.get_heap(hid).cloned() else {
            return Err(bc_err("olangrun", "invalid Lazy HeapId"));
        };
        match lstate {
            LazyState::Evaluated(v) => {
                self.state.stack.push(v);
                Ok(())
            }
            LazyState::Unevaluated(thunk) => self.apply_callable_with_hooks(
                thunk,
                Vec::new(),
                vec![PostReturnHook::MemoizeLazy(hid)],
            ),
        }
    }

    /// Evaluates [`Instr::TryMatch`], committing local bindings on match or branching to `fail_pc`.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `func_id` - Active function index.
    /// * `pat_idx` - Pattern index.
    /// * `fail_pc` - Branch target PC on mismatch.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `pat_idx` is invalid.
    fn exec_try_match(
        &mut self,
        unit_idx: usize,
        func_id: usize,
        pat_idx: u32,
        fail_pc: u32,
    ) -> OlangResult<()> {
        let scrut = self.pop_val()?;
        let pi = usize::try_from(pat_idx).unwrap_or(usize::MAX);
        let pat = self
            .units
            .get(unit_idx)
            .and_then(|u| u.functions.get(func_id))
            .and_then(|f| f.patterns.get(pi))
            .cloned()
            .ok_or("pattern index out of bounds")
            .map_err(vm_err)?;

        let mut bindings = Vec::new();
        if match_pattern(&pat, &scrut, &self.state.heap, &mut bindings) {
            let _ = self.state.frames.last_mut().map(|frame| {
                for (slot, val) in bindings {
                    let si = usize::from(slot);
                    if frame.locals.len() <= si {
                        frame.locals.resize(si.saturating_add(1), VmValue::Unit);
                    }
                    let _ = frame.locals.get_mut(si).map(|dst| *dst = val);
                }
            });
        } else {
            let _ = self.state.frames.last_mut().map(|frame| {
                frame.pc = usize::try_from(fail_pc).unwrap_or(0);
            });
        }
        Ok(())
    }

    /// Raises `Invalid_argument msg`.
    ///
    /// # Arguments
    /// * `msg` - Error string.
    ///
    /// # Errors
    /// Propagates VM dispatch errors.
    fn raise_invalid_arg(&mut self, msg: &str) -> OlangResult<()> {
        self.raise_exception(make_unary_exn(
            "Invalid_argument",
            VmValue::String(msg.to_owned()),
        ))
    }

    /// Unwinds frames and stack to the nearest enclosing [`HandlerEntry::Exception`] or [`HandlerEntry::Effect`].
    ///
    /// # Arguments
    /// * `exn` - Raised exception [`VmValue`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on handler invocation failure.
    fn raise_exception(&mut self, exn: VmValue) -> OlangResult<()> {
        let Some(top_handler) = self.state.handlers.pop() else {
            self.state.frames.clear();
            self.state.stack.clear();
            self.state.status = VmStatus::UncaughtException(exn);
            return Ok(());
        };
        match top_handler {
            HandlerEntry::Exception {
                frame_depth,
                stack_depth,
                handler_pc,
            } => {
                self.state.frames.truncate(frame_depth);
                self.state.stack.truncate(stack_depth);
                self.state.stack.push(exn);
                let _ = self.state.frames.last_mut().map(|f| f.pc = handler_pc);
                Ok(())
            }
            HandlerEntry::Effect {
                frame_depth,
                stack_depth,
                exnc,
                ..
            } => {
                self.state.frames.truncate(frame_depth);
                self.state.stack.truncate(stack_depth);
                self.apply_callable(exnc, vec![exn])
            }
        }
    }

    /// Installs a [`HandlerEntry::Effect`] and invokes `body_thunk ()` under [`PostReturnHook::CompleteEffectBody`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack underflow or invalid closure.
    fn exec_handle_effects(&mut self) -> OlangResult<()> {
        let effc = self.pop_val()?;
        let exnc = self.pop_val()?;
        let retc = self.pop_val()?;
        let body_thunk = self.pop_val()?;
        self.install_and_run_effect_handler(
            body_thunk,
            VmValue::Unit,
            (retc, exnc, effc),
            EffcStyle::Direct2Arg,
            Vec::new(),
        )
    }

    /// Shared helper installing a deep effect handler for `match ... with effect` and `Effect.Deep.match_with`.
    ///
    /// # Arguments
    /// * `body_fn` - Computation function `'a -> 'b`.
    /// * `body_arg` - Input argument `'a`.
    /// * `clauses` - Triple `(retc, exnc, effc)` of handler closures.
    /// * `style` - [`EffcStyle`] convention of `effc`.
    /// * `outer_hooks` - Inherited post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid callable.
    fn install_and_run_effect_handler(
        &mut self,
        body_fn: VmValue,
        body_arg: VmValue,
        clauses: (VmValue, VmValue, VmValue),
        style: EffcStyle,
        outer_hooks: Vec<PostReturnHook>,
    ) -> OlangResult<()> {
        let (retc, exnc, effc) = clauses;
        let frame_depth = self.state.frames.len();
        let stack_depth = self.state.stack.len();
        self.state.handlers.push(HandlerEntry::Effect {
            frame_depth,
            stack_depth,
            retc,
            exnc,
            effc,
            style,
        });
        let mut hooks = vec![PostReturnHook::CompleteEffectBody];
        hooks.extend(outer_hooks);
        self.apply_callable_with_hooks(body_fn, vec![body_arg], hooks)
    }

    /// Performs an algebraic effect `eff_val`, capturing or extending a delimited continuation up to the nearest [`HandlerEntry::Effect`].
    ///
    /// # Arguments
    /// * `eff_val` - Performed effect value.
    /// * `existing_cont` - `Some(cont_id)` when forwarding an unhandled effect outward, `None` on initial `perform`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on continuation capture or handler error.
    fn perform_effect(
        &mut self,
        eff_val: VmValue,
        existing_cont: Option<HeapId>,
    ) -> OlangResult<()> {
        let Some(h_pos) = self
            .state
            .handlers
            .iter()
            .rposition(|h| h.effect_parts().is_some())
        else {
            return self.raise_exception(make_unary_exn("Unhandled", eff_val));
        };

        let captured_handlers_raw: Vec<HandlerEntry> = self.state.handlers.drain(h_pos..).collect();
        let (frame_depth, stack_depth, _, effc, style) = captured_handlers_raw
            .first()
            .and_then(HandlerEntry::effect_parts)
            .ok_or("missing Effect handler entry")
            .map_err(vm_err)?;

        let mut new_frames: Vec<CallFrame> = self.state.frames.drain(frame_depth..).collect();
        for f in &mut new_frames {
            f.stack_base = f.stack_base.saturating_sub(stack_depth);
        }
        let mut new_stack: Vec<VmValue> = self.state.stack.drain(stack_depth..).collect();
        let mut new_handlers = captured_handlers_raw;
        for h in &mut new_handlers {
            match h {
                HandlerEntry::Exception {
                    frame_depth: fd,
                    stack_depth: sd,
                    ..
                }
                | HandlerEntry::Effect {
                    frame_depth: fd,
                    stack_depth: sd,
                    ..
                } => {
                    *fd = fd.saturating_sub(frame_depth);
                    *sd = sd.saturating_sub(stack_depth);
                }
            }
        }

        let cont_id = if let Some(cid) = existing_cont {
            let _ = self.heap_continuation_mut(cid).map(|prev| {
                let f_off = new_frames.len();
                let s_off = new_stack.len();
                for mut pf in prev.frames.drain(..) {
                    pf.stack_base = pf.stack_base.saturating_add(s_off);
                    new_frames.push(pf);
                }
                new_stack.append(&mut prev.stack);
                for mut ph in prev.handlers.drain(..) {
                    shift_handler(&mut ph, f_off, s_off);
                    new_handlers.push(ph);
                }
                prev.frames = new_frames;
                prev.stack = new_stack;
                prev.handlers = new_handlers;
            });
            cid
        } else {
            self.alloc_heap(HeapCell::Continuation(CapturedContinuation {
                resumed: false,
                frames: new_frames,
                stack: new_stack,
                handlers: new_handlers,
            }))
        };

        let call_args = match style {
            EffcStyle::Direct2Arg => vec![eff_val.clone(), VmValue::Continuation(cont_id)],
            EffcStyle::OptionContFn => vec![eff_val.clone()],
        };
        self.apply_callable_with_hooks(
            effc,
            call_args,
            vec![PostReturnHook::UnwrapEffectResult {
                eff_val,
                cont_id,
                style,
            }],
        )
    }

    /// Resumes (`Ok(reply)`) or discontinues (`Err(exn)`) a one-shot delimited continuation `cont_id`.
    ///
    /// Enforces one-shot linearity (`Continuation_already_resumed` on second resume).
    ///
    /// # Arguments
    /// * `cont_id` - Target [`HeapId`] of [`HeapCell::Continuation`].
    /// * `outcome` - `Ok(reply_val)` for `continue`, or `Err(exn_val)` for `discontinue`.
    /// * `outer_hooks` - Post-return hooks to attach to the resumed root fiber frame.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `cont_id` is invalid.
    fn resume_continuation(
        &mut self,
        cont_id: HeapId,
        outcome: Result<VmValue, VmValue>,
        outer_hooks: Vec<PostReturnHook>,
    ) -> OlangResult<()> {
        let cont = self
            .heap_continuation_mut(cont_id)
            .ok_or("expected Effect.Deep.continuation")
            .map_err(vm_err)?;
        let taken = if cont.resumed {
            None
        } else {
            cont.resumed = true;
            Some((
                std::mem::take(&mut cont.frames),
                std::mem::take(&mut cont.stack),
                std::mem::take(&mut cont.handlers),
            ))
        };
        let Some((mut frames, stack, handlers)) = taken else {
            return self.raise_exception(make_nullary_exn("Continuation_already_resumed"));
        };

        let base_frames = self.state.frames.len();
        let base_stack = self.state.stack.len();
        let _ = frames
            .first_mut()
            .map(|root_frame| root_frame.post_return.extend(outer_hooks));
        for mut h in handlers {
            shift_handler(&mut h, base_frames, base_stack);
            self.state.handlers.push(h);
        }
        self.state.stack.extend(stack);
        for mut f in frames {
            f.stack_base = f.stack_base.saturating_add(base_stack);
            self.state.frames.push(f);
        }
        match outcome {
            Ok(reply) => {
                self.state.stack.push(reply);
                Ok(())
            }
            Err(exn) => self.raise_exception(exn),
        }
    }

    /// Advances a curried [`VmValue::PrintfAccum`] over `args`.
    ///
    /// # Arguments
    /// * `dest` - [`PrintfDest`].
    /// * `remaining` - Remaining [`FmtSegment`]s.
    /// * `rendered` - Accumulated output string so far.
    /// * `args` - Newly supplied arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on argument mismatch.
    fn advance_printf(
        &mut self,
        dest: PrintfDest,
        remaining: &[FmtSegment],
        mut rendered: String,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let mut seg_idx: usize = 0;
        let mut arg_idx: usize = 0;
        while let Some(seg) = remaining.get(seg_idx) {
            match seg {
                FmtSegment::Literal(lit) => {
                    rendered.push_str(lit);
                    seg_idx = seg_idx.saturating_add(1);
                }
                FmtSegment::Spec {
                    conv,
                    width,
                    zero_pad,
                    precision,
                } => {
                    let Some(arg) = args.get(arg_idx) else {
                        let accum = VmValue::PrintfAccum {
                            dest,
                            remaining: remaining.get(seg_idx..).unwrap_or(&[]).to_vec(),
                            rendered,
                        };
                        return self.process_post_return_hooks(accum, hooks);
                    };
                    rendered.push_str(&format_printf_arg(
                        *conv, *width, *zero_pad, *precision, arg,
                    ));
                    seg_idx = seg_idx.saturating_add(1);
                    arg_idx = arg_idx.saturating_add(1);
                }
            }
        }
        let final_val = match dest {
            PrintfDest::ReturnString => VmValue::String(rendered),
            PrintfDest::WriteStdout => {
                self.state.stdout.push_str(&rendered);
                VmValue::Unit
            }
            PrintfDest::WriteStderr => {
                self.state.stderr.push_str(&rendered);
                VmValue::Unit
            }
        };
        let extra = args.get(arg_idx..).unwrap_or(&[]).to_vec();
        let mut all_hooks = Vec::new();
        if !extra.is_empty() {
            all_hooks.push(PostReturnHook::ApplyRemaining(extra));
        }
        all_hooks.extend_from_slice(hooks);
        self.process_post_return_hooks(final_val, &all_hooks)
    }

    /// Executes a native `Stdlib` primitive `name` with exact `args`.
    ///
    /// # Arguments
    /// * `name` - Canonical primitive name.
    /// * `args` - Arguments (`args.len() == arity`).
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on unknown primitive or type mismatch.
    fn invoke_builtin(
        &mut self,
        name: &str,
        args: Vec<VmValue>,
        hooks: Vec<PostReturnHook>,
    ) -> OlangResult<()> {
        if let Some(bop) = builtin_binary_op(name) {
            let lhs = args.first().unwrap_or(&VmValue::Unit);
            let rhs = args.get(1).unwrap_or(&VmValue::Unit);
            if matches!(bop, BinaryOp::DivInt | BinaryOp::ModInt) && matches!(rhs, VmValue::Int(0))
            {
                return self.raise_exception(make_nullary_exn("Division_by_zero"));
            }
            let v = eval_binary_op_pure(bop, lhs, rhs, &self.state.heap)?;
            return self.process_post_return_hooks(v, &hooks);
        }
        match name {
            "%identity" => {
                let v = args.into_iter().next().unwrap_or(VmValue::Unit);
                self.process_post_return_hooks(v, &hooks)
            }
            "failwith" => {
                let msg = extract_str(args.first())?;
                self.raise_exception(make_unary_exn("Failure", VmValue::String(msg)))
            }
            "invalid_arg" => {
                let msg = extract_str(args.first())?;
                self.raise_invalid_arg(&msg)
            }
            "raise" | "raise_notrace" => {
                let exn = args.into_iter().next().unwrap_or(VmValue::Unit);
                self.raise_exception(exn)
            }
            "Effect.perform" => {
                let eff = args.into_iter().next().unwrap_or(VmValue::Unit);
                self.perform_effect(eff, None)
            }
            "Effect.Deep.continue" => {
                let Some(&VmValue::Continuation(cid)) = args.first() else {
                    return Err(bc_err("olangrun", "continue expected continuation"));
                };
                let reply = args.get(1).cloned().unwrap_or(VmValue::Unit);
                self.resume_continuation(cid, Ok(reply), hooks)
            }
            "Effect.Deep.discontinue" => {
                let Some(&VmValue::Continuation(cid)) = args.first() else {
                    return Err(bc_err("olangrun", "discontinue expected continuation"));
                };
                let exn = args.get(1).cloned().unwrap_or(VmValue::Unit);
                self.resume_continuation(cid, Err(exn), hooks)
            }
            "Effect.Deep.match_with" => self.invoke_effect_match_with(&args, hooks),
            "Effect.Deep.try_with" => self.invoke_effect_try_with(&args, hooks),
            "Lazy.force" => {
                let v = args.into_iter().next().unwrap_or(VmValue::Unit);
                if let VmValue::Lazy(hid) = v {
                    let Some(HeapCell::Lazy(lstate)) = self.get_heap(hid).cloned() else {
                        return Err(bc_err("olangrun", "invalid Lazy cell"));
                    };
                    match lstate {
                        LazyState::Evaluated(ev) => self.process_post_return_hooks(ev, &hooks),
                        LazyState::Unevaluated(thunk) => {
                            let mut h = vec![PostReturnHook::MemoizeLazy(hid)];
                            h.extend(hooks);
                            self.apply_callable_with_hooks(thunk, Vec::new(), h)
                        }
                    }
                } else {
                    self.process_post_return_hooks(v, &hooks)
                }
            }
            "Printf.sprintf" => self.start_printf(PrintfDest::ReturnString, &args, &hooks),
            "Printf.printf" => self.start_printf(PrintfDest::WriteStdout, &args, &hooks),
            "Printf.eprintf" => self.start_printf(PrintfDest::WriteStderr, &args, &hooks),
            _ => self.invoke_leaf_stdlib_builtin(name, &args, &hooks),
        }
    }

    /// Implements `Effect.Deep.match_with f x { retc; exnc; effc }`.
    ///
    /// # Arguments
    /// * `args` - `[f, x, handler_record]`.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on missing handler fields.
    fn invoke_effect_match_with(
        &mut self,
        args: &[VmValue],
        hooks: Vec<PostReturnHook>,
    ) -> OlangResult<()> {
        let f = args.first().cloned().unwrap_or(VmValue::Unit);
        let x = args.get(1).cloned().unwrap_or(VmValue::Unit);
        let Some(&VmValue::Record(hid)) = args.get(2) else {
            return Err(bc_err("olangrun", "match_with expected handler record"));
        };
        let m = self
            .heap_record(hid)
            .cloned()
            .ok_or("invalid handler record")
            .map_err(vm_err)?;
        let retc = m
            .get("retc")
            .cloned()
            .ok_or("missing retc")
            .map_err(vm_err)?;
        let exnc = m
            .get("exnc")
            .cloned()
            .ok_or("missing exnc")
            .map_err(vm_err)?;
        let effc = m
            .get("effc")
            .cloned()
            .ok_or("missing effc")
            .map_err(vm_err)?;
        self.install_and_run_effect_handler(
            f,
            x,
            (retc, exnc, effc),
            EffcStyle::OptionContFn,
            hooks,
        )
    }

    /// Implements `Effect.Deep.try_with f x { effc }`.
    ///
    /// # Arguments
    /// * `args` - `[f, x, handler_record]`.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on missing `effc` field.
    fn invoke_effect_try_with(
        &mut self,
        args: &[VmValue],
        hooks: Vec<PostReturnHook>,
    ) -> OlangResult<()> {
        let f = args.first().cloned().unwrap_or(VmValue::Unit);
        let x = args.get(1).cloned().unwrap_or(VmValue::Unit);
        let Some(&VmValue::Record(hid)) = args.get(2) else {
            return Err(bc_err("olangrun", "try_with expected handler record"));
        };
        let m = self
            .heap_record(hid)
            .cloned()
            .ok_or("invalid handler record")
            .map_err(vm_err)?;
        let effc = m
            .get("effc")
            .cloned()
            .ok_or("missing effc")
            .map_err(vm_err)?;
        let retc = make_builtin("%identity", 1);
        let exnc = make_builtin("raise", 1);
        self.install_and_run_effect_handler(
            f,
            x,
            (retc, exnc, effc),
            EffcStyle::OptionContFn,
            hooks,
        )
    }

    /// Initializes `Printf.sprintf` / `printf` / `eprintf` from a format string argument.
    ///
    /// # Arguments
    /// * `dest` - [`PrintfDest`].
    /// * `args` - `[format_string]`.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if format argument is not a string.
    fn start_printf(
        &mut self,
        dest: PrintfDest,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let fmt = extract_str(args.first())?;
        let segments = parse_printf_format(&fmt);
        self.advance_printf(dest, &segments, String::new(), &[], hooks)
    }

    /// Executes synchronous leaf `Stdlib` builtins (I/O, conversions, `String`, `Array`, `Bytes`, `Atomic`).
    ///
    /// # Arguments
    /// * `name` - Builtin identifier.
    /// * `args` - Exact arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arguments or bounds failure.
    fn invoke_leaf_stdlib_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let res = match name {
            "print_string" => {
                self.state.stdout.push_str(&extract_str(args.first())?);
                VmValue::Unit
            }
            "print_endline" => {
                self.state.stdout.push_str(&extract_str(args.first())?);
                self.state.stdout.push('\n');
                VmValue::Unit
            }
            "print_int" => {
                let n = extract_int(args.first())?;
                let _ = write!(self.state.stdout, "{n}");
                VmValue::Unit
            }
            "print_float" => {
                let f = extract_float(args.first())?;
                self.state.stdout.push_str(&format_ocaml_float(f));
                VmValue::Unit
            }
            "print_char" => {
                let ch = extract_char(args.first())?;
                self.state.stdout.push(char::from(ch));
                VmValue::Unit
            }
            "print_newline" => {
                self.state.stdout.push('\n');
                VmValue::Unit
            }
            "prerr_string" => {
                self.state.stderr.push_str(&extract_str(args.first())?);
                VmValue::Unit
            }
            "prerr_endline" => {
                self.state.stderr.push_str(&extract_str(args.first())?);
                self.state.stderr.push('\n');
                VmValue::Unit
            }
            "string_of_int" => VmValue::String(extract_int(args.first())?.to_string()),
            "int_of_string" => {
                let s = extract_str(args.first())?;
                let Ok(n) = s.trim().parse::<i64>() else {
                    return self.raise_exception(make_unary_exn(
                        "Failure",
                        VmValue::String(String::from("int_of_string")),
                    ));
                };
                VmValue::Int(n)
            }
            "int_of_string_opt" => {
                let s = extract_str(args.first())?;
                s.trim().parse::<i64>().map_or_else(
                    |_| VmValue::Variant {
                        tag: String::from("None"),
                        payload: None,
                    },
                    |n| VmValue::Variant {
                        tag: String::from("Some"),
                        payload: Some(Box::new(VmValue::Int(n))),
                    },
                )
            }
            "string_of_float" => VmValue::String(format_ocaml_float(extract_float(args.first())?)),
            "float_of_int" => {
                let n = extract_int(args.first())?;
                let hi = i32::try_from(n).unwrap_or(0);
                VmValue::Float(f64::from(hi))
            }
            "int_of_float" => {
                let f = extract_float(args.first())?;
                let s = format!("{f:.0}");
                VmValue::Int(s.parse::<i64>().unwrap_or(0))
            }
            "string_of_bool" => {
                let b = matches!(args.first(), Some(VmValue::Bool(true)));
                VmValue::String(b.to_string())
            }
            "int_of_char" => VmValue::Int(i64::from(extract_char(args.first())?)),
            "char_of_int" => {
                let n = extract_int(args.first())?;
                let Ok(b) = u8::try_from(n) else {
                    return self.raise_invalid_arg("Char.chr");
                };
                VmValue::Char(b)
            }
            _ => return self.invoke_ref_scalar_builtin(name, args, hooks),
        };
        self.process_post_return_hooks(res, hooks)
    }

    /// Executes `ref`, `Atomic`, and scalar utility builtins.
    ///
    /// # Arguments
    /// * `name` - Builtin identifier.
    /// * `args` - Exact arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arguments.
    fn invoke_ref_scalar_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let res = match name {
            "not" => VmValue::Bool(args.first() == Some(&VmValue::Bool(false))),
            "succ" => VmValue::Int(extract_int(args.first())?.wrapping_add(1)),
            "pred" => VmValue::Int(extract_int(args.first())?.wrapping_sub(1)),
            "abs" => VmValue::Int(extract_int(args.first())?.wrapping_abs()),
            "min" => {
                let a = args.first().cloned().unwrap_or(VmValue::Unit);
                let b = args.get(1).cloned().unwrap_or(VmValue::Unit);
                if compare_values(&a, &b, &self.state.heap) <= 0 {
                    a
                } else {
                    b
                }
            }
            "max" => {
                let a = args.first().cloned().unwrap_or(VmValue::Unit);
                let b = args.get(1).cloned().unwrap_or(VmValue::Unit);
                if compare_values(&a, &b, &self.state.heap) >= 0 {
                    a
                } else {
                    b
                }
            }
            "fst" => {
                if let Some(VmValue::Tuple(t)) = args.first() {
                    t.first().cloned().unwrap_or(VmValue::Unit)
                } else {
                    VmValue::Unit
                }
            }
            "snd" => {
                if let Some(VmValue::Tuple(t)) = args.first() {
                    t.get(1).cloned().unwrap_or(VmValue::Unit)
                } else {
                    VmValue::Unit
                }
            }
            "ignore" => VmValue::Unit,
            "ref" | "Atomic.make" => {
                let mut m = BTreeMap::new();
                m.insert(
                    String::from("contents"),
                    args.first().cloned().unwrap_or(VmValue::Unit),
                );
                VmValue::Record(self.alloc_heap(HeapCell::Record(m)))
            }
            "!" | "Atomic.get" => {
                let Some(&VmValue::Record(hid)) = args.first() else {
                    return Err(bc_err("olangrun", "deref expected ref"));
                };
                self.heap_record(hid)
                    .and_then(|m| m.get("contents").cloned())
                    .unwrap_or(VmValue::Unit)
            }
            ":=" | "Atomic.set" => {
                let Some(&VmValue::Record(hid)) = args.first() else {
                    return Err(bc_err("olangrun", "assign expected ref"));
                };
                let v = args.get(1).cloned().unwrap_or(VmValue::Unit);
                let _ = self
                    .heap_record_mut(hid)
                    .map(|m| m.insert(String::from("contents"), v));
                VmValue::Unit
            }
            "incr" | "decr" => {
                let delta: i64 = if name == "incr" { 1 } else { -1 };
                let Some(&VmValue::Record(hid)) = args.first() else {
                    return Err(bc_err("olangrun", "incr/decr expected int ref"));
                };
                let _ = self
                    .heap_record_mut(hid)
                    .and_then(|m| m.get_mut("contents"))
                    .map(|slot| {
                        if let VmValue::Int(cur) = slot {
                            *cur = cur.wrapping_add(delta);
                        }
                    });
                VmValue::Unit
            }
            _ => return self.invoke_seq_builtin(name, args, hooks),
        };
        self.process_post_return_hooks(res, hooks)
    }

    /// Executes `String`, `Array`, and `Bytes` container builtins.
    ///
    /// # Arguments
    /// * `name` - Builtin identifier.
    /// * `args` - Exact arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arguments or out-of-bounds indices.
    fn invoke_seq_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let res = match name {
            "String.length" => {
                VmValue::Int(i64::try_from(extract_str(args.first())?.len()).unwrap_or(0))
            }
            "String.sub" => {
                let s = extract_str(args.first())?;
                let pos = usize::try_from(extract_int(args.get(1))?).ok();
                let len = usize::try_from(extract_int(args.get(2))?).ok();
                let sub = pos
                    .and_then(|p| len.and_then(|l| p.checked_add(l).map(|e| (p, e))))
                    .and_then(|(p, e)| s.get(p..e));
                let Some(slice) = sub else {
                    return self.raise_invalid_arg("String.sub");
                };
                VmValue::String(slice.to_owned())
            }
            "String.make" => {
                let Ok(n) = usize::try_from(extract_int(args.first())?) else {
                    return self.raise_invalid_arg("String.make");
                };
                let ch = char::from(extract_char(args.get(1))?);
                VmValue::String(std::iter::repeat_n(ch, n).collect())
            }
            "String.concat" => {
                let sep = extract_str(args.first())?;
                let elems = collect_list_elements(args.get(1).unwrap_or(&VmValue::Unit))
                    .unwrap_or_default();
                let mut parts = Vec::with_capacity(elems.len());
                for e in elems {
                    parts.push(extract_str(Some(&e))?);
                }
                VmValue::String(parts.join(&sep))
            }
            "String.trim" => VmValue::String(extract_str(args.first())?.trim().to_owned()),
            "String.uppercase_ascii" => {
                VmValue::String(extract_str(args.first())?.to_ascii_uppercase())
            }
            "String.lowercase_ascii" => {
                VmValue::String(extract_str(args.first())?.to_ascii_lowercase())
            }
            _ => return self.invoke_array_bytes_builtin(name, args, hooks),
        };
        self.process_post_return_hooks(res, hooks)
    }

    /// Executes `Array` and `Bytes` container builtins.
    ///
    /// # Arguments
    /// * `name` - Builtin identifier.
    /// * `args` - Exact arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arguments or bounds failure.
    fn invoke_array_bytes_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let res = match name {
            "Array.length" => {
                let Some(&VmValue::Array(hid)) = args.first() else {
                    return Err(bc_err("olangrun", "Array.length expected array"));
                };
                let len = self
                    .heap_array(hid)
                    .map_or(0, |v| i64::try_from(v.len()).unwrap_or(0));
                VmValue::Int(len)
            }
            "Array.make" => {
                let Ok(n) = usize::try_from(extract_int(args.first())?) else {
                    return self.raise_invalid_arg("Array.make");
                };
                let init = args.get(1).cloned().unwrap_or(VmValue::Unit);
                VmValue::Array(self.alloc_heap(HeapCell::Array(vec![init; n])))
            }
            "Array.get" => {
                self.state
                    .stack
                    .push(args.first().cloned().unwrap_or(VmValue::Unit));
                self.state
                    .stack
                    .push(args.get(1).cloned().unwrap_or(VmValue::Int(0)));
                self.exec_array_get()?;
                if self.state.status != VmStatus::Running {
                    return Ok(());
                }
                self.pop_val()?
            }
            "Array.set" => {
                self.state
                    .stack
                    .push(args.first().cloned().unwrap_or(VmValue::Unit));
                self.state
                    .stack
                    .push(args.get(1).cloned().unwrap_or(VmValue::Int(0)));
                self.state
                    .stack
                    .push(args.get(2).cloned().unwrap_or(VmValue::Unit));
                self.exec_array_set()?;
                if self.state.status != VmStatus::Running {
                    return Ok(());
                }
                self.pop_val()?
            }
            "Bytes.create" => {
                let Ok(n) = usize::try_from(extract_int(args.first())?) else {
                    return self.raise_invalid_arg("Bytes.create");
                };
                VmValue::Bytes(self.alloc_heap(HeapCell::Bytes(vec![0_u8; n])))
            }
            "Bytes.length" => {
                let Some(&VmValue::Bytes(hid)) = args.first() else {
                    return Err(bc_err("olangrun", "Bytes.length expected bytes"));
                };
                let len = self
                    .heap_bytes(hid)
                    .map_or(0, |b| i64::try_from(b.len()).unwrap_or(0));
                VmValue::Int(len)
            }
            "Bytes.to_string" => {
                let Some(&VmValue::Bytes(hid)) = args.first() else {
                    return Err(bc_err("olangrun", "Bytes.to_string expected bytes"));
                };
                let s = self
                    .heap_bytes(hid)
                    .map_or_else(String::new, |b| String::from_utf8_lossy(b).into_owned());
                VmValue::String(s)
            }
            "Bytes.of_string" => {
                let s = extract_str(args.first())?;
                VmValue::Bytes(self.alloc_heap(HeapCell::Bytes(s.into_bytes())))
            }
            _ => return Err(bc_err("olangrun", format!("unknown builtin '{name}'"))),
        };
        self.process_post_return_hooks(res, hooks)
    }
}

/// Shifts frame and stack base offsets inside a [`HandlerEntry`] when splicing a continuation.
///
/// # Arguments
/// * `h` - Mutable [`HandlerEntry`].
/// * `frame_offset` - Added frame index offset.
/// * `stack_offset` - Added stack index offset.
const fn shift_handler(h: &mut HandlerEntry, frame_offset: usize, stack_offset: usize) {
    match h {
        HandlerEntry::Exception {
            frame_depth,
            stack_depth,
            ..
        }
        | HandlerEntry::Effect {
            frame_depth,
            stack_depth,
            ..
        } => {
            *frame_depth = frame_depth.saturating_add(frame_offset);
            *stack_depth = stack_depth.saturating_add(stack_offset);
        }
    }
}

/// Constructs a nullary exception [`VmValue`].
///
/// # Arguments
/// * `tag` - Exception constructor name.
///
/// # Returns
/// [`VmValue::Variant`] with `payload: None`.
fn make_nullary_exn(tag: &str) -> VmValue {
    VmValue::Variant {
        tag: tag.to_owned(),
        payload: None,
    }
}

/// Constructs a unary exception [`VmValue`].
///
/// # Arguments
/// * `tag` - Exception constructor name.
/// * `arg` - Exception payload.
///
/// # Returns
/// [`VmValue::Variant`] with `payload: Some(arg)`.
fn make_unary_exn(tag: &str, arg: VmValue) -> VmValue {
    VmValue::Variant {
        tag: tag.to_owned(),
        payload: Some(Box::new(arg)),
    }
}

/// Constructs a curried [`VmValue::Builtin`] descriptor.
///
/// # Arguments
/// * `name` - Canonical primitive name.
/// * `arity` - Parameter count.
///
/// # Returns
/// Unapplied [`VmValue::Builtin`].
fn make_builtin(name: &str, arity: u16) -> VmValue {
    VmValue::Builtin {
        name: name.to_owned(),
        arity,
        applied_args: Vec::new(),
    }
}

/// Registers all core OCaml 5.5 `Stdlib` primitives and built-in modules into `globals`.
///
/// # Arguments
/// * `globals` - Target shared global map.
fn register_native_builtins(globals: &mut BTreeMap<String, VmValue>) {
    for (name, arity) in [
        ("%identity", 1),
        ("+", 2),
        ("-", 2),
        ("*", 2),
        ("/", 2),
        ("mod", 2),
        ("land", 2),
        ("lor", 2),
        ("lxor", 2),
        ("lsl", 2),
        ("lsr", 2),
        ("asr", 2),
        ("+.", 2),
        ("-.", 2),
        ("*.", 2),
        ("/.", 2),
        ("**", 2),
        ("^", 2),
        ("@", 2),
        ("=", 2),
        ("<>", 2),
        ("<", 2),
        ("<=", 2),
        (">", 2),
        (">=", 2),
        ("==", 2),
        ("!=", 2),
        ("compare", 2),
        ("not", 1),
        ("succ", 1),
        ("pred", 1),
        ("abs", 1),
        ("min", 2),
        ("max", 2),
        ("fst", 1),
        ("snd", 1),
        ("ignore", 1),
        ("ref", 1),
        ("!", 1),
        (":=", 2),
        ("incr", 1),
        ("decr", 1),
        ("raise", 1),
        ("raise_notrace", 1),
        ("failwith", 1),
        ("invalid_arg", 1),
        ("print_string", 1),
        ("print_endline", 1),
        ("print_int", 1),
        ("print_float", 1),
        ("print_char", 1),
        ("print_newline", 1),
        ("prerr_string", 1),
        ("prerr_endline", 1),
        ("string_of_int", 1),
        ("int_of_string", 1),
        ("int_of_string_opt", 1),
        ("string_of_float", 1),
        ("float_of_int", 1),
        ("int_of_float", 1),
        ("string_of_bool", 1),
        ("int_of_char", 1),
        ("char_of_int", 1),
    ] {
        globals.insert(name.to_owned(), make_builtin(name, arity));
    }

    register_native_stdlib_modules(globals);
}

/// Registers built-in `Stdlib` modules (`Printf`, `String`, `Array`, `Bytes`, `Int`, `Char`, `Lazy`, `Atomic`, `Effect`).
///
/// # Arguments
/// * `globals` - Target shared global map.
fn register_native_stdlib_modules(globals: &mut BTreeMap<String, VmValue>) {
    let mut printf_m = BTreeMap::new();
    printf_m.insert(String::from("sprintf"), make_builtin("Printf.sprintf", 1));
    printf_m.insert(String::from("printf"), make_builtin("Printf.printf", 1));
    printf_m.insert(String::from("eprintf"), make_builtin("Printf.eprintf", 1));
    globals.insert(String::from("Printf"), VmValue::Module(printf_m.clone()));
    globals.insert(String::from("Format"), VmValue::Module(printf_m));

    let mut str_m = BTreeMap::new();
    str_m.insert(String::from("length"), make_builtin("String.length", 1));
    str_m.insert(String::from("sub"), make_builtin("String.sub", 3));
    str_m.insert(String::from("make"), make_builtin("String.make", 2));
    str_m.insert(String::from("concat"), make_builtin("String.concat", 2));
    str_m.insert(String::from("trim"), make_builtin("String.trim", 1));
    str_m.insert(
        String::from("uppercase_ascii"),
        make_builtin("String.uppercase_ascii", 1),
    );
    str_m.insert(
        String::from("lowercase_ascii"),
        make_builtin("String.lowercase_ascii", 1),
    );
    str_m.insert(String::from("equal"), make_builtin("=", 2));
    str_m.insert(String::from("compare"), make_builtin("compare", 2));
    globals.insert(String::from("String"), VmValue::Module(str_m));

    let mut arr_m = BTreeMap::new();
    arr_m.insert(String::from("length"), make_builtin("Array.length", 1));
    arr_m.insert(String::from("make"), make_builtin("Array.make", 2));
    arr_m.insert(String::from("get"), make_builtin("Array.get", 2));
    arr_m.insert(String::from("set"), make_builtin("Array.set", 3));
    arr_m.insert(String::from("unsafe_get"), make_builtin("Array.get", 2));
    arr_m.insert(String::from("unsafe_set"), make_builtin("Array.set", 3));
    globals.insert(String::from("Array"), VmValue::Module(arr_m));

    let mut bytes_m = BTreeMap::new();
    bytes_m.insert(String::from("create"), make_builtin("Bytes.create", 1));
    bytes_m.insert(String::from("length"), make_builtin("Bytes.length", 1));
    bytes_m.insert(String::from("get"), make_builtin("Array.get", 2));
    bytes_m.insert(String::from("set"), make_builtin("Array.set", 3));
    bytes_m.insert(
        String::from("to_string"),
        make_builtin("Bytes.to_string", 1),
    );
    bytes_m.insert(
        String::from("of_string"),
        make_builtin("Bytes.of_string", 1),
    );
    globals.insert(String::from("Bytes"), VmValue::Module(bytes_m));

    let mut int_m = BTreeMap::new();
    int_m.insert(String::from("add"), make_builtin("+", 2));
    int_m.insert(String::from("sub"), make_builtin("-", 2));
    int_m.insert(String::from("mul"), make_builtin("*", 2));
    int_m.insert(String::from("div"), make_builtin("/", 2));
    int_m.insert(String::from("rem"), make_builtin("mod", 2));
    int_m.insert(String::from("abs"), make_builtin("abs", 1));
    int_m.insert(String::from("equal"), make_builtin("=", 2));
    int_m.insert(String::from("compare"), make_builtin("compare", 2));
    int_m.insert(String::from("to_string"), make_builtin("string_of_int", 1));
    globals.insert(String::from("Int"), VmValue::Module(int_m));

    let mut char_m = BTreeMap::new();
    char_m.insert(String::from("code"), make_builtin("int_of_char", 1));
    char_m.insert(String::from("chr"), make_builtin("char_of_int", 1));
    globals.insert(String::from("Char"), VmValue::Module(char_m));

    let mut lazy_m = BTreeMap::new();
    lazy_m.insert(String::from("force"), make_builtin("Lazy.force", 1));
    globals.insert(String::from("Lazy"), VmValue::Module(lazy_m));

    let mut atomic_m = BTreeMap::new();
    atomic_m.insert(String::from("make"), make_builtin("Atomic.make", 1));
    atomic_m.insert(String::from("get"), make_builtin("Atomic.get", 1));
    atomic_m.insert(String::from("set"), make_builtin("Atomic.set", 2));
    atomic_m.insert(String::from("incr"), make_builtin("incr", 1));
    atomic_m.insert(String::from("decr"), make_builtin("decr", 1));
    globals.insert(String::from("Atomic"), VmValue::Module(atomic_m));

    let mut deep_m = BTreeMap::new();
    deep_m.insert(
        String::from("continue"),
        make_builtin("Effect.Deep.continue", 2),
    );
    deep_m.insert(
        String::from("discontinue"),
        make_builtin("Effect.Deep.discontinue", 2),
    );
    deep_m.insert(
        String::from("match_with"),
        make_builtin("Effect.Deep.match_with", 3),
    );
    deep_m.insert(
        String::from("try_with"),
        make_builtin("Effect.Deep.try_with", 3),
    );
    let mut eff_m = BTreeMap::new();
    eff_m.insert(String::from("perform"), make_builtin("Effect.perform", 1));
    eff_m.insert(String::from("Deep"), VmValue::Module(deep_m));
    globals.insert(String::from("Effect"), VmValue::Module(eff_m));
}

/// Maps a first-class operator builtin name (`"+"`, `"mod"`, `"@"`) to [`BinaryOp`] if direct.
///
/// # Arguments
/// * `name` - Builtin operator name.
///
/// # Returns
/// `Some(BinaryOp)` for direct binary primitives.
fn builtin_binary_op(name: &str) -> Option<BinaryOp> {
    match name {
        "+" => Some(BinaryOp::AddInt),
        "-" => Some(BinaryOp::SubInt),
        "*" => Some(BinaryOp::MulInt),
        "/" => Some(BinaryOp::DivInt),
        "mod" => Some(BinaryOp::ModInt),
        "land" => Some(BinaryOp::BitAnd),
        "lor" => Some(BinaryOp::BitOr),
        "lxor" => Some(BinaryOp::BitXor),
        "lsl" => Some(BinaryOp::Shl),
        "lsr" => Some(BinaryOp::Lshr),
        "asr" => Some(BinaryOp::Ashr),
        "+." => Some(BinaryOp::AddFloat),
        "-." => Some(BinaryOp::SubFloat),
        "*." => Some(BinaryOp::MulFloat),
        "/." => Some(BinaryOp::DivFloat),
        "**" => Some(BinaryOp::PowFloat),
        "^" => Some(BinaryOp::ConcatStr),
        "=" => Some(BinaryOp::Eq),
        "<>" => Some(BinaryOp::Ne),
        "<" => Some(BinaryOp::Lt),
        "<=" => Some(BinaryOp::Le),
        ">" => Some(BinaryOp::Gt),
        ">=" => Some(BinaryOp::Ge),
        "==" => Some(BinaryOp::PhysEq),
        "!=" => Some(BinaryOp::PhysNe),
        "compare" => Some(BinaryOp::Compare),
        _ => None,
    }
}

/// Converts a [`BcConst`] into a runtime [`VmValue`].
///
/// # Arguments
/// * `c` - Constant pool entry.
///
/// # Returns
/// Runtime [`VmValue`].
fn const_to_value(c: &BcConst) -> VmValue {
    match c {
        BcConst::Unit => VmValue::Unit,
        BcConst::Bool(b) => VmValue::Bool(*b),
        BcConst::Int(n) => VmValue::Int(*n),
        BcConst::FloatBits(bits) => VmValue::Float(f64::from_bits(*bits)),
        BcConst::Char(ch) => VmValue::Char(*ch),
        BcConst::String(s) => VmValue::String(s.clone()),
    }
}

/// Evaluates a [`UnaryOp`] over `v`.
///
/// # Arguments
/// * `op` - [`UnaryOp`].
/// * `v` - Operand [`VmValue`].
///
/// # Returns
/// Resulting [`VmValue`].
///
/// # Errors
/// Returns [`olang_error::OlangError::BytecodeExecution`] on type mismatch.
fn eval_unary_op(op: UnaryOp, v: &VmValue) -> OlangResult<VmValue> {
    match (op, v) {
        (UnaryOp::NegInt, VmValue::Int(n)) => Ok(VmValue::Int(n.wrapping_neg())),
        (UnaryOp::NegFloat, VmValue::Float(f)) => Ok(VmValue::Float(-*f)),
        (UnaryOp::BoolNot, VmValue::Bool(b)) => Ok(VmValue::Bool(!*b)),
        _ => Err(bc_err("olangrun", "type mismatch in UnaryOp")),
    }
}

/// Evaluates a non-zero-checked [`BinaryOp`] over `(lhs, rhs)`.
///
/// # Arguments
/// * `op` - [`BinaryOp`].
/// * `lhs` - Left operand.
/// * `rhs` - Right operand.
/// * `heap` - VM heap for structural comparison of records/arrays.
///
/// # Returns
/// Resulting [`VmValue`].
///
/// # Errors
/// Returns [`olang_error::OlangError::BytecodeExecution`] on type mismatch.
fn eval_binary_op_pure(
    op: BinaryOp,
    lhs: &VmValue,
    rhs: &VmValue,
    heap: &[HeapCell],
) -> OlangResult<VmValue> {
    match op {
        BinaryOp::AddInt => Ok(VmValue::Int(
            extract_int(Some(lhs))?.wrapping_add(extract_int(Some(rhs))?),
        )),
        BinaryOp::SubInt => Ok(VmValue::Int(
            extract_int(Some(lhs))?.wrapping_sub(extract_int(Some(rhs))?),
        )),
        BinaryOp::MulInt => Ok(VmValue::Int(
            extract_int(Some(lhs))?.wrapping_mul(extract_int(Some(rhs))?),
        )),
        BinaryOp::DivInt => Ok(VmValue::Int(
            extract_int(Some(lhs))?
                .checked_div(extract_int(Some(rhs))?)
                .unwrap_or(0),
        )),
        BinaryOp::ModInt => Ok(VmValue::Int(
            extract_int(Some(lhs))?
                .checked_rem(extract_int(Some(rhs))?)
                .unwrap_or(0),
        )),
        BinaryOp::BitAnd => Ok(VmValue::Int(
            extract_int(Some(lhs))? & extract_int(Some(rhs))?,
        )),
        BinaryOp::BitOr => Ok(VmValue::Int(
            extract_int(Some(lhs))? | extract_int(Some(rhs))?,
        )),
        BinaryOp::BitXor => Ok(VmValue::Int(
            extract_int(Some(lhs))? ^ extract_int(Some(rhs))?,
        )),
        BinaryOp::Shl => {
            let a = extract_int(Some(lhs))?;
            let shift = u32::try_from(extract_int(Some(rhs))? & 63).unwrap_or(0);
            Ok(VmValue::Int(a.wrapping_shl(shift)))
        }
        BinaryOp::Lshr => {
            let ua = u64::from_ne_bytes(extract_int(Some(lhs))?.to_ne_bytes());
            let shift = u32::try_from(extract_int(Some(rhs))? & 63).unwrap_or(0);
            Ok(VmValue::Int(i64::from_ne_bytes(
                ua.wrapping_shr(shift).to_ne_bytes(),
            )))
        }
        BinaryOp::Ashr => {
            let a = extract_int(Some(lhs))?;
            let shift = u32::try_from(extract_int(Some(rhs))? & 63).unwrap_or(0);
            Ok(VmValue::Int(a.wrapping_shr(shift)))
        }
        BinaryOp::AddFloat => Ok(VmValue::Float(
            extract_float(Some(lhs))? + extract_float(Some(rhs))?,
        )),
        BinaryOp::SubFloat => Ok(VmValue::Float(
            extract_float(Some(lhs))? - extract_float(Some(rhs))?,
        )),
        BinaryOp::MulFloat => Ok(VmValue::Float(
            extract_float(Some(lhs))? * extract_float(Some(rhs))?,
        )),
        BinaryOp::DivFloat => Ok(VmValue::Float(
            extract_float(Some(lhs))? / extract_float(Some(rhs))?,
        )),
        BinaryOp::PowFloat => Ok(VmValue::Float(
            extract_float(Some(lhs))?.powf(extract_float(Some(rhs))?),
        )),
        BinaryOp::ConcatStr => {
            let mut s = extract_str(Some(lhs))?;
            s.push_str(&extract_str(Some(rhs))?);
            Ok(VmValue::String(s))
        }
        BinaryOp::Eq => Ok(VmValue::Bool(compare_values(lhs, rhs, heap) == 0)),
        BinaryOp::Ne => Ok(VmValue::Bool(compare_values(lhs, rhs, heap) != 0)),
        BinaryOp::Lt => Ok(VmValue::Bool(compare_values(lhs, rhs, heap) < 0)),
        BinaryOp::Le => Ok(VmValue::Bool(compare_values(lhs, rhs, heap) <= 0)),
        BinaryOp::Gt => Ok(VmValue::Bool(compare_values(lhs, rhs, heap) > 0)),
        BinaryOp::Ge => Ok(VmValue::Bool(compare_values(lhs, rhs, heap) >= 0)),
        BinaryOp::PhysEq => Ok(VmValue::Bool(phys_equal(lhs, rhs))),
        BinaryOp::PhysNe => Ok(VmValue::Bool(!phys_equal(lhs, rhs))),
        BinaryOp::Compare => Ok(VmValue::Int(i64::from(compare_values(lhs, rhs, heap)))),
    }
}

/// Physical equality (`==`) comparing immediate values and heap cell identities ([`HeapId`]).
///
/// # Arguments
/// * `a` - Left value.
/// * `b` - Right value.
///
/// # Returns
/// `true` iff physically identical.
fn phys_equal(a: &VmValue, b: &VmValue) -> bool {
    match (a, b) {
        (VmValue::Unit, VmValue::Unit) => true,
        (VmValue::Bool(x), VmValue::Bool(y)) => x == y,
        (VmValue::Int(x), VmValue::Int(y)) => x == y,
        (VmValue::Char(x), VmValue::Char(y)) => x == y,
        (VmValue::Record(x), VmValue::Record(y))
        | (VmValue::Array(x), VmValue::Array(y))
        | (VmValue::Bytes(x), VmValue::Bytes(y))
        | (VmValue::Lazy(x), VmValue::Lazy(y))
        | (VmValue::Continuation(x), VmValue::Continuation(y)) => x == y,
        _ => false,
    }
}

/// Structural three-way OCaml comparison (`-1`, `0`, `1`).
///
/// # Arguments
/// * `a` - Left [`VmValue`].
/// * `b` - Right [`VmValue`].
/// * `heap` - VM heap slice.
///
/// # Returns
/// `-1` if `a < b`, `0` if `a = b`, `1` if `a > b`.
fn compare_values(a: &VmValue, b: &VmValue, heap: &[HeapCell]) -> i8 {
    match (a, b) {
        (VmValue::Bool(x), VmValue::Bool(y)) => cmp_ord(x.cmp(y)),
        (VmValue::Int(x), VmValue::Int(y)) => cmp_ord(x.cmp(y)),
        (VmValue::Char(x), VmValue::Char(y)) => cmp_ord(x.cmp(y)),
        (VmValue::String(x), VmValue::String(y)) => cmp_ord(x.cmp(y)),
        (VmValue::Float(x), VmValue::Float(y)) => cmp_ord(x.total_cmp(y)),
        (VmValue::Tuple(xs), VmValue::Tuple(ys)) => compare_slices(xs, ys, heap),
        (
            VmValue::Variant {
                tag: tx,
                payload: px,
            },
            VmValue::Variant {
                tag: ty,
                payload: py,
            },
        ) => {
            let tcmp = cmp_ord(tx.cmp(ty));
            if tcmp != 0 {
                return tcmp;
            }
            match (px, py) {
                (None, None) => 0,
                (None, Some(_)) => -1,
                (Some(_), None) => 1,
                (Some(vx), Some(vy)) => compare_values(vx, vy, heap),
            }
        }
        (VmValue::Record(rx), VmValue::Record(ry)) => {
            let mx = heap.get(usize::try_from(rx.0).unwrap_or(usize::MAX));
            let my = heap.get(usize::try_from(ry.0).unwrap_or(usize::MAX));
            if let (Some(HeapCell::Record(fx)), Some(HeapCell::Record(fy))) = (mx, my) {
                for ((kx, vx), (ky, vy)) in fx.iter().zip(fy.iter()) {
                    let kc = cmp_ord(kx.cmp(ky));
                    if kc != 0 {
                        return kc;
                    }
                    let vc = compare_values(vx, vy, heap);
                    if vc != 0 {
                        return vc;
                    }
                }
                cmp_ord(fx.len().cmp(&fy.len()))
            } else {
                cmp_ord(rx.0.cmp(&ry.0))
            }
        }
        (VmValue::Array(ax), VmValue::Array(ay)) => {
            let vx = heap.get(usize::try_from(ax.0).unwrap_or(usize::MAX));
            let vy = heap.get(usize::try_from(ay.0).unwrap_or(usize::MAX));
            if let (Some(HeapCell::Array(sx)), Some(HeapCell::Array(sy))) = (vx, vy) {
                compare_slices(sx, sy, heap)
            } else {
                cmp_ord(ax.0.cmp(&ay.0))
            }
        }
        _ => 0,
    }
}

/// Lexicographically compares two `[VmValue]` slices.
///
/// # Arguments
/// * `xs` - Left slice.
/// * `ys` - Right slice.
/// * `heap` - VM heap.
///
/// # Returns
/// `-1`, `0`, or `1`.
fn compare_slices(xs: &[VmValue], ys: &[VmValue], heap: &[HeapCell]) -> i8 {
    for (x, y) in xs.iter().zip(ys.iter()) {
        let c = compare_values(x, y, heap);
        if c != 0 {
            return c;
        }
    }
    cmp_ord(xs.len().cmp(&ys.len()))
}

/// Converts [`std::cmp::Ordering`] into `-1`, `0`, or `1`.
///
/// # Arguments
/// * `ord` - [`std::cmp::Ordering`].
///
/// # Returns
/// Signed comparison byte.
const fn cmp_ord(ord: std::cmp::Ordering) -> i8 {
    match ord {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

/// Recursively tests whether `val` matches `pat`, collecting `(slot, VmValue)` bindings.
///
/// # Arguments
/// * `pat` - Compiled [`BcPattern`].
/// * `val` - Scrutinee [`VmValue`].
/// * `heap` - VM heap for record/array matching.
/// * `out` - Output binding list (rolled back automatically on failed sub-branches).
///
/// # Returns
/// `true` iff `pat` matches `val`.
fn match_pattern(
    pat: &BcPattern,
    val: &VmValue,
    heap: &[HeapCell],
    out: &mut Vec<(u16, VmValue)>,
) -> bool {
    match pat {
        BcPattern::Wildcard => true,
        BcPattern::Bind(slot) => {
            out.push((*slot, val.clone()));
            true
        }
        BcPattern::Alias(inner, slot) => {
            let mark = out.len();
            if match_pattern(inner, val, heap, out) {
                out.push((*slot, val.clone()));
                true
            } else {
                out.truncate(mark);
                false
            }
        }
        BcPattern::Const(c) => compare_values(val, &const_to_value(c), heap) == 0,
        BcPattern::Interval(lo, hi) => {
            compare_values(val, &const_to_value(lo), heap) >= 0
                && compare_values(val, &const_to_value(hi), heap) <= 0
        }
        BcPattern::Tuple(subs) => {
            let VmValue::Tuple(items) = val else {
                return false;
            };
            match_pattern_slice(subs, items, heap, out)
        }
        BcPattern::Variant { tag, payload } => {
            let VmValue::Variant {
                tag: vtag,
                payload: vpay,
            } = val
            else {
                return false;
            };
            tag == vtag
                && match (payload, vpay) {
                    (None, None) => true,
                    (Some(sp), Some(vp)) => match_pattern(sp, vp, heap, out),
                    (None, Some(_)) | (Some(_), None) => false,
                }
        }
        BcPattern::Record(rfields) => match_record_pattern(rfields, val, heap, out),
        BcPattern::Array(subs) => {
            let VmValue::Array(hid) = val else {
                return false;
            };
            let Some(HeapCell::Array(elems)) =
                heap.get(usize::try_from(hid.0).unwrap_or(usize::MAX))
            else {
                return false;
            };
            match_pattern_slice(subs, elems, heap, out)
        }
        BcPattern::Or(left, right) => {
            let mark = out.len();
            if match_pattern(left, val, heap, out) {
                true
            } else {
                out.truncate(mark);
                match_pattern(right, val, heap, out)
            }
        }
    }
}

/// Matches a slice of patterns element-wise against `items` with transactional rollback.
///
/// # Arguments
/// * `subs` - Sub-pattern slice.
/// * `items` - Value slice.
/// * `heap` - VM heap.
/// * `out` - Output bindings.
///
/// # Returns
/// `true` iff lengths match and every sub-pattern matches.
fn match_pattern_slice(
    subs: &[BcPattern],
    items: &[VmValue],
    heap: &[HeapCell],
    out: &mut Vec<(u16, VmValue)>,
) -> bool {
    if items.len() != subs.len() {
        return false;
    }
    let mark = out.len();
    for (sp, iv) in subs.iter().zip(items.iter()) {
        if !match_pattern(sp, iv, heap, out) {
            out.truncate(mark);
            return false;
        }
    }
    true
}

/// Matches record fields against `val` with transactional rollback.
///
/// # Arguments
/// * `rfields` - `(field_name, sub_pattern)` slice.
/// * `val` - Scrutinee [`VmValue`].
/// * `heap` - VM heap.
/// * `out` - Output bindings.
///
/// # Returns
/// `true` iff `val` is a record containing matching fields.
fn match_record_pattern(
    rfields: &[(String, BcPattern)],
    val: &VmValue,
    heap: &[HeapCell],
    out: &mut Vec<(u16, VmValue)>,
) -> bool {
    let VmValue::Record(hid) = val else {
        return false;
    };
    let Some(HeapCell::Record(rmap)) = heap.get(usize::try_from(hid.0).unwrap_or(usize::MAX))
    else {
        return false;
    };
    let mark = out.len();
    for (fname, fpat) in rfields {
        let Some(fval) = rmap.get(fname) else {
            out.truncate(mark);
            return false;
        };
        if !match_pattern(fpat, fval, heap, out) {
            out.truncate(mark);
            return false;
        }
    }
    true
}

/// Extracts a spine of proper OCaml list elements `(v1 :: v2 :: [])`.
///
/// # Arguments
/// * `first_pair` - Payload tuple `(head, tail)` of an outer `"::"` cell, or full list value.
///
/// # Returns
/// `Some(elements)` if terminated by `"[]"`, else `None`.
fn collect_list_elements(first_pair: &VmValue) -> Option<Vec<VmValue>> {
    let mut out = Vec::new();
    let mut cur = if matches!(first_pair, VmValue::Tuple(_)) {
        VmValue::Variant {
            tag: String::from("::"),
            payload: Some(Box::new(first_pair.clone())),
        }
    } else {
        first_pair.clone()
    };
    loop {
        let VmValue::Variant { tag, payload } = cur else {
            return None;
        };
        if tag == "[]" && payload.is_none() {
            return Some(out);
        }
        let p = payload?;
        if tag != "::" {
            return None;
        }
        let VmValue::Tuple(pair) = *p else {
            return None;
        };
        let head = pair.first()?.clone();
        let tail = pair.get(1)?.clone();
        out.push(head);
        cur = tail;
    }
}

/// Extracts an `i64` from an optional [`VmValue`].
///
/// # Arguments
/// * `v` - Optional [`VmValue`].
///
/// # Returns
/// Extracted `i64`.
///
/// # Errors
/// Returns [`olang_error::OlangError::BytecodeExecution`] if not `VmValue::Int`.
fn extract_int(v: Option<&VmValue>) -> OlangResult<i64> {
    match v {
        Some(VmValue::Int(n)) => Ok(*n),
        _ => Err(bc_err("olangrun", "expected int value")),
    }
}

/// Extracts an `f64` from an optional [`VmValue`].
///
/// # Arguments
/// * `v` - Optional [`VmValue`].
///
/// # Returns
/// Extracted `f64`.
///
/// # Errors
/// Returns [`olang_error::OlangError::BytecodeExecution`] if not `VmValue::Float`.
fn extract_float(v: Option<&VmValue>) -> OlangResult<f64> {
    match v {
        Some(VmValue::Float(f)) => Ok(*f),
        _ => Err(bc_err("olangrun", "expected float value")),
    }
}

/// Extracts a `u8` character from an optional [`VmValue`].
///
/// # Arguments
/// * `v` - Optional [`VmValue`].
///
/// # Returns
/// Extracted `u8`.
///
/// # Errors
/// Returns [`olang_error::OlangError::BytecodeExecution`] if not `VmValue::Char`.
fn extract_char(v: Option<&VmValue>) -> OlangResult<u8> {
    match v {
        Some(VmValue::Char(c)) => Ok(*c),
        _ => Err(bc_err("olangrun", "expected char value")),
    }
}

/// Extracts a `String` from an optional [`VmValue`].
///
/// # Arguments
/// * `v` - Optional [`VmValue`].
///
/// # Returns
/// Extracted `String`.
///
/// # Errors
/// Returns [`olang_error::OlangError::BytecodeExecution`] if not `VmValue::String`.
fn extract_str(v: Option<&VmValue>) -> OlangResult<String> {
    match v {
        Some(VmValue::String(s)) => Ok(s.clone()),
        _ => Err(bc_err("olangrun", "expected string value")),
    }
}

/// Parses an OCaml `Printf` format string into [`FmtSegment`]s.
///
/// # Arguments
/// * `fmt` - Format string text.
///
/// # Returns
/// Ordered [`FmtSegment`] vector.
fn parse_printf_format(fmt: &str) -> Vec<FmtSegment> {
    let mut out = Vec::new();
    let mut lit = String::new();
    let mut chars = fmt.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch != '%' {
            lit.push(ch);
            continue;
        }
        match chars.peek().copied() {
            Some('%') => {
                let _ = chars.next();
                lit.push('%');
            }
            Some('!') => {
                let _ = chars.next();
            }
            None => lit.push('%'),
            Some(_) => {
                if !lit.is_empty() {
                    out.push(FmtSegment::Literal(std::mem::take(&mut lit)));
                }
                let mut zero_pad = false;
                while let Some(&flag) = chars.peek()
                    && matches!(flag, '0' | '-' | '+' | ' ')
                {
                    if flag == '0' {
                        zero_pad = true;
                    }
                    let _ = chars.next();
                }
                let mut width: usize = 0;
                while let Some(&d) = chars.peek()
                    && d.is_ascii_digit()
                {
                    let _ = chars.next();
                    width = width.saturating_mul(10).saturating_add(
                        usize::try_from(u32::from(d).saturating_sub(48)).unwrap_or(0),
                    );
                }
                let precision = if chars.peek() == Some(&'.') {
                    let _ = chars.next();
                    let mut p: usize = 0;
                    while let Some(&d) = chars.peek()
                        && d.is_ascii_digit()
                    {
                        let _ = chars.next();
                        p = p.saturating_mul(10).saturating_add(
                            usize::try_from(u32::from(d).saturating_sub(48)).unwrap_or(0),
                        );
                    }
                    Some(p)
                } else {
                    None
                };
                if matches!(chars.peek(), Some('l' | 'L' | 'n')) {
                    let _ = chars.next();
                }
                let conv = chars.next().unwrap_or('s');
                out.push(FmtSegment::Spec {
                    conv,
                    width,
                    zero_pad,
                    precision,
                });
            }
        }
    }
    if !lit.is_empty() {
        out.push(FmtSegment::Literal(lit));
    }
    out
}

/// Formats one [`VmValue`] argument according to a `Printf` conversion specifier.
///
/// # Arguments
/// * `conv` - Conversion character.
/// * `width` - Minimum field width.
/// * `zero_pad` - Zero-pad flag.
/// * `precision` - Optional float precision.
/// * `val` - Supplied [`VmValue`].
///
/// # Returns
/// Rendered argument substring.
fn format_printf_arg(
    conv: char,
    width: usize,
    zero_pad: bool,
    precision: Option<usize>,
    val: &VmValue,
) -> String {
    let raw = match (conv, val) {
        ('d' | 'i' | 'u', VmValue::Int(n)) => n.to_string(),
        ('x', VmValue::Int(n)) => format!("{n:x}"),
        ('X', VmValue::Int(n)) => format!("{n:X}"),
        ('o', VmValue::Int(n)) => format!("{n:o}"),
        ('s', VmValue::String(s)) => s.clone(),
        ('S', VmValue::String(s)) => format!("\"{}\"", escape_ocaml_str(s)),
        ('c', VmValue::Char(c)) => char::from(*c).to_string(),
        ('C', VmValue::Char(c)) => format!("'{}'", escape_ocaml_char(*c)),
        ('B' | 'b', VmValue::Bool(b)) => b.to_string(),
        ('f' | 'F' | 'g', VmValue::Float(f)) => precision.map_or_else(
            || {
                if conv == 'F' {
                    format_ocaml_float(*f)
                } else {
                    format!("{f:.6}")
                }
            },
            |prec| format!("{f:.prec$}"),
        ),
        _ => String::from("?"),
    };
    if raw.len() >= width {
        return raw;
    }
    let pad_ch = if zero_pad { '0' } else { ' ' };
    let pad_n = width.saturating_sub(raw.len());
    let mut padded: String = std::iter::repeat_n(pad_ch, pad_n).collect();
    padded.push_str(&raw);
    padded
}

/// Formats an `f64` ensuring a trailing `.` on whole numbers matching OCaml (`3.` / `3.5`).
///
/// # Arguments
/// * `f` - Float value.
///
/// # Returns
/// OCaml-formatted float string.
fn format_ocaml_float(f: f64) -> String {
    if f.is_nan() {
        return String::from("nan");
    }
    if f.is_infinite() {
        return if f.is_sign_negative() {
            String::from("-infinity")
        } else {
            String::from("infinity")
        };
    }
    let s = f.to_string();
    if s.contains('.') { s } else { format!("{s}.") }
}

/// Escapes an 8-bit OCaml character literal body.
///
/// # Arguments
/// * `b` - Raw byte.
///
/// # Returns
/// Escaped character text.
fn escape_ocaml_char(b: u8) -> String {
    match b {
        b'\\' => String::from("\\\\"),
        b'\'' => String::from("\\'"),
        b'\n' => String::from("\\n"),
        b'\r' => String::from("\\r"),
        b'\t' => String::from("\\t"),
        0x20..=0x7E => char::from(b).to_string(),
        _ => format!("\\{b:03}"),
    }
}

/// Escapes an OCaml double-quoted string literal body.
///
/// # Arguments
/// * `s` - Raw string slice.
///
/// # Returns
/// Escaped string text.
fn escape_ocaml_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(ch),
        }
    }
    out
}

/// Returns the active [`BcFunction`] for `(unit_idx, func_id)` in `units`.
///
/// # Arguments
/// * `units` - Loaded [`BytecodeUnit`] slice.
/// * `unit_idx` - Unit index.
/// * `func_id` - Function index.
///
/// # Returns
/// `Some((&BytecodeUnit, &BcFunction))` if valid.
pub(crate) fn lookup_unit_fn(
    units: &[BytecodeUnit],
    unit_idx: usize,
    func_id: u32,
) -> Option<(&BytecodeUnit, &BcFunction)> {
    let u = units.get(unit_idx)?;
    let fi = usize::try_from(func_id).ok()?;
    let f = u.functions.get(fi)?;
    Some((u, f))
}

/// Builds an `"olangrun"` [`olang_error::OlangError::BytecodeExecution`] from a message slice.
///
/// # Arguments
/// * `reason` - Human-readable fault reason.
///
/// # Returns
/// [`olang_error::OlangError::BytecodeExecution`] value.
fn vm_err(reason: &str) -> olang_error::OlangError {
    bc_err("olangrun", reason)
}
