// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Deterministic portable bytecode VM (`olangrun`).
//!
//! Provides `Arc`-chunked persistent copy-on-write heap snapshots, automatic mark-and-sweep GC,
//! tail-call frame reuse (`Instr::TailCall` / `Instr::TailCallMethod`), 80-unit `Stdlib` +
//! `olang-rt` / `DynamicLibraryPort` C FFI dispatch, full OCaml 5.5 classes & objects, generative
//! extensible constructors, and both `Effect.Deep` and `Effect.Shallow` continuations.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use olang_error::OlangResult;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use olang_ports::fs::StdFs;
use olang_ports::{
    dynlib::{DynamicLibraryPort, DynlibHandle, DynlibSymbolVisibility},
    fs::FsPort,
};

use crate::{
    bytecode::{BytecodeUnit, bc_err},
    gc::{
        CowHeap, ExtCtorId, FIRST_GENERATIVE_EXT_CTOR_ID, GcCycleKind, GcStats,
        collect_frame_heap_refs, collect_handler_heap_refs, collect_value_heap_refs,
    },
    stdlib_bc::{cached_stdlib_ocma_units, register_all_80_stdlib_modules},
};

/// Integer, boxed-integer, floating-point, string/bytes, and IEEE/structural comparison execution.
mod exec_arith_and_cmp;
/// Stack, local, global, capture, record, variant, array, object, closure, and call dispatch.
mod exec_core;
/// Exception traps, deep and shallow algebraic effect handlers, continuations, `Lazy`, and `Atomic`.
mod exec_effects_and_exns;
/// Bytecode pattern matcher, value extractors, extensible variants, and native builtin wiring.
mod pattern_and_builtins;
/// `Printf` / `Format` runtime formatting engine, value pretty-printer, and heap/unit mounting helpers.
mod printf_and_format;

pub use pattern_and_builtins::{
    collect_list_elements, extract_char, extract_float, extract_int, extract_str, lookup_unit_fn,
    make_nullary_exn, make_unary_exn, vm_err,
};
pub use printf_and_format::{FmtSegment, PrintfDest, format_ocaml_float, parse_printf_format};

use pattern_and_builtins::register_native_builtins;

/// Default bounded sandbox instruction-step ceiling when explicit bounded fuel is requested (`5_000_000` steps).
pub const DEFAULT_VM_FUEL: u64 = 5_000_000;

/// Instruction-step fuel policy for [`Vm`] execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum VmStepFuel {
    /// Unbounded execution (default for [`Vm::new`] and `olangrun` when `--fuel` is omitted).
    #[default]
    Unbounded,
    /// Bounded sandbox ceiling returning a fuel-exhausted error once `step_count >= limit`.
    Bounded(u64),
}

/// Host C FFI callback signature registered via [`Vm::register_ffi_primitive`].
pub type VmFfiCallback = fn(&[VmValue]) -> OlangResult<VmValue>;

/// Virtualized OS command-line, environment, and working-directory configuration for [`Vm`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VmIoConfig {
    /// Command-line argument vector exposed as `Sys.argv` (`[|"olangrun"|]` by default).
    pub argv: Vec<String>,
    /// Environment variable table queried by `Sys.getenv` / `Sys.getenv_opt` / `Unix.putenv`.
    pub env_vars: BTreeMap<String, String>,
    /// Current working directory reported by `Sys.getcwd` / `Unix.getcwd`.
    pub cwd: PathBuf,
}

impl Default for VmIoConfig {
    fn default() -> Self {
        Self {
            argv: vec![String::from("olangrun")],
            env_vars: BTreeMap::new(),
            cwd: PathBuf::from("."),
        }
    }
}

/// Open buffered input file channel inside [`VmState::in_channels`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VmInChannel {
    /// Complete buffered channel bytes.
    pub data: Vec<u8>,
    /// Current read cursor byte offset.
    pub cursor: usize,
    /// Whether `In_channel.close` has been called.
    pub closed: bool,
}

/// Open buffered output file channel inside [`VmState::out_channels`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VmOutChannel {
    /// Target filesystem path written on `flush` / `close`.
    pub path: PathBuf,
    /// Accumulated output bytes.
    pub buffer: Vec<u8>,
    /// Whether `Out_channel.close` has been called.
    pub closed: bool,
}

/// Multi-dimensional `Bigarray` backing cell stored in [`HeapCell::Bigarray`].
#[derive(Clone, Debug, PartialEq)]
pub struct BigarrayCell {
    /// Dimension extents (`[]` for `Array0`, `[d1]` for `Array1`, `[d1, d2]` for `Array2`, etc.).
    pub dims: Vec<usize>,
    /// `true` for 1-based column-major `fortran_layout`, `false` for 0-based row-major `c_layout`.
    pub fortran_layout: bool,
    /// Flattened element storage.
    pub data: Vec<VmValue>,
}

/// Cloneable debug-printable wrapper around an injectable [`DynamicLibraryPort`].
#[derive(Clone)]
struct DynlibHolder(Arc<dyn DynamicLibraryPort>);

impl std::fmt::Debug for DynlibHolder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DynlibHolder(..)")
    }
}

/// Controls whether top-level `StoreGlobal` operations mirror bindings into `shared_globals`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplGlobalMirrorMode {
    /// Standard standalone bytecode execution (`StoreGlobal` updates only the active unit frame).
    Disabled,
    /// Incremental REPL phrase evaluation (`StoreGlobal` mirrors bindings into `shared_globals`).
    Enabled,
}

/// Arena index into [`VmState::heap`] identifying mutable records, arrays, bytes, lazy cells, and continuations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HeapId(pub u32);

/// First-class runtime OCaml 5.5 value inside the portable [`Vm`].
#[derive(Clone, Debug, PartialEq)]
pub enum VmValue {
    /// Unit value `()`.
    Unit,
    /// Boolean value (`false` or `true`).
    Bool(bool),
    /// 64-bit signed integer value (`int`).
    Int(i64),
    /// Boxed 32-bit two's-complement integer value (`int32`, literal suffix `l`).
    Int32(i32),
    /// Boxed 64-bit two's-complement integer value (`int64`, literal suffix `L`).
    Int64(i64),
    /// Boxed word-sized two's-complement integer value (`nativeint`, literal suffix `n`).
    Nativeint(i64),
    /// IEEE-754 64-bit floating-point value.
    Float(f64),
    /// 8-bit character value.
    Char(u8),
    /// Immutable string value.
    String(String),
    /// Product tuple `(v1, ..., vN)`.
    Tuple(Vec<Self>),
    /// Variant, list (`"[]"`, `"::"`), or polymorphic-variant (`` "`Tag" ``) value.
    Variant {
        /// Constructor or backtick tag name.
        tag: String,
        /// Optional payload value.
        payload: Option<Box<Self>>,
    },
    /// First-class generative extensible constructor descriptor (`exception E` / `type t += C`).
    ExtCtor {
        /// Constructor display name.
        tag: String,
        /// Unique generative [`ExtCtorId`] stamp.
        id: ExtCtorId,
    },
    /// Extensible variant / exception value carrying its generative [`ExtCtorId`] stamp.
    ExtVariant {
        /// Constructor display name.
        tag: String,
        /// Unique generative [`ExtCtorId`] stamp.
        id: ExtCtorId,
        /// Optional payload value.
        payload: Option<Box<Self>>,
    },
    /// Heap-allocated mutable record (including `'a ref` `{ contents = v }`).
    Record(HeapId),
    /// Heap-allocated mutable array (or `Bigarray`).
    Array(HeapId),
    /// Heap-allocated mutable byte buffer (`bytes`).
    Bytes(HeapId),
    /// Heap-allocated memoizing `Lazy.t` cell.
    Lazy(HeapId),
    /// First-class OCaml object value (`object ... end` / `new c`).
    Object {
        /// Static/nominal class identifier.
        class_id: u32,
        /// Unique monotonic runtime object ID (`Oo.id`).
        oid: u64,
        /// Heap-allocated mutable instance variable map ([`HeapCell::Record`]).
        fields: HeapId,
        /// Method dispatch table mapping method names to `(self, args...)` closures.
        methods: BTreeMap<String, Self>,
    },
    /// Heap-allocated one-shot deep delimited continuation (`Effect.Deep.continuation`).
    Continuation(HeapId),
    /// Heap-allocated one-shot shallow delimited continuation (`Effect.Shallow.continuation`).
    ShallowCont(HeapId),
    /// Compiled bytecode closure with lexical upvalues and curried partial arguments.
    Closure {
        /// Index of defining [`BytecodeUnit`] in `Vm::units`.
        unit_idx: usize,
        /// Index of [`crate::bytecode::BcFunction`] in `unit.functions`.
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

impl VmValue {
    /// Borrows the inner module map when `self` is [`Self::Module`].
    ///
    /// # Returns
    /// `Some(&BTreeMap<String, VmValue>)` on [`Self::Module`], else `None`.
    const fn as_module(&self) -> Option<&BTreeMap<String, Self>> {
        match self {
            Self::Module(m) => Some(m),
            Self::Unit
            | Self::Bool(_)
            | Self::Int(_)
            | Self::Int32(_)
            | Self::Int64(_)
            | Self::Nativeint(_)
            | Self::Float(_)
            | Self::Char(_)
            | Self::String(_)
            | Self::Tuple(_)
            | Self::Variant { .. }
            | Self::ExtCtor { .. }
            | Self::ExtVariant { .. }
            | Self::Record(_)
            | Self::Array(_)
            | Self::Bytes(_)
            | Self::Lazy(_)
            | Self::Object { .. }
            | Self::Continuation(_)
            | Self::ShallowCont(_)
            | Self::Closure { .. }
            | Self::Builtin { .. }
            | Self::PrintfAccum { .. } => None,
        }
    }

    /// Mutably borrows the inner module map when `self` is [`Self::Module`].
    ///
    /// # Returns
    /// `Some(&mut BTreeMap<String, VmValue>)` on [`Self::Module`], else `None`.
    const fn as_module_mut(&mut self) -> Option<&mut BTreeMap<String, Self>> {
        match self {
            Self::Module(m) => Some(m),
            Self::Unit
            | Self::Bool(_)
            | Self::Int(_)
            | Self::Int32(_)
            | Self::Int64(_)
            | Self::Nativeint(_)
            | Self::Float(_)
            | Self::Char(_)
            | Self::String(_)
            | Self::Tuple(_)
            | Self::Variant { .. }
            | Self::ExtCtor { .. }
            | Self::ExtVariant { .. }
            | Self::Record(_)
            | Self::Array(_)
            | Self::Bytes(_)
            | Self::Lazy(_)
            | Self::Object { .. }
            | Self::Continuation(_)
            | Self::ShallowCont(_)
            | Self::Closure { .. }
            | Self::Builtin { .. }
            | Self::PrintfAccum { .. } => None,
        }
    }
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

/// Lifecycle state of an `Effect.Shallow.continuation` stored in [`HeapCell::ShallowContinuation`].
#[derive(Clone, Debug, PartialEq)]
pub enum ShallowFiberState {
    /// Fresh unstarted fiber created by `Effect.Shallow.fiber f`.
    Unstarted(VmValue),
    /// Suspended shallow fiber captured after performing one algebraic effect.
    Suspended(CapturedContinuation),
    /// Already resumed or discontinued one-shot shallow fiber.
    Consumed,
}

/// Mutable heap cell stored in [`VmState::heap`] (`Arc`-chunked persistent [`CowHeap`]).
#[derive(Clone, Debug, PartialEq)]
pub enum HeapCell {
    /// Record field map (also backing `'a ref` via `"contents"` and object instance fields).
    Record(BTreeMap<String, VmValue>),
    /// Mutable `'a array` vector.
    Array(Vec<VmValue>),
    /// Mutable `bytes` buffer.
    Bytes(Vec<u8>),
    /// Memoizing `Lazy.t` cell.
    Lazy(LazyState),
    /// Delimited one-shot deep effect continuation.
    Continuation(CapturedContinuation),
    /// Delimited one-shot shallow effect continuation (`Effect.Shallow.continuation`).
    ShallowContinuation(ShallowFiberState),
    /// Multi-dimensional `Bigarray` storage cell.
    Bigarray(BigarrayCell),
    /// Weak pointer array (`Weak.t`) whose unreachable elements are cleared by mark-and-sweep GC.
    WeakArray(Vec<Option<VmValue>>),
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
    /// Completes a deep delimited effect-handler body by popping its handler and invoking `retc`.
    CompleteEffectBody,
    /// Completes a shallow delimited effect-handler body by popping its handler and invoking `retc`.
    CompleteShallowBody,
    /// Inspects `effc`'s `Some v | None` return value for `Effect.Deep`, forwarding unhandled effects outward on `None`.
    UnwrapEffectResult {
        /// Performed algebraic effect value.
        eff_val: VmValue,
        /// Captured continuation [`HeapId`].
        cont_id: HeapId,
        /// Whether `Some(fn)` must still be applied to `cont_id`.
        style: EffcStyle,
    },
    /// Inspects `effc`'s `Some fn | None` return value for `Effect.Shallow`.
    UnwrapShallowEffectResult {
        /// Performed algebraic effect value.
        eff_val: VmValue,
        /// Captured shallow continuation [`HeapId`].
        cont_id: HeapId,
        /// Consumed shallow `(retc, exnc, effc)` clauses retained in case `effc` returns `None`.
        shallow_clauses: (VmValue, VmValue, VmValue),
    },
    /// Sequentially invokes remaining class/object `initializer` closures before returning `self_obj`.
    RunObjectInitializers {
        /// Constructed object value.
        self_obj: VmValue,
        /// Remaining `fun self -> unit` initializer closures.
        remaining_inits: Vec<VmValue>,
    },
    /// Applies a returned higher-order function to remaining over-applied call arguments.
    ApplyRemaining(Vec<VmValue>),
}

/// Single activation frame on [`VmState::frames`].
#[derive(Clone, Debug, PartialEq)]
pub struct CallFrame {
    /// Defining unit index in `Vm::units`.
    pub unit_idx: usize,
    /// Target [`crate::bytecode::BcFunction`] index.
    pub func_id: u32,
    /// Zero-based instruction counter within `func.code`.
    pub pc: usize,
    /// Base operand-stack index owned by this frame.
    pub stack_base: usize,
    /// Indexed local variable slots.
    pub locals: Vec<VmValue>,
    /// Captured lexical upvalues of the invoked closure.
    pub captures: Vec<VmValue>,
    /// LIFO hooks processed when this frame executes [`crate::bytecode::Instr::Return`].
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
    /// Single-step shallow algebraic effect handler (`Effect.Shallow.continue_with` / `discontinue_with`).
    ShallowEffect {
        /// Index in `frames` of the shallow fiber root frame.
        frame_depth: usize,
        /// Base `stack.len()` prior to resuming the shallow fiber.
        stack_depth: usize,
        /// Normal value return continuation closure (`'a -> 'b`).
        retc: VmValue,
        /// Uncaught exception continuation closure (`exn -> 'b`).
        exnc: VmValue,
        /// Shallow effect handler closure (`'eff -> (shallow_cont -> 'b) option`).
        effc: VmValue,
    },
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

/// Complete self-contained snapshot of VM execution state (cloned in `O(chunks)` via [`CowHeap`] for time-travel replay).
#[derive(Clone, Debug, PartialEq)]
pub struct VmState {
    /// Active call stack.
    pub frames: Vec<CallFrame>,
    /// Operand value stack.
    pub stack: Vec<VmValue>,
    /// Installed exception traps and deep/shallow effect handlers.
    pub handlers: Vec<HandlerEntry>,
    /// `Arc`-chunked persistent copy-on-write heap with mark-and-sweep GC and free-list recycling.
    pub heap: CowHeap,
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
    /// Monotonic generative extensible-constructor counter (`exception` / `type +=`).
    pub next_ext_ctor_id: u64,
    /// Monotonic object identity counter (`Oo.id`).
    pub next_oo_id: u64,
    /// Buffered virtual `stdin` stream consumed by `read_line` / `In_channel.input_line stdin`.
    pub stdin_buffer: String,
    /// Current read cursor into `stdin_buffer`.
    pub stdin_cursor: usize,
    /// Open input file channels (`fd >= 3`).
    pub in_channels: BTreeMap<u32, VmInChannel>,
    /// Open output file channels (`fd >= 3`).
    pub out_channels: BTreeMap<u32, VmOutChannel>,
    /// Next file descriptor assigned to opened file channels (`starts at 3`).
    pub next_channel_fd: u32,
    /// Accumulated `Format.str_formatter` buffer.
    pub str_formatter_buf: String,
    /// Currently executing top-level unit index awaiting publication into `shared_globals` upon `__init` completion.
    pub active_root_unit: Option<usize>,
    /// Reversed queue of remaining linked `unit_idx` initializers scheduled after `active_root_unit` completes.
    pub pending_unit_queue: Vec<usize>,
}

/// Portable register/stack OCaml 5.5 bytecode virtual machine.
#[derive(Clone, Debug)]
pub struct Vm {
    /// Loaded [`BytecodeUnit`] table (`units[0..80]` are the precompiled 80-unit `stdlib.ocma` units).
    units: Vec<BytecodeUnit>,
    /// Current checkpointable [`VmState`].
    pub(crate) state: VmState,
    /// Instruction-step fuel policy (`VmStepFuel::Unbounded` by default).
    step_fuel: VmStepFuel,
    /// Function names currently traced by `#trace <fn>`.
    traced_functions: BTreeSet<String>,
    /// Whether `StoreGlobal` also mirrors bindings into `shared_globals` (enabled in REPL mode).
    mirror_globals_to_shared: bool,
    /// Command-line `Sys.argv`, environment variables, and working directory.
    pub(crate) io_config: VmIoConfig,
    /// Optional injected hexagonal [`FsPort`] (`StdFs` used when `None`).
    fs_port: Option<Arc<dyn FsPort>>,
    /// Recorded file writes/deletes performed during a scoped `eval_unit*_with_fs` run (`Some(bytes)` = write, `None` = delete).
    scoped_fs_journal: Option<BTreeMap<PathBuf, Option<Vec<u8>>>>,
    /// Registered host C FFI primitives (`symbol -> (arity, callback)`).
    pub(crate) ffi_callbacks: BTreeMap<String, (u16, VmFfiCallback)>,
    /// Optional injected dynamic-library loader port (`-dllib`).
    dynlib_port: Option<DynlibHolder>,
    /// Open shared-library handles loaded via [`Self::load_dllib`].
    loaded_dllibs: Vec<DynlibHandle>,
    /// Transient [`HeapId`] roots pinned across nested `Domain.spawn` or builtin `Gc.*` executions.
    pub(crate) transient_gc_roots: Vec<HeapId>,
}

/// Builds and caches a fully initialized prototype [`Vm`] loaded with all 80 `stdlib.ocma` units.
///
/// Subsequent [`Vm::new`] calls clone this `Arc`-chunked prototype in `< 0.2 ms`.
///
/// # Returns
/// Shared reference to the process-cached prototype [`Vm`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] only if internal `Stdlib` bootstrap fails.
fn cached_bootstrap_vm() -> OlangResult<&'static Vm> {
    /// Process-wide cache of the 80-unit bootstrapped [`Vm`].
    static BOOTSTRAP_VM: OnceLock<Vm> = OnceLock::new();
    if let Some(vm) = BOOTSTRAP_VM.get() {
        return Ok(vm);
    }
    let mut shared_globals = BTreeMap::new();
    register_native_builtins(&mut shared_globals);
    register_all_80_stdlib_modules(&mut shared_globals);
    let mut vm = Vm {
        units: Vec::new(),
        state: VmState {
            frames: Vec::new(),
            stack: Vec::new(),
            handlers: Vec::new(),
            heap: CowHeap::new(),
            unit_globals: Vec::new(),
            shared_globals,
            stdout: String::new(),
            stderr: String::new(),
            trace_log: String::new(),
            step_count: 0,
            status: VmStatus::Halted(VmValue::Unit),
            next_ext_ctor_id: FIRST_GENERATIVE_EXT_CTOR_ID,
            next_oo_id: 1,
            stdin_buffer: String::new(),
            stdin_cursor: 0,
            in_channels: BTreeMap::new(),
            out_channels: BTreeMap::new(),
            next_channel_fd: 3,
            str_formatter_buf: String::new(),
            active_root_unit: None,
            pending_unit_queue: Vec::new(),
        },
        step_fuel: VmStepFuel::Unbounded,
        traced_functions: BTreeSet::new(),
        mirror_globals_to_shared: false,
        io_config: VmIoConfig::default(),
        fs_port: None,
        scoped_fs_journal: None,
        ffi_callbacks: BTreeMap::new(),
        dynlib_port: None,
        loaded_dllibs: Vec::new(),
        transient_gc_roots: Vec::new(),
    };
    let stdlib_units = cached_stdlib_ocma_units()?.to_vec();
    let _ = vm.eval_units(stdlib_units)?;
    vm.sync_sys_argv_array();
    vm.state.step_count = 0;
    vm.state.status = VmStatus::Halted(VmValue::Unit);
    Ok(BOOTSTRAP_VM.get_or_init(|| vm))
}

impl Vm {
    /// Creates and initializes a fresh [`Vm`] preloaded with all 80 `stdlib.ocma` units and unbounded default fuel.
    ///
    /// # Returns
    /// Ready-to-run [`Vm`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if bootstrapping the 80-unit `Stdlib` fails.
    pub fn new() -> OlangResult<Self> {
        Ok(cached_bootstrap_vm()?.clone())
    }

    /// Configures a bounded maximum instruction step budget (`VmStepFuel::Bounded(fuel)`).
    ///
    /// # Arguments
    /// * `fuel` - Maximum steps before returning a fuel-exhausted error.
    pub const fn set_fuel_limit(&mut self, fuel: u64) {
        self.step_fuel = VmStepFuel::Bounded(fuel);
    }

    /// Configures the [`VmStepFuel`] execution policy (`Unbounded` vs `Bounded(n)`).
    ///
    /// # Arguments
    /// * `fuel` - Desired [`VmStepFuel`] policy.
    pub const fn set_step_fuel(&mut self, fuel: VmStepFuel) {
        self.step_fuel = fuel;
    }

    /// Queries the active [`VmStepFuel`] execution policy.
    ///
    /// # Returns
    /// Current [`VmStepFuel`].
    #[must_use]
    pub const fn step_fuel(&self) -> VmStepFuel {
        self.step_fuel
    }

    /// Configures `Sys.argv`, environment variables, and working directory (`Sys.getcwd`).
    ///
    /// # Arguments
    /// * `config` - [`VmIoConfig`] applied to `Sys` / `Unix` queries.
    pub fn set_io_config(&mut self, config: VmIoConfig) {
        self.io_config = config;
        self.sync_sys_argv_array();
    }

    /// Updates `Sys.argv` (`string array`) in `shared_globals["Sys"]`.
    ///
    /// # Arguments
    /// * `argv` - Command-line arguments (`argv[0]` = executable/artifact path).
    pub fn set_argv(&mut self, argv: Vec<String>) {
        self.io_config.argv = if argv.is_empty() {
            vec![String::from("olangrun")]
        } else {
            argv
        };
        self.sync_sys_argv_array();
    }

    /// Supplies buffered `stdin` text consumed by `read_line` and `In_channel.input_line In_channel.stdin`.
    ///
    /// # Arguments
    /// * `stdin_data` - Input text buffer.
    pub fn set_stdin_buffer(&mut self, stdin_data: impl Into<String>) {
        self.state.stdin_buffer = stdin_data.into();
        self.state.stdin_cursor = 0;
    }

    /// Injects a hexagonal [`FsPort`] backing `In_channel`, `Out_channel`, `Sys`, `Unix`, and `Dynlink`.
    ///
    /// # Arguments
    /// * `fs` - Shared [`FsPort`] implementation.
    pub fn set_fs_port(&mut self, fs: Arc<dyn FsPort>) {
        self.fs_port = Some(fs);
    }

    /// Injects a hexagonal [`DynamicLibraryPort`] backing `-dllib` C symbol resolution.
    ///
    /// # Arguments
    /// * `dynlib` - Shared [`DynamicLibraryPort`] implementation.
    pub fn set_dynlib_port(&mut self, dynlib: Arc<dyn DynamicLibraryPort>) {
        self.dynlib_port = Some(DynlibHolder(dynlib));
    }

    /// Registers a host Rust callback implementing a C `external` primitive `c_symbol`.
    ///
    /// # Arguments
    /// * `c_symbol` - C symbol name from `external f : ... = "c_symbol"`.
    /// * `arity` - Expected curried argument count.
    /// * `callback` - Host [`VmFfiCallback`] function pointer.
    pub fn register_ffi_primitive(
        &mut self,
        c_symbol: impl Into<String>,
        arity: u16,
        callback: VmFfiCallback,
    ) {
        self.ffi_callbacks
            .insert(c_symbol.into(), (arity.max(1), callback));
    }

    /// Opens a `-dllib` shared library via the configured [`DynamicLibraryPort`] for external C symbol lookup.
    ///
    /// # Arguments
    /// * `lib_path` - Path or library name passed to [`DynamicLibraryPort::open_library`].
    ///
    /// # Returns
    /// Opened [`DynlibHandle`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if no [`DynamicLibraryPort`] is configured or opening fails.
    pub fn load_dllib(&mut self, lib_path: &Path) -> OlangResult<DynlibHandle> {
        let Some(holder) = &self.dynlib_port else {
            return Err(bc_err(
                "olangrun",
                format!(
                    "cannot load dllib '{}': no DynamicLibraryPort configured",
                    lib_path.display()
                ),
            ));
        };
        let handle = holder
            .0
            .open_library(lib_path, DynlibSymbolVisibility::GlobalPublic)?;
        self.loaded_dllibs.push(handle);
        Ok(handle)
    }

    /// Queries cumulative mark-and-sweep garbage collector statistics.
    ///
    /// # Returns
    /// Shared reference to [`GcStats`].
    #[must_use]
    pub const fn gc_stats(&self) -> &GcStats {
        self.state.heap.stats()
    }

    /// Runs an immediate mark-and-sweep GC cycle from all live VM roots (`frames`, `stack`, `handlers`, `globals`).
    ///
    /// # Arguments
    /// * `kind` - [`GcCycleKind`] (`Minor`, `Major`, `FullMajor`, `Compact`, or `Automatic`).
    pub fn collect_garbage(&mut self, kind: GcCycleKind) {
        let mut roots = self.transient_gc_roots.clone();
        for f in &self.state.frames {
            collect_frame_heap_refs(f, &mut roots);
        }
        for v in &self.state.stack {
            collect_value_heap_refs(v, &mut roots);
        }
        for h in &self.state.handlers {
            collect_handler_heap_refs(h, &mut roots);
        }
        for ug in &self.state.unit_globals {
            for v in ug.values() {
                collect_value_heap_refs(v, &mut roots);
            }
        }
        for v in self.state.shared_globals.values() {
            collect_value_heap_refs(v, &mut roots);
        }
        match &self.state.status {
            VmStatus::Running => {}
            VmStatus::Halted(v) | VmStatus::UncaughtException(v) => {
                collect_value_heap_refs(v, &mut roots);
            }
        }
        self.state.heap.collect_mark_and_sweep(&roots, kind);
    }

    /// Synchronizes `Sys.argv` (`VmValue::Array`) inside `shared_globals["Sys"]` with `self.io_config.argv`.
    fn sync_sys_argv_array(&mut self) {
        let elems: Vec<VmValue> = self
            .io_config
            .argv
            .iter()
            .map(|a| VmValue::String(a.clone()))
            .collect();
        let arr_hid = self.alloc_heap(HeapCell::Array(elems));
        let _ = self
            .state
            .shared_globals
            .get_mut("Sys")
            .and_then(VmValue::as_module_mut)
            .map(|sys_m| sys_m.insert(String::from("argv"), VmValue::Array(arr_hid)));
    }

    /// Allocates a fresh monotonic runtime object identifier (`Oo.id`).
    ///
    /// # Returns
    /// Unique `u64` object identifier.
    pub(crate) const fn fresh_object_id(&mut self) -> u64 {
        let id = self.state.next_oo_id;
        self.state.next_oo_id = self.state.next_oo_id.saturating_add(1);
        id
    }

    /// Allocates a fresh monotonic generative extensible-constructor ID (`ExtCtorId`).
    ///
    /// # Returns
    /// Unique [`ExtCtorId`].
    const fn fresh_ext_ctor_id(&mut self) -> ExtCtorId {
        let id = self.state.next_ext_ctor_id;
        self.state.next_ext_ctor_id = self.state.next_ext_ctor_id.saturating_add(1);
        ExtCtorId(id)
    }

    /// Reads raw bytes from `path` via the configured [`FsPort`] (defaulting to [`StdFs`]).
    ///
    /// # Arguments
    /// * `path` - Target file path.
    ///
    /// # Returns
    /// `Ok(bytes)` on success.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if reading `path` from the active [`FsPort`] fails.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    pub(crate) fn read_fs_bytes(&self, path: &Path) -> OlangResult<Vec<u8>> {
        self.fs_port
            .as_ref()
            .map_or_else(|| StdFs.read_bytes(path), |port| port.read_bytes(path))
    }

    /// Writes `bytes` to `path` via the configured [`FsPort`] (defaulting to [`StdFs`]).
    ///
    /// # Arguments
    /// * `path` - Target file path.
    /// * `bytes` - Byte slice to write.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if writing `bytes` to `path` fails.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    pub(crate) fn write_fs_bytes(&mut self, path: &Path, bytes: &[u8]) -> OlangResult<()> {
        let res = self.fs_port.as_ref().map_or_else(
            || StdFs.write_bytes(path, bytes),
            |port| port.write_bytes(path, bytes),
        );
        if res.is_ok()
            && let Some(journal) = &mut self.scoped_fs_journal
        {
            journal.insert(path.to_path_buf(), Some(bytes.to_vec()));
        }
        res
    }

    /// Checks whether `path` exists via the configured [`FsPort`] (defaulting to [`StdFs`]).
    ///
    /// # Arguments
    /// * `path` - Candidate path.
    ///
    /// # Returns
    /// `true` if `path` exists.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    pub(crate) fn check_fs_exists(&self, path: &Path) -> bool {
        self.fs_port
            .as_ref()
            .map_or_else(|| StdFs.exists(path), |p| p.exists(path))
    }

    /// Checks whether `path` exists as a directory rather than a regular file.
    ///
    /// # Arguments
    /// * `path` - Candidate directory path.
    ///
    /// # Returns
    /// `true` if `path` exists and is a directory.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    pub(crate) fn check_fs_is_dir(&self, path: &Path) -> bool {
        self.fs_port.as_ref().map_or_else(
            || path.is_dir(),
            |port| port.exists(path) && port.read_bytes(path).is_err(),
        )
    }

    /// Removes a regular file at `path` via the configured [`FsPort`] (defaulting to [`StdFs`]).
    ///
    /// # Arguments
    /// * `path` - File path to remove.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if removing `path` from the active [`FsPort`] fails.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    pub(crate) fn remove_fs_file(&mut self, path: &Path) -> OlangResult<()> {
        let res = self
            .fs_port
            .as_ref()
            .map_or_else(|| StdFs.remove_file(path), |port| port.remove_file(path));
        if res.is_ok()
            && let Some(journal) = &mut self.scoped_fs_journal
        {
            journal.insert(path.to_path_buf(), None);
        }
        res
    }

    /// Enables or disables mirroring top-level `StoreGlobal` bindings into `shared_globals` (used by REPL).
    ///
    /// # Arguments
    /// * `mode` - [`ReplGlobalMirrorMode`] controlling incremental REPL global mirroring.
    pub const fn set_repl_global_mirror(&mut self, mode: ReplGlobalMirrorMode) {
        self.mirror_globals_to_shared = matches!(mode, ReplGlobalMirrorMode::Enabled);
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
        self.units.truncate(snap.unit_globals.len());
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

    /// Takes and clears the accumulated `Format.str_formatter` buffer.
    ///
    /// # Returns
    /// Drained `Format.str_formatter` text.
    pub fn take_str_formatter(&mut self) -> String {
        std::mem::take(&mut self.state.str_formatter_buf)
    }

    /// Invokes a runtime callable (`Closure`, `Builtin`, or `PrintfAccum`) on `args` and runs to completion.
    ///
    /// # Arguments
    /// * `func` - Runtime callable [`VmValue`].
    /// * `args` - Ordered argument values.
    ///
    /// # Returns
    /// Final return [`VmValue`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on type error, uncaught exception, or fuel exhaustion.
    pub fn invoke_callable_value(
        &mut self,
        func: VmValue,
        args: Vec<VmValue>,
    ) -> OlangResult<VmValue> {
        self.state.frames.clear();
        self.state.stack.clear();
        self.state.handlers.clear();
        self.state.active_root_unit = None;
        self.state.pending_unit_queue.clear();
        self.state.status = VmStatus::Running;
        self.apply_callable_with_hooks(func, args, Vec::new())?;
        self.run_until_halt()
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
    /// Returns [`olang_error::OlangError::BytecodeExecution`] if bounded step fuel is exhausted or bytecode is invalid.
    pub fn step_once(&mut self) -> OlangResult<VmStatus> {
        if self.state.status != VmStatus::Running {
            return Ok(self.state.status.clone());
        }
        if let VmStepFuel::Bounded(limit) = self.step_fuel
            && self.state.step_count >= limit
        {
            return Err(bc_err(
                "olangrun",
                format!("VM step fuel exhausted ({limit} steps)"),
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
        if self.state.heap.should_collect() {
            self.collect_garbage(GcCycleKind::Automatic);
        }
        Ok(self.state.status.clone())
    }
}
