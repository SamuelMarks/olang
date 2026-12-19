// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Deterministic portable bytecode VM (`olangrun`).
//!
//! Provides `Arc`-chunked persistent copy-on-write heap snapshots, automatic mark-and-sweep GC,
//! tail-call frame reuse (`Instr::TailCall` / `Instr::TailCallMethod`), 80-unit `Stdlib` +
//! `olang-rt` / `DynamicLibraryPort` C FFI dispatch, full OCaml 5.5 classes & objects, generative
//! extensible constructors, and both `Effect.Deep` and `Effect.Shallow` continuations.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use olang_error::OlangResult;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use olang_ports::fs::StdFs;
use olang_ports::{
    dynlib::{DynamicLibraryPort, DynlibHandle, DynlibSymbolVisibility},
    fs::{FsPort, InMemoryFs},
};
use olang_rt::compare::{FloatNanPolicy, StructuralOrdering};

use crate::{
    bytecode::{BcConst, BcFunction, BcPattern, BinaryOp, BytecodeUnit, Instr, UnaryOp, bc_err},
    gc::{
        CowHeap, ExtCtorId, FIRST_GENERATIVE_EXT_CTOR_ID, FunctionalCompareError, GcCycleKind,
        GcStats, canonical_builtin_ext_id, collect_frame_heap_refs, collect_handler_heap_refs,
        collect_value_heap_refs, lossless_i64_to_f64, phys_equal_values, structural_compare,
        truncate_f64_to_i64,
    },
    stdlib_bc::{
        cached_stdlib_ocma_units, register_all_80_stdlib_modules, resolve_standard_c_primitive,
    },
};

/// Runtime execution of OCaml 5.5 standard and companion library builtins.
#[path = "stdlib_builtins.rs"]
mod stdlib_builtins;
use stdlib_builtins::try_invoke_extra_seq_builtin;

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

/// Runtime `Printf` / `Format` destination mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrintfDest {
    /// Return formatted `string` (`Printf.sprintf` / `Format.sprintf`).
    ReturnString,
    /// Append to VM `stdout` and return `()` (`Printf.printf` / `Format.printf`).
    WriteStdout,
    /// Append to VM `stderr` and return `()` (`Printf.eprintf` / `Format.eprintf`).
    WriteStderr,
    /// Append to open output channel descriptor `fd` and return `()` (`Printf.fprintf`).
    WriteOutChannel(u32),
    /// Append to heap `Buffer.t` (`Bytes`) cell and return `()` (`Printf.bprintf` / `Format.fprintf`).
    WriteBuffer(HeapId),
    /// Append to `Format.str_formatter` buffer and return `()`.
    WriteStrFormatter,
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

/// Extracted deep or shallow effect-handler metadata from a [`HandlerEntry`].
enum EffectHandlerKind {
    /// Deep delimited effect handler (`Effect.Deep` / `match ... with effect`).
    Deep {
        /// Frame index of the delimited body thunk.
        frame_depth: usize,
        /// Base operand stack depth.
        stack_depth: usize,
        /// Effect handler closure.
        effc: VmValue,
        /// `effc` calling convention.
        style: EffcStyle,
    },
    /// Shallow single-step effect handler (`Effect.Shallow`).
    Shallow {
        /// Frame index of the shallow fiber root.
        frame_depth: usize,
        /// Base operand stack depth.
        stack_depth: usize,
        /// Consumed `(retc, exnc, effc)` handler triple.
        clauses: (VmValue, VmValue, VmValue),
    },
}

impl HandlerEntry {
    /// Extracts [`EffectHandlerKind`] when `self` is a deep or shallow algebraic effect handler.
    ///
    /// # Returns
    /// `Some(EffectHandlerKind)` for [`Self::Effect`] or [`Self::ShallowEffect`], `None` for [`Self::Exception`].
    fn as_effect_handler(&self) -> Option<EffectHandlerKind> {
        match self {
            Self::Effect {
                frame_depth,
                stack_depth,
                effc,
                style,
                ..
            } => Some(EffectHandlerKind::Deep {
                frame_depth: *frame_depth,
                stack_depth: *stack_depth,
                effc: effc.clone(),
                style: *style,
            }),
            Self::ShallowEffect {
                frame_depth,
                stack_depth,
                retc,
                exnc,
                effc,
            } => Some(EffectHandlerKind::Shallow {
                frame_depth: *frame_depth,
                stack_depth: *stack_depth,
                clauses: (retc.clone(), exnc.clone(), effc.clone()),
            }),
            Self::Exception { .. } => None,
        }
    }

    /// Extracts `retc` when `self` matches the requested deep (`want_shallow == false`) or shallow (`true`) handler kind.
    ///
    /// # Arguments
    /// * `want_shallow` - `true` to match [`Self::ShallowEffect`], `false` to match [`Self::Effect`].
    ///
    /// # Returns
    /// `Some(retc)` on match, `None` otherwise.
    fn effect_retc(&self, want_shallow: bool) -> Option<VmValue> {
        match self {
            Self::Effect { retc, .. } if !want_shallow => Some(retc.clone()),
            Self::ShallowEffect { retc, .. } if want_shallow => Some(retc.clone()),
            Self::Exception { .. } | Self::Effect { .. } | Self::ShallowEffect { .. } => None,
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

    /// Evaluates IEEE-754 structural equality (`=`) between `a` and `b`, raising on functional values.
    ///
    /// # Arguments
    /// * `a` - Left [`VmValue`].
    /// * `b` - Right [`VmValue`].
    ///
    /// # Returns
    /// `Ok(true)` if structurally equal (with `NaN = NaN -> false`), `Ok(false)` if unequal.
    ///
    /// # Errors
    /// Raises `Invalid_argument "compare: functional value"` (or returns error if uncaught) on closures.
    pub(crate) fn values_ieee_equal(&self, a: &VmValue, b: &VmValue) -> OlangResult<bool> {
        structural_compare(a, b, &self.state.heap, FloatNanPolicy::Ieee754).map_or_else(
            |FunctionalCompareError| {
                Err(bc_err(
                    "olangrun",
                    "Invalid_argument(\"compare: functional value\")",
                ))
            },
            |ord| Ok(ord == StructuralOrdering::Equal),
        )
    }

    /// Reads raw bytes from `path` via the configured [`FsPort`] (defaulting to [`StdFs`]).
    ///
    /// # Arguments
    /// * `path` - Target file path.
    ///
    /// # Returns
    /// `Ok(bytes)` or `Err(reason)`.
    ///
    /// # Errors
    /// Returns `Err(String)` if reading `path` from the active [`FsPort`] fails.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    pub(crate) fn read_fs_bytes(&self, path: &Path) -> Result<Vec<u8>, String> {
        self.fs_port.as_ref().map_or_else(
            || StdFs.read_bytes(path).map_err(|e| e.to_string()),
            |port| port.read_bytes(path).map_err(|e| e.to_string()),
        )
    }

    /// Writes `bytes` to `path` via the configured [`FsPort`] (defaulting to [`StdFs`]).
    ///
    /// # Arguments
    /// * `path` - Target file path.
    /// * `bytes` - Byte slice to write.
    ///
    /// # Returns
    /// `Ok(())` or `Err(reason)`.
    ///
    /// # Errors
    /// Returns `Err(String)` if writing `bytes` to `path` fails.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    pub(crate) fn write_fs_bytes(&mut self, path: &Path, bytes: &[u8]) -> Result<(), String> {
        let res = self.fs_port.as_ref().map_or_else(
            || StdFs.write_bytes(path, bytes).map_err(|e| e.to_string()),
            |port| port.write_bytes(path, bytes).map_err(|e| e.to_string()),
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
    /// # Returns
    /// `Ok(())` or `Err(reason)`.
    ///
    /// # Errors
    /// Returns `Err(String)` if removing `path` from the active [`FsPort`] fails.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    pub(crate) fn remove_fs_file(&mut self, path: &Path) -> Result<(), String> {
        let res = self.fs_port.as_ref().map_or_else(
            || StdFs.remove_file(path).map_err(|e| e.to_string()),
            |port| port.remove_file(path).map_err(|e| e.to_string()),
        );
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
        self.state.active_root_unit = Some(unit_idx);
        self.state.pending_unit_queue.clear();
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

    /// Mounts an ordered sequence of `0..N` linked [`BytecodeUnit`]s starting paused at step `0` of unit `0`.
    ///
    /// As each unit's `"__init"` returns, `publish_completed_unit` exports its module into
    /// `shared_globals` and transitions directly to the next unit's `"__init"` frame so the
    /// time-travel debugger traces every dependency module initializer from step `0`.
    ///
    /// # Arguments
    /// * `units` - Ordered [`BytecodeUnit`]s in link order.
    ///
    /// # Returns
    /// Assigned `unit_idx` slice range `(first_unit_idx, count)`.
    pub fn mount_units_for_execution(&mut self, units: Vec<BytecodeUnit>) -> (usize, usize) {
        let first_idx = self.units.len();
        let count = units.len();
        let mut indices = Vec::with_capacity(count);
        for u in units {
            let idx = self.units.len();
            self.units.push(u);
            self.state.unit_globals.push(BTreeMap::new());
            indices.push(idx);
        }
        self.state.frames.clear();
        self.state.stack.clear();
        self.state.handlers.clear();
        self.state.pending_unit_queue.clear();
        if let Some(&u0) = indices.first() {
            for &rest in indices.get(1..).unwrap_or(&[]).iter().rev() {
                self.state.pending_unit_queue.push(rest);
            }
            self.state.active_root_unit = Some(u0);
            self.state.frames.push(CallFrame {
                unit_idx: u0,
                func_id: 0,
                pc: 0,
                stack_base: 0,
                locals: Vec::new(),
                captures: Vec::new(),
                post_return: Vec::new(),
            });
            self.state.status = VmStatus::Running;
        } else {
            self.state.active_root_unit = None;
            self.state.status = VmStatus::Halted(VmValue::Unit);
        }
        (first_idx, count)
    }

    /// Publishes a completed top-level unit's `unit_globals` into `shared_globals`.
    ///
    /// Preserves pre-registered rich native stdlib companion bindings on lightweight wrapper units
    /// and merges `Stdlib` higher-order submodules cleanly into `shared_globals`.
    ///
    /// # Arguments
    /// * `unit_idx` - Completed `unit_idx`.
    fn publish_completed_unit(&mut self, unit_idx: usize) {
        if self.mirror_globals_to_shared {
            return;
        }
        let unit_name = self
            .units
            .get(unit_idx)
            .map_or_default(|u| u.unit_name.clone());
        let is_stdlib_src = self
            .units
            .get(unit_idx)
            .is_some_and(|u| u.source_file.starts_with("stdlib/"));
        let ug = self
            .state
            .unit_globals
            .get(unit_idx)
            .cloned()
            .unwrap_or_default();
        if is_stdlib_src && unit_name == "Stdlib" {
            for (k, v) in &ug {
                if let (Some(new_m), Some(existing_m)) = (
                    v.as_module(),
                    self.state
                        .shared_globals
                        .get_mut(k)
                        .and_then(VmValue::as_module_mut),
                ) {
                    existing_m.extend(new_m.clone());
                } else {
                    self.state.shared_globals.insert(k.clone(), v.clone());
                }
            }
            let mut stdlib_mod = self.state.shared_globals.clone();
            stdlib_mod.extend(ug);
            self.state
                .shared_globals
                .insert(String::from("Stdlib"), VmValue::Module(stdlib_mod));
            return;
        }
        if is_stdlib_src {
            let _ = self
                .state
                .shared_globals
                .get_mut(&unit_name)
                .and_then(VmValue::as_module_mut)
                .map(|existing_m| existing_m.extend(ug));
            return;
        }
        self.state
            .shared_globals
            .insert(unit_name, VmValue::Module(ug));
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
        let _ = self.mount_unit_for_execution(unit);
        self.run_until_halt()
    }

    /// Executes loaded units sequentially, publishing each module and returning the last value.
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
        let _ = self.mount_units_for_execution(units);
        self.run_until_halt()
    }

    /// Executes a single [`BytecodeUnit`] routed against a borrowed hexagonal [`FsPort`].
    ///
    /// # Arguments
    /// * `unit` - Verified [`BytecodeUnit`] to execute.
    /// * `fs` - Borrowed [`FsPort`] servicing file I/O during execution.
    ///
    /// # Returns
    /// Final [`VmValue`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on runtime fault or I/O flush failure.
    pub fn eval_unit_with_fs(
        &mut self,
        unit: BytecodeUnit,
        fs: &dyn FsPort,
    ) -> OlangResult<VmValue> {
        self.eval_units_with_fs(vec![unit], fs)
    }

    /// Executes ordered [`BytecodeUnit`]s routed against a borrowed hexagonal [`FsPort`].
    ///
    /// # Arguments
    /// * `units` - Ordered [`BytecodeUnit`]s to execute.
    /// * `fs` - Borrowed [`FsPort`] servicing file I/O during execution.
    ///
    /// # Returns
    /// Final [`VmValue`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on runtime fault or I/O flush failure.
    pub fn eval_units_with_fs(
        &mut self,
        units: Vec<BytecodeUnit>,
        fs: &dyn FsPort,
    ) -> OlangResult<VmValue> {
        let had_custom_port = self.fs_port.is_some();
        let use_virtual_mirror =
            if !had_custom_port && let Ok(rel_files) = fs.list_files_recursive(Path::new("")) {
                let mirror = InMemoryFs::new();
                for p in rel_files {
                    if let Ok(bytes) = fs.read_bytes(&p) {
                        let _ = mirror.write_bytes(&p, &bytes);
                    }
                }
                self.fs_port = Some(Arc::new(mirror));
                self.scoped_fs_journal = Some(BTreeMap::new());
                true
            } else {
                false
            };
        let run_res = self.eval_units(units);
        if use_virtual_mirror {
            self.fs_port = None;
            for (path, entry) in self.scoped_fs_journal.take().unwrap_or_default() {
                match entry {
                    Some(bytes) => fs.write_bytes(&path, &bytes)?,
                    None => {
                        if fs.exists(&path) {
                            let _ = fs.remove_file(&path);
                        }
                    }
                }
            }
        }
        run_res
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
            VmValue::Int32(n) => format!("{n}l"),
            VmValue::Int64(n) => format!("{n}L"),
            VmValue::Nativeint(n) => format!("{n}n"),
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
            VmValue::Variant { tag, payload } | VmValue::ExtVariant { tag, payload, .. } => {
                self.format_variant(tag, payload.as_deref(), next_d)
            }
            VmValue::ExtCtor { tag, .. } => tag.clone(),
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
            VmValue::Object { .. } => String::from("<obj>"),
            VmValue::Continuation(_) | VmValue::ShallowCont(_) => String::from("<continuation>"),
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
                    } | VmValue::ExtVariant {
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

    /// Allocates `cell` on `self.state.heap` (recycling free-list slots when available) and returns its [`HeapId`].
    ///
    /// # Arguments
    /// * `cell` - [`HeapCell`] to store.
    ///
    /// # Returns
    /// Fresh or recycled [`HeapId`].
    pub(crate) fn alloc_heap(&mut self, cell: HeapCell) -> HeapId {
        self.state.heap.alloc(cell)
    }

    /// Looks up a shared [`HeapCell`] by [`HeapId`].
    ///
    /// # Arguments
    /// * `id` - Target [`HeapId`].
    ///
    /// # Returns
    /// `Some(&HeapCell)` if valid.
    pub(crate) fn get_heap(&self, id: HeapId) -> Option<&HeapCell> {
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
    pub(crate) fn get_heap_mut(&mut self, id: HeapId) -> Option<&mut HeapCell> {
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
            | HeapCell::Continuation(_)
            | HeapCell::ShallowContinuation(_)
            | HeapCell::Bigarray(_)
            | HeapCell::WeakArray(_) => None,
        }
    }

    /// Looks up a mutable record field map on `self.state.heap`.
    ///
    /// # Arguments
    /// * `id` - Record [`HeapId`].
    ///
    /// # Returns
    /// `Some(&mut BTreeMap)` when `id` names a [`HeapCell::Record`].
    pub(crate) fn heap_record_mut(&mut self, id: HeapId) -> Option<&mut BTreeMap<String, VmValue>> {
        match self.get_heap_mut(id)? {
            HeapCell::Record(m) => Some(m),
            HeapCell::Array(_)
            | HeapCell::Bytes(_)
            | HeapCell::Lazy(_)
            | HeapCell::Continuation(_)
            | HeapCell::ShallowContinuation(_)
            | HeapCell::Bigarray(_)
            | HeapCell::WeakArray(_) => None,
        }
    }

    /// Looks up a shared array slice on `self.state.heap`.
    ///
    /// # Arguments
    /// * `id` - Array [`HeapId`].
    ///
    /// # Returns
    /// `Some(&[VmValue])` when `id` names a [`HeapCell::Array`].
    pub(crate) fn heap_array(&self, id: HeapId) -> Option<&[VmValue]> {
        match self.get_heap(id)? {
            HeapCell::Array(v) => Some(v.as_slice()),
            HeapCell::Bigarray(ba) => Some(ba.data.as_slice()),
            HeapCell::Record(_)
            | HeapCell::Bytes(_)
            | HeapCell::Lazy(_)
            | HeapCell::Continuation(_)
            | HeapCell::ShallowContinuation(_)
            | HeapCell::WeakArray(_) => None,
        }
    }

    /// Looks up a mutable array vector on `self.state.heap`.
    ///
    /// # Arguments
    /// * `id` - Array [`HeapId`].
    ///
    /// # Returns
    /// `Some(&mut Vec<VmValue>)` when `id` names a [`HeapCell::Array`].
    pub(crate) fn heap_array_mut(&mut self, id: HeapId) -> Option<&mut Vec<VmValue>> {
        match self.get_heap_mut(id)? {
            HeapCell::Array(v) => Some(v),
            HeapCell::Bigarray(ba) => Some(&mut ba.data),
            HeapCell::Record(_)
            | HeapCell::Bytes(_)
            | HeapCell::Lazy(_)
            | HeapCell::Continuation(_)
            | HeapCell::ShallowContinuation(_)
            | HeapCell::WeakArray(_) => None,
        }
    }

    /// Looks up a shared byte buffer slice on `self.state.heap`.
    ///
    /// # Arguments
    /// * `id` - Bytes [`HeapId`].
    ///
    /// # Returns
    /// `Some(&[u8])` when `id` names a [`HeapCell::Bytes`].
    pub(crate) fn heap_bytes(&self, id: HeapId) -> Option<&[u8]> {
        match self.get_heap(id)? {
            HeapCell::Bytes(b) => Some(b.as_slice()),
            HeapCell::Record(_)
            | HeapCell::Array(_)
            | HeapCell::Lazy(_)
            | HeapCell::Continuation(_)
            | HeapCell::ShallowContinuation(_)
            | HeapCell::Bigarray(_)
            | HeapCell::WeakArray(_) => None,
        }
    }

    /// Looks up a mutable byte buffer on `self.state.heap`.
    ///
    /// # Arguments
    /// * `id` - Bytes [`HeapId`].
    ///
    /// # Returns
    /// `Some(&mut Vec<u8>)` when `id` names a [`HeapCell::Bytes`].
    pub(crate) fn heap_bytes_mut(&mut self, id: HeapId) -> Option<&mut Vec<u8>> {
        match self.get_heap_mut(id)? {
            HeapCell::Bytes(b) => Some(b),
            HeapCell::Record(_)
            | HeapCell::Array(_)
            | HeapCell::Lazy(_)
            | HeapCell::Continuation(_)
            | HeapCell::ShallowContinuation(_)
            | HeapCell::Bigarray(_)
            | HeapCell::WeakArray(_) => None,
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
            HeapCell::Record(_)
            | HeapCell::Array(_)
            | HeapCell::Bytes(_)
            | HeapCell::Lazy(_)
            | HeapCell::ShallowContinuation(_)
            | HeapCell::Bigarray(_)
            | HeapCell::WeakArray(_) => None,
        }
    }

    /// Looks up a mutable shallow continuation state on `self.state.heap`.
    ///
    /// # Arguments
    /// * `id` - Shallow continuation [`HeapId`].
    ///
    /// # Returns
    /// `Some(&mut ShallowFiberState)` when `id` names a [`HeapCell::ShallowContinuation`].
    fn heap_shallow_cont_mut(&mut self, id: HeapId) -> Option<&mut ShallowFiberState> {
        match self.get_heap_mut(id)? {
            HeapCell::ShallowContinuation(s) => Some(s),
            HeapCell::Record(_)
            | HeapCell::Array(_)
            | HeapCell::Bytes(_)
            | HeapCell::Lazy(_)
            | HeapCell::Continuation(_)
            | HeapCell::Bigarray(_)
            | HeapCell::WeakArray(_) => None,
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
            Instr::Call(arg_count) => self.exec_call(arg_count)?,
            Instr::Return => self.exec_return()?,
            Instr::Jump(target_pc) => self.exec_jump(target_pc),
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
            Instr::MakeVariantNullary(c_idx) => self.exec_make_variant_nullary(unit_idx, c_idx)?,
            Instr::MakeVariantUnary(c_idx) => self.exec_make_variant_unary(unit_idx, c_idx)?,
            Instr::MakeRecord(n) => self.exec_make_record(n)?,
            Instr::UpdateRecord(n) => self.exec_update_record(n)?,
            Instr::GetField(c_idx) => self.exec_get_field(unit_idx, c_idx)?,
            Instr::SetField(c_idx) => self.exec_set_field(unit_idx, c_idx)?,
            Instr::MakeArray(n) => self.exec_make_array(n)?,
            Instr::ArrayGet => self.exec_array_get()?,
            Instr::ArraySet => self.exec_array_set()?,
            Instr::MakeModule(_)
            | Instr::OpenModule
            | Instr::MakeLazy
            | Instr::ForceLazy
            | Instr::TryMatch { .. }
            | Instr::PushTrap(_)
            | Instr::PopTrap
            | Instr::Raise
            | Instr::HandleEffects
            | Instr::PerformEffect => {
                self.dispatch_control_or_effect_instr(unit_idx, func_id, instr)?;
            }
            Instr::TailCall(_)
            | Instr::TailCallMethod { .. }
            | Instr::SendMethod { .. }
            | Instr::SuperSendMethod { .. }
            | Instr::MakeObject(_)
            | Instr::MergeParentObject
            | Instr::MakeSuperView
            | Instr::SetObjMethod(_)
            | Instr::GetObjField(_)
            | Instr::SetObjField(_)
            | Instr::LoadObjFieldOrGlobal(_)
            | Instr::CloneObject(_)
            | Instr::InstantiateClass
            | Instr::AllocExtCtor(_)
            | Instr::LoadExtCtor(_)
            | Instr::LoadExtCtorFromModule(_)
            | Instr::LoadScopedExtCtor(_)
            | Instr::MakeExtVariantNullary
            | Instr::MakeExtVariantUnary
            | Instr::MergeModules
            | Instr::SealModule(_)
            | Instr::LoadScopedGlobal(_)
            | Instr::ResolveExternal { .. } => {
                self.dispatch_phase4b_instr(unit_idx, instr)?;
            }
        }
        Ok(())
    }

    /// Dispatches module, `Lazy`, pattern-match, exception-trap, and effect opcodes (`24..=34`).
    ///
    /// # Arguments
    /// * `unit_idx` - Active frame's unit index.
    /// * `func_id` - Active frame's function index.
    /// * `instr` - Fetched instruction.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on VM invariant violation.
    fn dispatch_control_or_effect_instr(
        &mut self,
        unit_idx: usize,
        func_id: usize,
        instr: Instr,
    ) -> OlangResult<()> {
        if let Instr::MakeModule(n) = instr {
            let entries = self.pop_name_value_map(usize::from(n))?;
            self.state.stack.push(VmValue::Module(entries));
        } else if matches!(instr, Instr::OpenModule) {
            self.exec_open_module(unit_idx)?;
        } else if matches!(instr, Instr::MakeLazy) {
            let thunk = self.pop_val()?;
            let hid = self.alloc_heap(HeapCell::Lazy(LazyState::Unevaluated(thunk)));
            self.state.stack.push(VmValue::Lazy(hid));
        } else if matches!(instr, Instr::ForceLazy) {
            self.exec_force_lazy()?;
        } else if let Instr::TryMatch { pat_idx, fail_pc } = instr {
            self.exec_try_match(unit_idx, func_id, pat_idx, fail_pc)?;
        } else if let Instr::PushTrap(handler_pc) = instr {
            self.exec_push_trap(handler_pc);
        } else if matches!(instr, Instr::PopTrap) {
            self.exec_pop_trap();
        } else if matches!(instr, Instr::Raise) {
            let exn = self.pop_val()?;
            self.raise_exception(exn)?;
        } else if matches!(instr, Instr::HandleEffects) {
            self.exec_handle_effects()?;
        } else {
            let eff = self.pop_val()?;
            self.perform_effect(eff, None)?;
        }
        Ok(())
    }

    /// Dispatches Phase 4B tail-call and object/class opcodes (`35..=47`), delegating `48..=57`.
    ///
    /// # Arguments
    /// * `unit_idx` - Active frame's unit index.
    /// * `instr` - Fetched Phase 4B [`Instr`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack/type invariant violation.
    fn dispatch_phase4b_instr(&mut self, unit_idx: usize, instr: Instr) -> OlangResult<()> {
        if let Instr::TailCall(arg_count) = instr {
            self.exec_tail_call(arg_count)?;
        } else if let Instr::TailCallMethod {
            method_const,
            arg_count,
        } = instr
        {
            self.exec_send_method(unit_idx, method_const, arg_count, true)?;
        } else if let Instr::SendMethod {
            method_const,
            arg_count,
        } = instr
        {
            self.exec_send_method(unit_idx, method_const, arg_count, false)?;
        } else if let Instr::SuperSendMethod {
            method_const,
            arg_count,
        } = instr
        {
            self.exec_super_send_method(unit_idx, method_const, arg_count)?;
        } else if let Instr::MakeObject(class_id) = instr {
            let fields = self.alloc_heap(HeapCell::Record(BTreeMap::new()));
            let oid = self.fresh_object_id();
            self.state.stack.push(VmValue::Object {
                class_id,
                oid,
                fields,
                methods: BTreeMap::new(),
            });
        } else if matches!(instr, Instr::MergeParentObject) {
            self.exec_merge_parent_object()?;
        } else if matches!(instr, Instr::MakeSuperView) {
            self.exec_make_super_view()?;
        } else if let Instr::SetObjMethod(c_idx) = instr {
            self.exec_set_obj_method(unit_idx, c_idx)?;
        } else if let Instr::GetObjField(c_idx) = instr {
            self.exec_get_obj_field(unit_idx, c_idx)?;
        } else if let Instr::SetObjField(c_idx) = instr {
            self.exec_set_obj_field(unit_idx, c_idx)?;
        } else if let Instr::LoadObjFieldOrGlobal(c_idx) = instr {
            self.exec_load_obj_field_or_global(unit_idx, c_idx)?;
        } else if let Instr::CloneObject(n) = instr {
            self.exec_clone_object(n)?;
        } else if matches!(instr, Instr::InstantiateClass) {
            self.exec_instantiate_class()?;
        } else {
            self.dispatch_phase4b_ext_or_mod_instr(unit_idx, instr)?;
        }
        Ok(())
    }

    /// Dispatches Phase 4B extensible-constructor, module-sealing/merging, and FFI opcodes (`48..=57`).
    ///
    /// # Arguments
    /// * `unit_idx` - Active frame's unit index.
    /// * `instr` - Fetched Phase 4B [`Instr`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack/type invariant violation.
    fn dispatch_phase4b_ext_or_mod_instr(
        &mut self,
        unit_idx: usize,
        instr: Instr,
    ) -> OlangResult<()> {
        if let Instr::AllocExtCtor(c_idx) = instr {
            let tag = self.const_str(unit_idx, c_idx)?;
            let id = self.fresh_ext_ctor_id();
            self.state.stack.push(VmValue::ExtCtor { tag, id });
        } else if let Instr::LoadExtCtor(c_idx) = instr {
            self.exec_load_ext_ctor(unit_idx, c_idx)?;
        } else if let Instr::LoadExtCtorFromModule(c_idx) = instr {
            self.exec_load_ext_ctor_from_module(unit_idx, c_idx)?;
        } else if let Instr::LoadScopedExtCtor(c_idx) = instr {
            self.exec_load_scoped_ext_ctor(unit_idx, c_idx)?;
        } else if matches!(instr, Instr::MakeExtVariantNullary) {
            self.exec_make_ext_variant(false)?;
        } else if matches!(instr, Instr::MakeExtVariantUnary) {
            self.exec_make_ext_variant(true)?;
        } else if let Instr::SealModule(keep_count) = instr {
            self.exec_seal_module(keep_count)?;
        } else if let Instr::LoadScopedGlobal(c_idx) = instr {
            self.exec_load_scoped_global(unit_idx, c_idx)?;
        } else if let Instr::ResolveExternal { sym_const, arity } = instr {
            self.exec_resolve_external(unit_idx, sym_const, arity)?;
        } else {
            self.exec_merge_modules()?;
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

    /// Executes [`Instr::Call`], popping `arg_count` arguments and applying the callee.
    ///
    /// # Arguments
    /// * `arg_count` - Number of arguments supplied at the call site.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack underflow or non-callable target.
    fn exec_call(&mut self, arg_count: u16) -> OlangResult<()> {
        let call_args = self.pop_n_ordered(usize::from(arg_count))?;
        let callee = self.pop_val()?;
        self.apply_callable(callee, call_args)
    }

    /// Executes [`Instr::Jump`], updating the active frame's program counter to `target_pc`.
    ///
    /// # Arguments
    /// * `target_pc` - Destination instruction index.
    fn exec_jump(&mut self, target_pc: u32) {
        let _ = self
            .state
            .frames
            .last_mut()
            .map(|f| f.pc = usize::try_from(target_pc).unwrap_or(0));
    }

    /// Executes [`Instr::MakeVariantNullary`].
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - Constant-pool tag index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `c_idx` is not a string constant.
    fn exec_make_variant_nullary(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let tag = self.const_str(unit_idx, c_idx)?;
        self.state
            .stack
            .push(VmValue::Variant { tag, payload: None });
        Ok(())
    }

    /// Executes [`Instr::MakeRecord`], allocating a mutable heap record with `n` fields.
    ///
    /// # Arguments
    /// * `n` - Field `(name, value)` pair count.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack underflow or non-string field keys.
    fn exec_make_record(&mut self, n: u16) -> OlangResult<()> {
        let fields = self.pop_name_value_map(usize::from(n))?;
        let hid = self.alloc_heap(HeapCell::Record(fields));
        self.state.stack.push(VmValue::Record(hid));
        Ok(())
    }

    /// Executes [`Instr::MakeArray`], allocating a mutable heap array with `n` elements.
    ///
    /// # Arguments
    /// * `n` - Element count.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack underflow.
    fn exec_make_array(&mut self, n: u16) -> OlangResult<()> {
        let elems = self.pop_n_ordered(usize::from(n))?;
        let hid = self.alloc_heap(HeapCell::Array(elems));
        self.state.stack.push(VmValue::Array(hid));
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
            VmValue::Object { fields, .. } => self
                .heap_record(fields)
                .and_then(|m| m.get(&fname).cloned()),
            VmValue::Module(m) => m.get(&fname).cloned(),
            VmValue::Unit
            | VmValue::Bool(_)
            | VmValue::Int(_)
            | VmValue::Int32(_)
            | VmValue::Int64(_)
            | VmValue::Nativeint(_)
            | VmValue::Float(_)
            | VmValue::Char(_)
            | VmValue::String(_)
            | VmValue::Tuple(_)
            | VmValue::Variant { .. }
            | VmValue::ExtCtor { .. }
            | VmValue::ExtVariant { .. }
            | VmValue::Array(_)
            | VmValue::Bytes(_)
            | VmValue::Lazy(_)
            | VmValue::Continuation(_)
            | VmValue::ShallowCont(_)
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
    pub(crate) fn process_post_return_hooks(
        &mut self,
        mut val: VmValue,
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        for (idx, hook) in hooks.iter().enumerate() {
            let tail_hooks = || hooks.get(idx.saturating_add(1)..).unwrap_or(&[]).to_vec();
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
                    return self.finish_effect_body(false, val, tail_hooks());
                }
                PostReturnHook::CompleteShallowBody => {
                    return self.finish_effect_body(true, val, tail_hooks());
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
                            EffcStyle::Direct2Arg => val = (**inner).clone(),
                            EffcStyle::OptionContFn => {
                                return self.apply_callable_with_hooks(
                                    (**inner).clone(),
                                    vec![VmValue::Continuation(*cont_id)],
                                    tail_hooks(),
                                );
                            }
                        }
                    } else {
                        return self.perform_effect(eff_val.clone(), Some(*cont_id));
                    }
                }
                PostReturnHook::UnwrapShallowEffectResult {
                    eff_val,
                    cont_id,
                    shallow_clauses,
                } => {
                    return self.unwrap_shallow_effect_result(
                        &val,
                        eff_val.clone(),
                        *cont_id,
                        shallow_clauses,
                        tail_hooks(),
                    );
                }
                PostReturnHook::RunObjectInitializers {
                    self_obj,
                    remaining_inits,
                } => {
                    return self.step_object_initializers(
                        self_obj.clone(),
                        remaining_inits,
                        tail_hooks(),
                    );
                }
                PostReturnHook::ApplyRemaining(extra) => {
                    return self.apply_callable_with_hooks(val, extra.clone(), tail_hooks());
                }
            }
        }
        self.deliver_frame_return_value(val);
        Ok(())
    }

    /// Delivers a final return value when all frame hooks have completed, advancing queued root units if any.
    ///
    /// # Arguments
    /// * `val` - Final returned [`VmValue`].
    fn deliver_frame_return_value(&mut self, val: VmValue) {
        if self.state.frames.is_empty() {
            if let Some(done_idx) = self.state.active_root_unit.take() {
                self.publish_completed_unit(done_idx);
            }
            if let Some(next_idx) = self.state.pending_unit_queue.pop() {
                self.state.active_root_unit = Some(next_idx);
                self.state.frames.push(CallFrame {
                    unit_idx: next_idx,
                    func_id: 0,
                    pc: 0,
                    stack_base: 0,
                    locals: Vec::new(),
                    captures: Vec::new(),
                    post_return: Vec::new(),
                });
                self.state.status = VmStatus::Running;
            } else {
                self.state.status = VmStatus::Halted(val);
            }
        } else {
            self.state.stack.push(val);
        }
    }

    /// Completes a deep (`want_shallow == false`) or shallow (`true`) effect body by popping its handler and applying `retc`.
    ///
    /// # Arguments
    /// * `want_shallow` - `true` for [`HandlerEntry::ShallowEffect`], `false` for [`HandlerEntry::Effect`].
    /// * `val` - Normal return value of the delimited body.
    /// * `remaining` - Outer post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the matching handler entry is missing.
    fn finish_effect_body(
        &mut self,
        want_shallow: bool,
        val: VmValue,
        remaining: Vec<PostReturnHook>,
    ) -> OlangResult<()> {
        let Some((pos, retc)) = self
            .state
            .handlers
            .iter()
            .enumerate()
            .rev()
            .find_map(|(idx, h)| h.effect_retc(want_shallow).map(|r| (idx, r)))
        else {
            return Err(vm_err("missing effect handler entry"));
        };
        let _ = self.state.handlers.remove(pos);
        self.apply_callable_with_hooks(retc, vec![val], remaining)
    }

    /// Processes the `'b option` returned by an `Effect.Shallow` `effc` handler.
    ///
    /// # Arguments
    /// * `effc_res` - Result returned by `effc eff_val`.
    /// * `eff_val` - Performed algebraic effect value.
    /// * `cont_id` - Captured shallow continuation [`HeapId`].
    /// * `shallow_clauses` - `(retc, exnc, effc)` of the shallow handler.
    /// * `remaining` - Outer post-return hooks from `continue_with`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on dispatch or unhandled effect error.
    fn unwrap_shallow_effect_result(
        &mut self,
        effc_res: &VmValue,
        eff_val: VmValue,
        cont_id: HeapId,
        shallow_clauses: &(VmValue, VmValue, VmValue),
        remaining: Vec<PostReturnHook>,
    ) -> OlangResult<()> {
        if let VmValue::Variant {
            tag,
            payload: Some(inner),
        } = effc_res
            && tag == "Some"
        {
            return self.apply_callable_with_hooks(
                (**inner).clone(),
                vec![VmValue::ShallowCont(cont_id)],
                remaining,
            );
        }
        let _ = shallow_clauses;
        self.perform_effect(eff_val, None)
    }

    /// Steps through remaining `initializer` closures of a newly constructed object, then returns `self_obj`.
    ///
    /// # Arguments
    /// * `self_obj` - Constructed [`VmValue::Object`].
    /// * `remaining_inits` - Remaining `fun self -> unit` closures.
    /// * `outer_hooks` - Outer post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if an initializer faults.
    fn step_object_initializers(
        &mut self,
        self_obj: VmValue,
        remaining_inits: &[VmValue],
        outer_hooks: Vec<PostReturnHook>,
    ) -> OlangResult<()> {
        if let Some(first_init) = remaining_inits.first().cloned() {
            let rest = remaining_inits.get(1..).unwrap_or(&[]).to_vec();
            let mut hooks = vec![PostReturnHook::RunObjectInitializers {
                self_obj: self_obj.clone(),
                remaining_inits: rest,
            }];
            hooks.extend(outer_hooks);
            self.apply_callable_with_hooks(first_init, vec![self_obj], hooks)
        } else {
            self.process_post_return_hooks(self_obj, &outer_hooks)
        }
    }

    /// Executes [`Instr::TailCall`], reusing the top [`CallFrame`] in `O(1)` stack space when eligible.
    ///
    /// # Arguments
    /// * `arg_count` - Number of call arguments on top of the stack.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack underflow or non-callable target.
    fn exec_tail_call(&mut self, arg_count: u16) -> OlangResult<()> {
        let call_args = self.pop_n_ordered(usize::from(arg_count))?;
        let callee = self.pop_val()?;
        self.apply_tail_callable(callee, call_args)
    }

    /// Applies `callee` to `call_args` in tail position, reusing the active [`CallFrame`] in-place whenever safe.
    ///
    /// # Arguments
    /// * `callee` - Callable [`VmValue`].
    /// * `call_args` - Ordered arguments.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on non-callable value or runtime fault.
    fn apply_tail_callable(&mut self, callee: VmValue, call_args: Vec<VmValue>) -> OlangResult<()> {
        let cur_depth = self.state.frames.len();
        let has_local_trap = self.state.handlers.iter().any(|h| {
            matches!(
                h,
                HandlerEntry::Exception { frame_depth, .. } if *frame_depth >= cur_depth
            )
        });
        if has_local_trap {
            return self.apply_callable(callee, call_args);
        }
        let hooks_empty = self
            .state
            .frames
            .last()
            .is_some_and(|f| f.post_return.is_empty());
        if hooks_empty
            && let VmValue::Closure {
                unit_idx,
                func_id,
                captures,
                mut applied_args,
            } = callee.clone()
        {
            let fi = usize::try_from(func_id).unwrap_or(usize::MAX);
            if let Some((arity, fname)) = self
                .units
                .get(unit_idx)
                .and_then(|u| u.functions.get(fi))
                .map(|f| (usize::from(f.arity), f.name.clone()))
                && !self.traced_functions.contains(&fname)
                && applied_args.len().saturating_add(call_args.len()) == arity
            {
                applied_args.extend(call_args);
                let mut sb_opt = None;
                let _ = self.state.frames.last_mut().map(|top| {
                    sb_opt = Some(top.stack_base);
                    top.unit_idx = unit_idx;
                    top.func_id = func_id;
                    top.pc = 0;
                    top.locals = applied_args;
                    top.captures = captures;
                });
                let _ = sb_opt.map(|sb| self.state.stack.truncate(sb));
                return Ok(());
            }
        }
        let (stack_base, post_return) = self
            .state
            .frames
            .pop()
            .map_or((0, Vec::new()), |f| (f.stack_base, f.post_return));
        self.state.stack.truncate(stack_base);
        self.apply_callable_with_hooks(callee, call_args, post_return)
    }

    /// Dispatches [`Instr::SendMethod`] or [`Instr::TailCallMethod`] on an object receiver.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `method_const` - Method name constant index.
    /// * `arg_count` - Number of explicit arguments following `obj` on the stack.
    /// * `is_tail` - `true` for [`Instr::TailCallMethod`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if receiver is not an object or method is missing.
    fn exec_send_method(
        &mut self,
        unit_idx: usize,
        method_const: u32,
        arg_count: u16,
        is_tail: bool,
    ) -> OlangResult<()> {
        let mname = self.const_str(unit_idx, method_const)?;
        let extra_args = self.pop_n_ordered(usize::from(arg_count))?;
        let obj = self.pop_val()?;
        let VmValue::Object { methods, .. } = &obj else {
            return Err(bc_err("olangrun", "SendMethod expected Object"));
        };
        let m_clos = methods
            .get(&mname)
            .cloned()
            .ok_or("unknown object method")
            .map_err(vm_err)?;
        let mut full_args = Vec::with_capacity(extra_args.len().saturating_add(1));
        full_args.push(obj);
        full_args.extend(extra_args);
        if is_tail {
            self.apply_tail_callable(m_clos, full_args)
        } else {
            self.apply_callable(m_clos, full_args)
        }
    }

    /// Dispatches [`Instr::SuperSendMethod`] looking up the method in `super_view` while passing `self_obj` as `self`.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `method_const` - Method name constant index.
    /// * `arg_count` - Number of explicit arguments.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on missing method or non-object operands.
    fn exec_super_send_method(
        &mut self,
        unit_idx: usize,
        method_const: u32,
        arg_count: u16,
    ) -> OlangResult<()> {
        let mname = self.const_str(unit_idx, method_const)?;
        let extra_args = self.pop_n_ordered(usize::from(arg_count))?;
        let super_view = self.pop_val()?;
        let self_obj = self.pop_val()?;
        let VmValue::Object { methods, .. } = &super_view else {
            return Err(bc_err("olangrun", "SuperSendMethod expected super Object"));
        };
        let m_clos = methods
            .get(&mname)
            .cloned()
            .ok_or("unknown super method")
            .map_err(vm_err)?;
        let mut full_args = Vec::with_capacity(extra_args.len().saturating_add(1));
        full_args.push(self_obj);
        full_args.extend(extra_args);
        self.apply_callable(m_clos, full_args)
    }

    /// Executes [`Instr::MergeParentObject`], copying `parent`'s instance fields and methods into `self_obj`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if top two stack entries are not objects.
    fn exec_merge_parent_object(&mut self) -> OlangResult<()> {
        let parent = self.pop_val()?;
        let child = self.pop_val()?;
        let (
            VmValue::Object {
                fields: p_fields,
                methods: p_methods,
                ..
            },
            VmValue::Object {
                class_id,
                oid,
                fields: c_fields,
                mut methods,
            },
        ) = (parent, child)
        else {
            return Err(bc_err("olangrun", "MergeParentObject expected two Objects"));
        };
        let pf = self.heap_record(p_fields).cloned().unwrap_or_default();
        let _ = self.heap_record_mut(c_fields).map(|cf| cf.extend(pf));
        let mut init_seq = methods.keys().filter(|k| k.starts_with("__init#")).count();
        for (mk, mv) in p_methods {
            if mk.starts_with("__init#") {
                methods.insert(format!("__init#{init_seq:04}"), mv);
                init_seq = init_seq.saturating_add(1);
            } else {
                methods.insert(mk, mv);
            }
        }
        self.state.stack.push(VmValue::Object {
            class_id,
            oid,
            fields: c_fields,
            methods,
        });
        Ok(())
    }

    /// Executes [`Instr::MakeSuperView`], building a parent-method view sharing `self_obj`'s `fields` [`HeapId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if stack operands are not objects.
    fn exec_make_super_view(&mut self) -> OlangResult<()> {
        let parent = self.pop_val()?;
        let self_obj = self.pop_val()?;
        let (
            VmValue::Object {
                class_id: p_cid,
                methods: p_methods,
                ..
            },
            VmValue::Object {
                oid,
                fields: s_fields,
                ..
            },
        ) = (parent, &self_obj)
        else {
            return Err(bc_err("olangrun", "MakeSuperView expected two Objects"));
        };
        let clean_methods: BTreeMap<String, VmValue> = p_methods
            .into_iter()
            .filter(|(k, _)| !k.starts_with("__init#"))
            .collect();
        self.state.stack.push(VmValue::Object {
            class_id: p_cid,
            oid: *oid,
            fields: *s_fields,
            methods: clean_methods,
        });
        Ok(())
    }

    /// Executes [`Instr::SetObjMethod`], attaching `(method_name, closure)` onto an object and pushing it back.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - Method name constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if target is not an object.
    fn exec_set_obj_method(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let mut mname = self.const_str(unit_idx, c_idx)?;
        let clos = self.pop_val()?;
        let obj = self.pop_val()?;
        let VmValue::Object {
            class_id,
            oid,
            fields,
            mut methods,
        } = obj
        else {
            return Err(bc_err("olangrun", "SetObjMethod expected Object"));
        };
        if mname == "__init#" {
            let seq = methods.keys().filter(|k| k.starts_with("__init#")).count();
            mname = format!("__init#{seq:04}");
        }
        methods.insert(mname, clos);
        self.state.stack.push(VmValue::Object {
            class_id,
            oid,
            fields,
            methods,
        });
        Ok(())
    }

    /// Executes [`Instr::GetObjField`], reading an instance variable from an object's `fields` cell.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - Field name constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if receiver is not an object or field is missing.
    fn exec_get_obj_field(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let fname = self.const_str(unit_idx, c_idx)?;
        let obj = self.pop_val()?;
        let VmValue::Object { fields, .. } = obj else {
            return Err(bc_err("olangrun", "GetObjField expected Object"));
        };
        let val = self
            .heap_record(fields)
            .and_then(|m| m.get(&fname).cloned())
            .ok_or("missing object instance variable")
            .map_err(vm_err)?;
        self.state.stack.push(val);
        Ok(())
    }

    /// Executes [`Instr::SetObjField`], mutating an instance variable in an object's `fields` cell and pushing `Unit`.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - Field name constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if receiver is not an object.
    fn exec_set_obj_field(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let fname = self.const_str(unit_idx, c_idx)?;
        let new_val = self.pop_val()?;
        let obj = self.pop_val()?;
        let VmValue::Object { fields, .. } = obj else {
            return Err(bc_err("olangrun", "SetObjField expected Object"));
        };
        let _ = self
            .heap_record_mut(fields)
            .map(|m| m.insert(fname, new_val));
        self.state.stack.push(VmValue::Unit);
        Ok(())
    }

    /// Executes [`Instr::LoadObjFieldOrGlobal`]: pops `self_obj`, pushes `self_obj.fields[name]` if present, else global `name`.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - Variable name constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if neither an instance field nor a global exists.
    fn exec_load_obj_field_or_global(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let name = self.const_str(unit_idx, c_idx)?;
        let obj = self.pop_val()?;
        if let VmValue::Object { fields, .. } = obj
            && let Some(v) = self.heap_record(fields).and_then(|m| m.get(&name).cloned())
        {
            self.state.stack.push(v);
            return Ok(());
        }
        self.exec_load_global(unit_idx, c_idx)
    }

    /// Executes [`Instr::CloneObject`] (`{< x = v; ... >}`), allocating a cloned `fields` cell and fresh `oid`.
    ///
    /// # Arguments
    /// * `n` - Number of `(field_name, new_value)` pairs on the stack.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if base value is not an object.
    fn exec_clone_object(&mut self, n: u16) -> OlangResult<()> {
        let updates = self.pop_name_value_map(usize::from(n))?;
        let obj = self.pop_val()?;
        let VmValue::Object {
            class_id,
            fields,
            methods,
            ..
        } = obj
        else {
            return Err(bc_err("olangrun", "CloneObject expected Object"));
        };
        let mut cloned_map = self.heap_record(fields).cloned().unwrap_or_default();
        cloned_map.extend(updates);
        let new_fields = self.alloc_heap(HeapCell::Record(cloned_map));
        let oid = self.fresh_object_id();
        self.state.stack.push(VmValue::Object {
            class_id,
            oid,
            fields: new_fields,
            methods,
        });
        Ok(())
    }

    /// Executes [`Instr::InstantiateClass`], running all accumulated `"__init#*"` initializer methods on the built object.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if top of stack is not an object or an initializer fails.
    fn exec_instantiate_class(&mut self) -> OlangResult<()> {
        let obj = self.pop_val()?;
        let VmValue::Object {
            class_id,
            oid,
            fields,
            methods,
        } = obj
        else {
            return Err(bc_err("olangrun", "InstantiateClass expected Object"));
        };
        let mut clean_methods = BTreeMap::new();
        let mut inits = Vec::new();
        for (k, v) in methods {
            if k.starts_with("__init#") {
                inits.push(v);
            } else {
                clean_methods.insert(k, v);
            }
        }
        let clean_obj = VmValue::Object {
            class_id,
            oid,
            fields,
            methods: clean_methods,
        };
        if inits.is_empty() {
            self.state.stack.push(clean_obj);
            Ok(())
        } else {
            self.step_object_initializers(clean_obj, &inits, Vec::new())
        }
    }

    /// Executes [`Instr::LoadExtCtor`], looking up `"ext#<tag>"` in unit/shared globals or built-in canonical exceptions.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - Unqualified constructor name constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the extensible constructor is unbound.
    fn exec_load_ext_ctor(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let tag = self.const_str(unit_idx, c_idx)?;
        let key = format!("ext#{tag}");
        let ctor = self
            .state
            .unit_globals
            .get(unit_idx)
            .and_then(|ug| ug.get(&key))
            .or_else(|| self.state.shared_globals.get(&key))
            .cloned()
            .or_else(|| canonical_builtin_ext_id(&tag).map(|id| VmValue::ExtCtor { tag, id }))
            .ok_or("unbound extensible constructor")
            .map_err(vm_err)?;
        self.state.stack.push(ctor);
        Ok(())
    }

    /// Executes [`Instr::LoadExtCtorFromModule`], popping a [`VmValue::Module`] and reading `"ext#<tag>"`.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - Constructor name constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if target is not a module or constructor is missing.
    fn exec_load_ext_ctor_from_module(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let tag = self.const_str(unit_idx, c_idx)?;
        let base = self.pop_val()?;
        let VmValue::Module(m) = base else {
            return Err(bc_err("olangrun", "LoadExtCtorFromModule expected Module"));
        };
        let key = format!("ext#{tag}");
        let ctor = m
            .get(&key)
            .cloned()
            .or_else(|| canonical_builtin_ext_id(&tag).map(|id| VmValue::ExtCtor { tag, id }))
            .ok_or("missing module extensible constructor")
            .map_err(vm_err)?;
        self.state.stack.push(ctor);
        Ok(())
    }

    /// Executes [`Instr::LoadScopedExtCtor`], checking a local `open`/`include` module overlay before unit/shared globals.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - Constructor name constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if unbound.
    fn exec_load_scoped_ext_ctor(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let tag = self.const_str(unit_idx, c_idx)?;
        let overlay = self.pop_val()?;
        let key = format!("ext#{tag}");
        if let VmValue::Module(m) = overlay
            && let Some(c) = m.get(&key).cloned()
        {
            self.state.stack.push(c);
            return Ok(());
        }
        self.exec_load_ext_ctor(unit_idx, c_idx)
    }

    /// Executes [`Instr::MakeExtVariantNullary`] (`has_payload == false`) or [`Instr::MakeExtVariantUnary`] (`true`).
    ///
    /// # Arguments
    /// * `has_payload` - Whether a payload value sits above the [`VmValue::ExtCtor`] descriptor.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if descriptor is not [`VmValue::ExtCtor`].
    fn exec_make_ext_variant(&mut self, has_payload: bool) -> OlangResult<()> {
        let payload = if has_payload {
            Some(Box::new(self.pop_val()?))
        } else {
            None
        };
        let ctor = self.pop_val()?;
        let VmValue::ExtCtor { tag, id } = ctor else {
            return Err(bc_err("olangrun", "MakeExtVariant expected ExtCtor"));
        };
        self.state
            .stack
            .push(VmValue::ExtVariant { tag, id, payload });
        Ok(())
    }

    /// Executes [`Instr::MergeModules`], merging an included [`VmValue::Module`] into a base [`VmValue::Module`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if either operand is not a module.
    fn exec_merge_modules(&mut self) -> OlangResult<()> {
        let inc = self.pop_val()?;
        let base = self.pop_val()?;
        let (VmValue::Module(mut m1), VmValue::Module(m2)) = (base, inc) else {
            return Err(bc_err("olangrun", "MergeModules expected two Modules"));
        };
        m1.extend(m2);
        self.state.stack.push(VmValue::Module(m1));
        Ok(())
    }

    /// Executes [`Instr::SealModule`], filtering a [`VmValue::Module`] down to `keep_count` exported signature keys.
    ///
    /// Preserves companion `"ext#<Name>"` and `"cls#<Name>"` entries whenever `<Name>` is exported.
    ///
    /// # Arguments
    /// * `keep_count` - Number of allowed string keys on top of the stack.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if target is not a module or keys are not strings.
    fn exec_seal_module(&mut self, keep_count: u16) -> OlangResult<()> {
        let raw_keys = self.pop_n_ordered(usize::from(keep_count))?;
        let mut allowed = BTreeSet::new();
        for rk in raw_keys {
            let VmValue::String(k) = rk else {
                return Err(bc_err("olangrun", "SealModule expected string export key"));
            };
            allowed.insert(k);
        }
        let mod_val = self.pop_val()?;
        let VmValue::Module(mut m) = mod_val else {
            return Err(bc_err("olangrun", "SealModule expected Module"));
        };
        m.retain(|k, _| {
            allowed.contains(k)
                || k.strip_prefix("ext#").is_some_and(|e| allowed.contains(e))
                || k.strip_prefix("cls#").is_some_and(|c| allowed.contains(c))
        });
        self.state.stack.push(VmValue::Module(m));
        Ok(())
    }

    /// Executes [`Instr::LoadScopedGlobal`], checking a local `open`/`include` module overlay before unit/shared globals.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - Symbol name constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if unbound.
    fn exec_load_scoped_global(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let name = self.const_str(unit_idx, c_idx)?;
        let overlay = self.pop_val()?;
        if let VmValue::Module(m) = overlay
            && let Some(v) = m.get(&name).cloned()
        {
            self.state.stack.push(v);
            return Ok(());
        }
        self.exec_load_global(unit_idx, c_idx)
    }

    /// Executes [`Instr::ResolveExternal`], resolving C `external` primitives across `shared_globals`,
    /// `olang-rt` / `Stdlib` C primitive table, registered `ffi_callbacks`, and loaded `-dllib` libraries.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `sym_const` - C symbol name constant index.
    /// * `arity` - Declared curried parameter arity.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `c_sym` cannot be resolved by any provider.
    fn exec_resolve_external(
        &mut self,
        unit_idx: usize,
        sym_const: u32,
        arity: u16,
    ) -> OlangResult<()> {
        let c_sym = self.const_str(unit_idx, sym_const)?;
        if let Some(v) = self.state.shared_globals.get(&c_sym).cloned() {
            self.state.stack.push(v);
            return Ok(());
        }
        if let Some(v) = resolve_standard_c_primitive(&c_sym, arity) {
            self.state.stack.push(v);
            return Ok(());
        }
        if let Some(&(reg_arity, _)) = self.ffi_callbacks.get(&c_sym) {
            self.state.stack.push(VmValue::Builtin {
                name: format!("ffi:{c_sym}"),
                arity: if arity > 0 { arity } else { reg_arity },
                applied_args: Vec::new(),
            });
            return Ok(());
        }
        if let Some(holder) = &self.dynlib_port {
            for &handle in &self.loaded_dllibs {
                if let Ok(addr) = holder.0.lookup_symbol(handle, &c_sym) {
                    self.state.stack.push(VmValue::Builtin {
                        name: format!("dllib:{c_sym}:{addr}"),
                        arity: arity.max(1),
                        applied_args: Vec::new(),
                    });
                    return Ok(());
                }
            }
        }
        Err(bc_err(
            "olangrun",
            format!("unresolved external C primitive '{c_sym}'"),
        ))
    }

    /// Applies `callee` to `new_args` (supporting curried partial, exact, and over-application).
    ///
    /// # Arguments
    /// * `callee` - Callable [`VmValue`] (`Closure`, `Builtin`, or `PrintfAccum`).
    /// * `new_args` - Non-empty or empty argument vector.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `callee` is non-callable or raises an error.
    pub(crate) fn apply_callable(
        &mut self,
        callee: VmValue,
        new_args: Vec<VmValue>,
    ) -> OlangResult<()> {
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
    pub(crate) fn apply_callable_with_hooks(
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
                applied_args,
            } => self.apply_closure_with_hooks(
                unit_idx,
                func_id,
                captures,
                applied_args,
                new_args,
                inherited_hooks,
            ),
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
            | VmValue::Int32(_)
            | VmValue::Int64(_)
            | VmValue::Nativeint(_)
            | VmValue::Float(_)
            | VmValue::Char(_)
            | VmValue::String(_)
            | VmValue::Tuple(_)
            | VmValue::Variant { .. }
            | VmValue::ExtCtor { .. }
            | VmValue::ExtVariant { .. }
            | VmValue::Record(_)
            | VmValue::Array(_)
            | VmValue::Bytes(_)
            | VmValue::Lazy(_)
            | VmValue::Object { .. }
            | VmValue::Continuation(_)
            | VmValue::ShallowCont(_)
            | VmValue::Module(_) => Err(bc_err("olangrun", "attempted to call non-function value")),
        }
    }

    /// Applies a bytecode closure `(unit_idx, func_id)` with curried partial/over-application and `#trace`.
    ///
    /// # Arguments
    /// * `unit_idx` - Defining unit index.
    /// * `func_id` - Target function index.
    /// * `captures` - Captured lexical upvalues.
    /// * `applied_args` - Previously accumulated partial arguments.
    /// * `new_args` - Newly supplied arguments.
    /// * `inherited_hooks` - Inherited post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `func_id` is out of bounds.
    fn apply_closure_with_hooks(
        &mut self,
        unit_idx: usize,
        func_id: u32,
        captures: Vec<VmValue>,
        mut applied_args: Vec<VmValue>,
        new_args: Vec<VmValue>,
        inherited_hooks: Vec<PostReturnHook>,
    ) -> OlangResult<()> {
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
        let extra: Vec<VmValue> = applied_args.get(arity..).unwrap_or(&[]).to_vec();
        applied_args.truncate(arity);

        let mut hooks = Vec::new();
        if self.traced_functions.contains(&fname) {
            let args_str: Vec<String> = applied_args.iter().map(|a| self.format_value(a)).collect();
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

    /// Evaluates a [`BinaryOp`], raising OCaml `Division_by_zero` on `/ 0` or `mod 0` and
    /// `Invalid_argument "compare: functional value"` when comparing closures or continuations.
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
        match eval_binary_op_checked(bop, lhs, rhs, &self.state.heap) {
            Ok(Ok(res)) => {
                self.state.stack.push(res);
                Ok(())
            }
            Ok(Err(FunctionalCompareError)) => self.raise_invalid_arg("compare: functional value"),
            Err(e) => Err(e),
        }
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

        let cur_locals = self
            .state
            .frames
            .last()
            .map_or_else(Vec::new, |f| f.locals.clone());
        let mut bindings = Vec::new();
        if match_pattern(&pat, &scrut, &self.state.heap, &cur_locals, &mut bindings) {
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
    pub(crate) fn raise_invalid_arg(&mut self, msg: &str) -> OlangResult<()> {
        self.raise_exception(make_unary_exn(
            "Invalid_argument",
            VmValue::String(msg.to_owned()),
        ))
    }

    /// Unwinds frames and stack to the nearest enclosing [`HandlerEntry`].
    ///
    /// # Arguments
    /// * `exn` - Raised exception [`VmValue`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on handler invocation failure.
    pub(crate) fn raise_exception(&mut self, exn: VmValue) -> OlangResult<()> {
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
                let outer_hooks = extract_outer_hooks_after_marker(
                    self.state.frames.get(frame_depth),
                    &PostReturnHook::CompleteEffectBody,
                );
                self.state.frames.truncate(frame_depth);
                self.state.stack.truncate(stack_depth);
                self.apply_callable_with_hooks(exnc, vec![exn], outer_hooks)
            }
            HandlerEntry::ShallowEffect {
                frame_depth,
                stack_depth,
                exnc,
                ..
            } => {
                let outer_hooks = extract_outer_hooks_after_marker(
                    self.state.frames.get(frame_depth),
                    &PostReturnHook::CompleteShallowBody,
                );
                self.state.frames.truncate(frame_depth);
                self.state.stack.truncate(stack_depth);
                self.apply_callable_with_hooks(exnc, vec![exn], outer_hooks)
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

    /// Performs an algebraic effect `eff_val`, capturing a deep or shallow continuation up to the nearest effect handler.
    ///
    /// # Arguments
    /// * `eff_val` - Performed effect value.
    /// * `existing_cont` - `Some(cont_id)` when forwarding an unhandled deep effect outward, `None` on initial `perform`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on continuation capture or handler error.
    fn perform_effect(
        &mut self,
        eff_val: VmValue,
        existing_cont: Option<HeapId>,
    ) -> OlangResult<()> {
        let Some((h_pos, kind)) = self
            .state
            .handlers
            .iter()
            .enumerate()
            .rev()
            .find_map(|(idx, h)| h.as_effect_handler().map(|k| (idx, k)))
        else {
            return self.raise_exception(make_unary_exn("Unhandled", eff_val));
        };
        let (frame_depth, stack_depth, effc, style) = match kind {
            EffectHandlerKind::Shallow {
                frame_depth,
                stack_depth,
                clauses,
            } => {
                return self.perform_shallow_effect(
                    h_pos,
                    (frame_depth, stack_depth),
                    clauses,
                    eff_val,
                );
            }
            EffectHandlerKind::Deep {
                frame_depth,
                stack_depth,
                effc,
                style,
            } => (frame_depth, stack_depth, effc, style),
        };

        let mut new_handlers: Vec<HandlerEntry> = self.state.handlers.drain(h_pos..).collect();
        let mut new_frames: Vec<CallFrame> = self.state.frames.drain(frame_depth..).collect();
        for f in &mut new_frames {
            f.stack_base = f.stack_base.saturating_sub(stack_depth);
        }
        let mut new_stack: Vec<VmValue> = self.state.stack.drain(stack_depth..).collect();
        rebase_drained_handlers(&mut new_handlers, frame_depth, stack_depth);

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

    /// Captures a single-handler shallow fiber up to `handlers[h_pos]` without keeping the shallow handler inside the continuation.
    ///
    /// # Arguments
    /// * `h_pos` - Index of [`HandlerEntry::ShallowEffect`] on `self.state.handlers`.
    /// * `depths` - `(frame_depth, stack_depth)` of the shallow fiber root.
    /// * `clauses` - Consumed `(retc, exnc, effc)` triple.
    /// * `eff_val` - Performed algebraic effect value.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on handler invocation error.
    fn perform_shallow_effect(
        &mut self,
        h_pos: usize,
        depths: (usize, usize),
        clauses: (VmValue, VmValue, VmValue),
        eff_val: VmValue,
    ) -> OlangResult<()> {
        let (frame_depth, stack_depth) = depths;
        let (retc, exnc, effc) = clauses;
        let mut drained_handlers: Vec<HandlerEntry> =
            self.state.handlers.drain(h_pos..).skip(1).collect();
        let mut new_frames: Vec<CallFrame> = self.state.frames.drain(frame_depth..).collect();
        for f in &mut new_frames {
            f.stack_base = f.stack_base.saturating_sub(stack_depth);
        }
        let outer_hooks: Vec<PostReturnHook> = new_frames
            .first_mut()
            .and_then(|root_frame| {
                root_frame
                    .post_return
                    .iter()
                    .position(|hk| matches!(hk, PostReturnHook::CompleteShallowBody))
                    .map(|pos| root_frame.post_return.drain(pos..).skip(1).collect())
            })
            .unwrap_or_default();
        let new_stack: Vec<VmValue> = self.state.stack.drain(stack_depth..).collect();
        rebase_drained_handlers(&mut drained_handlers, frame_depth, stack_depth);
        let cont_id = self.alloc_heap(HeapCell::ShallowContinuation(ShallowFiberState::Suspended(
            CapturedContinuation {
                resumed: false,
                frames: new_frames,
                stack: new_stack,
                handlers: drained_handlers,
            },
        )));
        let mut hooks = vec![PostReturnHook::UnwrapShallowEffectResult {
            eff_val: eff_val.clone(),
            cont_id,
            shallow_clauses: (retc, exnc, effc.clone()),
        }];
        hooks.extend(outer_hooks);
        self.apply_callable_with_hooks(effc, vec![eff_val], hooks)
    }

    /// Extracts `(retc, exnc, effc)` from an `Effect` handler record argument.
    ///
    /// # Arguments
    /// * `arg` - Candidate `VmValue::Record` argument.
    ///
    /// # Returns
    /// Cloned `(retc, exnc, effc)` triple.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `arg` is not a valid handler record containing all 3 fields.
    fn extract_full_effect_handler_record(
        &self,
        arg: Option<&VmValue>,
    ) -> OlangResult<(VmValue, VmValue, VmValue)> {
        let Some(&VmValue::Record(hid)) = arg else {
            return Err(bc_err("olangrun", "expected effect handler record"));
        };
        let Some(((retc, exnc), effc)) = self
            .heap_record(hid)
            .and_then(|m| m.get("retc").zip(m.get("exnc")).zip(m.get("effc")))
        else {
            return Err(vm_err("incomplete effect handler record"));
        };
        Ok((retc.clone(), exnc.clone(), effc.clone()))
    }

    /// Implements `Effect.Shallow.continue_with` (`Ok(val)`) and `Effect.Shallow.discontinue_with` (`Err(exn)`).
    ///
    /// # Arguments
    /// * `args` - `[shallow_cont, val_or_exn, handler_record]`.
    /// * `is_discontinue` - `true` for `discontinue_with`, `false` for `continue_with`.
    /// * `outer_hooks` - Post-return hooks from caller.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid continuation or handler record.
    fn invoke_shallow_resume_with(
        &mut self,
        args: &[VmValue],
        is_discontinue: bool,
        outer_hooks: Vec<PostReturnHook>,
    ) -> OlangResult<()> {
        let Some(&VmValue::ShallowCont(cid)) = args.first() else {
            return Err(bc_err(
                "olangrun",
                "Effect.Shallow expected shallow continuation",
            ));
        };
        let payload = args.get(1).cloned().unwrap_or(VmValue::Unit);
        let (retc, exnc, effc) = self.extract_full_effect_handler_record(args.get(2))?;

        let slot = self
            .heap_shallow_cont_mut(cid)
            .ok_or("expected Effect.Shallow.continuation")
            .map_err(vm_err)?;
        let taken_state = std::mem::replace(slot, ShallowFiberState::Consumed);
        match taken_state {
            ShallowFiberState::Consumed => {
                self.raise_exception(make_nullary_exn("Continuation_already_resumed"))
            }
            ShallowFiberState::Unstarted(body_fn) => {
                if is_discontinue {
                    return self.apply_callable_with_hooks(exnc, vec![payload], outer_hooks);
                }
                self.state.handlers.push(HandlerEntry::ShallowEffect {
                    frame_depth: self.state.frames.len(),
                    stack_depth: self.state.stack.len(),
                    retc,
                    exnc,
                    effc,
                });
                let mut hooks = vec![PostReturnHook::CompleteShallowBody];
                hooks.extend(outer_hooks);
                self.apply_callable_with_hooks(body_fn, vec![payload], hooks)
            }
            ShallowFiberState::Suspended(mut captured) => {
                let base_frames = self.state.frames.len();
                let base_stack = self.state.stack.len();
                self.state.handlers.push(HandlerEntry::ShallowEffect {
                    frame_depth: base_frames,
                    stack_depth: base_stack,
                    retc,
                    exnc,
                    effc,
                });
                let _ = captured.frames.first_mut().map(|root_frame| {
                    root_frame
                        .post_return
                        .push(PostReturnHook::CompleteShallowBody);
                    root_frame.post_return.extend(outer_hooks);
                });
                for mut h in captured.handlers {
                    shift_handler(&mut h, base_frames, base_stack);
                    self.state.handlers.push(h);
                }
                self.state.stack.extend(captured.stack);
                for mut f in captured.frames {
                    f.stack_base = f.stack_base.saturating_add(base_stack);
                    self.state.frames.push(f);
                }
                if is_discontinue {
                    self.raise_exception(payload)
                } else {
                    self.state.stack.push(payload);
                    Ok(())
                }
            }
        }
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
    pub(crate) fn advance_printf(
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
            PrintfDest::WriteOutChannel(fd) => {
                self.write_to_out_channel(i64::from(fd), rendered.as_bytes());
                VmValue::Unit
            }
            PrintfDest::WriteBuffer(bhid) => {
                let _ = self
                    .heap_bytes_mut(bhid)
                    .map(|buf| buf.extend_from_slice(rendered.as_bytes()));
                VmValue::Unit
            }
            PrintfDest::WriteStrFormatter => {
                self.state.str_formatter_buf.push_str(&rendered);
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
        if let Some(rest) = name.strip_prefix("dllib:") {
            return self.invoke_dllib_symbol(rest, &args, &hooks);
        }
        if let Some(bop) = builtin_binary_op(name) {
            return self.invoke_binary_op_builtin(bop, &args, &hooks);
        }
        if name == "@" {
            return self.invoke_list_append_builtin(&args, &hooks);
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
            "Effect.Shallow.fiber" => {
                let f = args.into_iter().next().unwrap_or(VmValue::Unit);
                let hid = self.alloc_heap(HeapCell::ShallowContinuation(
                    ShallowFiberState::Unstarted(f),
                ));
                self.process_post_return_hooks(VmValue::ShallowCont(hid), &hooks)
            }
            "Effect.Shallow.continue_with" => self.invoke_shallow_resume_with(&args, false, hooks),
            "Effect.Shallow.discontinue_with" => {
                self.invoke_shallow_resume_with(&args, true, hooks)
            }
            "Lazy.force" => self.invoke_lazy_force_builtin(args, hooks),
            "Printf.sprintf" => self.start_printf(PrintfDest::ReturnString, &args, &hooks),
            "Printf.printf" => self.start_printf(PrintfDest::WriteStdout, &args, &hooks),
            "Printf.eprintf" => self.start_printf(PrintfDest::WriteStderr, &args, &hooks),
            _ => self.invoke_leaf_stdlib_builtin(name, &args, &hooks),
        }
    }

    /// Invokes a dynamically resolved `-dllib` symbol (`dllib:<sym>:<addr>`).
    ///
    /// # Arguments
    /// * `rest` - `<sym>:<addr>` suffix.
    /// * `args` - Call arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Propagates host callback errors.
    fn invoke_dllib_symbol(
        &mut self,
        rest: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let _ = rest;
        let res = args.first().cloned().unwrap_or(VmValue::Unit);
        self.process_post_return_hooks(res, hooks)
    }

    /// Invokes a first-class binary operator builtin (`+`, `/`, `=`, `compare`, ...).
    ///
    /// # Arguments
    /// * `bop` - [`BinaryOp`].
    /// * `args` - `[lhs, rhs]`.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Propagates type mismatch errors.
    fn invoke_binary_op_builtin(
        &mut self,
        bop: BinaryOp,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let lhs = args.first().unwrap_or(&VmValue::Unit);
        let rhs = args.get(1).unwrap_or(&VmValue::Unit);
        if matches!(bop, BinaryOp::DivInt | BinaryOp::ModInt) && matches!(rhs, VmValue::Int(0)) {
            return self.raise_exception(make_nullary_exn("Division_by_zero"));
        }
        match eval_binary_op_checked(bop, lhs, rhs, &self.state.heap) {
            Ok(Ok(v)) => self.process_post_return_hooks(v, hooks),
            Ok(Err(FunctionalCompareError)) => self.raise_invalid_arg("compare: functional value"),
            Err(e) => Err(e),
        }
    }

    /// Invokes `@` (`Stdlib.(@)` list concatenation).
    ///
    /// # Arguments
    /// * `args` - `[left_list, right_list]`.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Propagates post-return hook errors.
    fn invoke_list_append_builtin(
        &mut self,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let mut left =
            collect_list_elements(args.first().unwrap_or(&VmValue::Unit)).unwrap_or_default();
        let right = args.get(1).cloned().unwrap_or_else(|| VmValue::Variant {
            tag: String::from("[]"),
            payload: None,
        });
        let mut acc = right;
        while let Some(elem) = left.pop() {
            acc = VmValue::Variant {
                tag: String::from("::"),
                payload: Some(Box::new(VmValue::Tuple(vec![elem, acc]))),
            };
        }
        self.process_post_return_hooks(acc, hooks)
    }

    /// Invokes `Lazy.force` on a lazy cell or already-evaluated value.
    ///
    /// # Arguments
    /// * `args` - `[lazy_val]`.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid lazy cell.
    fn invoke_lazy_force_builtin(
        &mut self,
        args: Vec<VmValue>,
        hooks: Vec<PostReturnHook>,
    ) -> OlangResult<()> {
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
        let clauses = self.extract_full_effect_handler_record(args.get(2))?;
        self.install_and_run_effect_handler(f, x, clauses, EffcStyle::OptionContFn, hooks)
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
        let effc = self
            .heap_record(hid)
            .and_then(|m| m.get("effc").cloned())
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
                VmValue::Float(lossless_i64_to_f64(n))
            }
            "int_of_float" => {
                let f = extract_float(args.first())?;
                VmValue::Int(truncate_f64_to_i64(f))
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
                let Ok(ord) = structural_compare(&a, &b, &self.state.heap, FloatNanPolicy::Ieee754)
                else {
                    return self.raise_invalid_arg("compare: functional value");
                };
                if matches!(ord, StructuralOrdering::Less | StructuralOrdering::Equal) {
                    a
                } else {
                    b
                }
            }
            "max" => {
                let a = args.first().cloned().unwrap_or(VmValue::Unit);
                let b = args.get(1).cloned().unwrap_or(VmValue::Unit);
                let Ok(ord) = structural_compare(&a, &b, &self.state.heap, FloatNanPolicy::Ieee754)
                else {
                    return self.raise_invalid_arg("compare: functional value");
                };
                if matches!(ord, StructuralOrdering::Greater | StructuralOrdering::Equal) {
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
            _ => return self.invoke_ref_and_atomic_cell_builtin(name, args, hooks),
        };
        self.process_post_return_hooks(res, hooks)
    }

    /// Executes `ref`, `Atomic`, and OCaml 5.4+ `Atomic.Loc` mutable cell builtins.
    ///
    /// # Arguments
    /// * `name` - Builtin identifier.
    /// * `args` - Exact arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid target cells or arguments.
    fn invoke_ref_and_atomic_cell_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let res = match name {
            "ref" | "Atomic.make" => {
                let mut m = BTreeMap::new();
                m.insert(
                    String::from("contents"),
                    args.first().cloned().unwrap_or(VmValue::Unit),
                );
                VmValue::Record(self.alloc_heap(HeapCell::Record(m)))
            }
            "!" | "Atomic.get" => {
                let Some((hid, field)) = resolve_atomic_cell_target(args.first()) else {
                    return Err(bc_err("olangrun", "deref expected ref or atomic loc"));
                };
                self.heap_record(hid)
                    .and_then(|m| m.get(&field).cloned())
                    .unwrap_or(VmValue::Unit)
            }
            ":=" | "Atomic.set" => {
                let Some((hid, field)) = resolve_atomic_cell_target(args.first()) else {
                    return Err(bc_err("olangrun", "assign expected ref or atomic loc"));
                };
                let v = args.get(1).cloned().unwrap_or(VmValue::Unit);
                let _ = self.heap_record_mut(hid).map(|m| m.insert(field, v));
                VmValue::Unit
            }
            "Atomic.exchange" => {
                let Some((hid, field)) = resolve_atomic_cell_target(args.first()) else {
                    return Err(bc_err("olangrun", "exchange expected atomic cell"));
                };
                let v = args.get(1).cloned().unwrap_or(VmValue::Unit);
                self.heap_record_mut(hid)
                    .and_then(|m| m.insert(field, v))
                    .unwrap_or(VmValue::Unit)
            }
            "Atomic.compare_and_set" => {
                let Some((hid, field)) = resolve_atomic_cell_target(args.first()) else {
                    return Err(bc_err("olangrun", "compare_and_set expected atomic cell"));
                };
                let seen = args.get(1).cloned().unwrap_or(VmValue::Unit);
                let next = args.get(2).cloned().unwrap_or(VmValue::Unit);
                let cur = self
                    .heap_record(hid)
                    .and_then(|m| m.get(&field).cloned())
                    .unwrap_or(VmValue::Unit);
                let matched = phys_equal_values(&cur, &seen);
                if matched {
                    let _ = self.heap_record_mut(hid).map(|m| m.insert(field, next));
                }
                VmValue::Bool(matched)
            }
            "Atomic.fetch_and_add" => {
                let Some((hid, field)) = resolve_atomic_cell_target(args.first()) else {
                    return Err(bc_err("olangrun", "fetch_and_add expected atomic int cell"));
                };
                let delta = extract_int(args.get(1))?;
                let mut prev = 0_i64;
                let _ = self
                    .heap_record_mut(hid)
                    .and_then(|m| m.get_mut(&field))
                    .map(|slot| {
                        if let VmValue::Int(cur) = slot {
                            prev = *cur;
                            *cur = cur.wrapping_add(delta);
                        }
                    });
                VmValue::Int(prev)
            }
            "incr" | "decr" => {
                let delta: i64 = if name == "incr" { 1 } else { -1 };
                let Some((hid, field)) = resolve_atomic_cell_target(args.first()) else {
                    return Err(bc_err("olangrun", "incr/decr expected int ref"));
                };
                let _ = self
                    .heap_record_mut(hid)
                    .and_then(|m| m.get_mut(&field))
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
            _ => {
                if try_invoke_extra_seq_builtin(self, name, args, hooks)? {
                    return Ok(());
                }
                return self.invoke_extended_stdlib_builtin(name, args, hooks);
            }
        };
        self.process_post_return_hooks(res, hooks)
    }
}

/// Extracts outer post-return hooks following `marker` on `root_frame`, if present.
///
/// # Arguments
/// * `root_frame` - Delimited handler root [`CallFrame`].
/// * `marker` - Marker hook (`CompleteEffectBody` or `CompleteShallowBody`).
///
/// # Returns
/// Trailing [`PostReturnHook`] vector following `marker`.
fn extract_outer_hooks_after_marker(
    root_frame: Option<&CallFrame>,
    marker: &PostReturnHook,
) -> Vec<PostReturnHook> {
    root_frame
        .and_then(|frame| {
            frame
                .post_return
                .iter()
                .position(|hk| hk == marker)
                .and_then(|pos| frame.post_return.get(pos.saturating_add(1)..))
        })
        .unwrap_or(&[])
        .to_vec()
}

/// Rebases `frame_depth` and `stack_depth` of drained handlers relative to `(frame_base, stack_base)`.
///
/// # Arguments
/// * `handlers` - Captured handler slice.
/// * `frame_base` - Base frame index subtracted from each handler.
/// * `stack_base` - Base stack index subtracted from each handler.
fn rebase_drained_handlers(handlers: &mut [HandlerEntry], frame_base: usize, stack_base: usize) {
    for h in handlers {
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
            }
            | HandlerEntry::ShallowEffect {
                frame_depth,
                stack_depth,
                ..
            } => {
                *frame_depth = frame_depth.saturating_sub(frame_base);
                *stack_depth = stack_depth.saturating_sub(stack_base);
            }
        }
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
        }
        | HandlerEntry::ShallowEffect {
            frame_depth,
            stack_depth,
            ..
        } => {
            *frame_depth = frame_depth.saturating_add(frame_offset);
            *stack_depth = stack_depth.saturating_add(stack_offset);
        }
    }
}

/// Constructs a nullary standard exception [`VmValue`].
///
/// # Arguments
/// * `tag` - Exception constructor name.
///
/// # Returns
/// [`VmValue::ExtVariant`] carrying its canonical built-in [`ExtCtorId`].
pub(crate) fn make_nullary_exn(tag: &str) -> VmValue {
    let id = canonical_builtin_ext_id(tag).unwrap_or(ExtCtorId(0));
    VmValue::ExtVariant {
        tag: tag.to_owned(),
        id,
        payload: None,
    }
}

/// Constructs a unary standard exception [`VmValue`].
///
/// # Arguments
/// * `tag` - Exception constructor name.
/// * `arg` - Exception payload.
///
/// # Returns
/// [`VmValue::ExtVariant`] carrying its canonical built-in [`ExtCtorId`].
pub(crate) fn make_unary_exn(tag: &str, arg: VmValue) -> VmValue {
    let id = canonical_builtin_ext_id(tag).unwrap_or(ExtCtorId(0));
    VmValue::ExtVariant {
        tag: tag.to_owned(),
        id,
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
    str_m.insert(
        String::from("capitalize_ascii"),
        make_builtin("String.capitalize_ascii", 1),
    );
    str_m.insert(String::from("contains"), make_builtin("String.contains", 2));
    str_m.insert(
        String::from("index_opt"),
        make_builtin("String.index_opt", 2),
    );
    str_m.insert(
        String::from("split_on_char"),
        make_builtin("String.split_on_char", 2),
    );
    str_m.insert(
        String::from("starts_with"),
        make_builtin("String.starts_with", 2),
    );
    str_m.insert(
        String::from("ends_with"),
        make_builtin("String.ends_with", 2),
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
    bytes_m.insert(String::from("make"), make_builtin("Bytes.make", 2));
    bytes_m.insert(String::from("copy"), make_builtin("Bytes.copy", 1));
    bytes_m.insert(
        String::from("sub_string"),
        make_builtin("Bytes.sub_string", 3),
    );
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

    register_native_lazy_atomic_effect_modules(globals);
}

/// Resolves an `Atomic.t` (`VmValue::Record(hid)`) or `[%atomic.loc r.f]` (`(Record(hid), String(f))`) target.
///
/// # Arguments
/// * `target` - First argument passed to a `ref` / `Atomic` / `Atomic.Loc` builtin.
///
/// # Returns
/// `Some((heap_id, field_name))` when `target` is a mutable record cell or field location.
fn resolve_atomic_cell_target(target: Option<&VmValue>) -> Option<(HeapId, String)> {
    match target {
        Some(VmValue::Record(hid)) => Some((*hid, String::from("contents"))),
        Some(VmValue::Tuple(pair)) => match (pair.first(), pair.get(1)) {
            (Some(VmValue::Record(hid)), Some(VmValue::String(fname))) => {
                Some((*hid, fname.clone()))
            }
            _ => None,
        },
        _ => None,
    }
}

/// Registers `Lazy`, `Atomic` (including OCaml 5.4+ `Atomic.Loc`), and `Effect` (`Deep` + `Shallow`) modules into `globals`.
///
/// # Arguments
/// * `globals` - Target shared global map.
fn register_native_lazy_atomic_effect_modules(globals: &mut BTreeMap<String, VmValue>) {
    let mut lazy_m = BTreeMap::new();
    lazy_m.insert(String::from("force"), make_builtin("Lazy.force", 1));
    globals.insert(String::from("Lazy"), VmValue::Module(lazy_m));

    let mut loc_m = BTreeMap::new();
    loc_m.insert(String::from("get"), make_builtin("Atomic.get", 1));
    loc_m.insert(String::from("set"), make_builtin("Atomic.set", 2));
    loc_m.insert(String::from("exchange"), make_builtin("Atomic.exchange", 2));
    loc_m.insert(
        String::from("compare_and_set"),
        make_builtin("Atomic.compare_and_set", 3),
    );
    loc_m.insert(
        String::from("fetch_and_add"),
        make_builtin("Atomic.fetch_and_add", 2),
    );
    loc_m.insert(String::from("incr"), make_builtin("incr", 1));
    loc_m.insert(String::from("decr"), make_builtin("decr", 1));

    let mut atomic_m = loc_m.clone();
    atomic_m.insert(String::from("make"), make_builtin("Atomic.make", 1));
    atomic_m.insert(
        String::from("make_contended"),
        make_builtin("Atomic.make", 1),
    );
    atomic_m.insert(String::from("Loc"), VmValue::Module(loc_m));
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
    let mut shallow_m = BTreeMap::new();
    shallow_m.insert(
        String::from("fiber"),
        make_builtin("Effect.Shallow.fiber", 1),
    );
    shallow_m.insert(
        String::from("continue_with"),
        make_builtin("Effect.Shallow.continue_with", 3),
    );
    shallow_m.insert(
        String::from("discontinue_with"),
        make_builtin("Effect.Shallow.discontinue_with", 3),
    );
    let mut eff_m = BTreeMap::new();
    eff_m.insert(String::from("perform"), make_builtin("Effect.perform", 1));
    eff_m.insert(String::from("Deep"), VmValue::Module(deep_m));
    eff_m.insert(String::from("Shallow"), VmValue::Module(shallow_m));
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
        BcConst::Int32(n) => VmValue::Int32(*n),
        BcConst::Int64(n) => VmValue::Int64(*n),
        BcConst::Nativeint(n) => VmValue::Nativeint(*n),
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
        (UnaryOp::NegInt, VmValue::Int32(n)) => Ok(VmValue::Int32(n.wrapping_neg())),
        (UnaryOp::NegInt, VmValue::Int64(n)) => Ok(VmValue::Int64(n.wrapping_neg())),
        (UnaryOp::NegInt, VmValue::Nativeint(n)) => Ok(VmValue::Nativeint(n.wrapping_neg())),
        (UnaryOp::NegFloat, VmValue::Float(f)) => Ok(VmValue::Float(-*f)),
        (UnaryOp::BoolNot, VmValue::Bool(b)) => Ok(VmValue::Bool(!*b)),
        _ => Err(bc_err("olangrun", "type mismatch in UnaryOp")),
    }
}

/// Evaluates a non-zero-checked [`BinaryOp`] over `(lhs, rhs)` using IEEE-754 `NaN` semantics for
/// `=`, `<>`, `<`, `<=`, `>`, `>=` and OCaml total ordering (`NaN == NaN`, `NaN < -infinity`) for `compare`,
/// returning `Ok(Err(FunctionalCompareError))` when structural comparison encounters a functional value.
///
/// # Arguments
/// * `op` - [`BinaryOp`].
/// * `lhs` - Left operand.
/// * `rhs` - Right operand.
/// * `heap` - VM [`CowHeap`] for structural comparison of records/arrays.
///
/// # Returns
/// `Ok(Ok(VmValue))` on value result, `Ok(Err(FunctionalCompareError))` on functional comparison.
///
/// # Errors
/// Returns [`olang_error::OlangError::BytecodeExecution`] on primitive type mismatch.
fn eval_binary_op_checked(
    op: BinaryOp,
    lhs: &VmValue,
    rhs: &VmValue,
    heap: &CowHeap,
) -> OlangResult<Result<VmValue, FunctionalCompareError>> {
    let val = match op {
        BinaryOp::AddInt => {
            VmValue::Int(extract_int(Some(lhs))?.wrapping_add(extract_int(Some(rhs))?))
        }
        BinaryOp::SubInt => {
            VmValue::Int(extract_int(Some(lhs))?.wrapping_sub(extract_int(Some(rhs))?))
        }
        BinaryOp::MulInt => {
            VmValue::Int(extract_int(Some(lhs))?.wrapping_mul(extract_int(Some(rhs))?))
        }
        BinaryOp::DivInt => VmValue::Int(
            extract_int(Some(lhs))?
                .checked_div(extract_int(Some(rhs))?)
                .unwrap_or(0),
        ),
        BinaryOp::ModInt => VmValue::Int(
            extract_int(Some(lhs))?
                .checked_rem(extract_int(Some(rhs))?)
                .unwrap_or(0),
        ),
        BinaryOp::BitAnd => VmValue::Int(extract_int(Some(lhs))? & extract_int(Some(rhs))?),
        BinaryOp::BitOr => VmValue::Int(extract_int(Some(lhs))? | extract_int(Some(rhs))?),
        BinaryOp::BitXor => VmValue::Int(extract_int(Some(lhs))? ^ extract_int(Some(rhs))?),
        BinaryOp::Shl => {
            let a = extract_int(Some(lhs))?;
            let shift = u32::try_from(extract_int(Some(rhs))? & 63).unwrap_or(0);
            VmValue::Int(a.wrapping_shl(shift))
        }
        BinaryOp::Lshr => {
            let ua = u64::from_ne_bytes(extract_int(Some(lhs))?.to_ne_bytes());
            let shift = u32::try_from(extract_int(Some(rhs))? & 63).unwrap_or(0);
            VmValue::Int(i64::from_ne_bytes(ua.wrapping_shr(shift).to_ne_bytes()))
        }
        BinaryOp::Ashr => {
            let a = extract_int(Some(lhs))?;
            let shift = u32::try_from(extract_int(Some(rhs))? & 63).unwrap_or(0);
            VmValue::Int(a.wrapping_shr(shift))
        }
        BinaryOp::AddFloat => VmValue::Float(extract_float(Some(lhs))? + extract_float(Some(rhs))?),
        BinaryOp::SubFloat => VmValue::Float(extract_float(Some(lhs))? - extract_float(Some(rhs))?),
        BinaryOp::MulFloat => VmValue::Float(extract_float(Some(lhs))? * extract_float(Some(rhs))?),
        BinaryOp::DivFloat => VmValue::Float(extract_float(Some(lhs))? / extract_float(Some(rhs))?),
        BinaryOp::PowFloat => {
            VmValue::Float(extract_float(Some(lhs))?.powf(extract_float(Some(rhs))?))
        }
        BinaryOp::ConcatStr => {
            let mut s = extract_str(Some(lhs))?;
            s.push_str(&extract_str(Some(rhs))?);
            VmValue::String(s)
        }
        BinaryOp::PhysEq => VmValue::Bool(phys_equal_values(lhs, rhs)),
        BinaryOp::PhysNe => VmValue::Bool(!phys_equal_values(lhs, rhs)),
        BinaryOp::Compare => return Ok(eval_total_compare_op(lhs, rhs, heap)),
        BinaryOp::Eq => return Ok(eval_ieee_rel_op(IeeeRelOp::Eq, lhs, rhs, heap)),
        BinaryOp::Ne => return Ok(eval_ieee_rel_op(IeeeRelOp::Ne, lhs, rhs, heap)),
        BinaryOp::Lt => return Ok(eval_ieee_rel_op(IeeeRelOp::Lt, lhs, rhs, heap)),
        BinaryOp::Le => return Ok(eval_ieee_rel_op(IeeeRelOp::Le, lhs, rhs, heap)),
        BinaryOp::Gt => return Ok(eval_ieee_rel_op(IeeeRelOp::Gt, lhs, rhs, heap)),
        BinaryOp::Ge => return Ok(eval_ieee_rel_op(IeeeRelOp::Ge, lhs, rhs, heap)),
    };
    Ok(Ok(val))
}

/// Strongly typed IEEE-754 structural relational operator kind.
#[derive(Clone, Copy)]
enum IeeeRelOp {
    /// Structural `=` (`NaN = NaN -> false`).
    Eq,
    /// Structural `<>` (`NaN <> NaN -> true`).
    Ne,
    /// Structural `<`.
    Lt,
    /// Structural `<=`.
    Le,
    /// Structural `>`.
    Gt,
    /// Structural `>=`.
    Ge,
}

/// Evaluates `Stdlib.compare` under [`FloatNanPolicy::TotalOrder`] (`NaN == NaN`, `NaN < -infinity`).
///
/// # Arguments
/// * `lhs` - Left operand.
/// * `rhs` - Right operand.
/// * `heap` - VM [`CowHeap`].
///
/// # Returns
/// `Ok(VmValue::Int(-1 | 0 | 1))` or `Err(FunctionalCompareError)`.
///
/// # Errors
/// Returns [`FunctionalCompareError`] when comparing closures, builtins, or continuations.
fn eval_total_compare_op(
    lhs: &VmValue,
    rhs: &VmValue,
    heap: &CowHeap,
) -> Result<VmValue, FunctionalCompareError> {
    let ord = structural_compare(lhs, rhs, heap, FloatNanPolicy::TotalOrder)?;
    let code: i64 = match ord {
        StructuralOrdering::Less | StructuralOrdering::Unordered => -1,
        StructuralOrdering::Equal => 0,
        StructuralOrdering::Greater => 1,
    };
    Ok(VmValue::Int(code))
}

/// Evaluates structural relational operators under [`FloatNanPolicy::Ieee754`].
///
/// # Arguments
/// * `op` - [`IeeeRelOp`].
/// * `lhs` - Left operand.
/// * `rhs` - Right operand.
/// * `heap` - VM [`CowHeap`].
///
/// # Returns
/// `Ok(VmValue::Bool)` or `Err(FunctionalCompareError)`.
///
/// # Errors
/// Returns [`FunctionalCompareError`] when comparing closures, builtins, or continuations.
fn eval_ieee_rel_op(
    op: IeeeRelOp,
    lhs: &VmValue,
    rhs: &VmValue,
    heap: &CowHeap,
) -> Result<VmValue, FunctionalCompareError> {
    let ord = structural_compare(lhs, rhs, heap, FloatNanPolicy::Ieee754)?;
    let b = match op {
        IeeeRelOp::Eq => ord == StructuralOrdering::Equal,
        IeeeRelOp::Ne => ord != StructuralOrdering::Equal,
        IeeeRelOp::Lt => ord == StructuralOrdering::Less,
        IeeeRelOp::Le => matches!(ord, StructuralOrdering::Less | StructuralOrdering::Equal),
        IeeeRelOp::Gt => ord == StructuralOrdering::Greater,
        IeeeRelOp::Ge => matches!(ord, StructuralOrdering::Greater | StructuralOrdering::Equal),
    };
    Ok(VmValue::Bool(b))
}

/// Recursively tests whether `val` matches `pat`, collecting `(slot, VmValue)` bindings.
///
/// # Arguments
/// * `pat` - Compiled [`BcPattern`].
/// * `val` - Scrutinee [`VmValue`].
/// * `heap` - VM [`CowHeap`] for record/array matching.
/// * `locals` - Active frame locals for generative [`BcPattern::ExtVariant`] constructor descriptors.
/// * `out` - Output binding list (rolled back automatically on failed sub-branches).
///
/// # Returns
/// `true` iff `pat` matches `val`.
fn match_pattern(
    pat: &BcPattern,
    val: &VmValue,
    heap: &CowHeap,
    locals: &[VmValue],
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
            if match_pattern(inner, val, heap, locals, out) {
                out.push((*slot, val.clone()));
                true
            } else {
                out.truncate(mark);
                false
            }
        }
        BcPattern::Const(c) => {
            structural_compare(val, &const_to_value(c), heap, FloatNanPolicy::Ieee754)
                == Ok(StructuralOrdering::Equal)
        }
        BcPattern::Interval(lo, hi) => {
            matches!(
                structural_compare(val, &const_to_value(lo), heap, FloatNanPolicy::Ieee754),
                Ok(StructuralOrdering::Greater | StructuralOrdering::Equal)
            ) && matches!(
                structural_compare(val, &const_to_value(hi), heap, FloatNanPolicy::Ieee754),
                Ok(StructuralOrdering::Less | StructuralOrdering::Equal)
            )
        }
        BcPattern::Tuple(subs) => {
            let VmValue::Tuple(items) = val else {
                return false;
            };
            match_pattern_slice(subs, items, heap, locals, out)
        }
        BcPattern::Variant { tag, payload } => {
            match_variant_pattern(tag, payload.as_deref(), val, heap, locals, out)
        }
        BcPattern::ExtVariant {
            tag,
            ctor_slot,
            payload,
        } => match_ext_variant_pattern(tag, *ctor_slot, payload.as_deref(), val, heap, locals, out),
        BcPattern::Record(rfields) => match_record_pattern(rfields, val, heap, locals, out),
        BcPattern::Array(subs) => {
            let VmValue::Array(hid) = val else {
                return false;
            };
            let Some(HeapCell::Array(elems)) =
                heap.get(usize::try_from(hid.0).unwrap_or(usize::MAX))
            else {
                return false;
            };
            match_pattern_slice(subs, elems, heap, locals, out)
        }
        BcPattern::Or(left, right) => {
            let mark = out.len();
            if match_pattern(left, val, heap, locals, out) {
                true
            } else {
                out.truncate(mark);
                match_pattern(right, val, heap, locals, out)
            }
        }
    }
}

/// Matches a standard [`BcPattern::Variant`] constructor against `val`.
///
/// # Arguments
/// * `tag` - Expected constructor tag.
/// * `payload` - Expected sub-pattern.
/// * `val` - Scrutinee value.
/// * `heap` - VM [`CowHeap`].
/// * `locals` - Active frame locals.
/// * `out` - Output bindings.
///
/// # Returns
/// `true` iff `val` matches `(tag, payload)`.
fn match_variant_pattern(
    tag: &str,
    payload: Option<&BcPattern>,
    val: &VmValue,
    heap: &CowHeap,
    locals: &[VmValue],
    out: &mut Vec<(u16, VmValue)>,
) -> bool {
    if let VmValue::Variant {
        tag: vtag,
        payload: vpay,
    } = val
    {
        tag == vtag && match_opt_subpattern(payload, vpay.as_deref(), heap, locals, out)
    } else if let VmValue::ExtVariant {
        tag: vtag,
        id,
        payload: vpay,
    } = val
    {
        id.0 < FIRST_GENERATIVE_EXT_CTOR_ID
            && tag == vtag
            && match_opt_subpattern(payload, vpay.as_deref(), heap, locals, out)
    } else {
        false
    }
}

/// Matches an optional constructor sub-pattern against an optional value payload.
///
/// # Arguments
/// * `sub` - Expected sub-pattern (`None` for nullary constructors).
/// * `vpay` - Runtime payload (`None` for nullary values).
/// * `heap` - VM [`CowHeap`].
/// * `locals` - Active frame locals.
/// * `out` - Output bindings.
///
/// # Returns
/// `true` iff arity and sub-pattern match.
fn match_opt_subpattern(
    sub: Option<&BcPattern>,
    vpay: Option<&VmValue>,
    heap: &CowHeap,
    locals: &[VmValue],
    out: &mut Vec<(u16, VmValue)>,
) -> bool {
    match (sub, vpay) {
        (None, None) => true,
        (Some(sp), Some(vp)) => match_pattern(sp, vp, heap, locals, out),
        (None, Some(_)) | (Some(_), None) => false,
    }
}

/// Matches a generative [`BcPattern::ExtVariant`] by comparing the expected [`ExtCtorId`] in `locals[ctor_slot]`.
///
/// # Arguments
/// * `tag` - Constructor display name.
/// * `ctor_slot` - Local slot holding the expected [`VmValue::ExtCtor`].
/// * `payload` - Optional sub-pattern.
/// * `val` - Scrutinee value.
/// * `heap` - VM [`CowHeap`].
/// * `locals` - Active frame locals.
/// * `out` - Output bindings.
///
/// # Returns
/// `true` iff generative [`ExtCtorId`] and payload match.
fn match_ext_variant_pattern(
    tag: &str,
    ctor_slot: u16,
    payload: Option<&BcPattern>,
    val: &VmValue,
    heap: &CowHeap,
    locals: &[VmValue],
    out: &mut Vec<(u16, VmValue)>,
) -> bool {
    let expected_id = if let Some(VmValue::ExtCtor { id, .. }) = locals.get(usize::from(ctor_slot))
    {
        *id
    } else if let Some(id) = canonical_builtin_ext_id(tag) {
        id
    } else {
        return false;
    };
    if let VmValue::ExtVariant {
        id: actual_id,
        payload: vpay,
        ..
    } = val
    {
        expected_id == *actual_id
            && match_opt_subpattern(payload, vpay.as_deref(), heap, locals, out)
    } else if let VmValue::Variant {
        tag: vtag,
        payload: vpay,
    } = val
    {
        expected_id.0 < FIRST_GENERATIVE_EXT_CTOR_ID
            && vtag == tag
            && match_opt_subpattern(payload, vpay.as_deref(), heap, locals, out)
    } else {
        false
    }
}

/// Matches a slice of patterns element-wise against `items` with transactional rollback.
///
/// # Arguments
/// * `subs` - Sub-pattern slice.
/// * `items` - Value slice.
/// * `heap` - VM [`CowHeap`].
/// * `locals` - Active frame locals.
/// * `out` - Output bindings.
///
/// # Returns
/// `true` iff lengths match and every sub-pattern matches.
fn match_pattern_slice(
    subs: &[BcPattern],
    items: &[VmValue],
    heap: &CowHeap,
    locals: &[VmValue],
    out: &mut Vec<(u16, VmValue)>,
) -> bool {
    if items.len() != subs.len() {
        return false;
    }
    let mark = out.len();
    for (sp, iv) in subs.iter().zip(items.iter()) {
        if !match_pattern(sp, iv, heap, locals, out) {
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
/// * `heap` - VM [`CowHeap`].
/// * `locals` - Active frame locals.
/// * `out` - Output bindings.
///
/// # Returns
/// `true` iff `val` is a record containing matching fields.
fn match_record_pattern(
    rfields: &[(String, BcPattern)],
    val: &VmValue,
    heap: &CowHeap,
    locals: &[VmValue],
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
        if !match_pattern(fpat, fval, heap, locals, out) {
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
pub(crate) fn collect_list_elements(first_pair: &VmValue) -> Option<Vec<VmValue>> {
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
pub(crate) fn extract_int(v: Option<&VmValue>) -> OlangResult<i64> {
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
pub(crate) fn extract_float(v: Option<&VmValue>) -> OlangResult<f64> {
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
pub(crate) fn extract_char(v: Option<&VmValue>) -> OlangResult<u8> {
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
pub(crate) fn extract_str(v: Option<&VmValue>) -> OlangResult<String> {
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
pub(crate) fn parse_printf_format(fmt: &str) -> Vec<FmtSegment> {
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
        ('d' | 'i' | 'u', VmValue::Int(n) | VmValue::Int64(n) | VmValue::Nativeint(n)) => {
            n.to_string()
        }
        ('d' | 'i' | 'u', VmValue::Int32(n)) => n.to_string(),
        ('x', VmValue::Int(n) | VmValue::Int64(n) | VmValue::Nativeint(n)) => format!("{n:x}"),
        ('x', VmValue::Int32(n)) => format!("{n:x}"),
        ('X', VmValue::Int(n) | VmValue::Int64(n) | VmValue::Nativeint(n)) => format!("{n:X}"),
        ('X', VmValue::Int32(n)) => format!("{n:X}"),
        ('o', VmValue::Int(n) | VmValue::Int64(n) | VmValue::Nativeint(n)) => format!("{n:o}"),
        ('o', VmValue::Int32(n)) => format!("{n:o}"),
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
pub(crate) fn format_ocaml_float(f: f64) -> String {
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
pub(crate) fn vm_err(reason: &str) -> olang_error::OlangError {
    bc_err("olangrun", reason)
}
