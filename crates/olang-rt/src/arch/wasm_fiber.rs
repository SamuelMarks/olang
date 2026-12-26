// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! WebAssembly algebraic effect fiber schedulers over Binaryen Asyncify and WasmFX continuations.
//!
//! Provides [`AsyncifyFiberScheduler`](crate::arch::wasm_fiber::AsyncifyFiberScheduler) (implementing [`FiberArchPort`](crate::ports::FiberArchPort) over an injectable
//! [`AsyncifyVtable`](crate::arch::wasm_fiber::AsyncifyVtable) with lazy `"asyncify"` leaf resolution so `wasm-ld --gc-sections` dead-strips
//! all 5 `"asyncify"` imports when no effect fibers are allocated) and [`WasmFxContPort`](crate::arch::wasm_fiber::WasmFxContPort) /
//! [`WasmFxFiberScheduler`](crate::arch::wasm_fiber::WasmFxFiberScheduler) for the WebAssembly Stack-Switching (`WasmFX`) proposal.

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

use olang_error::{OlangError, OlangResult};

use crate::ports::{FiberArchPort, FiberEntryFn, StackContextId};

/// Binaryen Asyncify 2-pointer unwind/rewind buffer descriptor placed at the base of a fiber arena.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct AsyncifyHeader {
    /// Current read/write cursor inside `[unwind_buf_start .. stack_end)`.
    pub stack_ptr: usize,
    /// One-past-end address of the fiber's Asyncify unwind buffer.
    pub stack_end: usize,
}

/// Execution phase reported by Binaryen's `asyncify_get_state()` intrinsic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AsyncifyState {
    /// Normal forward WebAssembly execution (`0`).
    #[default]
    Normal,
    /// Unwinding active WebAssembly frames into an [`AsyncifyHeader`] buffer (`1`).
    Unwinding,
    /// Rewinding saved WebAssembly frames out of an [`AsyncifyHeader`] buffer (`2`).
    Rewinding,
}

impl AsyncifyState {
    /// Decodes a raw `i32` status returned by `asyncify_get_state()`.
    ///
    /// # Arguments
    /// * `code` - Raw integer state (`0` = normal, `1` = unwinding, `2` = rewinding).
    ///
    /// # Returns
    /// Decoded [`AsyncifyState`] (unknown integers map to [`Self::Normal`]).
    #[must_use]
    pub const fn from_raw(code: i32) -> Self {
        match code {
            1 => Self::Unwinding,
            2 => Self::Rewinding,
            _ => Self::Normal,
        }
    }

    /// Encodes `self` into Binaryen's canonical `i32` status code.
    ///
    /// # Returns
    /// `0` for [`Self::Normal`], `1` for [`Self::Unwinding`], or `2` for [`Self::Rewinding`].
    #[must_use]
    pub const fn to_raw(self) -> i32 {
        match self {
            Self::Normal => 0,
            Self::Unwinding => 1,
            Self::Rewinding => 2,
        }
    }
}

/// Partition of a 16-byte-aligned fiber arena into `[AsyncifyHeader | UnwindBuffer | LinearShadowStack]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AsyncifyStackPartition {
    /// 16-byte-aligned address of the leading [`AsyncifyHeader`].
    pub header_addr: usize,
    /// Start address of the Asyncify frame-unwind payload area (`header_addr + 16`).
    pub unwind_buf_start: usize,
    /// End address of the Asyncify frame-unwind payload area (`stack_base + half`).
    pub unwind_buf_end: usize,
    /// Lower bound of the dedicated downward-growing linear shadow stack (`== unwind_buf_end`).
    pub shadow_stack_base: usize,
    /// 16-byte-aligned initial top of the dedicated downward-growing linear shadow stack.
    pub shadow_stack_top: usize,
}

impl AsyncifyStackPartition {
    /// Carves `[stack_base_addr .. stack_base_addr + stack_byte_len)` into an Asyncify header,
    /// unwind buffer, and downward-growing linear shadow stack.
    ///
    /// # Arguments
    /// * `stack_base_addr` - Non-null 16-byte-aligned base address of the fiber segment.
    /// * `stack_byte_len` - Segment capacity in bytes (`>= MIN_FIBER_STACK_BYTES`, multiple of `16`).
    ///
    /// # Returns
    /// Computed [`AsyncifyStackPartition`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `stack_base_addr` or `stack_byte_len` fails bounds validation.
    pub fn carve(stack_base_addr: usize, stack_byte_len: usize) -> OlangResult<Self> {
        let top_addr = super::validate_stack_bounds(stack_base_addr, stack_byte_len)?;
        let half = (stack_byte_len / 2) & !15_usize;
        let hdr_reserved = size_of::<AsyncifyHeader>().max(16);
        let unwind_start = stack_base_addr.saturating_add(hdr_reserved);
        let unwind_end = stack_base_addr.saturating_add(half);
        let shadow_top = top_addr & !15_usize;
        Ok(Self {
            header_addr: stack_base_addr,
            unwind_buf_start: unwind_start,
            unwind_buf_end: unwind_end,
            shadow_stack_base: unwind_end,
            shadow_stack_top: shadow_top,
        })
    }

    /// Writes the initial `[unwind_buf_start, unwind_buf_end]` [`AsyncifyHeader`] at `self.header_addr`.
    ///
    /// # Safety
    /// Caller must ensure `self.header_addr` points to writable, 16-byte-aligned memory of at least
    /// `size_of::<AsyncifyHeader>()` bytes.
    pub const unsafe fn write_initial_header(&self) {
        let hdr_ptr = core::ptr::with_exposed_provenance_mut::<AsyncifyHeader>(self.header_addr);
        // SAFETY: Caller guarantees `self.header_addr` points to writable `AsyncifyHeader` storage.
        unsafe {
            hdr_ptr.write(AsyncifyHeader {
                stack_ptr: self.unwind_buf_start,
                stack_end: self.unwind_buf_end,
            });
        }
    }
}

/// Injectable function-pointer table abstracting Binaryen's 5 `"asyncify"` intrinsics.
#[derive(Clone, Copy, Debug)]
pub struct AsyncifyVtable {
    /// Initiates unwinding active Wasm call frames into `*data` (`asyncify_start_unwind`).
    pub start_unwind: unsafe extern "C" fn(data: *mut AsyncifyHeader),
    /// Terminates an active Wasm call-stack unwind at the trampoline root (`asyncify_stop_unwind`).
    pub stop_unwind: unsafe extern "C" fn(),
    /// Initiates rewinding saved Wasm call frames from `*data` (`asyncify_start_rewind`).
    pub start_rewind: unsafe extern "C" fn(data: *mut AsyncifyHeader),
    /// Terminates an active Wasm call-stack rewind at the yield site (`asyncify_stop_rewind`).
    pub stop_rewind: unsafe extern "C" fn(),
    /// Returns Binaryen's current integer state (`0`, `1`, or `2`).
    pub get_state: unsafe extern "C" fn() -> i32,
}

/// Thin WebAssembly leaf module isolating the 5 `"asyncify"` extern imports for `--gc-sections` dead-stripping.
#[cfg(target_family = "wasm")]
mod wasm_asyncify_leaf {
    use super::{AsyncifyHeader, AsyncifyVtable};

    #[link(wasm_import_module = "asyncify")]
    unsafe extern "C" {
        /// Binaryen `asyncify_start_unwind(data_ptr)` import lowered by `wasm-opt --asyncify`.
        fn asyncify_start_unwind(data: *mut AsyncifyHeader);
        /// Binaryen `asyncify_stop_unwind()` import lowered by `wasm-opt --asyncify`.
        pub(crate) fn asyncify_stop_unwind();
        /// Binaryen `asyncify_start_rewind(data_ptr)` import lowered by `wasm-opt --asyncify`.
        pub(crate) fn asyncify_start_rewind(data: *mut AsyncifyHeader);
        /// Binaryen `asyncify_stop_rewind()` import lowered by `wasm-opt --asyncify`.
        fn asyncify_stop_rewind();
        /// Binaryen `asyncify_get_state()` import lowered by `wasm-opt --asyncify`.
        pub(crate) fn asyncify_get_state() -> i32;
    }

    /// Leaf yield point stopping an active rewind (`state == 2`) or initiating an unwind (`state == 0`).
    ///
    /// # Arguments
    /// * `data` - Target [`AsyncifyHeader`] buffer for `asyncify_start_unwind`.
    ///
    /// # Safety
    /// During forward execution (`state != 2`), `data` must point to a valid writable [`AsyncifyHeader`].
    unsafe extern "C" fn yield_unwind_or_stop_rewind(data: *mut AsyncifyHeader) {
        // SAFETY: Invoking Binaryen's direct `"asyncify"` intrinsics without indirect calls.
        unsafe {
            if asyncify_get_state() == 2 {
                asyncify_stop_rewind();
            } else {
                asyncify_start_unwind(data);
            }
        }
    }

    /// Constructs the production `WebAssembly` [`AsyncifyVtable`] referencing `"asyncify"` imports.
    ///
    /// # Returns
    /// Production [`AsyncifyVtable`].
    #[must_use]
    pub(super) fn vtable() -> AsyncifyVtable {
        AsyncifyVtable {
            start_unwind: yield_unwind_or_stop_rewind,
            stop_unwind: asyncify_stop_unwind,
            start_rewind: asyncify_start_rewind,
            stop_rewind: asyncify_stop_rewind,
            get_state: asyncify_get_state,
        }
    }
}

#[cfg(all(target_family = "wasm", feature = "c-abi"))]
pub(crate) use wasm_asyncify_leaf::{
    asyncify_get_state, asyncify_start_rewind, asyncify_stop_unwind,
};

/// Internal state of [`SimulatedAsyncifyBackend`] used for deterministic host unit testing.
#[derive(Debug, Default)]
struct SimulatedAsyncifyInner {
    /// Current simulated [`AsyncifyState`].
    state: AsyncifyState,
    /// Exposed address of the most recent [`AsyncifyHeader`] passed to `start_unwind` / `start_rewind`.
    active_header_addr: usize,
    /// Total number of `start_unwind` + `start_rewind` transitions recorded since reset.
    transition_count: u64,
}

/// Deterministic host-executable simulation of Binaryen's `"asyncify"` runtime intrinsics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SimulatedAsyncifyBackend;

/// Returns the process-wide mutex-protected [`SimulatedAsyncifyInner`] state.
///
/// # Returns
/// Static mutex-guarded [`SimulatedAsyncifyInner`].
fn simulated_asyncify_inner() -> &'static Mutex<SimulatedAsyncifyInner> {
    static STATE: OnceLock<Mutex<SimulatedAsyncifyInner>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(SimulatedAsyncifyInner::default()))
}

/// Simulated `asyncify_start_unwind` implementation advancing `(*data).stack_ptr` by 16 bytes.
///
/// # Arguments
/// * `data` - Optional pointer to an [`AsyncifyHeader`].
///
/// # Safety
/// If `data` is non-null, it must point to a valid writable [`AsyncifyHeader`].
unsafe extern "C" fn sim_asyncify_start_unwind(data: *mut AsyncifyHeader) {
    if !data.is_null() {
        // SAFETY: Caller guarantees non-null `data` points to a writable `AsyncifyHeader`.
        unsafe {
            let cur = (*data).stack_ptr;
            (*data).stack_ptr = cur.saturating_add(16).min((*data).stack_end);
        }
    }
    let mut guard = simulated_asyncify_inner()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.state = AsyncifyState::Unwinding;
    guard.active_header_addr = data.expose_provenance();
    guard.transition_count = guard.transition_count.saturating_add(1);
}

/// Simulated `asyncify_stop_unwind` resetting state to [`AsyncifyState::Normal`].
///
/// # Safety
/// Always safe to invoke.
unsafe extern "C" fn sim_asyncify_stop_unwind() {
    let mut guard = simulated_asyncify_inner()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.state = AsyncifyState::Normal;
}

/// Simulated `asyncify_start_rewind` rewinding `(*data).stack_ptr` by 16 bytes.
///
/// # Arguments
/// * `data` - Optional pointer to an [`AsyncifyHeader`].
///
/// # Safety
/// If `data` is non-null, it must point to a valid writable [`AsyncifyHeader`].
unsafe extern "C" fn sim_asyncify_start_rewind(data: *mut AsyncifyHeader) {
    if !data.is_null() {
        // SAFETY: Caller guarantees non-null `data` points to a writable `AsyncifyHeader`.
        unsafe {
            let cur = (*data).stack_ptr;
            (*data).stack_ptr = cur.saturating_sub(16);
        }
    }
    let mut guard = simulated_asyncify_inner()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.state = AsyncifyState::Rewinding;
    guard.active_header_addr = data.expose_provenance();
    guard.transition_count = guard.transition_count.saturating_add(1);
}

/// Simulated `asyncify_stop_rewind` resetting state to [`AsyncifyState::Normal`].
///
/// # Safety
/// Always safe to invoke.
unsafe extern "C" fn sim_asyncify_stop_rewind() {
    let mut guard = simulated_asyncify_inner()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.state = AsyncifyState::Normal;
}

/// Simulated `asyncify_get_state` returning the active integer [`AsyncifyState`] code.
///
/// # Returns
/// Current state code (`0`, `1`, or `2`).
///
/// # Safety
/// Always safe to invoke.
unsafe extern "C" fn sim_asyncify_get_state() -> i32 {
    let guard = simulated_asyncify_inner()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.state.to_raw()
}

impl SimulatedAsyncifyBackend {
    /// Resets the simulated Asyncify state machine to [`AsyncifyState::Normal`] with zero transitions.
    pub fn reset() {
        let mut guard = simulated_asyncify_inner()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = SimulatedAsyncifyInner::default();
    }

    /// Returns an [`AsyncifyVtable`] wired to [`SimulatedAsyncifyBackend`].
    ///
    /// # Returns
    /// Host-executable [`AsyncifyVtable`].
    #[must_use]
    pub fn vtable() -> AsyncifyVtable {
        AsyncifyVtable {
            start_unwind: sim_asyncify_start_unwind,
            stop_unwind: sim_asyncify_stop_unwind,
            start_rewind: sim_asyncify_start_rewind,
            stop_rewind: sim_asyncify_stop_rewind,
            get_state: sim_asyncify_get_state,
        }
    }

    /// Reads the current [`AsyncifyState`] of the simulated backend.
    ///
    /// # Returns
    /// Active [`AsyncifyState`].
    #[must_use]
    pub fn current_state() -> AsyncifyState {
        let guard = simulated_asyncify_inner()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.state
    }

    /// Overrides the simulated [`AsyncifyState`] directly for state-machine edge-case testing.
    ///
    /// # Arguments
    /// * `state` - Desired [`AsyncifyState`].
    pub fn set_state(state: AsyncifyState) {
        let mut guard = simulated_asyncify_inner()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.state = state;
    }

    /// Returns `(active_header_addr, transition_count)` recorded by the simulated backend.
    ///
    /// # Returns
    /// Pair `(active_header_addr, transition_count)`.
    #[must_use]
    pub fn snapshot_metrics() -> (usize, u64) {
        let guard = simulated_asyncify_inner()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (guard.active_header_addr, guard.transition_count)
    }
}

/// Distinguishes the domain root stack context from child effect-fiber contexts.
#[derive(Clone, Copy, Debug)]
enum AsyncifyContextKind {
    /// Root Wasm call stack (`create_root_context`).
    Root,
    /// Allocated child effect fiber (`init_stack_context`).
    Child {
        /// Bootstrap [`FiberEntryFn`] invoked when first scheduled.
        entry: FiberEntryFn,
        /// Opaque word argument passed to `entry`.
        arg: usize,
    },
}

/// Lifecycle phase of an [`AsyncifyFiberSlot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AsyncifySlotPhase {
    /// Child fiber has been initialized but never entered.
    NotStarted,
    /// Fiber is currently executing forward Wasm code.
    Running,
    /// Fiber has unwound its frames into its [`AsyncifyHeader`] buffer.
    Suspended,
}

/// Byte capacity (`8 MiB`) of the lazily allocated root-domain `Asyncify` unwind buffer on `WebAssembly`.
#[cfg(target_family = "wasm")]
const ROOT_UNWIND_BUF_BYTES: usize = 8 * 1024 * 1024;

/// Byte capacity (`64 KiB`) of the lazily allocated root-domain `Asyncify` fallback unwind buffer in host simulations.
#[cfg(not(target_family = "wasm"))]
const ROOT_UNWIND_BUF_BYTES: usize = 65_536;

/// Number of 16-byte [`RootAlignedChunk`] elements in a root-domain `Asyncify` fallback unwind buffer.
const ROOT_UNWIND_BUF_CHUNKS: usize = ROOT_UNWIND_BUF_BYTES / 16;

/// 16-byte-aligned 2-word chunk backing heap-allocated root-domain `Asyncify` unwind buffers.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
struct RootAlignedChunk([u64; 2]);

/// Per-context Asyncify state managed inside [`AsyncifyFiberScheduler`].
#[derive(Debug)]
struct AsyncifyFiberSlot {
    /// Root vs child entrypoint descriptor.
    kind: AsyncifyContextKind,
    /// Optional carved fiber stack partition (`Some` for child fibers, `None` for root).
    partition: Option<AsyncifyStackPartition>,
    /// Optional heap-pinned `64 KiB` Asyncify unwind buffer owned by the root context.
    root_buf: Option<Box<[RootAlignedChunk]>>,
    /// Address of this context's [`AsyncifyHeader`] (`0` until root buffer is lazily initialized).
    header_addr: usize,
    /// Saved linear shadow-stack pointer (`__stack_pointer`) for this context.
    saved_shadow_sp: usize,
    /// Current lifecycle phase.
    phase: AsyncifySlotPhase,
}

impl AsyncifyFiberSlot {
    /// Ensures this slot owns a valid [`AsyncifyHeader`] in linear memory and returns its address.
    ///
    /// # Returns
    /// Non-zero exposed address of this slot's [`AsyncifyHeader`].
    fn ensure_header_addr(&mut self) -> usize {
        if self.header_addr != 0 {
            return self.header_addr;
        }
        let mut boxed =
            vec![RootAlignedChunk([0_u64; 2]); ROOT_UNWIND_BUF_CHUNKS].into_boxed_slice();
        let base_ptr = boxed.as_mut_ptr().cast::<u8>();
        let base_addr = base_ptr.expose_provenance();
        let hdr_reserved = size_of::<AsyncifyHeader>().max(16);
        let buf_start = base_addr.saturating_add(hdr_reserved);
        let buf_end = base_addr.saturating_add(ROOT_UNWIND_BUF_BYTES);
        let hdr_ptr = core::ptr::with_exposed_provenance_mut::<AsyncifyHeader>(base_addr);
        // SAFETY: `boxed` is a 16-byte-aligned 65,536-byte heap allocation starting at `base_addr`.
        unsafe {
            hdr_ptr.write(AsyncifyHeader {
                stack_ptr: buf_start,
                stack_end: buf_end,
            });
        }
        self.root_buf = Some(boxed);
        self.header_addr = base_addr;
        base_addr
    }

    /// Resets this slot's [`AsyncifyHeader`] cursor to the start of its unwind buffer prior to unwinding.
    ///
    /// # Returns
    /// Non-zero exposed address of this slot's [`AsyncifyHeader`].
    #[cfg(target_family = "wasm")]
    fn reset_header_for_unwind(&mut self) -> usize {
        let addr = self.ensure_header_addr();
        let (buf_start, buf_end) = self.partition.map_or_else(
            || {
                let hdr_reserved = size_of::<AsyncifyHeader>().max(16);
                (
                    addr.saturating_add(hdr_reserved),
                    addr.saturating_add(ROOT_UNWIND_BUF_BYTES),
                )
            },
            |part| (part.unwind_buf_start, part.unwind_buf_end),
        );
        let hdr_ptr = core::ptr::with_exposed_provenance_mut::<AsyncifyHeader>(addr);
        // SAFETY: `addr` points to this slot's live `AsyncifyHeader` storage.
        unsafe {
            hdr_ptr.write(AsyncifyHeader {
                stack_ptr: buf_start,
                stack_end: buf_end,
            });
        }
        addr
    }
}

/// Top-level `WebAssembly` trampoline action executed directly inside `olang_rt_run_main`.
#[cfg(target_family = "wasm")]
#[derive(Clone, Copy, Debug)]
pub enum WasmDirectTrampolineStep {
    /// No pending fiber context remains; program execution is complete.
    Idle,
    /// Rewind the suspended root domain context.
    DriveRoot,
    /// Start or rewind child hardware fiber `fid_usize`.
    DriveChild {
        /// Hardware fiber identifier passed to `__olang_wasm_drive_child_fiber`.
        fid_usize: usize,
    },
}

/// Next action emitted by [`AsyncifyFiberScheduler::poll_trampoline_step`] after stopping an unwind.
#[derive(Clone, Copy, Debug)]
pub enum AsyncifyTrampolineAction {
    /// No pending target context requires scheduling.
    Idle,
    /// Target child fiber is entering execution for the first time.
    StartChild {
        /// Target [`StackContextId`].
        ctx: StackContextId,
        /// Child [`FiberEntryFn`] to invoke.
        entry: FiberEntryFn,
        /// Opaque argument word for `entry`.
        arg: usize,
        /// Initial linear shadow-stack top (`__stack_pointer`) for `ctx`.
        shadow_sp: usize,
    },
    /// Target suspended context has started rewinding via `asyncify_start_rewind`.
    RewindSuspended {
        /// Target [`StackContextId`].
        ctx: StackContextId,
        /// Address of `ctx`'s [`AsyncifyHeader`] passed to `start_rewind`.
        header_addr: usize,
        /// Saved linear shadow-stack pointer (`__stack_pointer`) for `ctx`.
        shadow_sp: usize,
    },
}

/// Synchronized state inside [`AsyncifyFiberScheduler`].
#[derive(Debug, Default)]
struct AsyncifySchedulerState {
    /// Monotonic [`StackContextId`] generator.
    next_id: u64,
    /// Optional active [`AsyncifyVtable`] (lazily populated in `init_stack_context` on Wasm).
    vtable: Option<AsyncifyVtable>,
    /// Next context scheduled to run once the current Asyncify unwind reaches the trampoline root.
    pending_target: Option<StackContextId>,
    /// Registered root and child fiber contexts.
    slots: BTreeMap<StackContextId, AsyncifyFiberSlot>,
}

/// WebAssembly [`FiberArchPort`] scheduler backed by Binaryen's two-phase Asyncify unwind/rewind protocol.
#[derive(Debug, Default)]
pub struct AsyncifyFiberScheduler {
    /// Lock-free flag indicating whether an [`AsyncifyVtable`] is installed, avoiding `Mutex::lock`
    /// inside the top-level WebAssembly `Asyncify` trampoline loop.
    vtable_ready: std::sync::atomic::AtomicBool,
    /// Mutex-protected Asyncify context table and pending target slot.
    state: Mutex<AsyncifySchedulerState>,
}

impl AsyncifyFiberScheduler {
    /// Creates an [`AsyncifyFiberScheduler`] with lazy vtable initialization.
    ///
    /// Does not reference `"asyncify"` extern imports until [`FiberArchPort::init_stack_context`]
    /// is invoked on WebAssembly, allowing `wasm-ld --gc-sections` to strip all `"asyncify"` imports
    /// when a program allocates zero effect fibers.
    ///
    /// # Returns
    /// Fresh [`AsyncifyFiberScheduler`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an [`AsyncifyFiberScheduler`] pre-configured with `vtable` for deterministic host testing.
    ///
    /// # Arguments
    /// * `vtable` - Injectable [`AsyncifyVtable`].
    ///
    /// # Returns
    /// Configured [`AsyncifyFiberScheduler`].
    #[must_use]
    pub const fn with_vtable(vtable: AsyncifyVtable) -> Self {
        Self {
            vtable_ready: std::sync::atomic::AtomicBool::new(true),
            state: Mutex::new(AsyncifySchedulerState {
                next_id: 0,
                vtable: Some(vtable),
                pending_target: None,
                slots: BTreeMap::new(),
            }),
        }
    }

    /// Replaces or clears the active [`AsyncifyVtable`] on `self`.
    ///
    /// # Arguments
    /// * `vtable` - Replacement `Option<AsyncifyVtable>`.
    pub fn set_vtable(&self, vtable: Option<AsyncifyVtable>) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.vtable_ready
            .store(vtable.is_some(), std::sync::atomic::Ordering::Release);
        guard.vtable = vtable;
    }

    /// Queries the carved [`AsyncifyStackPartition`] for a child context `ctx`, if registered.
    ///
    /// # Arguments
    /// * `ctx` - Registered [`StackContextId`].
    ///
    /// # Returns
    /// `Some(AsyncifyStackPartition)` for child fiber contexts, or `None` for root / unknown IDs.
    #[must_use]
    pub fn partition_of(&self, ctx: StackContextId) -> Option<AsyncifyStackPartition> {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.slots.get(&ctx).and_then(|s| s.partition)
    }

    /// Reads the saved linear shadow-stack pointer for `ctx`, if non-zero.
    ///
    /// # Arguments
    /// * `ctx` - Registered [`StackContextId`].
    ///
    /// # Returns
    /// `Some(shadow_sp)` when `ctx` exists and has a non-zero `saved_shadow_sp`, else `None`.
    #[must_use]
    pub fn saved_sp(&self, ctx: StackContextId) -> Option<usize> {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .slots
            .get(&ctx)
            .map(|s| s.saved_shadow_sp)
            .filter(|&sp| sp != 0)
    }

    /// Updates the saved linear shadow-stack pointer (`__stack_pointer`) recorded on `ctx`.
    ///
    /// # Arguments
    /// * `ctx` - Target [`StackContextId`].
    /// * `shadow_sp` - Updated linear shadow-stack address.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `ctx` is not registered.
    pub fn update_saved_sp(&self, ctx: StackContextId, shadow_sp: usize) -> OlangResult<()> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = guard
            .slots
            .get_mut(&ctx)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "wasm_fiber",
                reason: format!("unknown Asyncify fiber context {}", ctx.0),
            })?;
        slot.saved_shadow_sp = shadow_sp;
        drop(guard);
        Ok(())
    }

    /// Arms a one-way unwind back to `to` when a child fiber completes execution.
    ///
    /// # Arguments
    /// * `to` - Target parent [`StackContextId`] to resume at the trampoline root.
    ///
    /// # Returns
    /// Address of `to`'s [`AsyncifyHeader`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if no [`AsyncifyVtable`] is configured or `to` is unknown.
    pub fn prepare_return_to_context(&self, to: StackContextId) -> OlangResult<usize> {
        let (vt, hdr_addr) = {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let vt = guard.vtable.ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "wasm_fiber",
                reason: String::from("AsyncifyVtable is not configured for fiber return"),
            })?;
            let to_slot = guard
                .slots
                .get_mut(&to)
                .ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "wasm_fiber",
                    reason: format!("unknown target Asyncify fiber context {}", to.0),
                })?;
            let addr = to_slot.ensure_header_addr();
            guard.pending_target = Some(to);
            drop(guard);
            (vt, addr)
        };
        let hdr_ptr = core::ptr::with_exposed_provenance_mut::<AsyncifyHeader>(hdr_addr);
        // SAFETY: `hdr_ptr` points to `to`'s valid `AsyncifyHeader` buffer.
        unsafe { (vt.start_unwind)(hdr_ptr) };
        Ok(hdr_addr)
    }

    /// Completes an active Asyncify unwind at the top-level driver and dispatches the pending target context.
    ///
    /// # Returns
    /// [`AsyncifyTrampolineAction`] describing whether to invoke a fresh child entry or rewind a suspended context.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if no [`AsyncifyVtable`] is configured or the pending target was destroyed.
    pub fn poll_trampoline_step(&self) -> OlangResult<AsyncifyTrampolineAction> {
        let vt = {
            let guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.vtable.ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "wasm_fiber",
                reason: String::from("AsyncifyVtable is not configured for trampoline step"),
            })?
        };
        // SAFETY: Querying and stopping an active Asyncify unwind via `vt`.
        if AsyncifyState::from_raw(unsafe { (vt.get_state)() }) == AsyncifyState::Unwinding {
            unsafe { (vt.stop_unwind)() };
        }
        let step = {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(target) = guard.pending_target.take() else {
                return Ok(AsyncifyTrampolineAction::Idle);
            };
            let slot = guard
                .slots
                .get_mut(&target)
                .ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "wasm_fiber",
                    reason: format!("pending target Asyncify context {} not found", target.0),
                })?;
            let action =
                if let (AsyncifySlotPhase::NotStarted, AsyncifyContextKind::Child { entry, arg }) =
                    (slot.phase, slot.kind)
                {
                    slot.phase = AsyncifySlotPhase::Running;
                    AsyncifyTrampolineAction::StartChild {
                        ctx: target,
                        entry,
                        arg,
                        shadow_sp: slot.saved_shadow_sp,
                    }
                } else {
                    let hdr_addr = slot.ensure_header_addr();
                    AsyncifyTrampolineAction::RewindSuspended {
                        ctx: target,
                        header_addr: hdr_addr,
                        shadow_sp: slot.saved_shadow_sp,
                    }
                };
            drop(guard);
            action
        };
        if let AsyncifyTrampolineAction::RewindSuspended { header_addr, .. } = step {
            let hdr_ptr = core::ptr::with_exposed_provenance_mut::<AsyncifyHeader>(header_addr);
            // SAFETY: `hdr_ptr` points to the suspended fiber's valid `AsyncifyHeader` buffer.
            unsafe { (vt.start_rewind)(hdr_ptr) };
        }
        Ok(step)
    }

    /// Records `parent` as the next context to resume when a child `WebAssembly` fiber completes.
    ///
    /// # Arguments
    /// * `parent` - Parent [`StackContextId`] to rewind on the next trampoline iteration.
    #[cfg(target_family = "wasm")]
    pub fn wasm_schedule_completed_parent(&self, parent: StackContextId) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.pending_target = Some(parent);
    }

    /// Checks whether an `Asyncify` vtable is installed on this scheduler.
    ///
    /// # Returns
    /// `true` when `Asyncify` unwinding/rewinding is active on `WebAssembly`.
    #[cfg(target_family = "wasm")]
    #[must_use]
    pub fn wasm_has_vtable(&self) -> bool {
        self.vtable_ready.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Updates saved `__stack_pointer` after unwind and selects the next fiber quantum to drive.
    ///
    /// # Arguments
    /// * `active_ctx` - Mutable [`StackContextId`] tracking the context that just ran.
    /// * `unwound_sp` - Optional saved `__stack_pointer` captured upon stopping an `Asyncify` unwind.
    ///
    /// # Returns
    /// `Some((target_sp, rewind_hdr, next_step))` when a pending fiber switch is queued, or `None`.
    #[cfg(target_family = "wasm")]
    pub fn wasm_prepare_next_step(
        &self,
        active_ctx: &mut StackContextId,
        unwound_sp: Option<usize>,
    ) -> Option<(usize, Option<usize>, WasmDirectTrampolineStep)> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(sp) = unwound_sp
            && let Some(prev_slot) = guard.slots.get_mut(active_ctx)
        {
            prev_slot.saved_shadow_sp = sp;
        }
        let target = guard.pending_target.take()?;
        let slot = guard.slots.get_mut(&target)?;
        *active_ctx = target;
        let outcome = match (slot.phase, slot.kind) {
            (AsyncifySlotPhase::NotStarted, AsyncifyContextKind::Child { arg, .. }) => {
                slot.phase = AsyncifySlotPhase::Running;
                (
                    slot.saved_shadow_sp,
                    None,
                    WasmDirectTrampolineStep::DriveChild { fid_usize: arg },
                )
            }
            (_, AsyncifyContextKind::Root) => {
                let hdr = slot.ensure_header_addr();
                (
                    slot.saved_shadow_sp,
                    Some(hdr),
                    WasmDirectTrampolineStep::DriveRoot,
                )
            }
            (_, AsyncifyContextKind::Child { arg, .. }) => {
                let hdr = slot.ensure_header_addr();
                (
                    slot.saved_shadow_sp,
                    Some(hdr),
                    WasmDirectTrampolineStep::DriveChild { fid_usize: arg },
                )
            }
        };
        drop(guard);
        Some(outcome)
    }
}

impl FiberArchPort for AsyncifyFiberScheduler {
    fn create_root_context(&self) -> OlangResult<StackContextId> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.next_id = guard.next_id.saturating_add(1);
        let id = StackContextId(guard.next_id);
        guard.slots.insert(
            id,
            AsyncifyFiberSlot {
                kind: AsyncifyContextKind::Root,
                partition: None,
                root_buf: None,
                header_addr: 0,
                saved_shadow_sp: 0,
                phase: AsyncifySlotPhase::Running,
            },
        );
        drop(guard);
        Ok(id)
    }

    fn init_stack_context(
        &self,
        stack_base: *mut u8,
        stack_byte_len: usize,
        entry: FiberEntryFn,
        arg: usize,
    ) -> OlangResult<StackContextId> {
        let partition =
            AsyncifyStackPartition::carve(stack_base.expose_provenance(), stack_byte_len)?;
        // SAFETY: Caller supplies a valid writable `[stack_base .. stack_base + stack_byte_len)` arena.
        unsafe { partition.write_initial_header() };
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        #[cfg(target_family = "wasm")]
        if guard.vtable.is_none() {
            let leaf_vt = wasm_asyncify_leaf::vtable();
            guard.vtable = Some(leaf_vt);
            self.vtable_ready
                .store(true, std::sync::atomic::Ordering::Release);
            super::olang_rt_register_wasm_eh_asyncify_vtable(Some(leaf_vt));
        }
        guard.next_id = guard.next_id.saturating_add(1);
        let id = StackContextId(guard.next_id);
        guard.slots.insert(
            id,
            AsyncifyFiberSlot {
                kind: AsyncifyContextKind::Child { entry, arg },
                partition: Some(partition),
                root_buf: None,
                header_addr: partition.header_addr,
                saved_shadow_sp: partition.shadow_stack_top,
                phase: AsyncifySlotPhase::NotStarted,
            },
        );
        drop(guard);
        Ok(id)
    }

    unsafe fn switch_stacks(&self, from: StackContextId, to: StackContextId) -> OlangResult<()> {
        if from == to {
            return Err(OlangError::RuntimeFault {
                subsystem: "wasm_fiber",
                reason: format!(
                    "cannot switch Asyncify fiber context {} onto itself",
                    from.0
                ),
            });
        }
        let vt = {
            let guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.vtable.ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "wasm_fiber",
                reason: String::from("AsyncifyVtable is not configured"),
            })?
        };
        // SAFETY: Querying current Asyncify phase from `vt`.
        let cur_state = AsyncifyState::from_raw(unsafe { (vt.get_state)() });
        match cur_state {
            AsyncifyState::Rewinding => {
                // SAFETY: Reached suspended `switch_stacks` site during rewind; stop rewinding now.
                unsafe { (vt.stop_rewind)() };
                let mut guard = self
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let slot = guard
                    .slots
                    .get_mut(&from)
                    .ok_or_else(|| OlangError::RuntimeFault {
                        subsystem: "wasm_fiber",
                        reason: format!("rewound source Asyncify context {} not found", from.0),
                    })?;
                slot.phase = AsyncifySlotPhase::Running;
                drop(guard);
                Ok(())
            }
            AsyncifyState::Normal => {
                let from_hdr = {
                    let mut guard = self
                        .state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if !guard.slots.contains_key(&to) {
                        return Err(OlangError::RuntimeFault {
                            subsystem: "wasm_fiber",
                            reason: format!("unknown target Asyncify context {}", to.0),
                        });
                    }
                    let from_slot =
                        guard
                            .slots
                            .get_mut(&from)
                            .ok_or_else(|| OlangError::RuntimeFault {
                                subsystem: "wasm_fiber",
                                reason: format!("unknown source Asyncify context {}", from.0),
                            })?;
                    #[cfg(target_family = "wasm")]
                    let hdr = from_slot.reset_header_for_unwind();
                    #[cfg(not(target_family = "wasm"))]
                    let hdr = from_slot.ensure_header_addr();
                    from_slot.phase = AsyncifySlotPhase::Suspended;
                    guard.pending_target = Some(to);
                    hdr
                };
                let hdr_ptr = core::ptr::with_exposed_provenance_mut::<AsyncifyHeader>(from_hdr);
                // SAFETY: `hdr_ptr` points to `from`'s live `AsyncifyHeader` buffer.
                unsafe { (vt.start_unwind)(hdr_ptr) };
                #[cfg(target_family = "wasm")]
                if AsyncifyState::from_raw(unsafe { (vt.get_state)() }) == AsyncifyState::Normal {
                    let mut guard = self
                        .state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if let Some(slot) = guard.slots.get_mut(&from) {
                        slot.phase = AsyncifySlotPhase::Running;
                    }
                }
                Ok(())
            }
            AsyncifyState::Unwinding => Err(OlangError::RuntimeFault {
                subsystem: "wasm_fiber",
                reason: String::from("switch_stacks invoked while already unwinding"),
            }),
        }
    }

    fn destroy_context(&self, ctx: StackContextId) -> OlangResult<()> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .slots
            .remove(&ctx)
            .map(|_| ())
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "wasm_fiber",
                reason: format!("unknown Asyncify fiber context {}", ctx.0),
            })
    }
}

/// Opaque typed continuation reference (`(ref null $cont)`) for the WebAssembly Stack-Switching (`WasmFX`) proposal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WasmFxContRef(
    /// Non-zero monotonic handle identifying a live `WasmFX` typed continuation.
    pub u64,
);

/// Outcome of a `WasmFX` `resume` instruction on a typed continuation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WasmFxResumeOutcome {
    /// Continuation completed normally with 64-bit result word.
    Returned(u64),
    /// Continuation executed `suspend $tag` and yielded a fresh resumed continuation handle.
    Suspended {
        /// Tag ordinal passed to `suspend`.
        tag_id: u32,
        /// 64-bit effect payload word passed to `suspend`.
        payload: u64,
        /// Resumable one-shot continuation token captured at `suspend`.
        next_cont: WasmFxContRef,
    },
}

/// Hexagonal port seam for the WebAssembly Stack-Switching (`WasmFX` `cont.new` / `resume` / `suspend`) proposal.
pub trait WasmFxContPort: std::fmt::Debug + Send + Sync {
    /// Allocates a new suspended `WasmFX` typed continuation (`cont.new`) bound to `entry(arg)`.
    ///
    /// # Arguments
    /// * `entry` - Bootstrap [`FiberEntryFn`] for the continuation.
    /// * `arg` - Opaque word argument passed to `entry`.
    ///
    /// # Returns
    /// Newly allocated [`WasmFxContRef`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if continuation creation fails.
    fn cont_new(&self, entry: FiberEntryFn, arg: usize) -> OlangResult<WasmFxContRef>;

    /// Resumes `cont` under handler tag `tag_id` (`resume $cont (on $tag ...)`).
    ///
    /// # Arguments
    /// * `cont` - Live unconsumed [`WasmFxContRef`].
    /// * `tag_id` - Effect tag identifier intercepted by the enclosing `resume` handler.
    ///
    /// # Returns
    /// [`WasmFxResumeOutcome`] describing normal return or `suspend` capture.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `cont` is unknown or already consumed.
    fn cont_resume(&self, cont: WasmFxContRef, tag_id: u32) -> OlangResult<WasmFxResumeOutcome>;

    /// Suspends the currently running `WasmFX` continuation (`suspend $tag`) with `payload`.
    ///
    /// # Arguments
    /// * `tag_id` - Effect tag identifier to suspend on.
    /// * `payload` - 64-bit effect payload word delivered to the `resume` handler.
    ///
    /// # Returns
    /// 64-bit resumption value supplied when the continuation is later resumed.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if invoked outside an active `WasmFX` continuation handler.
    fn cont_suspend(&self, tag_id: u32, payload: u64) -> OlangResult<u64>;

    /// Releases an unconsumed [`WasmFxContRef`] when dropped or swept by major GC.
    ///
    /// # Arguments
    /// * `cont` - [`WasmFxContRef`] to release.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `cont` is unknown.
    fn cont_drop(&self, cont: WasmFxContRef) -> OlangResult<()>;
}

/// Per-slot record inside [`WasmFxFiberScheduler`].
#[derive(Clone, Copy, Debug)]
struct WasmFxSlot {
    /// Optional underlying [`WasmFxContRef`] (`None` for the root context).
    cont_ref: Option<WasmFxContRef>,
    /// Linear shadow-stack top (`0` for root).
    shadow_sp: usize,
}

/// Internal state of [`WasmFxFiberScheduler`].
#[derive(Debug, Default)]
struct WasmFxSchedulerState {
    /// Monotonic [`StackContextId`] counter.
    next_id: u64,
    /// Last [`WasmFxResumeOutcome`] observed by `switch_stacks`.
    last_outcome: Option<WasmFxResumeOutcome>,
    /// Registered root and child continuation slots.
    slots: BTreeMap<StackContextId, WasmFxSlot>,
}

/// [`FiberArchPort`] adapter delegating stack switches directly to a [`WasmFxContPort`] engine (`+stack-switching`).
#[derive(Debug)]
pub struct WasmFxFiberScheduler<P: WasmFxContPort> {
    /// Underlying `WasmFX` typed-continuation port.
    port: P,
    /// Default `WasmFX` effect tag ordinal intercepted by `resume`.
    effect_tag_id: u32,
    /// Synchronized slot map.
    state: Mutex<WasmFxSchedulerState>,
}

impl<P: WasmFxContPort> WasmFxFiberScheduler<P> {
    /// Creates a new [`WasmFxFiberScheduler`] over `port` intercepting `effect_tag_id`.
    ///
    /// # Arguments
    /// * `port` - Concrete [`WasmFxContPort`] implementation.
    /// * `effect_tag_id` - `WasmFX` tag ordinal handled by `cont_resume`.
    ///
    /// # Returns
    /// Configured [`WasmFxFiberScheduler`].
    #[must_use]
    pub fn new(port: P, effect_tag_id: u32) -> Self {
        Self {
            port,
            effect_tag_id,
            state: Mutex::new(WasmFxSchedulerState::default()),
        }
    }

    /// Borrows the underlying [`WasmFxContPort`].
    ///
    /// # Returns
    /// Shared reference to `P`.
    #[must_use]
    pub const fn port(&self) -> &P {
        &self.port
    }

    /// Returns the most recent [`WasmFxResumeOutcome`] recorded by `switch_stacks`.
    ///
    /// # Returns
    /// `Option<WasmFxResumeOutcome>`.
    #[must_use]
    pub fn last_outcome(&self) -> Option<WasmFxResumeOutcome> {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.last_outcome
    }

    /// Reads the linear shadow-stack pointer associated with `ctx`, if non-zero.
    ///
    /// # Arguments
    /// * `ctx` - Registered [`StackContextId`].
    ///
    /// # Returns
    /// `Some(shadow_sp)` for child continuations, or `None` for root / unknown IDs.
    #[must_use]
    pub fn saved_sp(&self, ctx: StackContextId) -> Option<usize> {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .slots
            .get(&ctx)
            .map(|s| s.shadow_sp)
            .filter(|&sp| sp != 0)
    }
}

impl<P: WasmFxContPort> FiberArchPort for WasmFxFiberScheduler<P> {
    fn create_root_context(&self) -> OlangResult<StackContextId> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.next_id = guard.next_id.saturating_add(1);
        let id = StackContextId(guard.next_id);
        guard.slots.insert(
            id,
            WasmFxSlot {
                cont_ref: None,
                shadow_sp: 0,
            },
        );
        drop(guard);
        Ok(id)
    }

    fn init_stack_context(
        &self,
        stack_base: *mut u8,
        stack_byte_len: usize,
        entry: FiberEntryFn,
        arg: usize,
    ) -> OlangResult<StackContextId> {
        let top_addr =
            super::validate_stack_bounds(stack_base.expose_provenance(), stack_byte_len)?;
        let cont = self.port.cont_new(entry, arg)?;
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.next_id = guard.next_id.saturating_add(1);
        let id = StackContextId(guard.next_id);
        guard.slots.insert(
            id,
            WasmFxSlot {
                cont_ref: Some(cont),
                shadow_sp: top_addr & !15_usize,
            },
        );
        drop(guard);
        Ok(id)
    }

    unsafe fn switch_stacks(&self, from: StackContextId, to: StackContextId) -> OlangResult<()> {
        if from == to {
            return Err(OlangError::RuntimeFault {
                subsystem: "wasmfx",
                reason: format!("cannot switch WasmFX context {} onto itself", from.0),
            });
        }
        let target_cont = {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !guard.slots.contains_key(&from) {
                return Err(OlangError::RuntimeFault {
                    subsystem: "wasmfx",
                    reason: format!("unknown source WasmFX context {}", from.0),
                });
            }
            let to_slot = guard
                .slots
                .get_mut(&to)
                .ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "wasmfx",
                    reason: format!("unknown target WasmFX context {}", to.0),
                })?;
            let out = to_slot.cont_ref.take();
            drop(guard);
            out
        };
        if let Some(cref) = target_cont {
            let outcome = self.port.cont_resume(cref, self.effect_tag_id)?;
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let WasmFxResumeOutcome::Suspended { next_cont, .. } = outcome {
                let _ = guard
                    .slots
                    .get_mut(&to)
                    .map(|slot| slot.cont_ref = Some(next_cont));
            }
            guard.last_outcome = Some(outcome);
        }
        Ok(())
    }

    fn destroy_context(&self, ctx: StackContextId) -> OlangResult<()> {
        let removed = {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard
                .slots
                .remove(&ctx)
                .ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "wasmfx",
                    reason: format!("unknown WasmFX context {}", ctx.0),
                })?
        };
        if let Some(cref) = removed.cont_ref {
            self.port.cont_drop(cref)?;
        }
        Ok(())
    }
}

/// Scripted continuation record inside [`SimulatedWasmFxBackend`].
#[derive(Clone, Copy, Debug)]
struct SimulatedWasmFxEntry {
    /// Entry function pointer passed to `cont_new`.
    entry: FiberEntryFn,
    /// Opaque argument word passed to `cont_new`.
    arg: usize,
    /// Whether this one-shot continuation has already been consumed.
    consumed: bool,
}

/// Internal state of [`SimulatedWasmFxBackend`].
#[derive(Debug, Default)]
struct SimulatedWasmFxState {
    /// Monotonic [`WasmFxContRef`] counter.
    next_cont: u64,
    /// Whether the next `cont_new` invocation should fail with an allocation fault.
    fail_next_new: bool,
    /// Optional scripted suspend `(tag_id, payload)` triggered on the next `cont_resume`.
    next_suspend: Option<(u32, u64)>,
    /// Value returned by `cont_suspend` when active.
    resume_reply: Option<u64>,
    /// Live and consumed continuations keyed by [`WasmFxContRef`].
    entries: BTreeMap<WasmFxContRef, SimulatedWasmFxEntry>,
}

/// Deterministic host-testable [`WasmFxContPort`] simulator for WebAssembly Stack-Switching (`WasmFX`).
#[derive(Debug, Default)]
pub struct SimulatedWasmFxBackend {
    /// Synchronized simulated continuation table.
    state: Mutex<SimulatedWasmFxState>,
}

impl SimulatedWasmFxBackend {
    /// Creates an empty [`SimulatedWasmFxBackend`].
    ///
    /// # Returns
    /// Fresh [`SimulatedWasmFxBackend`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Scripts the next `cont_new` call to return a simulated allocation error.
    pub fn script_fail_next_new(&self) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.fail_next_new = true;
    }

    /// Scripts the next `cont_resume` call to suspend on `(tag_id, payload)` instead of returning immediately.
    ///
    /// # Arguments
    /// * `tag_id` - Simulated `suspend` tag ordinal.
    /// * `payload` - Simulated 64-bit effect payload word.
    pub fn script_next_suspend(&self, tag_id: u32, payload: u64) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.next_suspend = Some((tag_id, payload));
    }

    /// Configures the next `cont_suspend` call to succeed with `reply` (or fail if `None`).
    ///
    /// # Arguments
    /// * `reply` - `Some(val)` to return from `cont_suspend`, or `None` to simulate unhandled suspend.
    pub fn set_suspend_reply(&self, reply: Option<u64>) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.resume_reply = reply;
    }
}

impl WasmFxContPort for SimulatedWasmFxBackend {
    fn cont_new(&self, entry: FiberEntryFn, arg: usize) -> OlangResult<WasmFxContRef> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.fail_next_new {
            guard.fail_next_new = false;
            return Err(OlangError::RuntimeFault {
                subsystem: "wasmfx",
                reason: String::from("simulated WasmFX cont.new allocation failure"),
            });
        }
        guard.next_cont = guard.next_cont.saturating_add(1);
        let cref = WasmFxContRef(guard.next_cont);
        guard.entries.insert(
            cref,
            SimulatedWasmFxEntry {
                entry,
                arg,
                consumed: false,
            },
        );
        drop(guard);
        Ok(cref)
    }

    fn cont_resume(&self, cont: WasmFxContRef, tag_id: u32) -> OlangResult<WasmFxResumeOutcome> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (entry_fn, arg_val) = {
            let rec = guard
                .entries
                .get_mut(&cont)
                .ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "wasmfx",
                    reason: format!("unknown WasmFX continuation {}", cont.0),
                })?;
            if rec.consumed {
                return Err(OlangError::RuntimeFault {
                    subsystem: "wasmfx",
                    reason: format!("WasmFX continuation {} already consumed", cont.0),
                });
            }
            rec.consumed = true;
            (rec.entry, rec.arg)
        };
        if let Some((susp_tag, payload)) = guard.next_suspend.take() {
            if susp_tag != tag_id {
                return Err(OlangError::RuntimeFault {
                    subsystem: "wasmfx",
                    reason: format!("unhandled WasmFX tag {susp_tag} (expected {tag_id})"),
                });
            }
            guard.next_cont = guard.next_cont.saturating_add(1);
            let next_cont = WasmFxContRef(guard.next_cont);
            guard.entries.insert(
                next_cont,
                SimulatedWasmFxEntry {
                    entry: entry_fn,
                    arg: arg_val,
                    consumed: false,
                },
            );
            drop(guard);
            return Ok(WasmFxResumeOutcome::Suspended {
                tag_id: susp_tag,
                payload,
                next_cont,
            });
        }
        drop(guard);
        Ok(WasmFxResumeOutcome::Returned(
            u64::try_from(arg_val).unwrap_or(0),
        ))
    }

    fn cont_suspend(&self, tag_id: u32, payload: u64) -> OlangResult<u64> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .resume_reply
            .take()
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "wasmfx",
                reason: format!("unhandled WasmFX suspend on tag {tag_id} (payload {payload})"),
            })
    }

    fn cont_drop(&self, cont: WasmFxContRef) -> OlangResult<()> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .entries
            .remove(&cont)
            .map(|_| ())
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "wasmfx",
                reason: format!("unknown WasmFX continuation {}", cont.0),
            })
    }
}
