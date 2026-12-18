// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Continuation fiber stacks, dynamic stack growth/shrinking, and algebraic effect switching.
//!
//! Implements `@olang_rt_alloc_stack`, `@olang_rt_runstack`, `@olang_rt_perform`,
//! `@olang_rt_reperform`, `@olang_rt_resume`, and `@olang_rt_discontinue` over [`FiberArchPort`](crate::ports::FiberArchPort)
//! and [`OsMemoryPort`](crate::ports::OsMemoryPort), including `100,000+` frame dynamic stack reallocation with frame-link
//! relocation, `Effect.Continuation_already_resumed`, and `Effect.Unhandled`.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use olang_error::{OlangError, OlangResult};

use crate::arch::{HostFiberArchPort, MIN_FIBER_STACK_BYTES};
use crate::domain::{CamlDomainState, DomainId, DomainOutcome};
use crate::gc_minor::{FiberRootRole, FiberStackRoots, StackFrameActivation};
use crate::ports::{ArenaRegion, FiberArchPort, HostMemoryPort, OsMemoryPort, StackContextId};
use crate::value::RuntimeValue;

/// Default native fiber stack size in bytes (`64 KiB`).
pub const DEFAULT_NATIVE_FIBER_STACK_BYTES: usize = 64 * 1024;

/// Minimum dynamic shadow/frametable fiber stack arena size in bytes (`256` bytes = `32` words).
pub const MIN_DYNAMIC_STACK_BYTES: usize = 256;

/// Semantic effect-system fault conditions corresponding to OCaml 5 standard exceptions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FiberTrap {
    /// Resuming or discontinuing an already-consumed one-shot continuation (`Effect.Continuation_already_resumed`).
    ContinuationAlreadyResumed,
    /// Performing or reperforming an effect with no matching enclosing handler (`Effect.Unhandled(eff)`).
    UnhandledEffect(RuntimeValue),
}

/// Handler installation discipline (`Effect.Deep` vs `Effect.Shallow`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandlerKind {
    /// Deep handler remains installed around the resumed continuation automatically.
    Deep,
    /// Shallow handler detaches upon the first performed effect (`continue_with` supplies a fresh handler).
    Shallow,
}

/// Resumption signal delivered to a suspended leaf fiber at its `perform` site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResumeSignal {
    /// Normal `Effect.Deep.continue k v` value delivery.
    ContinueValue(RuntimeValue),
    /// `Effect.Deep.discontinue k exn` exception injection for `try..with` / `Fun.protect` cleanup.
    DiscontinueExn(RuntimeValue),
}

/// Dynamically growable and shrinkable call-frame stack relocating frame-pointer chains cleanly.
///
/// Frame layout at word offset `fp_word_ofs` (`3 + N` 64-bit words per frame):
/// - `word[0]`: absolute pointer address (`usize` as `u64`) of caller's frame (`0` for bottom frame)
/// - `word[1]`: `return_pc` (`u64` key into `FrametableRegistry`)
/// - `word[2]`: `num_roots` (`u64`)
/// - `word[3 .. 3 + N]`: live `RuntimeValue` root slots (at byte offsets `+24, +32, ...` from frame base)
#[derive(Debug)]
pub struct DynamicFiberStack {
    /// Backing memory arena managed via `OsMemoryPort`.
    arena: ArenaRegion,
    /// Minimum capacity floor in bytes (`>= 64`).
    min_bytes: usize,
    /// Number of 64-bit words currently occupied (`0..=capacity_words`).
    used_words: usize,
    /// Absolute byte address of the newest (topmost) frame (`0` when empty).
    top_fp_addr: usize,
    /// Active frame count (`0..`, tested at `100,000+` depth!).
    frame_count: usize,
    /// Count of dynamic growth reallocations performed.
    grow_events: u64,
    /// Count of dynamic shrink reallocations performed.
    shrink_events: u64,
}

impl DynamicFiberStack {
    /// Allocates a new [`DynamicFiberStack`] with `initial_bytes` capacity from `memory`.
    ///
    /// # Arguments
    /// * `memory` - [`OsMemoryPort`] arena allocator.
    /// * `initial_bytes` - Starting byte capacity (`>= 64`, power of two).
    ///
    /// # Returns
    /// Initialized empty [`DynamicFiberStack`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `initial_bytes < 64`, not a power of two, or allocation fails.
    pub fn create<M: OsMemoryPort>(memory: &M, initial_bytes: usize) -> OlangResult<Self> {
        if initial_bytes < 64 || !initial_bytes.is_power_of_two() {
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber-stack",
                reason: format!(
                    "initial fiber stack bytes {initial_bytes} must be a power of two >= 64"
                ),
            });
        }
        let arena = memory.allocate_arena(initial_bytes, 16)?;
        Ok(Self {
            arena,
            min_bytes: initial_bytes,
            used_words: 0,
            top_fp_addr: 0,
            frame_count: 0,
            grow_events: 0,
            shrink_events: 0,
        })
    }

    /// Returns the current frame depth (`0..`).
    ///
    /// # Returns
    /// Active frame count.
    #[must_use]
    pub const fn frame_count(&self) -> usize {
        self.frame_count
    }

    /// Returns the current arena byte capacity.
    ///
    /// # Returns
    /// Capacity in bytes.
    #[must_use]
    pub const fn capacity_bytes(&self) -> usize {
        self.arena.byte_len()
    }

    /// Returns the `(grow_events, shrink_events)` reallocation counters.
    ///
    /// # Returns
    /// Pair `(grow_events, shrink_events)`.
    #[must_use]
    pub const fn realloc_counts(&self) -> (u64, u64) {
        (self.grow_events, self.shrink_events)
    }

    /// Returns the absolute byte address of the topmost frame (`0` if empty).
    ///
    /// # Returns
    /// Top frame-pointer address.
    #[must_use]
    pub const fn top_fp_addr(&self) -> usize {
        self.top_fp_addr
    }

    /// Resizes the stack buffer to `new_bytes`, copying `[0..used_words)` and relocating every
    /// frame's saved caller `fp` link (`word[0]`) from `old_base` to `new_base`.
    ///
    /// # Arguments
    /// * `memory` - [`OsMemoryPort`] used to allocate the new arena and release the old arena.
    /// * `new_bytes` - Target capacity in bytes (`>= used_words * 8`).
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if allocation or release fails.
    fn resize_and_relocate<M: OsMemoryPort>(
        &mut self,
        memory: &M,
        new_bytes: usize,
    ) -> OlangResult<()> {
        let new_arena = memory.allocate_arena(new_bytes, 16)?;
        let old_base = self.arena.base_ptr().expose_provenance();
        let new_base = new_arena.base_ptr().expose_provenance();

        if self.used_words > 0 {
            // SAFETY: Both `self.arena` and `new_arena` contain at least `self.used_words` 64-bit words.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    self.arena.word_ptr(),
                    new_arena.word_ptr(),
                    self.used_words,
                );
            }
        }

        // Relocate `top_fp_addr` and walk the entire linked `fp` chain adjusting every saved link!
        if self.top_fp_addr != 0 {
            let top_rel = self.top_fp_addr.saturating_sub(old_base);
            self.top_fp_addr = new_base.saturating_add(top_rel);

            let mut cur_fp = self.top_fp_addr;
            while cur_fp != 0 {
                let fp_ptr = std::ptr::with_exposed_provenance_mut::<u64>(cur_fp);
                // SAFETY: `cur_fp` points to word 0 (`saved_fp`) of a valid frame inside `new_arena`.
                let saved_old_fp_u64 = unsafe { fp_ptr.read() };
                let saved_old_fp = usize::try_from(saved_old_fp_u64).unwrap_or(0);
                cur_fp = if saved_old_fp == 0 {
                    0
                } else {
                    let caller_rel = saved_old_fp.saturating_sub(old_base);
                    let relocated_fp = new_base.saturating_add(caller_rel);
                    // SAFETY: Write relocated caller frame pointer into `word[0]` of `cur_fp`.
                    unsafe { fp_ptr.write(u64::try_from(relocated_fp).unwrap_or(0)) };
                    relocated_fp
                };
            }
        }

        let old_arena = core::mem::replace(&mut self.arena, new_arena);
        // SAFETY: All pointers have been relocated to `self.arena`; `old_arena` is no longer referenced.
        unsafe { memory.release_arena(old_arena)? };
        Ok(())
    }

    /// Pushes a new call frame with `return_pc` and initial `live_roots`, growing the stack 2x if needed.
    ///
    /// # Arguments
    /// * `memory` - [`OsMemoryPort`] backing arena reallocations.
    /// * `return_pc` - Safepoint return PC key.
    /// * `live_roots` - Initial [`RuntimeValue`]s stored at byte offsets `+24, +32, ...` of the frame.
    ///
    /// # Returns
    /// Current `top_fp_addr` after pushing.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on size overflow or arena OOM.
    pub fn push_frame<M: OsMemoryPort>(
        &mut self,
        memory: &M,
        return_pc: u64,
        live_roots: &[RuntimeValue],
    ) -> OlangResult<usize> {
        let frame_words = 3_usize.saturating_add(live_roots.len());
        let needed_words = self.used_words.saturating_add(frame_words);
        let needed_bytes = needed_words.saturating_mul(8);

        if needed_bytes > self.arena.byte_len() {
            let mut target_cap = self.arena.byte_len();
            while target_cap < needed_bytes {
                target_cap = target_cap.saturating_mul(2);
            }
            self.resize_and_relocate(memory, target_cap)?;
            self.grow_events = self.grow_events.saturating_add(1);
        }

        // SAFETY: `self.used_words + frame_words` fits within `self.arena`.
        let frame_ptr = unsafe { self.arena.word_ptr().add(self.used_words) };
        let new_fp_addr = frame_ptr.expose_provenance();
        let prev_fp_u64 = u64::try_from(self.top_fp_addr).unwrap_or(0);
        let num_roots_u64 = u64::try_from(live_roots.len()).unwrap_or(0);

        // SAFETY: Writing `3 + live_roots.len()` words inside `self.arena`.
        unsafe {
            frame_ptr.write(prev_fp_u64);
            frame_ptr.add(1).write(return_pc);
            frame_ptr.add(2).write(num_roots_u64);
            for (idx, &rv) in live_roots.iter().enumerate() {
                frame_ptr.add(3_usize.saturating_add(idx)).write(rv.raw());
            }
        }

        self.used_words = needed_words;
        self.top_fp_addr = new_fp_addr;
        self.frame_count = self.frame_count.saturating_add(1);
        Ok(new_fp_addr)
    }

    /// Pops the topmost frame and returns its `(return_pc, Vec<RuntimeValue>)`, shrinking the stack
    /// by 2x when utilization falls to `<= 1/4` of current capacity (above `min_bytes`).
    ///
    /// # Arguments
    /// * `memory` - [`OsMemoryPort`] backing arena shrinking.
    ///
    /// # Returns
    /// Popped `(return_pc, live_roots)` values (including any GC updates applied while suspended!).
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if the stack is empty or shrinking fails.
    pub fn pop_frame<M: OsMemoryPort>(
        &mut self,
        memory: &M,
    ) -> OlangResult<(u64, Vec<RuntimeValue>)> {
        if self.frame_count == 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber-stack",
                reason: String::from("cannot pop_frame from empty DynamicFiberStack"),
            });
        }
        let frame_ptr = std::ptr::with_exposed_provenance_mut::<u64>(self.top_fp_addr);
        // SAFETY: `top_fp_addr` points to the topmost valid frame inside `self.arena`.
        let (prev_fp_u64, return_pc, num_roots_u64) = unsafe {
            (
                frame_ptr.read(),
                frame_ptr.add(1).read(),
                frame_ptr.add(2).read(),
            )
        };
        let root_count = usize::try_from(num_roots_u64).unwrap_or(0);
        let mut roots = Vec::with_capacity(root_count);
        let mut idx = 0_usize;
        while idx < root_count {
            // SAFETY: `3 + idx` lies inside the popped frame.
            let raw = unsafe { frame_ptr.add(3_usize.saturating_add(idx)).read() };
            roots.push(RuntimeValue::from_raw(raw));
            idx = idx.saturating_add(1);
        }

        let frame_words = 3_usize.saturating_add(root_count);
        self.used_words = self.used_words.saturating_sub(frame_words);
        self.top_fp_addr = usize::try_from(prev_fp_u64).unwrap_or(0);
        self.frame_count = self.frame_count.saturating_sub(1);

        let used_bytes = self.used_words.saturating_mul(8);
        let cur_cap = self.arena.byte_len();
        if cur_cap > self.min_bytes && used_bytes.saturating_mul(4) <= cur_cap {
            self.resize_and_relocate(memory, cur_cap / 2)?;
            self.shrink_events = self.shrink_events.saturating_add(1);
        }

        Ok((return_pc, roots))
    }

    /// Walks the linked frame-pointer chain from `top_fp_addr` to bottom and produces [`FiberStackRoots`]
    /// for minor/major GC root scanning.
    ///
    /// # Arguments
    /// * `role` - [`FiberRootRole`] (`Active`, `ParentHandler`, or `SuspendedContinuation`).
    /// * `handler_closure_slots` - Mutable pointers to handler closure slots on the fiber header.
    ///
    /// # Returns
    /// Populated [`FiberStackRoots`].
    #[must_use]
    pub fn build_gc_roots(
        &self,
        role: FiberRootRole,
        handler_closure_slots: Vec<*mut u64>,
    ) -> FiberStackRoots {
        let mut frames = Vec::with_capacity(self.frame_count);
        let mut cur_fp = self.top_fp_addr;
        while cur_fp != 0 {
            let fp_ptr = std::ptr::with_exposed_provenance_mut::<u64>(cur_fp);
            // SAFETY: Every `cur_fp != 0` in the linked chain lies inside `self.arena`.
            let (prev_fp_u64, return_pc) = unsafe { (fp_ptr.read(), fp_ptr.add(1).read()) };
            frames.push(StackFrameActivation {
                return_pc,
                frame_base: fp_ptr.cast::<u8>(),
            });
            cur_fp = usize::try_from(prev_fp_u64).unwrap_or(0);
        }
        FiberStackRoots {
            role,
            frames,
            handler_closure_slots,
        }
    }

    /// Releases the underlying `ArenaRegion` back to `memory` when the fiber completes or is dropped.
    ///
    /// # Arguments
    /// * `memory` - [`OsMemoryPort`] that allocated this stack.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if arena release fails.
    pub fn destroy<M: OsMemoryPort>(self, memory: &M) -> OlangResult<()> {
        // SAFETY: Consuming `self` guarantees no remaining frame pointers into `self.arena` will be used.
        unsafe { memory.release_arena(self.arena) }
    }
}

/// Strongly typed identifier of an allocated continuation fiber stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FiberId(pub u64);

/// Strongly typed identifier of a one-shot captured continuation (`('a, 'b) continuation`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContinuationId(pub u64);

///Atomic one-shot linearity guard backing OCaml 5 continuations (`Effect.Continuation_already_resumed`).
#[derive(Debug)]
pub struct OneShotGuard {
    /// `false` until consumed by the first `resume` or `discontinue` call.
    consumed: AtomicBool,
}

impl Default for OneShotGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl OneShotGuard {
    /// Creates an unconsumed [`OneShotGuard`].
    ///
    /// # Returns
    /// Fresh unconsumed [`OneShotGuard`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            consumed: AtomicBool::new(false),
        }
    }

    /// Atomically marks the continuation as consumed; fails with [`FiberTrap::ContinuationAlreadyResumed`] if already consumed.
    ///
    /// # Errors
    /// Returns `Err(FiberTrap::ContinuationAlreadyResumed)` if previously consumed.
    pub fn consume_once(&self) -> Result<(), FiberTrap> {
        if self.consumed.swap(true, Ordering::SeqCst) {
            Err(FiberTrap::ContinuationAlreadyResumed)
        } else {
            Ok(())
        }
    }

    /// Returns whether this continuation has already been consumed.
    ///
    /// # Returns
    /// `true` if consumed.
    #[must_use]
    pub fn is_consumed(&self) -> bool {
        self.consumed.load(Ordering::SeqCst)
    }
}

/// Effect-handler dispatch decision returned by an `effc` clause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EffHandlerDecision {
    /// Effect did not match this handler (`None` in OCaml 5 `effc`); runtime automatically `reperform`s to parent!
    ForwardToParent,
    /// Effect was intercepted by this handler, which immediately returns/produces `HandlerStep`.
    Intercepted,
}

/// Step outcome returned to an enclosing caller when a fiber finishes or suspends on an intercepted effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FiberStepOutcome {
    /// Fiber body completed normally with [`RuntimeValue`].
    CompletedValue(RuntimeValue),
    /// Fiber body terminated with uncaught exception [`RuntimeValue`].
    UncaughtExn(RuntimeValue),
    /// Fiber performed `effect` and was intercepted by the handler with fresh one-shot [`ContinuationId`].
    EffectIntercepted {
        /// Performed effect descriptor value.
        effect: RuntimeValue,
        /// Captured one-shot continuation token.
        continuation: ContinuationId,
    },
    /// Fiber trapped with [`FiberTrap`] (`UnhandledEffect` or `ContinuationAlreadyResumed`).
    Trapped(FiberTrap),
}

/// Filter predicate deciding whether a handler fiber intercepts a given effect [`RuntimeValue`].
pub type EffectFilterFn = fn(RuntimeValue) -> EffHandlerDecision;

/// Internal fiber record managed by [`FiberTable`].
#[derive(Debug)]
struct ManagedFiber<M: OsMemoryPort> {
    /// Backing native stack arena (`MIN_FIBER_STACK_BYTES..`).
    native_stack: ArenaRegion,
    /// Architecture stack context identifier in [`FiberArchPort`].
    arch_ctx: StackContextId,
    /// Dynamic call-frame shadow stack for frametable GC scanning and deep recursion.
    dynamic_frames: DynamicFiberStack,
    /// Enclosing parent handler fiber (`None` when detached inside a suspended continuation or root).
    parent: Option<FiberId>,
    /// Deep vs shallow handler behavior.
    kind: HandlerKind,
    /// Filter deciding whether `effc` intercepts or `reperform`s an effect.
    eff_filter: EffectFilterFn,
    /// Pinned handler closure words `[retc, exnc, effc]` scanned as GC roots.
    handler_closures: Box<[u64; 3]>,
    /// Owning memory reference marker.
    _phantom: core::marker::PhantomData<fn() -> M>,
}

/// Captured continuation chain (`leaf_fiber -> ... -> outer_forwarded_fiber`).
#[derive(Debug)]
struct ManagedContinuation {
    /// Atomic one-shot consumption guard.
    guard: OneShotGuard,
    /// Innermost suspended leaf fiber where `perform` occurred.
    leaf_fiber: FiberId,
    /// Outermost fiber in the captured chain (equals `leaf_fiber` unless `reperform` appended intermediate handlers).
    outer_fiber: FiberId,
}

/// Portable hexagonal fiber table over [`OsMemoryPort`] and [`FiberArchPort`].
///
/// Implements `@olang_rt_alloc_stack`, `@olang_rt_runstack`, `@olang_rt_perform`,
/// `@olang_rt_reperform`, `@olang_rt_resume`, and `@olang_rt_discontinue`.
#[derive(Debug)]
pub struct FiberTable<M: OsMemoryPort, A: FiberArchPort> {
    /// Memory arena provider.
    memory: M,
    /// Architecture context-switch provider.
    arch: A,
    /// Root OS thread stack context ID (`FiberId(0)`).
    root_ctx: StackContextId,
    /// Currently active [`FiberId`] (`FiberId(0)` for the root stack).
    active_fiber: FiberId,
    /// Monotonic ID counter for fibers and continuations.
    next_id: u64,
    /// Live fiber control blocks (`FiberId(1..)`).
    fibers: BTreeMap<FiberId, ManagedFiber<M>>,
    /// Live unconsumed/consumed continuation descriptors.
    continuations: BTreeMap<ContinuationId, ManagedContinuation>,
    /// Most recent [`ResumeSignal`] delivered into a resumed/discontinued leaf fiber.
    last_resume_signal: Option<ResumeSignal>,
}

impl<M: OsMemoryPort, A: FiberArchPort> FiberTable<M, A> {
    /// Initializes a [`FiberTable`] creating the root stack context (`FiberId(0)`).
    ///
    /// # Arguments
    /// * `memory` - [`OsMemoryPort`] allocator.
    /// * `arch` - [`FiberArchPort`] stack switcher.
    ///
    /// # Returns
    /// Initialized [`FiberTable`] with `active_fiber == FiberId(0)`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if root context creation fails.
    pub fn new(memory: M, arch: A) -> OlangResult<Self> {
        let root_ctx = arch.create_root_context()?;
        Ok(Self {
            memory,
            arch,
            root_ctx,
            active_fiber: FiberId(0),
            next_id: 1,
            fibers: BTreeMap::new(),
            continuations: BTreeMap::new(),
            last_resume_signal: None,
        })
    }

    /// Borrows the underlying [`OsMemoryPort`].
    ///
    /// # Returns
    /// Reference to `M`.
    #[must_use]
    pub const fn memory_port(&self) -> &M {
        &self.memory
    }

    /// Borrows the underlying [`FiberArchPort`].
    ///
    /// # Returns
    /// Reference to `A`.
    #[must_use]
    pub const fn arch_port(&self) -> &A {
        &self.arch
    }

    /// Returns the currently executing [`FiberId`] (`FiberId(0)` for the root stack).
    ///
    /// # Returns
    /// Active [`FiberId`].
    #[must_use]
    pub const fn active_fiber(&self) -> FiberId {
        self.active_fiber
    }

    /// Returns the most recent [`ResumeSignal`] delivered into the active fiber.
    ///
    /// # Returns
    /// `Some(ResumeSignal)` if resumed/discontinued.
    #[must_use]
    pub const fn last_resume_signal(&self) -> Option<ResumeSignal> {
        self.last_resume_signal
    }

    /// Resolves the [`StackContextId`] for `fiber_id` (`root_ctx` for `FiberId(0)`).
    ///
    /// # Arguments
    /// * `fiber_id` - Target [`FiberId`].
    ///
    /// # Returns
    /// Corresponding [`StackContextId`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `fiber_id` is unknown.
    pub fn context_of(&self, fiber_id: FiberId) -> OlangResult<StackContextId> {
        if fiber_id == FiberId(0) {
            return Ok(self.root_ctx);
        }
        let Some(rec) = self.fibers.get(&fiber_id) else {
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber",
                reason: format!("unknown FiberId {}", fiber_id.0),
            });
        };
        Ok(rec.arch_ctx)
    }

    /// Allocates a new continuation fiber stack (`@olang_rt_alloc_stack`).
    ///
    /// # Arguments
    /// * `kind` - [`HandlerKind::Deep`] or [`HandlerKind::Shallow`].
    /// * `eff_filter` - Effect matcher deciding whether `effc` intercepts or forwards.
    /// * `handler_closures` - `[retc, exnc, effc]` closure [`RuntimeValue`]s rooted on the fiber.
    ///
    /// # Returns
    /// Newly allocated [`FiberId`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if native stack, dynamic frame stack, or arch context allocation fails.
    pub fn alloc_stack(
        &mut self,
        kind: HandlerKind,
        eff_filter: EffectFilterFn,
        handler_closures: [RuntimeValue; 3],
    ) -> OlangResult<FiberId> {
        let native_stack = self.memory.allocate_arena(MIN_FIBER_STACK_BYTES, 16)?;
        let dyn_frames = match DynamicFiberStack::create(&self.memory, MIN_DYNAMIC_STACK_BYTES) {
            Ok(df) => df,
            Err(err) => {
                // SAFETY: `native_stack` was just allocated and is unreferenced.
                let _ = unsafe { self.memory.release_arena(native_stack) };
                return Err(err);
            }
        };
        let id = FiberId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);
        let id_usize = usize::try_from(id.0).unwrap_or(0);
        let arch_ctx = match self.arch.init_stack_context(
            native_stack.base_ptr(),
            native_stack.byte_len(),
            native_coroutine_bootstrap,
            id_usize,
        ) {
            Ok(ctx) => ctx,
            Err(err) => {
                let _ = dyn_frames.destroy(&self.memory);
                // SAFETY: `native_stack` was just allocated and `init_stack_context` failed.
                let _ = unsafe { self.memory.release_arena(native_stack) };
                return Err(err);
            }
        };
        let [c0, c1, c2] = handler_closures;
        self.fibers.insert(
            id,
            ManagedFiber {
                native_stack,
                arch_ctx,
                dynamic_frames: dyn_frames,
                parent: None,
                kind,
                eff_filter,
                handler_closures: Box::new([c0.raw(), c1.raw(), c2.raw()]),
                _phantom: core::marker::PhantomData,
            },
        );
        Ok(id)
    }

    /// Enters `child` from the current `active_fiber`, linking `child.parent = Some(active_fiber)` (`@olang_rt_runstack`).
    ///
    /// # Arguments
    /// * `child` - Allocated [`FiberId`] to enter.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `child` is unknown, already attached, or stack switching fails.
    ///
    /// # Safety
    /// Caller must ensure [`FiberArchPort`] contexts correspond to valid disjoint stacks (or simulated contexts).
    pub unsafe fn enter_runstack(&mut self, child: FiberId) -> OlangResult<()> {
        let caller = self.active_fiber;
        let caller_ctx = self.context_of(caller)?;
        let child_ctx = {
            let child_rec =
                self.fibers
                    .get_mut(&child)
                    .ok_or_else(|| OlangError::RuntimeFault {
                        subsystem: "fiber",
                        reason: format!("unknown FiberId {} in runstack", child.0),
                    })?;
            if child_rec.parent.is_some() {
                return Err(OlangError::RuntimeFault {
                    subsystem: "fiber",
                    reason: format!("FiberId {} already has an active parent", child.0),
                });
            }
            child_rec.parent = Some(caller);
            child_rec.arch_ctx
        };
        self.active_fiber = child;
        // SAFETY: Caller upholds `FiberArchPort::switch_stacks` preconditions.
        if let Err(err) = unsafe { self.arch.switch_stacks(caller_ctx, child_ctx) } {
            self.active_fiber = caller;
            self.fibers.entry(child).and_modify(|child_rec| {
                child_rec.parent = None;
            });
            return Err(err);
        }
        Ok(())
    }

    /// Completes the currently running `active_fiber`, switching back to its parent and reclaiming its stack.
    ///
    /// # Arguments
    /// * `outcome` - Normal return or uncaught exception from the completing fiber.
    ///
    /// # Returns
    /// [`FiberStepOutcome::CompletedValue`] or [`FiberStepOutcome::UncaughtExn`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if called on the root stack (`FiberId(0)`) or switching fails.
    ///
    /// # Safety
    /// Caller must uphold [`FiberArchPort::switch_stacks`] invariants.
    pub unsafe fn complete_active_fiber(
        &mut self,
        outcome: DomainOutcome,
    ) -> OlangResult<FiberStepOutcome> {
        let finishing = self.active_fiber;
        let Some(removed) = (finishing != FiberId(0))
            .then(|| self.fibers.remove(&finishing))
            .flatten()
        else {
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber",
                reason: format!("cannot complete root or unknown FiberId {}", finishing.0),
            });
        };
        let parent_id = removed.parent.unwrap_or(FiberId(0));
        let parent_ctx = self.context_of(parent_id)?;
        // SAFETY: Switching from `finishing` back to `parent_id` before destroying `finishing`.
        unsafe { self.arch.switch_stacks(removed.arch_ctx, parent_ctx)? };
        self.active_fiber = parent_id;

        let _ = self.arch.destroy_context(removed.arch_ctx);
        let _ = removed.dynamic_frames.destroy(&self.memory);
        // SAFETY: `finishing` has switched out and been removed from `self.fibers`.
        let _ = unsafe { self.memory.release_arena(removed.native_stack) };

        Ok(match outcome {
            DomainOutcome::Returned(v) => FiberStepOutcome::CompletedValue(v),
            DomainOutcome::Raised(exn) => FiberStepOutcome::UncaughtExn(exn),
        })
    }

    /// Performs algebraic `effect` on `active_fiber` (`@olang_rt_perform`), automatically forwarding
    /// via `@olang_rt_reperform` across any enclosing handlers whose `eff_filter` returns `ForwardToParent`!
    ///
    /// If `effect` reaches the root stack (`FiberId(0)`) unhandled, returns
    /// [`FiberStepOutcome::Trapped`] wrapping [`FiberTrap::UnhandledEffect`]!
    ///
    /// # Arguments
    /// * `effect` - Performed effect descriptor [`RuntimeValue`].
    ///
    /// # Returns
    /// [`FiberStepOutcome::EffectIntercepted`] on the matching handler stack, or `Trapped(UnhandledEffect)`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on corrupted fiber links or switch failure.
    ///
    /// # Safety
    /// Caller must uphold [`FiberArchPort::switch_stacks`] invariants.
    pub unsafe fn perform(&mut self, effect: RuntimeValue) -> OlangResult<FiberStepOutcome> {
        let leaf = self.active_fiber;
        if leaf == FiberId(0) {
            return Ok(FiberStepOutcome::Trapped(FiberTrap::UnhandledEffect(
                effect,
            )));
        }
        let k_id = ContinuationId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);
        self.continuations.insert(
            k_id,
            ManagedContinuation {
                guard: OneShotGuard::new(),
                leaf_fiber: leaf,
                outer_fiber: leaf,
            },
        );
        // SAFETY: Delegate to `dispatch_or_reperform` which detaches `leaf` from its parent and walks upward.
        unsafe { self.dispatch_or_reperform(effect, k_id, leaf) }
    }

    /// Explicitly forwards `(effect, k_id)` from the current handler fiber to its enclosing parent (`@olang_rt_reperform`).
    ///
    /// Appends the current `active_fiber` onto `k_id`'s outer fiber chain so intermediate frames and
    /// handler clauses remain intact when `k_id` is later resumed!
    ///
    /// # Arguments
    /// * `effect` - Effect descriptor [`RuntimeValue`].
    /// * `k_id` - Unconsumed [`ContinuationId`] being forwarded.
    ///
    /// # Returns
    /// [`FiberStepOutcome::EffectIntercepted`] at an outer handler, or `Trapped` on consumed continuation or root unhandled effect.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `k_id` is unknown.
    ///
    /// # Safety
    /// Caller must uphold [`FiberArchPort::switch_stacks`] invariants.
    pub unsafe fn reperform(
        &mut self,
        effect: RuntimeValue,
        k_id: ContinuationId,
    ) -> OlangResult<FiberStepOutcome> {
        let cur_handler_fiber = self.active_fiber;
        if cur_handler_fiber == FiberId(0) {
            return Ok(FiberStepOutcome::Trapped(FiberTrap::UnhandledEffect(
                effect,
            )));
        }
        let Some(cont_mut) = self.continuations.get_mut(&k_id) else {
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber",
                reason: format!("unknown ContinuationId {} in reperform", k_id.0),
            });
        };
        if cont_mut.guard.is_consumed() {
            return Ok(FiberStepOutcome::Trapped(
                FiberTrap::ContinuationAlreadyResumed,
            ));
        }
        let prev_outer = cont_mut.outer_fiber;
        cont_mut.outer_fiber = cur_handler_fiber;
        self.fibers.entry(prev_outer).and_modify(|prev_rec| {
            prev_rec.parent = Some(cur_handler_fiber);
        });
        // SAFETY: Now walk upward from `cur_handler_fiber` to its parent.
        unsafe { self.dispatch_or_reperform(effect, k_id, cur_handler_fiber) }
    }

    /// Internal upward walk detaching `outer` from its parent, switching to the parent stack,
    /// and checking whether `outer`'s handler intercepts `effect` or forwards via `reperform`.
    ///
    /// # Arguments
    /// * `effect` - Performed [`RuntimeValue`].
    /// * `k_id` - Active [`ContinuationId`].
    /// * `outer` - Starting outer [`FiberId`] of `k_id`.
    ///
    /// # Returns
    /// [`FiberStepOutcome`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on switch failure.
    ///
    /// # Safety
    /// Caller must uphold [`FiberArchPort::switch_stacks`] invariants.
    unsafe fn dispatch_or_reperform(
        &mut self,
        effect: RuntimeValue,
        k_id: ContinuationId,
        mut outer: FiberId,
    ) -> OlangResult<FiberStepOutcome> {
        while let Some(rec) = self.fibers.get_mut(&outer) {
            let parent_id = rec.parent.take().unwrap_or(FiberId(0));
            let outer_ctx = rec.arch_ctx;
            let filter_fn = rec.eff_filter;
            let parent_ctx = self.context_of(parent_id)?;
            // SAFETY: Switch out of `outer` into `parent_id`.
            unsafe { self.arch.switch_stacks(outer_ctx, parent_ctx)? };
            self.active_fiber = parent_id;

            match filter_fn(effect) {
                EffHandlerDecision::Intercepted => {
                    return Ok(FiberStepOutcome::EffectIntercepted {
                        effect,
                        continuation: k_id,
                    });
                }
                EffHandlerDecision::ForwardToParent => {
                    if parent_id != FiberId(0) {
                        // Chain `outer.parent = Some(parent_id)` and promote `k.outer_fiber = parent_id`!
                        self.fibers.entry(outer).and_modify(|outer_rec| {
                            outer_rec.parent = Some(parent_id);
                        });
                        self.continuations.entry(k_id).and_modify(|cont_mut| {
                            cont_mut.outer_fiber = parent_id;
                        });
                    }
                    outer = parent_id;
                }
            }
        }
        Ok(FiberStepOutcome::Trapped(FiberTrap::UnhandledEffect(
            effect,
        )))
    }

    /// Resumes one-shot continuation `k_id` delivering `val` (`@olang_rt_resume`).
    ///
    /// Atomically consumes `k_id`; if `k_id` was already resumed or discontinued, returns
    /// [`FiberStepOutcome::Trapped`] wrapping [`FiberTrap::ContinuationAlreadyResumed`]!
    ///
    /// # Arguments
    /// * `k_id` - Target [`ContinuationId`].
    /// * `val` - Resumption [`RuntimeValue`].
    /// * `shallow_replacement` - Optional `(eff_filter, [retc, exnc, effc])` when resuming a `Shallow` continuation via `continue_with`.
    ///
    /// # Returns
    /// `Ok(None)` upon switching into `k_id`'s leaf fiber, or `Ok(Some(Trapped(ContinuationAlreadyResumed)))`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `k_id` is unknown or stack switching fails.
    ///
    /// # Safety
    /// Caller must uphold [`FiberArchPort::switch_stacks`] invariants.
    pub unsafe fn resume(
        &mut self,
        k_id: ContinuationId,
        val: RuntimeValue,
        shallow_replacement: Option<(EffectFilterFn, [RuntimeValue; 3])>,
    ) -> OlangResult<Option<FiberStepOutcome>> {
        // SAFETY: Delegates to `resume_with_signal` with `ResumeSignal::ContinueValue(val)`.
        unsafe {
            self.resume_with_signal(k_id, ResumeSignal::ContinueValue(val), shallow_replacement)
        }
    }

    /// Discontinues one-shot continuation `k_id` raising `exn` at its suspended `perform` site (`@olang_rt_discontinue`).
    ///
    /// Atomically consumes `k_id`; if `k_id` was already resumed or discontinued, returns
    /// [`FiberStepOutcome::Trapped`] wrapping [`FiberTrap::ContinuationAlreadyResumed`]!
    ///
    /// # Arguments
    /// * `k_id` - Target [`ContinuationId`].
    /// * `exn` - Exception [`RuntimeValue`] injected into the suspended fiber.
    /// * `shallow_replacement` - Optional handler replacement for `Shallow.discontinue_with`.
    ///
    /// # Returns
    /// `Ok(None)` upon switching into `k_id`'s leaf fiber, or `Ok(Some(Trapped(ContinuationAlreadyResumed)))`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `k_id` is unknown or stack switching fails.
    ///
    /// # Safety
    /// Caller must uphold [`FiberArchPort::switch_stacks`] invariants.
    pub unsafe fn discontinue(
        &mut self,
        k_id: ContinuationId,
        exn: RuntimeValue,
        shallow_replacement: Option<(EffectFilterFn, [RuntimeValue; 3])>,
    ) -> OlangResult<Option<FiberStepOutcome>> {
        // SAFETY: Delegates to `resume_with_signal` with `ResumeSignal::DiscontinueExn(exn)`.
        unsafe {
            self.resume_with_signal(k_id, ResumeSignal::DiscontinueExn(exn), shallow_replacement)
        }
    }

    /// Shared implementation of `resume` and `discontinue` enforcing atomic one-shot linearity.
    ///
    /// # Arguments
    /// * `k_id` - Target [`ContinuationId`].
    /// * `signal` - [`ResumeSignal`] delivered to the leaf fiber.
    /// * `shallow_replacement` - Optional updated handler for `Shallow` continuations.
    ///
    /// # Returns
    /// `Ok(None)` on successful stack switch, or `Ok(Some(Trapped(ContinuationAlreadyResumed)))`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `k_id` is unknown or switching fails.
    ///
    /// # Safety
    /// Caller must uphold [`FiberArchPort::switch_stacks`] invariants.
    unsafe fn resume_with_signal(
        &mut self,
        k_id: ContinuationId,
        signal: ResumeSignal,
        shallow_replacement: Option<(EffectFilterFn, [RuntimeValue; 3])>,
    ) -> OlangResult<Option<FiberStepOutcome>> {
        let (leaf, outer) = {
            let cont = self
                .continuations
                .get(&k_id)
                .ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "fiber",
                    reason: format!("unknown ContinuationId {}", k_id.0),
                })?;
            if let Err(trap) = cont.guard.consume_once() {
                return Ok(Some(FiberStepOutcome::Trapped(trap)));
            }
            (cont.leaf_fiber, cont.outer_fiber)
        };

        let resumer = self.active_fiber;
        let resumer_ctx = self.context_of(resumer)?;
        let leaf_ctx = self.context_of(leaf)?;

        self.fibers.entry(outer).and_modify(|outer_rec| {
            if outer_rec.kind == HandlerKind::Shallow
                && let Some((new_filter, [c0, c1, c2])) = shallow_replacement
            {
                outer_rec.eff_filter = new_filter;
                *outer_rec.handler_closures = [c0.raw(), c1.raw(), c2.raw()];
            }
            outer_rec.parent = Some(resumer);
        });

        self.last_resume_signal = Some(signal);
        self.active_fiber = leaf;
        // SAFETY: Switching from `resumer` directly into `leaf` with `outer.parent = Some(resumer)` linked.
        unsafe { self.arch.switch_stacks(resumer_ctx, leaf_ctx)? };
        Ok(None)
    }

    /// Drops an unresumed continuation `k_id` and releases all detached fibers in its chain so GC finalizers run.
    ///
    /// # Arguments
    /// * `k_id` - Unresumed [`ContinuationId`] to drop.
    ///
    /// # Returns
    /// Number of detached fibers released from `k_id`'s chain.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `k_id` is unknown or already consumed.
    pub fn drop_unresumed_continuation(&mut self, k_id: ContinuationId) -> OlangResult<usize> {
        if self
            .continuations
            .get(&k_id)
            .is_some_and(|c| c.guard.is_consumed())
        {
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber",
                reason: format!("cannot drop already-consumed ContinuationId {}", k_id.0),
            });
        }
        let Some(cont) = self.continuations.remove(&k_id) else {
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber",
                reason: format!("unknown ContinuationId {}", k_id.0),
            });
        };
        let mut freed = 0_usize;
        let mut cur_opt = Some(cont.leaf_fiber);
        while let Some(removed) = cur_opt.and_then(|fid| self.fibers.remove(&fid)) {
            cur_opt = removed.parent;
            let _ = self.arch.destroy_context(removed.arch_ctx);
            let _ = removed.dynamic_frames.destroy(&self.memory);
            // SAFETY: `fid` was suspended inside an unresumed continuation and is now destroyed.
            let _ = unsafe { self.memory.release_arena(removed.native_stack) };
            freed = freed.saturating_add(1);
        }
        Ok(freed)
    }

    /// Mutably borrows the [`DynamicFiberStack`] of `fiber_id` to push/pop frametable activations.
    ///
    /// # Arguments
    /// * `fiber_id` - Target [`FiberId`].
    ///
    /// # Returns
    /// Mutable reference to [`DynamicFiberStack`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `fiber_id` is unknown (`FiberId(0)` has no child dynamic stack).
    pub fn dynamic_frames_mut(&mut self, fiber_id: FiberId) -> OlangResult<&mut DynamicFiberStack> {
        self.fibers
            .get_mut(&fiber_id)
            .map(|f| &mut f.dynamic_frames)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "fiber",
                reason: format!("unknown child FiberId {}", fiber_id.0),
            })
    }

    /// Collects [`FiberStackRoots`] across the active fiber, its parent handler chain, and all
    /// unconsumed suspended continuations in `reachable_continuations` for minor/major GC!
    ///
    /// # Arguments
    /// * `reachable_continuations` - Reachable [`ContinuationId`]s whose suspended stacks must be traced.
    ///
    /// # Returns
    /// Vector of [`FiberStackRoots`] tagged with `Active`, `ParentHandler`, or `SuspendedContinuation`.
    #[must_use]
    pub fn collect_all_fiber_roots(
        &mut self,
        reachable_continuations: &[ContinuationId],
    ) -> Vec<FiberStackRoots> {
        let mut out = Vec::new();

        // 1. Active fiber + parent handler chain.
        let mut cur_opt = (self.active_fiber != FiberId(0)).then_some(self.active_fiber);
        let mut is_first = true;
        while let Some(rec) = cur_opt.and_then(|cur| self.fibers.get_mut(&cur)) {
            let role = if is_first {
                FiberRootRole::Active
            } else {
                FiberRootRole::ParentHandler
            };
            is_first = false;
            let base_ptr = rec.handler_closures.as_mut_ptr();
            // SAFETY: `rec.handler_closures` is a pinned `[u64; 3]` array.
            let closure_slots = unsafe { vec![base_ptr, base_ptr.add(1), base_ptr.add(2)] };
            out.push(rec.dynamic_frames.build_gc_roots(role, closure_slots));
            let next = rec.parent.unwrap_or(FiberId(0));
            cur_opt = (next != FiberId(0)).then_some(next);
        }

        // 2. Reachable unconsumed suspended continuation fiber chains.
        for &k_id in reachable_continuations {
            let Some(cont) = self.continuations.get(&k_id) else {
                continue;
            };
            if cont.guard.is_consumed() {
                continue;
            }
            let mut f_opt = Some(cont.leaf_fiber);
            while let Some(rec) = f_opt.and_then(|fid| self.fibers.get_mut(&fid)) {
                let base_ptr = rec.handler_closures.as_mut_ptr();
                // SAFETY: `rec.handler_closures` is a pinned `[u64; 3]` array.
                let closure_slots = unsafe { vec![base_ptr, base_ptr.add(1), base_ptr.add(2)] };
                out.push(
                    rec.dynamic_frames
                        .build_gc_roots(FiberRootRole::SuspendedContinuation, closure_slots),
                );
                f_opt = rec.parent;
            }
        }

        out
    }
}

impl<M: OsMemoryPort, A: FiberArchPort> Drop for FiberTable<M, A> {
    fn drop(&mut self) {
        let _ = self.arch.destroy_context(self.root_ctx);
        for (_, removed) in core::mem::take(&mut self.fibers) {
            let _ = self.arch.destroy_context(removed.arch_ctx);
            let _ = removed.dynamic_frames.destroy(&self.memory);
            // SAFETY: `FiberTable` is dropping with exclusive `&mut self`.
            let _ = unsafe { self.memory.release_arena(removed.native_stack) };
        }
    }
}

/// Real host-CPU coroutine yielder executing genuine `aarch64` / `x86_64` stack switches!
#[derive(Debug)]
pub struct NativeCoroutineHost {
    /// Host memory provider allocating `64 KiB` coroutine stacks.
    memory: HostMemoryPort,
    /// Host CPU register/stack switcher.
    arch: HostFiberArchPort,
    /// Caller context ID.
    caller_ctx: StackContextId,
    /// Child fiber context ID.
    child_ctx: StackContextId,
    /// Backing child stack region.
    child_stack: ArenaRegion,
    /// Shared mailbox exchanging `(yielded_effect, resume_signal, final_outcome)` across stack switches.
    mailbox: Mutex<NativeCoroutineMailbox>,
}

/// Mailbox state shared between caller stack and child coroutine stack inside [`NativeCoroutineHost`].
#[derive(Debug)]
struct NativeCoroutineMailbox {
    /// Coroutine body function pointer executed on the child stack.
    body: fn(&NativeCoroutineHost, RuntimeValue) -> DomainOutcome,
    /// Initial argument passed to `body`.
    init_arg: RuntimeValue,
    /// Most recent yielded effect when child suspends (`None` when completed).
    yielded_effect: Option<RuntimeValue>,
    /// Signal delivered from caller to child upon resume/discontinue.
    resume_signal: Option<ResumeSignal>,
    /// Terminal `DomainOutcome` once `body` finishes.
    completed: Option<DomainOutcome>,
}

/// Step result observed on the caller stack when driving a [`NativeCoroutineHost`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeCoroutineStep {
    /// Child fiber suspended via `perform_on_native_stack(eff)`.
    Suspended(RuntimeValue),
    /// Child fiber returned or raised `DomainOutcome` and switched back to caller stack.
    Finished(DomainOutcome),
}

/// `extern "C"` bootstrap invoked on the newly switched 64 KiB `aarch64`/`x86_64` child stack!
///
/// # Arguments
/// * `host_addr` - Exposed provenance address of the owning [`NativeCoroutineHost`].
extern "C" fn native_coroutine_bootstrap(host_addr: usize) -> ! {
    let host_ptr = std::ptr::with_exposed_provenance::<NativeCoroutineHost>(host_addr);
    // SAFETY: `host_ptr` points to a heap-pinned `Box<NativeCoroutineHost>` valid for the coroutine's lifetime.
    let host = unsafe { &*host_ptr };
    let (body, arg) = {
        let guard = host
            .mailbox
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (guard.body, guard.init_arg)
    };
    let outcome = body(host, arg);
    {
        let mut guard = host
            .mailbox
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.yielded_effect = None;
        guard.completed = Some(outcome);
    }
    // SAFETY: `caller_ctx` is live and waiting inside `step_into_child` on the parent stack.
    unsafe { host.arch.jump_to_context_noreturn(host.caller_ctx) }
}

impl NativeCoroutineHost {
    /// Allocates a real native-stack coroutine over a `64 KiB` `mmap` stack using [`HostFiberArchPort`].
    ///
    /// # Arguments
    /// * `body` - Coroutine function executed on the fresh hardware stack.
    /// * `init_arg` - Initial [`RuntimeValue`] passed to `body`.
    ///
    /// # Returns
    /// Heap-pinned `Box<NativeCoroutineHost>` ready to be driven via [`Self::start`] / [`Self::resume`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if stack mapping or context setup fails.
    pub fn create(
        body: fn(&Self, RuntimeValue) -> DomainOutcome,
        init_arg: RuntimeValue,
    ) -> OlangResult<Box<Self>> {
        let memory = HostMemoryPort;
        let arch = HostFiberArchPort::new();
        let caller_ctx = arch.create_root_context()?;
        let child_stack = memory.allocate_arena(DEFAULT_NATIVE_FIBER_STACK_BYTES, 16)?;
        let mut boxed = Box::new(Self {
            memory,
            arch,
            caller_ctx,
            child_ctx: StackContextId(0),
            child_stack,
            mailbox: Mutex::new(NativeCoroutineMailbox {
                body,
                init_arg,
                yielded_effect: None,
                resume_signal: None,
                completed: None,
            }),
        });
        let self_addr = core::ptr::from_ref::<Self>(&*boxed).expose_provenance();
        let (base, len) = (child_stack.base_ptr(), child_stack.byte_len());
        let boot: extern "C" fn(usize) -> ! = native_coroutine_bootstrap;
        let real_child_ctx = boxed.arch.init_stack_context(base, len, boot, self_addr)?;
        boxed.child_ctx = real_child_ctx;
        Ok(boxed)
    }

    /// Enters the child coroutine for the first time from the caller stack.
    ///
    /// # Returns
    /// [`NativeCoroutineStep::Suspended`] or [`NativeCoroutineStep::Finished`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if already finished or stack switching fails.
    pub fn start(&self) -> OlangResult<NativeCoroutineStep> {
        self.step_into_child(None)
    }

    /// Resumes or discontinues a suspended child coroutine with `signal`.
    ///
    /// # Arguments
    /// * `signal` - [`ResumeSignal::ContinueValue`] or [`ResumeSignal::DiscontinueExn`].
    ///
    /// # Returns
    /// Next [`NativeCoroutineStep`] after the child suspends again or finishes.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if the child coroutine has already finished.
    pub fn resume(&self, signal: ResumeSignal) -> OlangResult<NativeCoroutineStep> {
        self.step_into_child(Some(signal))
    }

    /// Called FROM INSIDE the child hardware stack to perform `effect` and suspend back to the caller stack!
    ///
    /// # Arguments
    /// * `effect` - Effect [`RuntimeValue`] delivered to the caller's handler.
    ///
    /// # Returns
    /// [`ResumeSignal`] supplied when the caller subsequently invokes [`Self::resume`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if switching back fails or no [`ResumeSignal`] was provided.
    pub fn perform_from_child(&self, effect: RuntimeValue) -> OlangResult<ResumeSignal> {
        {
            let mut guard = self
                .mailbox
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.yielded_effect = Some(effect);
            guard.resume_signal = None;
        }
        // SAFETY: Switching from active `child_ctx` back to `caller_ctx`.
        unsafe { self.arch.switch_stacks(self.child_ctx, self.caller_ctx)? };

        let mut guard = self
            .mailbox
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sig_opt = guard.resume_signal.take();
        drop(guard);
        let Some(sig) = sig_opt else {
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber",
                reason: String::from("native coroutine resumed without ResumeSignal"),
            });
        };
        Ok(sig)
    }

    /// Internal caller-side transition into `child_ctx` and inspection of the post-switch mailbox.
    ///
    /// # Arguments
    /// * `signal` - `None` on initial `start`, `Some(ResumeSignal)` on `resume`.
    ///
    /// # Returns
    /// [`NativeCoroutineStep`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if coroutine already finished or switching fails.
    fn step_into_child(&self, signal: Option<ResumeSignal>) -> OlangResult<NativeCoroutineStep> {
        {
            let mut guard = self
                .mailbox
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.completed.is_some() {
                return Err(OlangError::RuntimeFault {
                    subsystem: "fiber",
                    reason: String::from("cannot enter already-completed NativeCoroutineHost"),
                });
            }
            guard.resume_signal = signal;
        }
        // SAFETY: Both `caller_ctx` and `child_ctx` are live disjoint stacks owned by `self`.
        unsafe { self.arch.switch_stacks(self.caller_ctx, self.child_ctx)? };

        let mut guard = self
            .mailbox
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(done) = guard.completed {
            drop(guard);
            return Ok(NativeCoroutineStep::Finished(done));
        }
        let eff = guard.yielded_effect.take().unwrap_or(RuntimeValue::UNIT);
        drop(guard);
        Ok(NativeCoroutineStep::Suspended(eff))
    }
}

impl Drop for NativeCoroutineHost {
    fn drop(&mut self) {
        let _ = self.arch.destroy_context(self.caller_ctx);
        let _ = self.arch.destroy_context(self.child_ctx);
        // SAFETY: `NativeCoroutineHost` is dropping with exclusive `&mut self`, so `child_stack` is idle.
        let _ = unsafe { self.memory.release_arena(self.child_stack) };
    }
}

/// Default initial dynamically grown fiber segment capacity in bytes (`2,048` bytes = `256` words).
pub const DYNAMIC_2KIB_FIBER_BYTES: usize = 2048;

/// Phantom typestate marker for a suspended continuation awaiting one-shot claim in the global registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unclaimed;

/// Phantom typestate marker for a continuation atomically claimed by a target [`DomainId`] for resumption.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClaimedByTargetDomain;

/// Phantom typestate marker proving [`CamlDomainState`] TLS reload after a cross-domain fiber switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DomainPtrRefreshed;

/// Compile-time phantom-typestate token tracking a suspended continuation across domain migration.
///
/// Enforces the three-stage transition `SuspendedFiber<Unclaimed>` ->
/// `SuspendedFiber<ClaimedByTargetDomain>` -> [`ResumedFiber<DomainPtrRefreshed>`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SuspendedFiber<State = Unclaimed> {
    /// Hardware fiber identifier (`>= 1`).
    fiber_id: u64,
    /// Domain on which the fiber most recently suspended.
    origin_domain: DomainId,
    /// Target domain that claimed this continuation (`origin_domain` until claimed).
    target_domain: DomainId,
    /// Number of inner `%reperform`-chained parent links migrating alongside this fiber.
    chained_depth: usize,
    /// Compile-time lifecycle typestate witness.
    _state: core::marker::PhantomData<State>,
}

impl SuspendedFiber<Unclaimed> {
    /// Records a newly suspended continuation on `origin_domain` carrying `chained_depth` inner `%reperform` links.
    ///
    /// # Arguments
    /// * `fiber_id` - Globally unique hardware fiber identifier (`>= 1`).
    /// * `origin_domain` - Suspending [`DomainId`].
    /// * `chained_depth` - Count of inner continuations owned in its `FiberParentChain`.
    ///
    /// # Returns
    /// [`SuspendedFiber<Unclaimed>`] ready to be stored in the global continuation registry.
    #[must_use]
    pub const fn new(fiber_id: u64, origin_domain: DomainId, chained_depth: usize) -> Self {
        Self {
            fiber_id,
            origin_domain,
            target_domain: origin_domain,
            chained_depth,
            _state: core::marker::PhantomData,
        }
    }

    /// Transitions this continuation from [`Unclaimed`] to [`ClaimedByTargetDomain`] upon atomic one-shot claim.
    ///
    /// # Arguments
    /// * `target_domain` - Resuming [`DomainId`] taking exclusive ownership of the fiber and its chain.
    ///
    /// # Returns
    /// [`SuspendedFiber<ClaimedByTargetDomain>`] bound to `target_domain`.
    #[must_use]
    pub const fn claim_for_domain(
        self,
        target_domain: DomainId,
    ) -> SuspendedFiber<ClaimedByTargetDomain> {
        SuspendedFiber {
            fiber_id: self.fiber_id,
            origin_domain: self.origin_domain,
            target_domain,
            chained_depth: self.chained_depth,
            _state: core::marker::PhantomData,
        }
    }
}

impl<State> SuspendedFiber<State> {
    /// Returns the hardware fiber identifier.
    ///
    /// # Returns
    /// Hardware fiber ID (`>= 1`).
    #[must_use]
    pub const fn fiber_id(&self) -> u64 {
        self.fiber_id
    }

    /// Returns the [`DomainId`] where this fiber suspended.
    ///
    /// # Returns
    /// Origin [`DomainId`].
    #[must_use]
    pub const fn origin_domain(&self) -> DomainId {
        self.origin_domain
    }

    /// Returns the number of inner `%reperform`-chained continuations attached to this fiber.
    ///
    /// # Returns
    /// Attached `FiberParentChain` depth.
    #[must_use]
    pub const fn chained_depth(&self) -> usize {
        self.chained_depth
    }
}

impl SuspendedFiber<ClaimedByTargetDomain> {
    /// Returns the claiming target [`DomainId`].
    ///
    /// # Returns
    /// Target [`DomainId`].
    #[must_use]
    pub const fn target_domain(&self) -> DomainId {
        self.target_domain
    }

    /// Completes cross-domain continuation resumption by validating the freshly reloaded TLS
    /// `*mut CamlDomainState` pointer on `target_domain` immediately after `switch_stacks`.
    ///
    /// # Arguments
    /// * `refreshed_ds` - Non-null `*mut CamlDomainState` reloaded from `target_domain`'s TLS.
    ///
    /// # Returns
    /// [`ResumedFiber<DomainPtrRefreshed>`] authorizing post-switch access to `young_ptr` and `exn_handler`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `refreshed_ds` is null or its `domain_id` mismatches `target_domain`.
    ///
    /// # Safety
    /// Caller must ensure `refreshed_ds` is either null or points to a live [`CamlDomainState`].
    pub unsafe fn refresh_domain_ptr(
        self,
        refreshed_ds: *mut CamlDomainState,
    ) -> OlangResult<ResumedFiber<DomainPtrRefreshed>> {
        if refreshed_ds.is_null() {
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber-migration",
                reason: String::from("null CamlDomainState pointer on continuation resume"),
            });
        }
        // SAFETY: Caller guarantees non-null `refreshed_ds` points to a live `CamlDomainState`.
        let actual_dom = unsafe { (*refreshed_ds).domain_id_typed() };
        if actual_dom != self.target_domain {
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber-migration",
                reason: format!(
                    "resumed fiber {} expected target domain {} but TLS holds domain {}",
                    self.fiber_id, self.target_domain.0, actual_dom.0
                ),
            });
        }
        Ok(ResumedFiber {
            fiber_id: self.fiber_id,
            origin_domain: self.origin_domain,
            active_domain: actual_dom,
            chained_depth: self.chained_depth,
            domain_state_ptr: refreshed_ds,
            _state: core::marker::PhantomData,
        })
    }

    /// Fast zero-`OlangResult` typestate refresh for `2 KiB` (`Dynamic2KiB`) fiber wakeup frames,
    /// returning `Some(ResumedFiber)` when `refreshed_ds` is non-null and matches `target_domain`.
    ///
    /// # Arguments
    /// * `refreshed_ds` - Reloaded TLS `*mut CamlDomainState` on the resuming domain.
    ///
    /// # Returns
    /// `Some(ResumedFiber<DomainPtrRefreshed>)` on valid domain reload, or `None`.
    ///
    /// # Safety
    /// Caller must ensure `refreshed_ds` is either null or points to a live [`CamlDomainState`].
    #[must_use]
    pub unsafe fn try_refresh_domain_ptr_fast(
        self,
        refreshed_ds: *mut CamlDomainState,
    ) -> Option<ResumedFiber<DomainPtrRefreshed>> {
        if refreshed_ds.is_null() {
            return None;
        }
        // SAFETY: Caller guarantees non-null `refreshed_ds` points to a live `CamlDomainState`.
        let actual_dom = unsafe { (*refreshed_ds).domain_id_typed() };
        if actual_dom != self.target_domain {
            return None;
        }
        Some(ResumedFiber {
            fiber_id: self.fiber_id,
            origin_domain: self.origin_domain,
            active_domain: actual_dom,
            chained_depth: self.chained_depth,
            domain_state_ptr: refreshed_ds,
            _state: core::marker::PhantomData,
        })
    }
}

/// Compile-time witness that a resumed fiber has reloaded its active `*mut CamlDomainState` from TLS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResumedFiber<State = DomainPtrRefreshed> {
    /// Hardware fiber identifier (`>= 1`).
    fiber_id: u64,
    /// Domain on which the fiber originally suspended.
    origin_domain: DomainId,
    /// Active domain on which the fiber is now executing.
    active_domain: DomainId,
    /// Number of inner `%reperform`-chained continuations migrated with this fiber.
    chained_depth: usize,
    /// Freshly reloaded `*mut CamlDomainState` on `active_domain`.
    domain_state_ptr: *mut CamlDomainState,
    /// Compile-time lifecycle typestate witness.
    _state: core::marker::PhantomData<State>,
}

impl ResumedFiber<DomainPtrRefreshed> {
    /// Returns the hardware fiber identifier.
    ///
    /// # Returns
    /// Hardware fiber ID (`>= 1`).
    #[must_use]
    pub const fn fiber_id(&self) -> u64 {
        self.fiber_id
    }

    /// Returns whether this continuation migrated across distinct domains (`origin_domain != active_domain`).
    ///
    /// # Returns
    /// `true` iff resumed on a different [`DomainId`] from where it suspended.
    #[must_use]
    pub fn migrated_across_domains(&self) -> bool {
        self.origin_domain != self.active_domain
    }

    /// Returns the active [`DomainId`] executing the resumed fiber.
    ///
    /// # Returns
    /// Active [`DomainId`].
    #[must_use]
    pub const fn active_domain(&self) -> DomainId {
        self.active_domain
    }

    /// Returns the count of inner `%reperform`-chained continuations transferred with this fiber.
    ///
    /// # Returns
    /// Transferred `FiberParentChain` depth.
    #[must_use]
    pub const fn chained_depth(&self) -> usize {
        self.chained_depth
    }

    /// Returns the freshly reloaded `*mut CamlDomainState` on `active_domain`.
    ///
    /// # Returns
    /// Validated `*mut CamlDomainState`.
    #[must_use]
    pub const fn domain_state_ptr(&self) -> *mut CamlDomainState {
        self.domain_state_ptr
    }
}
