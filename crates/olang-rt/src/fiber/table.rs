// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Per-domain continuation fiber table, one-shot resumption guards, and algebraic effect dispatch.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};

use olang_error::{OlangError, OlangResult};

use crate::arch::MIN_FIBER_STACK_BYTES;
use crate::domain::DomainOutcome;
use crate::gc_minor::{FiberRootRole, FiberStackRoots};
use crate::ports::{ArenaRegion, FiberArchPort, OsMemoryPort, StackContextId};
use crate::value::RuntimeValue;

use super::{
    DynamicFiberStack, FiberTrap, HandlerKind, MIN_DYNAMIC_STACK_BYTES, ResumeSignal,
    native_coroutine_bootstrap,
};

/// Strongly typed identifier of an allocated continuation fiber stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FiberId(pub u64);

/// Strongly typed identifier of a one-shot captured continuation (`('a, 'b) continuation`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContinuationId(pub u64);

/// Outcome of attempting to claim an atomic one-shot continuation ([`OneShotGuard`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContinuationClaimOutcome {
    /// First `resume` or `discontinue` call atomically claimed the continuation.
    ClaimedOnce,
    /// Continuation was already consumed (`Effect.Continuation_already_resumed`).
    AlreadyConsumed,
}

/// Atomic one-shot linearity guard backing OCaml 5 continuations (`Effect.Continuation_already_resumed`).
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

    /// Atomically marks the continuation as consumed, reporting whether this call won linearity.
    ///
    /// # Returns
    /// [`ContinuationClaimOutcome::ClaimedOnce`] on the first call, or
    /// [`ContinuationClaimOutcome::AlreadyConsumed`] on subsequent calls.
    #[must_use]
    pub fn consume_once(&self) -> ContinuationClaimOutcome {
        if self.consumed.swap(true, Ordering::SeqCst) {
            ContinuationClaimOutcome::AlreadyConsumed
        } else {
            ContinuationClaimOutcome::ClaimedOnce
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
            if cont.guard.consume_once() == ContinuationClaimOutcome::AlreadyConsumed {
                return Ok(Some(FiberStepOutcome::Trapped(
                    FiberTrap::ContinuationAlreadyResumed,
                )));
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
