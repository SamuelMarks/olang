// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Stop-the-world safepoint coordinator and domain-aware mutex, condition, and semaphore primitives.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};

use olang_error::{OlangError, OlangResult};

use crate::ports::{LockAttemptOutcome, OsSyncPort, SyncCondvarId, SyncMutexId};

use super::{CamlDomainState, DomainId};

/// Execution mode of an attached domain with respect to the Stop-The-World safepoint protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DomainExecMode {
    /// Actively executing OCaml code and obligated to poll `young_limit` safepoints.
    Mutator,
    /// Executing an external blocking C call (`caml_enter_blocking_section`); does not block STW entry.
    BlockingSection,
    /// Domain has finished execution and detached from STW barriers.
    Terminated,
}

/// Per-domain record inside [`StwState`].
#[derive(Debug)]
struct StwDomainSlot {
    /// Current mutator / blocking-section / terminated status.
    mode: DomainExecMode,
    /// Raw pointer to the domain's pinned [`CamlDomainState`].
    state_ptr: *const CamlDomainState,
    /// Epoch of the latest STW request acknowledged by this domain at `poll_safepoint`.
    arrived_epoch: u64,
    /// Paused stack pointer recorded while this domain sleeps at an STW barrier.
    paused_sp: Option<usize>,
}

// SAFETY: `state_ptr` points to a heap-pinned `CamlDomainState` valid for the lifetime of the domain,
// and cross-thread mutations only call `signal_interrupt()` / `clear_interrupt()` on `AtomicU64`.
unsafe impl Send for StwDomainSlot {}

/// Shared state coordinating Stop-The-World (`STW`) handshakes across active domains.
#[derive(Debug, Default)]
struct StwState {
    /// Active and terminated domain records indexed by [`DomainId`].
    domains: BTreeMap<DomainId, StwDomainSlot>,
    /// Monotonic STW cycle counter (`1, 2, ...`).
    current_epoch: u64,
    /// `Some((epoch, leader_id))` while an STW handshake or STW work callback is active.
    active_stw: Option<(u64, DomainId)>,
}

/// Stop-The-World (`STW`) safepoint coordinator cooperating with blocking C sections.
#[derive(Debug, Default)]
pub struct StwCoordinator {
    /// Synchronized STW participant table.
    state: Mutex<StwState>,
    /// Condition variable waking the STW leader when mutators arrive / enter blocking sections,
    /// and waking paused mutators / returning C threads when STW finishes.
    cv: Condvar,
}

impl StwCoordinator {
    /// Creates an empty [`StwCoordinator`].
    ///
    /// # Returns
    /// Fresh [`StwCoordinator`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers `domain` in [`DomainExecMode::Mutator`] mode with its pinned `state`.
    ///
    /// If an STW cycle is currently active when a child domain attempts to attach, blocks until
    /// that STW cycle completes before admitting the new mutator.
    ///
    /// # Arguments
    /// * `domain` - Identifier of the attaching domain.
    /// * `state` - Reference to the domain's pinned [`CamlDomainState`].
    pub fn register_domain(&self, domain: DomainId, state: &CamlDomainState) {
        let ptr = core::ptr::from_ref(state);
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while guard.active_stw.is_some() {
            guard = self
                .cv
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        let epoch = guard.current_epoch;
        guard.domains.insert(
            domain,
            StwDomainSlot {
                mode: DomainExecMode::Mutator,
                state_ptr: ptr,
                arrived_epoch: epoch,
                paused_sp: None,
            },
        );
        drop(guard);
    }

    /// Marks `domain` as [`DomainExecMode::Terminated`] and notifies any waiting STW leader.
    ///
    /// # Arguments
    /// * `domain` - Identifier of the exiting domain.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `domain` is unknown.
    pub fn unregister_domain(&self, domain: DomainId) -> OlangResult<()> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = guard
            .domains
            .get_mut(&domain)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "stw",
                reason: format!("cannot unregister unknown domain {}", domain.0),
            })?;
        slot.mode = DomainExecMode::Terminated;
        drop(guard);
        self.cv.notify_all();
        Ok(())
    }

    /// Queries the live STW-barrier paused stack pointer of `domain` if currently parked in `poll_safepoint`
    /// or dual-leader `run_stw_handshake` cooperation.
    ///
    /// # Arguments
    /// * `domain` - Target [`DomainId`].
    ///
    /// # Returns
    /// `Some(paused_sp)` when `domain` is sleeping at an active STW barrier with a registered [`crate::arch::MachineContext`].
    #[must_use]
    pub fn paused_safepoint_sp(&self, domain: DomainId) -> Option<usize> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .domains
            .get(&domain)
            .and_then(|slot| slot.paused_sp)
    }

    /// Queries the current [`DomainExecMode`] of `domain`.
    ///
    /// # Arguments
    /// * `domain` - Target [`DomainId`].
    ///
    /// # Returns
    /// Current [`DomainExecMode`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `domain` is unknown.
    pub fn domain_mode(&self, domain: DomainId) -> OlangResult<DomainExecMode> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .domains
            .get(&domain)
            .map(|slot| slot.mode)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "stw",
                reason: format!("unknown domain {}", domain.0),
            })
    }

    /// Transitions `domain` from `Mutator` to `BlockingSection` (`caml_enter_blocking_section`).
    ///
    /// Immediately notifies any waiting STW leader so blocking C calls never delay GC.
    ///
    /// # Arguments
    /// * `domain` - Calling [`DomainId`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `domain` is unknown or not currently in `Mutator` mode.
    pub fn enter_blocking_section(&self, domain: DomainId) -> OlangResult<()> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = guard
            .domains
            .get_mut(&domain)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "stw",
                reason: format!("unknown domain {} entering blocking section", domain.0),
            })?;
        if slot.mode != DomainExecMode::Mutator {
            return Err(OlangError::RuntimeFault {
                subsystem: "stw",
                reason: format!(
                    "domain {} cannot enter blocking section from mode {:?}",
                    domain.0, slot.mode
                ),
            });
        }
        slot.mode = DomainExecMode::BlockingSection;
        drop(guard);
        self.cv.notify_all();
        Ok(())
    }

    /// Transitions `domain` from `BlockingSection` back to `Mutator` (`caml_leave_blocking_section`).
    ///
    /// Cooperates with STW by waiting until any active STW cycle completes before re-entering mutator mode.
    ///
    /// # Arguments
    /// * `domain` - Calling [`DomainId`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `domain` is unknown or not in `BlockingSection` mode.
    pub fn leave_blocking_section(&self, domain: DomainId) -> OlangResult<()> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let initial_mode = guard
            .domains
            .get(&domain)
            .map(|slot| slot.mode)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "stw",
                reason: format!("unknown domain {} leaving blocking section", domain.0),
            })?;
        if initial_mode != DomainExecMode::BlockingSection {
            return Err(OlangError::RuntimeFault {
                subsystem: "stw",
                reason: format!(
                    "domain {} cannot leave blocking section from mode {initial_mode:?}",
                    domain.0
                ),
            });
        }
        while guard.active_stw.is_some() {
            guard = self
                .cv
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        let epoch = guard.current_epoch;
        guard.domains.entry(domain).and_modify(|slot| {
            slot.mode = DomainExecMode::Mutator;
            slot.arrived_epoch = epoch;
            // SAFETY: `state_ptr` points to the live `CamlDomainState` of `domain`.
            unsafe { (*slot.state_ptr).clear_interrupt() };
        });
        drop(guard);
        Ok(())
    }

    /// Polls `domain`'s safepoint and joins any active Stop-The-World barrier until released.
    ///
    /// # Arguments
    /// * `domain` - Calling mutator [`DomainId`].
    ///
    /// # Returns
    /// `true` if `domain` participated in an STW barrier, `false` if no STW was active.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `domain` is unknown or not in `Mutator` mode.
    pub fn poll_safepoint(&self, domain: DomainId) -> OlangResult<bool> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mode = guard
            .domains
            .get(&domain)
            .map(|slot| slot.mode)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "stw",
                reason: format!("unknown domain {} polling safepoint", domain.0),
            })?;
        if mode != DomainExecMode::Mutator {
            return Err(OlangError::RuntimeFault {
                subsystem: "stw",
                reason: format!(
                    "domain {} polled safepoint while in {mode:?} mode",
                    domain.0
                ),
            });
        }
        let Some((stw_epoch, leader)) = guard.active_stw else {
            return Ok(false);
        };
        if leader == domain {
            return Ok(false);
        }
        let mut mc = crate::arch::MachineContext {
            words: [0_u64; crate::arch::MACHINE_CONTEXT_WORDS],
        };
        let paused_sp = crate::arch::capture_safepoint_paused_context_in_place!(&mut mc);
        crate::arch::record_paused_context_for_sp(paused_sp, mc);
        guard.domains.entry(domain).and_modify(|slot| {
            slot.arrived_epoch = stw_epoch;
            slot.paused_sp = (paused_sp != 0).then_some(paused_sp);
        });
        self.cv.notify_all();
        while guard
            .active_stw
            .is_some_and(|(active_ep, _)| active_ep == stw_epoch)
        {
            guard = self
                .cv
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        guard.domains.entry(domain).and_modify(|slot| {
            slot.paused_sp = None;
        });
        drop(guard);
        crate::arch::remove_paused_context_for_sp(paused_sp);
        Ok(true)
    }

    /// Checks whether every non-leader active mutator has arrived at `epoch` or entered a blocking section.
    ///
    /// # Arguments
    /// * `guard` - Locked [`StwState`].
    /// * `epoch` - Target STW epoch.
    /// * `leader` - Initiating leader [`DomainId`].
    ///
    /// # Returns
    /// `true` once all active peers are stopped at the safepoint or in C blocking sections.
    fn all_peers_stopped(guard: &StwState, epoch: u64, leader: DomainId) -> bool {
        guard.domains.iter().all(|(&dom_id, slot)| {
            dom_id == leader
                || match slot.mode {
                    DomainExecMode::Mutator => slot.arrived_epoch >= epoch,
                    DomainExecMode::BlockingSection | DomainExecMode::Terminated => true,
                }
        })
    }

    /// Executes a full Stop-The-World handshake led by `leader`, running `work` once all peers stop.
    ///
    /// If another domain is already leading an STW cycle when `leader` calls `run_stw_handshake`,
    /// `leader` first cooperates with that active STW barrier before initiating its own epoch,
    /// preventing dual-leader deadlocks!
    ///
    /// # Arguments
    /// * `leader` - Initiating mutator [`DomainId`].
    /// * `work` - Callback receiving the list of non-terminated [`DomainId`]s while the world is stopped.
    ///
    /// # Returns
    /// Result of `work`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `leader` is unknown or not in `Mutator` mode.
    pub fn run_stw_handshake<R, F>(&self, leader: DomainId, work: F) -> OlangResult<R>
    where
        F: FnOnce(&[DomainId]) -> R,
    {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let leader_mode = guard
            .domains
            .get(&leader)
            .map(|slot| slot.mode)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "stw",
                reason: format!("unknown STW leader domain {}", leader.0),
            })?;
        if leader_mode != DomainExecMode::Mutator {
            return Err(OlangError::RuntimeFault {
                subsystem: "stw",
                reason: format!(
                    "STW leader domain {} must be in Mutator mode, found {leader_mode:?}",
                    leader.0
                ),
            });
        }

        // Cooperate if another domain already won the race to lead an STW cycle!
        while let Some((other_epoch, _other_leader)) = guard.active_stw {
            let mut mc = crate::arch::MachineContext {
                words: [0_u64; crate::arch::MACHINE_CONTEXT_WORDS],
            };
            let paused_sp = crate::arch::capture_safepoint_paused_context_in_place!(&mut mc);
            crate::arch::record_paused_context_for_sp(paused_sp, mc);
            guard.domains.entry(leader).and_modify(|slot| {
                slot.arrived_epoch = other_epoch;
                slot.paused_sp = (paused_sp != 0).then_some(paused_sp);
            });
            self.cv.notify_all();
            while guard.active_stw.is_some_and(|(ep, _)| ep == other_epoch) {
                guard = self
                    .cv
                    .wait(guard)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            guard.domains.entry(leader).and_modify(|slot| {
                slot.paused_sp = None;
            });
            crate::arch::remove_paused_context_for_sp(paused_sp);
        }

        let epoch = guard.current_epoch.saturating_add(1);
        guard.current_epoch = epoch;
        guard.active_stw = Some((epoch, leader));

        for (&dom_id, slot) in &mut guard.domains {
            if dom_id == leader {
                slot.arrived_epoch = epoch;
            } else if slot.mode == DomainExecMode::Mutator {
                // SAFETY: `state_ptr` points to the live `CamlDomainState` of `dom_id`.
                unsafe { (*slot.state_ptr).signal_interrupt() };
            }
        }
        self.cv.notify_all();

        while !Self::all_peers_stopped(&guard, epoch, leader) {
            guard = self
                .cv
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }

        let live_domains: Vec<DomainId> = guard
            .domains
            .iter()
            .filter_map(|(&id, slot)| (slot.mode != DomainExecMode::Terminated).then_some(id))
            .collect();
        drop(guard);

        let result = work(&live_domains);

        let mut finish_guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for slot in finish_guard.domains.values() {
            if slot.mode != DomainExecMode::Terminated {
                // SAFETY: `state_ptr` remains valid for every non-terminated domain.
                unsafe { (*slot.state_ptr).clear_interrupt() };
            }
        }
        finish_guard.active_stw = None;
        drop(finish_guard);
        self.cv.notify_all();

        Ok(result)
    }
}

/// Domain-aware error-checking `Mutex` releasing the mutator lock across contended OS waits.
#[derive(Debug)]
pub struct DomainMutex {
    /// Underlying [`OsSyncPort`] mutex identifier.
    raw: SyncMutexId,
}

impl DomainMutex {
    /// Allocates a new unlocked [`DomainMutex`] on `sync`.
    ///
    /// # Arguments
    /// * `sync` - [`OsSyncPort`] provider.
    ///
    /// # Returns
    /// Initialized [`DomainMutex`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if OS mutex creation fails.
    pub fn create<S: OsSyncPort>(sync: &S) -> OlangResult<Self> {
        Ok(Self {
            raw: sync.mutex_create()?,
        })
    }

    /// Converts a [`DomainId`] into a non-zero 64-bit owner token (`domain.0 + 1`).
    ///
    /// # Arguments
    /// * `domain` - Owning [`DomainId`].
    ///
    /// # Returns
    /// Non-zero owner token `u64`.
    #[must_use]
    pub fn owner_token(domain: DomainId) -> u64 {
        u64::try_from(domain.0).unwrap_or(0).saturating_add(1)
    }

    /// Returns the underlying [`SyncMutexId`].
    ///
    /// # Returns
    /// Raw [`SyncMutexId`].
    #[must_use]
    pub const fn raw_id(&self) -> SyncMutexId {
        self.raw
    }

    /// Acquires this mutex for `domain`, cooperating with STW if contended.
    ///
    /// # Arguments
    /// * `domain` - Acquiring [`DomainId`].
    /// * `sync` - [`OsSyncPort`] provider.
    /// * `stw` - [`StwCoordinator`] releasing mutator lock on contention.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on recursive self-lock or sync fault.
    pub fn lock<S: OsSyncPort>(
        &self,
        domain: DomainId,
        sync: &S,
        stw: &StwCoordinator,
    ) -> OlangResult<()> {
        let token = Self::owner_token(domain);
        if sync.mutex_try_lock(self.raw, token)? == LockAttemptOutcome::Acquired {
            return Ok(());
        }
        stw.enter_blocking_section(domain)?;
        let lock_res = sync.mutex_lock(self.raw, token);
        let leave_res = stw.leave_blocking_section(domain);
        lock_res?;
        leave_res
    }

    /// Attempts to acquire this mutex for `domain` without blocking.
    ///
    /// # Arguments
    /// * `domain` - Acquiring [`DomainId`].
    /// * `sync` - [`OsSyncPort`] provider.
    ///
    /// # Returns
    /// [`LockAttemptOutcome::Acquired`] or [`LockAttemptOutcome::Contended`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on underlying sync error.
    pub fn try_lock<S: OsSyncPort>(
        &self,
        domain: DomainId,
        sync: &S,
    ) -> OlangResult<LockAttemptOutcome> {
        sync.mutex_try_lock(self.raw, Self::owner_token(domain))
    }

    /// Releases this mutex held by `domain`.
    ///
    /// # Arguments
    /// * `domain` - Releasing [`DomainId`].
    /// * `sync` - [`OsSyncPort`] provider.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `domain` does not hold this mutex.
    pub fn unlock<S: OsSyncPort>(&self, domain: DomainId, sync: &S) -> OlangResult<()> {
        sync.mutex_unlock(self.raw, Self::owner_token(domain))
    }

    /// Destroys this unlocked mutex in `sync`.
    ///
    /// # Arguments
    /// * `sync` - [`OsSyncPort`] provider.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if currently locked or already destroyed.
    pub fn destroy<S: OsSyncPort>(&self, sync: &S) -> OlangResult<()> {
        sync.mutex_destroy(self.raw)
    }
}

/// Domain-aware `Condition` variable releasing the mutator lock across OS waits.
#[derive(Debug)]
pub struct DomainCondition {
    /// Underlying [`OsSyncPort`] condition variable identifier.
    raw: SyncCondvarId,
}

impl DomainCondition {
    /// Allocates a new [`DomainCondition`] on `sync`.
    ///
    /// # Arguments
    /// * `sync` - [`OsSyncPort`] provider.
    ///
    /// # Returns
    /// Initialized [`DomainCondition`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if OS condvar creation fails.
    pub fn create<S: OsSyncPort>(sync: &S) -> OlangResult<Self> {
        Ok(Self {
            raw: sync.condvar_create()?,
        })
    }

    /// Atomically releases `mutex`, enters a blocking section across the OS wait, re-acquires the
    /// mutator lock (cooperating with STW), and re-locks `mutex` for `domain`.
    ///
    /// # Arguments
    /// * `domain` - Waiting [`DomainId`] currently holding `mutex`.
    /// * `mutex` - Held [`DomainMutex`].
    /// * `sync` - [`OsSyncPort`] provider.
    /// * `stw` - [`StwCoordinator`] managing mutator lock handshakes.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `mutex` is not held by `domain` or waiting fails.
    pub fn wait<S: OsSyncPort>(
        &self,
        domain: DomainId,
        mutex: &DomainMutex,
        sync: &S,
        stw: &StwCoordinator,
    ) -> OlangResult<()> {
        let token = DomainMutex::owner_token(domain);
        stw.enter_blocking_section(domain)?;
        let wait_res = sync.condvar_wait(self.raw, mutex.raw_id(), token);
        // Release `mutex` before `leave_blocking_section` if an STW handshake is active so another
        // mutator holding `mutex` cannot deadlock against STW; re-acquire cleanly once STW finishes.
        if wait_res.is_ok() {
            let _ = sync.mutex_unlock(mutex.raw_id(), token);
            stw.leave_blocking_section(domain)?;
            return mutex.lock(domain, sync, stw);
        }
        let _ = stw.leave_blocking_section(domain);
        wait_res
    }

    /// Wakes one waiter blocked on this condition variable (`Condition.signal`).
    ///
    /// # Arguments
    /// * `sync` - [`OsSyncPort`] provider.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `self` was destroyed.
    pub fn signal<S: OsSyncPort>(&self, sync: &S) -> OlangResult<()> {
        sync.condvar_signal(self.raw)
    }

    /// Wakes all waiters blocked on this condition variable (`Condition.broadcast`).
    ///
    /// # Arguments
    /// * `sync` - [`OsSyncPort`] provider.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `self` was destroyed.
    pub fn broadcast<S: OsSyncPort>(&self, sync: &S) -> OlangResult<()> {
        sync.condvar_broadcast(self.raw)
    }

    /// Destroys this condition variable in `sync`.
    ///
    /// # Arguments
    /// * `sync` - [`OsSyncPort`] provider.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if already destroyed.
    pub fn destroy<S: OsSyncPort>(&self, sync: &S) -> OlangResult<()> {
        sync.condvar_destroy(self.raw)
    }
}

/// Counting semaphore (`Semaphore.Counting`) cooperating with STW safepoints.
#[derive(Debug)]
pub struct CountingSemaphore {
    /// Mutex guarding `permits`.
    mtx: DomainMutex,
    /// Condition variable signaled when permits increase from `0`.
    cv: DomainCondition,
    /// Current non-negative permit count.
    permits: AtomicU64,
}

impl CountingSemaphore {
    /// Maximum permit count matching `Int32.max_int` / `Semaphore.Counting` bounds (`i32::MAX as u64`).
    pub const MAX_PERMITS: u64 = 0x7FFF_FFFF;

    /// Creates a new [`CountingSemaphore`] initialized with `initial_permits` (`0..=MAX_PERMITS`).
    ///
    /// # Arguments
    /// * `initial_permits` - Starting permit count.
    /// * `sync` - [`OsSyncPort`] provider.
    ///
    /// # Returns
    /// Initialized [`CountingSemaphore`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `initial_permits > Self::MAX_PERMITS` or sync creation fails.
    pub fn create<S: OsSyncPort>(initial_permits: u64, sync: &S) -> OlangResult<Self> {
        if initial_permits > Self::MAX_PERMITS {
            return Err(OlangError::RuntimeFault {
                subsystem: "semaphore",
                reason: format!(
                    "initial permit count {initial_permits} exceeds MAX_PERMITS {}",
                    Self::MAX_PERMITS
                ),
            });
        }
        let mtx = DomainMutex::create(sync)?;
        let cv = match DomainCondition::create(sync) {
            Ok(cond) => cond,
            Err(err) => {
                let _ = mtx.destroy(sync);
                return Err(err);
            }
        };
        Ok(Self {
            mtx,
            cv,
            permits: AtomicU64::new(initial_permits),
        })
    }

    /// Returns the current permit count (`Semaphore.Counting.get_value`).
    ///
    /// # Returns
    /// Current available permits.
    #[must_use]
    pub fn get_value(&self) -> u64 {
        self.permits.load(Ordering::SeqCst)
    }

    /// Releases one permit and wakes a waiting domain (`Semaphore.Counting.release`).
    ///
    /// # Arguments
    /// * `domain` - Calling [`DomainId`].
    /// * `sync` - [`OsSyncPort`] provider.
    /// * `stw` - [`StwCoordinator`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] (`Sys_error` overflow) if permits would exceed [`Self::MAX_PERMITS`].
    pub fn release<S: OsSyncPort>(
        &self,
        domain: DomainId,
        sync: &S,
        stw: &StwCoordinator,
    ) -> OlangResult<()> {
        self.mtx.lock(domain, sync, stw)?;
        let cur = self.permits.load(Ordering::SeqCst);
        if cur >= Self::MAX_PERMITS {
            let _ = self.mtx.unlock(domain, sync);
            return Err(OlangError::RuntimeFault {
                subsystem: "semaphore",
                reason: String::from("Semaphore.Counting.release: permit count overflow"),
            });
        }
        self.permits.store(cur.saturating_add(1), Ordering::SeqCst);
        let sig_res = self.cv.signal(sync);
        let unlock_res = self.mtx.unlock(domain, sync);
        sig_res?;
        unlock_res
    }

    /// Acquires one permit, blocking and cooperating with STW while `permits == 0`.
    ///
    /// # Arguments
    /// * `domain` - Acquiring [`DomainId`].
    /// * `sync` - [`OsSyncPort`] provider.
    /// * `stw` - [`StwCoordinator`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on synchronization failure.
    pub fn acquire<S: OsSyncPort>(
        &self,
        domain: DomainId,
        sync: &S,
        stw: &StwCoordinator,
    ) -> OlangResult<()> {
        self.mtx.lock(domain, sync, stw)?;
        while self.permits.load(Ordering::SeqCst) == 0 {
            if let Err(err) = self.cv.wait(domain, &self.mtx, sync, stw) {
                let _ = self.mtx.unlock(domain, sync);
                return Err(err);
            }
        }
        let cur = self.permits.load(Ordering::SeqCst);
        self.permits.store(cur.saturating_sub(1), Ordering::SeqCst);
        self.mtx.unlock(domain, sync)
    }

    /// Attempts to decrement `permits` without blocking (`Semaphore.Counting.try_acquire`).
    ///
    /// # Arguments
    /// * `domain` - Acquiring [`DomainId`].
    /// * `sync` - [`OsSyncPort`] provider.
    /// * `stw` - [`StwCoordinator`].
    ///
    /// # Returns
    /// [`LockAttemptOutcome::Acquired`] if a permit was consumed, [`LockAttemptOutcome::Contended`] if `0`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on synchronization failure.
    pub fn try_acquire<S: OsSyncPort>(
        &self,
        domain: DomainId,
        sync: &S,
        stw: &StwCoordinator,
    ) -> OlangResult<LockAttemptOutcome> {
        self.mtx.lock(domain, sync, stw)?;
        let cur = self.permits.load(Ordering::SeqCst);
        let outcome = if cur > 0 {
            self.permits.store(cur.saturating_sub(1), Ordering::SeqCst);
            LockAttemptOutcome::Acquired
        } else {
            LockAttemptOutcome::Contended
        };
        self.mtx.unlock(domain, sync)?;
        Ok(outcome)
    }
}

/// Strongly typed initial state for [`BinarySemaphore::create`] avoiding boolean mode arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinarySemaphoreInit {
    /// Binary semaphore starts with `1` permit available (`true` in `Semaphore.Binary.make`).
    Available,
    /// Binary semaphore starts empty (`false` in `Semaphore.Binary.make`).
    Empty,
}

/// Binary `{0, 1}` semaphore (`Semaphore.Binary`) cooperating with STW safepoints.
#[derive(Debug)]
pub struct BinarySemaphore {
    /// Mutex guarding `available`.
    mtx: DomainMutex,
    /// Condition variable signaled when `available` becomes `1`.
    cv: DomainCondition,
    /// Atomic `{0, 1}` permit flag.
    available: AtomicU64,
}

impl BinarySemaphore {
    /// Creates a new [`BinarySemaphore`] with `init` state.
    ///
    /// # Arguments
    /// * `init` - [`BinarySemaphoreInit::Available`] or [`BinarySemaphoreInit::Empty`].
    /// * `sync` - [`OsSyncPort`] provider.
    ///
    /// # Returns
    /// Initialized [`BinarySemaphore`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if underlying mutex/condvar creation fails.
    pub fn create<S: OsSyncPort>(init: BinarySemaphoreInit, sync: &S) -> OlangResult<Self> {
        let mtx = DomainMutex::create(sync)?;
        let cv = match DomainCondition::create(sync) {
            Ok(cond) => cond,
            Err(err) => {
                let _ = mtx.destroy(sync);
                return Err(err);
            }
        };
        let initial_word = match init {
            BinarySemaphoreInit::Available => 1_u64,
            BinarySemaphoreInit::Empty => 0_u64,
        };
        Ok(Self {
            mtx,
            cv,
            available: AtomicU64::new(initial_word),
        })
    }

    /// Sets the binary semaphore to available (`1`) idempotently and wakes one waiter (`Semaphore.Binary.release`).
    ///
    /// # Arguments
    /// * `domain` - Calling [`DomainId`].
    /// * `sync` - [`OsSyncPort`] provider.
    /// * `stw` - [`StwCoordinator`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on synchronization failure.
    pub fn release<S: OsSyncPort>(
        &self,
        domain: DomainId,
        sync: &S,
        stw: &StwCoordinator,
    ) -> OlangResult<()> {
        self.mtx.lock(domain, sync, stw)?;
        self.available.store(1, Ordering::SeqCst);
        let sig_res = self.cv.signal(sync);
        let unlock_res = self.mtx.unlock(domain, sync);
        sig_res?;
        unlock_res
    }

    /// Acquires the single permit, blocking and cooperating with STW while empty (`Semaphore.Binary.acquire`).
    ///
    /// # Arguments
    /// * `domain` - Acquiring [`DomainId`].
    /// * `sync` - [`OsSyncPort`] provider.
    /// * `stw` - [`StwCoordinator`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on synchronization failure.
    pub fn acquire<S: OsSyncPort>(
        &self,
        domain: DomainId,
        sync: &S,
        stw: &StwCoordinator,
    ) -> OlangResult<()> {
        self.mtx.lock(domain, sync, stw)?;
        while self.available.load(Ordering::SeqCst) == 0 {
            if let Err(err) = self.cv.wait(domain, &self.mtx, sync, stw) {
                let _ = self.mtx.unlock(domain, sync);
                return Err(err);
            }
        }
        self.available.store(0, Ordering::SeqCst);
        self.mtx.unlock(domain, sync)
    }

    /// Attempts to consume the binary permit without blocking (`Semaphore.Binary.try_acquire`).
    ///
    /// # Arguments
    /// * `domain` - Acquiring [`DomainId`].
    /// * `sync` - [`OsSyncPort`] provider.
    /// * `stw` - [`StwCoordinator`].
    ///
    /// # Returns
    /// [`LockAttemptOutcome::Acquired`] or [`LockAttemptOutcome::Contended`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on synchronization failure.
    pub fn try_acquire<S: OsSyncPort>(
        &self,
        domain: DomainId,
        sync: &S,
        stw: &StwCoordinator,
    ) -> OlangResult<LockAttemptOutcome> {
        self.mtx.lock(domain, sync, stw)?;
        let outcome = if self.available.swap(0, Ordering::SeqCst) == 1 {
            LockAttemptOutcome::Acquired
        } else {
            LockAttemptOutcome::Contended
        };
        self.mtx.unlock(domain, sync)?;
        Ok(outcome)
    }
}
