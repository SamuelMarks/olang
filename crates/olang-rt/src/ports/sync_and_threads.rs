// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Host OS and deterministic simulated thread, mutex, condition-variable, and park synchronization ports.

#[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
use super::{DomainThreadingSupport, active_domain_threading_support};
use super::{SINGLE_THREADED_WASM_SPAWN_ERR, SimulatedSyncPort, SyncFaultKind};
use olang_error::{OlangError, OlangResult};
use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex};
#[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
use std::thread::JoinHandle;

/// Non-blocking mutex acquisition outcome (`try_lock`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LockAttemptOutcome {
    /// Lock was uncontended and is now held by the caller.
    Acquired,
    /// Lock is currently held by another owner.
    Contended,
}

/// Strongly typed identifier for an [`OsSyncPort`] mutex.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SyncMutexId(pub u64);

/// Strongly typed identifier for an [`OsSyncPort`] condition variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SyncCondvarId(pub u64);

/// Strongly typed identifier for an [`OsSyncPort`] atomic park/unpark token.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SyncParkId(pub u64);

/// Strongly typed identifier for an [`OsSyncPort`] OS thread handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SyncThreadId(pub u64);

/// Function-pointer thread entry descriptor avoiding dynamic trait objects (`Box<dyn FnOnce>`).
#[derive(Clone, Copy, Debug)]
pub struct ThreadTask {
    /// Entry function executed on the spawned thread.
    pub entry: fn(usize) -> u64,
    /// Opaque context word passed to `entry`.
    pub arg: usize,
}

/// Hexagonal port abstracting OS thread spawn/join, error-checking mutexes, condvars, and park/unpark.
pub trait OsSyncPort: std::fmt::Debug + Send + Sync {
    /// Spawns a new execution thread running `task`.
    ///
    /// # Arguments
    /// * `task` - Entry function pointer and context word.
    ///
    /// # Returns
    /// Handle [`SyncThreadId`] for joining the spawned thread.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if thread creation fails.
    fn spawn_thread(&self, task: ThreadTask) -> OlangResult<SyncThreadId>;

    /// Waits for `thread` to finish and returns its 64-bit exit word.
    ///
    /// # Arguments
    /// * `thread` - Handle previously returned by [`Self::spawn_thread`].
    ///
    /// # Returns
    /// 64-bit word returned by `task.entry`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `thread` is unknown or already joined.
    fn join_thread(&self, thread: SyncThreadId) -> OlangResult<u64>;

    /// Allocates a new unlocked error-checking mutex.
    ///
    /// # Returns
    /// Fresh [`SyncMutexId`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if mutex creation fails.
    fn mutex_create(&self) -> OlangResult<SyncMutexId>;

    /// Acquires `mutex` on behalf of `owner_token`, blocking if held by a different owner.
    ///
    /// # Arguments
    /// * `mutex` - Target mutex identifier.
    /// * `owner_token` - Non-zero caller domain/thread owner identifier.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `mutex` is unknown, `owner_token == 0`, or recursive self-deadlock is detected.
    fn mutex_lock(&self, mutex: SyncMutexId, owner_token: u64) -> OlangResult<()>;

    /// Attempts to acquire `mutex` without blocking.
    ///
    /// # Arguments
    /// * `mutex` - Target mutex identifier.
    /// * `owner_token` - Non-zero caller domain/thread owner identifier.
    ///
    /// # Returns
    /// [`LockAttemptOutcome::Acquired`] or [`LockAttemptOutcome::Contended`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `mutex` is unknown or `owner_token == 0`.
    fn mutex_try_lock(
        &self,
        mutex: SyncMutexId,
        owner_token: u64,
    ) -> OlangResult<LockAttemptOutcome>;

    /// Releases `mutex` currently held by `owner_token`.
    ///
    /// # Arguments
    /// * `mutex` - Target mutex identifier.
    /// * `owner_token` - Caller domain/thread owner identifier.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `mutex` is unknown, unlocked, or owned by a different token.
    fn mutex_unlock(&self, mutex: SyncMutexId, owner_token: u64) -> OlangResult<()>;

    /// Destroys an unlocked `mutex`.
    ///
    /// # Arguments
    /// * `mutex` - Target mutex identifier.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `mutex` is unknown or currently locked.
    fn mutex_destroy(&self, mutex: SyncMutexId) -> OlangResult<()>;

    /// Allocates a new condition variable.
    ///
    /// # Returns
    /// Fresh [`SyncCondvarId`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if condition variable creation fails.
    fn condvar_create(&self) -> OlangResult<SyncCondvarId>;

    /// Atomically releases `mutex`, waits on `condvar`, and re-acquires `mutex` for `owner_token`.
    ///
    /// # Arguments
    /// * `condvar` - Condition variable to wait on.
    /// * `mutex` - Held mutex protecting the predicate.
    /// * `owner_token` - Caller owner identifier currently holding `mutex`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `condvar`/`mutex` is unknown or `mutex` is not held by `owner_token`.
    fn condvar_wait(
        &self,
        condvar: SyncCondvarId,
        mutex: SyncMutexId,
        owner_token: u64,
    ) -> OlangResult<()>;

    /// Wakes up to one waiter blocked on `condvar`.
    ///
    /// # Arguments
    /// * `condvar` - Condition variable to signal.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `condvar` is unknown.
    fn condvar_signal(&self, condvar: SyncCondvarId) -> OlangResult<()>;

    /// Wakes all waiters blocked on `condvar`.
    ///
    /// # Arguments
    /// * `condvar` - Condition variable to broadcast.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `condvar` is unknown.
    fn condvar_broadcast(&self, condvar: SyncCondvarId) -> OlangResult<()>;

    /// Destroys `condvar`.
    ///
    /// # Arguments
    /// * `condvar` - Condition variable identifier.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `condvar` is unknown.
    fn condvar_destroy(&self, condvar: SyncCondvarId) -> OlangResult<()>;

    /// Creates a new atomic park/unpark permit slot.
    ///
    /// # Returns
    /// Fresh [`SyncParkId`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if park slot creation fails.
    fn park_create(&self) -> OlangResult<SyncParkId>;

    /// Consumes an available permit on `park_id` or blocks until [`Self::unpark`] supplies one.
    ///
    /// # Arguments
    /// * `park_id` - Target park slot identifier.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `park_id` is unknown.
    fn park(&self, park_id: SyncParkId) -> OlangResult<()>;

    /// Atomically makes a permit available on `park_id` and wakes a parked waiter if present.
    ///
    /// # Arguments
    /// * `park_id` - Target park slot identifier.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `park_id` is unknown.
    fn unpark(&self, park_id: SyncParkId) -> OlangResult<()>;

    /// Destroys `park_id`.
    ///
    /// # Arguments
    /// * `park_id` - Target park slot identifier.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `park_id` is unknown.
    fn park_destroy(&self, park_id: SyncParkId) -> OlangResult<()>;
}

/// Host mutex slot pairing an owner word with a condition variable for blocking acquisition.
#[derive(Debug, Default)]
struct HostMutexSlot {
    /// Current lock owner (`None` when unlocked).
    owner: Mutex<Option<u64>>,
    /// Queue waking contending lockers when `owner` becomes `None`.
    wake: Condvar,
}

/// Host condition variable slot tracking generation counters for deterministic wakeups.
#[derive(Debug, Default)]
struct HostCondvarSlot {
    /// Monotonic signal/broadcast epoch pair `(signal_tickets, broadcast_epoch)`.
    epochs: Mutex<(u64, u64)>,
    /// Underlying OS condition variable.
    cv: Condvar,
}

/// Host park/unpark permit slot.
#[derive(Debug, Default)]
struct HostParkSlot {
    /// Boolean permit flag (`true` if an unconsumed `unpark` occurred).
    permit: Mutex<bool>,
    /// Underlying OS condition variable waking a parked thread.
    cv: Condvar,
}

/// Registry state inside [`HostSyncPort`].
#[derive(Debug, Default)]
struct HostSyncState {
    /// Monotonic handle ID generator.
    next_id: u64,
    /// Spawned OS threads awaiting `join_thread`.
    #[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
    threads: BTreeMap<SyncThreadId, JoinHandle<u64>>,
    /// Active mutex slots.
    mutexes: BTreeMap<SyncMutexId, Arc<HostMutexSlot>>,
    /// Active condition variable slots.
    condvars: BTreeMap<SyncCondvarId, Arc<HostCondvarSlot>>,
    /// Active park/unpark slots.
    parks: BTreeMap<SyncParkId, Arc<HostParkSlot>>,
}

/// Production [`OsSyncPort`] backed by OS threads, mutexes, and condition variables.
#[derive(Debug, Default)]
pub struct HostSyncPort {
    /// Synchronized handle table.
    state: Mutex<HostSyncState>,
}

impl HostSyncPort {
    /// Creates a new [`HostSyncPort`].
    ///
    /// # Returns
    /// Fresh [`HostSyncPort`] instance.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocates the next non-zero handle integer.
    ///
    /// # Arguments
    /// * `guard` - Locked [`HostSyncState`].
    ///
    /// # Returns
    /// Monotonic non-zero `u64` identifier.
    const fn alloc_id(guard: &mut HostSyncState) -> u64 {
        guard.next_id = guard.next_id.saturating_add(1);
        guard.next_id
    }

    /// Looks up a cloned [`HostMutexSlot`] handle.
    ///
    /// # Arguments
    /// * `mutex` - Mutex identifier.
    ///
    /// # Returns
    /// Shared [`HostMutexSlot`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `mutex` is unknown.
    fn get_mutex(&self, mutex: SyncMutexId) -> OlangResult<Arc<HostMutexSlot>> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .mutexes
            .get(&mutex)
            .cloned()
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown mutex id {}", mutex.0),
            })
    }

    /// Looks up a cloned [`HostCondvarSlot`] handle.
    ///
    /// # Arguments
    /// * `condvar` - Condition variable identifier.
    ///
    /// # Returns
    /// Shared [`HostCondvarSlot`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `condvar` is unknown.
    fn get_condvar(&self, condvar: SyncCondvarId) -> OlangResult<Arc<HostCondvarSlot>> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .condvars
            .get(&condvar)
            .cloned()
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown condvar id {}", condvar.0),
            })
    }

    /// Looks up a cloned [`HostParkSlot`] handle.
    ///
    /// # Arguments
    /// * `park_id` - Park slot identifier.
    ///
    /// # Returns
    /// Shared [`HostParkSlot`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `park_id` is unknown.
    fn get_park(&self, park_id: SyncParkId) -> OlangResult<Arc<HostParkSlot>> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .parks
            .get(&park_id)
            .cloned()
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown park id {}", park_id.0),
            })
    }
}

impl OsSyncPort for HostSyncPort {
    fn spawn_thread(&self, task: ThreadTask) -> OlangResult<SyncThreadId> {
        #[cfg(all(target_family = "wasm", not(olang_wasm_threads)))]
        {
            let _ = task;
            Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: String::from(SINGLE_THREADED_WASM_SPAWN_ERR),
            })
        }
        #[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
        {
            if active_domain_threading_support() == DomainThreadingSupport::SingleThreadedWasm {
                return Err(OlangError::RuntimeFault {
                    subsystem: "os-sync",
                    reason: String::from(SINGLE_THREADED_WASM_SPAWN_ERR),
                });
            }
            let entry = task.entry;
            let arg = task.arg;
            let handle = std::thread::spawn(move || entry(arg));
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let id = SyncThreadId(Self::alloc_id(&mut guard));
            guard.threads.insert(id, handle);
            drop(guard);
            Ok(id)
        }
    }

    fn join_thread(&self, thread: SyncThreadId) -> OlangResult<u64> {
        #[cfg(all(target_family = "wasm", not(olang_wasm_threads)))]
        {
            let _ = &self.state;
            Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown or already-joined thread id {}", thread.0),
            })
        }
        #[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
        {
            let handle = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .threads
                .remove(&thread)
                .ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "os-sync",
                    reason: format!("unknown or already-joined thread id {}", thread.0),
                })?;
            handle.join().map_err(|_| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("OS thread {} terminated unexpectedly", thread.0),
            })
        }
    }

    fn mutex_create(&self) -> OlangResult<SyncMutexId> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = SyncMutexId(Self::alloc_id(&mut guard));
        guard.mutexes.insert(id, Arc::new(HostMutexSlot::default()));
        drop(guard);
        Ok(id)
    }

    fn mutex_lock(&self, mutex: SyncMutexId, owner_token: u64) -> OlangResult<()> {
        if owner_token == 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: String::from("mutex owner_token must be non-zero"),
            });
        }
        let slot = self.get_mutex(mutex)?;
        let mut owner = slot
            .owner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *owner == Some(owner_token) {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("recursive deadlock on error-checking mutex {}", mutex.0),
            });
        }
        while owner.is_some() {
            owner = slot
                .wake
                .wait(owner)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        *owner = Some(owner_token);
        drop(owner);
        Ok(())
    }

    fn mutex_try_lock(
        &self,
        mutex: SyncMutexId,
        owner_token: u64,
    ) -> OlangResult<LockAttemptOutcome> {
        if owner_token == 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: String::from("mutex owner_token must be non-zero"),
            });
        }
        let slot = self.get_mutex(mutex)?;
        let mut owner = slot
            .owner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let outcome = if owner.is_some() {
            LockAttemptOutcome::Contended
        } else {
            *owner = Some(owner_token);
            LockAttemptOutcome::Acquired
        };
        drop(owner);
        Ok(outcome)
    }

    fn mutex_unlock(&self, mutex: SyncMutexId, owner_token: u64) -> OlangResult<()> {
        let slot = self.get_mutex(mutex)?;
        let mut owner = slot
            .owner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *owner != Some(owner_token) {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!(
                    "mutex {} unlock mismatch: caller {owner_token} is not current owner",
                    mutex.0
                ),
            });
        }
        *owner = None;
        drop(owner);
        slot.wake.notify_one();
        Ok(())
    }

    fn mutex_destroy(&self, mutex: SyncMutexId) -> OlangResult<()> {
        let slot = self.get_mutex(mutex)?;
        let is_locked = slot
            .owner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some();
        if is_locked {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("cannot destroy locked mutex {}", mutex.0),
            });
        }
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .mutexes
            .remove(&mutex);
        Ok(())
    }

    fn condvar_create(&self) -> OlangResult<SyncCondvarId> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = SyncCondvarId(Self::alloc_id(&mut guard));
        guard
            .condvars
            .insert(id, Arc::new(HostCondvarSlot::default()));
        drop(guard);
        Ok(id)
    }

    fn condvar_wait(
        &self,
        condvar: SyncCondvarId,
        mutex: SyncMutexId,
        owner_token: u64,
    ) -> OlangResult<()> {
        let cv_slot = self.get_condvar(condvar)?;
        let mut epochs = cv_slot
            .epochs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let start_bcast = epochs.1;
        // Unlock `mutex` while holding `epochs` so no signal/broadcast between unlock and wait is lost.
        self.mutex_unlock(mutex, owner_token)?;
        loop {
            if epochs.0 > 0 {
                epochs.0 = epochs.0.saturating_sub(1);
                break;
            }
            if epochs.1 != start_bcast {
                break;
            }
            epochs = cv_slot
                .cv
                .wait(epochs)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        drop(epochs);
        self.mutex_lock(mutex, owner_token)
    }

    fn condvar_signal(&self, condvar: SyncCondvarId) -> OlangResult<()> {
        let cv_slot = self.get_condvar(condvar)?;
        let mut epochs = cv_slot
            .epochs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        epochs.0 = epochs.0.saturating_add(1);
        drop(epochs);
        cv_slot.cv.notify_one();
        Ok(())
    }

    fn condvar_broadcast(&self, condvar: SyncCondvarId) -> OlangResult<()> {
        let cv_slot = self.get_condvar(condvar)?;
        let mut epochs = cv_slot
            .epochs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        epochs.1 = epochs.1.saturating_add(1);
        drop(epochs);
        cv_slot.cv.notify_all();
        Ok(())
    }

    fn condvar_destroy(&self, condvar: SyncCondvarId) -> OlangResult<()> {
        let removed = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .condvars
            .remove(&condvar);
        removed.map(|_| ()).ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "os-sync",
            reason: format!("unknown condvar id {}", condvar.0),
        })
    }

    fn park_create(&self) -> OlangResult<SyncParkId> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = SyncParkId(Self::alloc_id(&mut guard));
        guard.parks.insert(id, Arc::new(HostParkSlot::default()));
        drop(guard);
        Ok(id)
    }

    fn park(&self, park_id: SyncParkId) -> OlangResult<()> {
        let slot = self.get_park(park_id)?;
        let mut permit = slot
            .permit
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while !*permit {
            permit = slot
                .cv
                .wait(permit)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        *permit = false;
        drop(permit);
        Ok(())
    }

    fn unpark(&self, park_id: SyncParkId) -> OlangResult<()> {
        let slot = self.get_park(park_id)?;
        let mut permit = slot
            .permit
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *permit = true;
        drop(permit);
        slot.cv.notify_one();
        Ok(())
    }

    fn park_destroy(&self, park_id: SyncParkId) -> OlangResult<()> {
        let removed = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .parks
            .remove(&park_id);
        removed.map(|_| ()).ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "os-sync",
            reason: format!("unknown park id {}", park_id.0),
        })
    }
}

impl OsSyncPort for SimulatedSyncPort {
    fn spawn_thread(&self, task: ThreadTask) -> OlangResult<SyncThreadId> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self::check_fault(&mut guard, SyncFaultKind::SpawnThread)?;
        guard.next_id = guard.next_id.saturating_add(1);
        let id = SyncThreadId(guard.next_id);
        drop(guard);

        let res = (task.entry)(task.arg);
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .thread_results
            .insert(id, res);
        Ok(id)
    }

    fn join_thread(&self, thread: SyncThreadId) -> OlangResult<u64> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .thread_results
            .remove(&thread)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown simulated thread {}", thread.0),
            })
    }

    fn mutex_create(&self) -> OlangResult<SyncMutexId> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self::check_fault(&mut guard, SyncFaultKind::MutexCreate)?;
        guard.next_id = guard.next_id.saturating_add(1);
        let id = SyncMutexId(guard.next_id);
        guard.mutex_owners.insert(id, None);
        drop(guard);
        Ok(id)
    }

    fn mutex_lock(&self, mutex: SyncMutexId, owner_token: u64) -> OlangResult<()> {
        if owner_token == 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: String::from("simulated mutex owner_token must be non-zero"),
            });
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = guard
            .mutex_owners
            .get_mut(&mutex)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown simulated mutex {}", mutex.0),
            })?;
        if let Some(existing) = *slot {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!(
                    "simulated single-thread contention/deadlock on mutex {} (held by {existing})",
                    mutex.0
                ),
            });
        }
        *slot = Some(owner_token);
        drop(guard);
        Ok(())
    }

    fn mutex_try_lock(
        &self,
        mutex: SyncMutexId,
        owner_token: u64,
    ) -> OlangResult<LockAttemptOutcome> {
        if owner_token == 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: String::from("simulated mutex owner_token must be non-zero"),
            });
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = guard
            .mutex_owners
            .get_mut(&mutex)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown simulated mutex {}", mutex.0),
            })?;
        let outcome = if slot.is_some() {
            LockAttemptOutcome::Contended
        } else {
            *slot = Some(owner_token);
            LockAttemptOutcome::Acquired
        };
        drop(guard);
        Ok(outcome)
    }

    fn mutex_unlock(&self, mutex: SyncMutexId, owner_token: u64) -> OlangResult<()> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = guard
            .mutex_owners
            .get_mut(&mutex)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown simulated mutex {}", mutex.0),
            })?;
        if *slot != Some(owner_token) {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("simulated mutex {} not held by {owner_token}", mutex.0),
            });
        }
        *slot = None;
        drop(guard);
        Ok(())
    }

    fn mutex_destroy(&self, mutex: SyncMutexId) -> OlangResult<()> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let state =
            guard
                .mutex_owners
                .get(&mutex)
                .copied()
                .ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "os-sync",
                    reason: format!("unknown simulated mutex {}", mutex.0),
                })?;
        if state.is_some() {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("cannot destroy locked simulated mutex {}", mutex.0),
            });
        }
        guard.mutex_owners.remove(&mutex);
        drop(guard);
        Ok(())
    }

    fn condvar_create(&self) -> OlangResult<SyncCondvarId> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self::check_fault(&mut guard, SyncFaultKind::CondvarCreate)?;
        guard.next_id = guard.next_id.saturating_add(1);
        let id = SyncCondvarId(guard.next_id);
        guard.condvars.insert(id, (0, 0));
        drop(guard);
        Ok(id)
    }

    fn condvar_wait(
        &self,
        condvar: SyncCondvarId,
        mutex: SyncMutexId,
        owner_token: u64,
    ) -> OlangResult<()> {
        self.mutex_unlock(mutex, owner_token)?;
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(counts) = guard.condvars.get_mut(&condvar) else {
            drop(guard);
            let _ = self.mutex_lock(mutex, owner_token);
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown simulated condvar {}", condvar.0),
            });
        };
        if counts.0 == 0 && counts.1 == 0 {
            drop(guard);
            let _ = self.mutex_lock(mutex, owner_token);
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!(
                    "simulated condvar {} waited with no pending signal/broadcast",
                    condvar.0
                ),
            });
        }
        if counts.0 > 0 {
            counts.0 = counts.0.saturating_sub(1);
        } else {
            counts.1 = 0;
        }
        drop(guard);
        self.mutex_lock(mutex, owner_token)
    }

    fn condvar_signal(&self, condvar: SyncCondvarId) -> OlangResult<()> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let counts = guard
            .condvars
            .get_mut(&condvar)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown simulated condvar {}", condvar.0),
            })?;
        counts.0 = counts.0.saturating_add(1);
        drop(guard);
        Ok(())
    }

    fn condvar_broadcast(&self, condvar: SyncCondvarId) -> OlangResult<()> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let counts = guard
            .condvars
            .get_mut(&condvar)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown simulated condvar {}", condvar.0),
            })?;
        counts.1 = counts.1.saturating_add(1);
        drop(guard);
        Ok(())
    }

    fn condvar_destroy(&self, condvar: SyncCondvarId) -> OlangResult<()> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .condvars
            .remove(&condvar)
            .map(|_| ())
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown simulated condvar {}", condvar.0),
            })
    }

    fn park_create(&self) -> OlangResult<SyncParkId> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self::check_fault(&mut guard, SyncFaultKind::ParkCreate)?;
        guard.next_id = guard.next_id.saturating_add(1);
        let id = SyncParkId(guard.next_id);
        guard.parks.insert(id, false);
        drop(guard);
        Ok(id)
    }

    fn park(&self, park_id: SyncParkId) -> OlangResult<()> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let permit = guard
            .parks
            .get_mut(&park_id)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown simulated park {}", park_id.0),
            })?;
        if !*permit {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("simulated park {} blocked without prior unpark", park_id.0),
            });
        }
        *permit = false;
        drop(guard);
        Ok(())
    }

    fn unpark(&self, park_id: SyncParkId) -> OlangResult<()> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let permit = guard
            .parks
            .get_mut(&park_id)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown simulated park {}", park_id.0),
            })?;
        *permit = true;
        drop(guard);
        Ok(())
    }

    fn park_destroy(&self, park_id: SyncParkId) -> OlangResult<()> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .parks
            .remove(&park_id)
            .map(|_| ())
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown simulated park {}", park_id.0),
            })
    }
}
