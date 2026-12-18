// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Multicore domains, `CamlDomainState`, `Domain.DLS`, synchronization primitives, and STW safepoints.
//!
//! Implements `#[repr(C)] CamlDomainState` matching `<caml/domain_state.h>` and `olang-lower-oml`,
//! `Domain.spawn` / `Domain.join` (value return and uncaught exception propagation), `Domain.DLS`
//! (`new_key` with `split_from_parent` inheritance and domain isolation), `Mutex`, `Condition`,
//! `Semaphore` (`Counting` and `Binary`), and `young_limit = u64::MAX` Stop-The-World handshakes
//! cooperating cleanly with blocking C sections (`enter_blocking_section` / `leave_blocking_section`).

use core::hash::{Hash, Hasher};
use core::marker::PhantomData;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use olang_error::{OlangError, OlangResult};

use crate::ports::{
    ArenaRegion, LockAttemptOutcome, OsMemoryPort, OsSyncPort, SyncCondvarId, SyncMutexId,
    SyncThreadId, ThreadTask,
};
use crate::value::RuntimeValue;

/// Sentinel stored in [`CamlDomainState::young_limit`] (`u64::MAX`) to trigger a safepoint/GC poll.
pub const STW_INTERRUPT_LIMIT: u64 = u64::MAX;

/// Default per-domain minor heap size in bytes (`2 MiB` = `262,144` 64-bit words, matching OCaml 5.5.2).
pub const DEFAULT_MINOR_HEAP_BYTES: usize = 2 * 1024 * 1024;

/// Compact default WebAssembly per-domain minor heap size in bytes (`512 KiB` = `65,536` 64-bit words).
pub const DEFAULT_WASM_MINOR_HEAP_BYTES: usize = 512 * 1024;

/// Fixed 64-bit little-endian pointer wrapper guaranteeing identical 8-byte size and alignment
/// inside `#[repr(C)]` runtime structs across 32-bit WebAssembly (`wasm32`) and 64-bit targets.
#[repr(C, align(8))]
pub struct AbiPtr64<T>(
    /// Zero-extended 64-bit pointer address with exposed provenance.
    u64,
    /// Variance and pointee-type marker.
    PhantomData<*mut T>,
);

impl<T> AbiPtr64<T> {
    /// Returns a null 64-bit ABI pointer (`0`).
    ///
    /// # Returns
    /// Null [`AbiPtr64`].
    #[must_use]
    pub const fn null() -> Self {
        Self(0, PhantomData)
    }

    /// Wraps a raw 64-bit integer address into an [`AbiPtr64`].
    ///
    /// # Arguments
    /// * `raw` - Raw 64-bit zero-extended pointer address.
    ///
    /// # Returns
    /// [`AbiPtr64`] storing `raw`.
    #[must_use]
    pub const fn from_raw_u64(raw: u64) -> Self {
        Self(raw, PhantomData)
    }

    /// Exposes provenance of `ptr` and stores its zero-extended 64-bit address.
    ///
    /// # Arguments
    /// * `ptr` - Mutable native pointer (`NULL` encodes as `0`).
    ///
    /// # Returns
    /// [`AbiPtr64`] encoding `ptr`.
    #[must_use]
    pub fn from_mut_ptr(ptr: *mut T) -> Self {
        let raw = u64::try_from(ptr.expose_provenance()).unwrap_or(0);
        Self(raw, PhantomData)
    }

    /// Exposes provenance of `ptr` and stores its zero-extended 64-bit address.
    ///
    /// # Arguments
    /// * `ptr` - Const native pointer (`NULL` encodes as `0`).
    ///
    /// # Returns
    /// [`AbiPtr64`] encoding `ptr`.
    #[must_use]
    pub fn from_const_ptr(ptr: *const T) -> Self {
        let raw = u64::try_from(ptr.expose_provenance()).unwrap_or(0);
        Self(raw, PhantomData)
    }

    /// Returns the raw 64-bit encoded address word.
    ///
    /// # Returns
    /// Raw `u64` address (`0` when null).
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Converts the 64-bit encoded address into a target-width `usize` (`0` if out of range on 32-bit targets).
    ///
    /// # Returns
    /// Target pointer-width byte address.
    #[must_use]
    pub fn addr(self) -> usize {
        usize::try_from(self.0).unwrap_or(0)
    }

    /// Tests whether this pointer is null (`raw == 0`).
    ///
    /// # Returns
    /// `true` when null.
    #[must_use]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }

    /// Reconstructs a mutable pointer `*mut T` with exposed provenance (`null_mut()` when `addr() == 0`).
    ///
    /// # Returns
    /// Mutable native pointer `*mut T`.
    #[must_use]
    pub fn as_mut_ptr(self) -> *mut T {
        core::ptr::with_exposed_provenance_mut::<T>(self.addr())
    }

    /// Reconstructs a const pointer `*const T` with exposed provenance (`null()` when `addr() == 0`).
    ///
    /// # Returns
    /// Const native pointer `*const T`.
    #[must_use]
    pub fn as_const_ptr(self) -> *const T {
        core::ptr::with_exposed_provenance::<T>(self.addr())
    }
}

impl<T> Clone for AbiPtr64<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for AbiPtr64<T> {}

impl<T> Default for AbiPtr64<T> {
    fn default() -> Self {
        Self::null()
    }
}

impl<T> PartialEq for AbiPtr64<T> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<T> Eq for AbiPtr64<T> {}

impl<T> Hash for AbiPtr64<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

impl<T> core::fmt::Debug for AbiPtr64<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "AbiPtr64(0x{:016x})", self.0)
    }
}

/// Byte offset of `young_ptr` inside [`CamlDomainState`] (`0`).
pub const OFFSET_YOUNG_PTR: usize = core::mem::offset_of!(CamlDomainState, young_ptr);
/// Byte offset of `young_limit` inside [`CamlDomainState`] (`8`).
pub const OFFSET_YOUNG_LIMIT: usize = core::mem::offset_of!(CamlDomainState, young_limit);
/// Byte offset of `young_start` inside [`CamlDomainState`] (`16`).
pub const OFFSET_YOUNG_START: usize = core::mem::offset_of!(CamlDomainState, young_start);
/// Byte offset of `young_end` inside [`CamlDomainState`] (`24`).
pub const OFFSET_YOUNG_END: usize = core::mem::offset_of!(CamlDomainState, young_end);
/// Byte offset of `current_stack` inside [`CamlDomainState`] (`32`).
pub const OFFSET_CURRENT_STACK: usize = core::mem::offset_of!(CamlDomainState, current_stack);
/// Byte offset of `c_stack` inside [`CamlDomainState`] (`40`).
pub const OFFSET_C_STACK: usize = core::mem::offset_of!(CamlDomainState, c_stack);
/// Byte offset of `exn_handler` inside [`CamlDomainState`] (`48`).
pub const OFFSET_EXN_HANDLER: usize = core::mem::offset_of!(CamlDomainState, exn_handler);
/// Byte offset of `dls_root` inside [`CamlDomainState`] (`56`).
pub const OFFSET_DLS_ROOT: usize = core::mem::offset_of!(CamlDomainState, dls_root);
/// Byte offset of `remembered_set` inside [`CamlDomainState`] (`64`).
pub const OFFSET_REMEMBERED_SET: usize = core::mem::offset_of!(CamlDomainState, remembered_set);
/// Byte offset of `local_roots` inside [`CamlDomainState`] (`72`).
pub const OFFSET_LOCAL_ROOTS: usize = core::mem::offset_of!(CamlDomainState, local_roots);
/// Byte offset of `domain_id` inside [`CamlDomainState`] (`80`).
pub const OFFSET_DOMAIN_ID: usize = core::mem::offset_of!(CamlDomainState, domain_id);
/// Byte offset of `domain_index` inside [`CamlDomainState`] (`88`).
pub const OFFSET_DOMAIN_INDEX: usize = core::mem::offset_of!(CamlDomainState, domain_index);
/// Maximum concurrent domain slot count (`128`, matching `<caml/domain.h>` `Max_domains`).
pub const MAX_DOMAINS: usize = 128;

/// Linked shadow-stack frame matching `struct caml__roots_block` in `<caml/memory.h>`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CamlRootsBlock {
    /// Previous caller frame in the domain's local-roots linked list.
    pub next: AbiPtr64<Self>,
    /// Number of active pointer tables (`0..=5`).
    pub ntables: i64,
    /// Number of `value` slots per table (`>= 0`).
    pub nitems: i64,
    /// Pointers to stack-allocated `value` variables or arrays scanned/updated by GC.
    pub tables: [AbiPtr64<u64>; 5],
}

/// Per-domain C-ABI runtime state matching `struct caml_domain_state` in `<caml/domain_state.h>`.
#[repr(C)]
#[derive(Debug)]
pub struct CamlDomainState {
    /// Offset `0`: Bump-allocation cursor moving downward from `young_end` toward `young_start`.
    pub young_ptr: AbiPtr64<u64>,
    /// Offset `8`: Lower allocation bound (`young_start` address normally, `u64::MAX` on STW interrupt).
    pub young_limit: AtomicU64,
    /// Offset `16`: Lowest word address of the domain's minor heap arena.
    pub young_start: AbiPtr64<u64>,
    /// Offset `24`: One-past-end word address of the domain's minor heap arena.
    pub young_end: AbiPtr64<u64>,
    /// Offset `32`: Active continuation fiber stack descriptor pointer.
    pub current_stack: AbiPtr64<u8>,
    /// Offset `40`: Saved C call-stack descriptor across OCaml-to-C transitions.
    pub c_stack: AbiPtr64<u8>,
    /// Offset `48`: Top exception trap / C `caml_callback*_exn` handler frame pointer.
    pub exn_handler: AbiPtr64<u8>,
    /// Offset `56`: Per-domain `Domain.DLS` root word.
    pub dls_root: u64,
    /// Offset `64`: Major-to-minor generational `caml_modify` remembered-set buffer pointer.
    pub remembered_set: AbiPtr64<u8>,
    /// Offset `72`: Head of the `CAMLparam*` / `CAMLlocal*` shadow-stack root chain.
    pub local_roots: AbiPtr64<CamlRootsBlock>,
    /// Offset `80`: Unique non-negative integer identifier of this domain (`0` for main domain).
    pub domain_id: u64,
    /// Offset `88`: Dense reusable domain slot index in `0..MAX_DOMAINS` (`boxroot` / `Domain.self_index`).
    pub domain_index: u64,
    /// Offset `96`: Thread-local active `BiBOP` slab cache per [`crate::gc_slab::PoolSizeClass`].
    pub major_slab_cache: crate::gc_slab::DomainMajorSlabCache,
}

/// Compile-time ABI layout assertions for [`AbiPtr64`], [`CamlDomainState`], and [`CamlRootsBlock`].
const _: () = {
    assert!(size_of::<AbiPtr64<u8>>() == 8);
    assert!(align_of::<AbiPtr64<u8>>() == 8);
    assert!(OFFSET_YOUNG_PTR == 0);
    assert!(OFFSET_YOUNG_LIMIT == 8);
    assert!(OFFSET_YOUNG_START == 16);
    assert!(OFFSET_YOUNG_END == 24);
    assert!(OFFSET_CURRENT_STACK == 32);
    assert!(OFFSET_C_STACK == 40);
    assert!(OFFSET_EXN_HANDLER == 48);
    assert!(OFFSET_DLS_ROOT == 56);
    assert!(OFFSET_REMEMBERED_SET == 64);
    assert!(OFFSET_LOCAL_ROOTS == 72);
    assert!(OFFSET_DOMAIN_ID == 80);
    assert!(OFFSET_DOMAIN_INDEX == 88);
    assert!(size_of::<CamlRootsBlock>() == 64);
    assert!(align_of::<CamlRootsBlock>() == 8);
};

// SAFETY: Each `CamlDomainState` is mutated locally by its owning mutator domain or inspected while
// all mutators are paused at a Stop-The-World barrier, while cross-domain signaling uses `AtomicU64`.
unsafe impl Send for CamlDomainState {}
// SAFETY: Cross-domain interrupt writes target only `young_limit: AtomicU64`.
unsafe impl Sync for CamlDomainState {}

impl CamlDomainState {
    /// Initializes a [`CamlDomainState`] backed by `minor_arena` for `domain_id`.
    ///
    /// # Arguments
    /// * `domain_id` - Unique domain identifier (`0` for main domain).
    /// * `minor_arena` - Allocated word-aligned minor heap [`ArenaRegion`].
    ///
    /// # Returns
    /// Initialized [`CamlDomainState`] with `young_ptr == young_end` and `young_limit == young_start`.
    #[must_use]
    pub fn from_minor_arena(domain_id: DomainId, minor_arena: ArenaRegion) -> Self {
        let word_count = minor_arena.byte_len() / 8;
        let start_ptr = minor_arena.word_ptr();
        // SAFETY: `minor_arena` has `word_count * 8 <= byte_len` mapped bytes starting at `start_ptr`.
        let end_ptr = unsafe { start_ptr.add(word_count) };
        let start_abi = AbiPtr64::from_mut_ptr(start_ptr);
        let end_abi = AbiPtr64::from_mut_ptr(end_ptr);
        let dom_u64 = u64::try_from(domain_id.0).unwrap_or(0);
        Self {
            young_ptr: end_abi,
            young_limit: AtomicU64::new(start_abi.raw()),
            young_start: start_abi,
            young_end: end_abi,
            current_stack: AbiPtr64::null(),
            c_stack: AbiPtr64::null(),
            exn_handler: AbiPtr64::null(),
            dls_root: RuntimeValue::UNIT.raw(),
            remembered_set: AbiPtr64::null(),
            local_roots: AbiPtr64::null(),
            domain_id: dom_u64,
            domain_index: dom_u64
                .checked_rem(u64::try_from(MAX_DOMAINS).unwrap_or(128))
                .unwrap_or(0),
            major_slab_cache: crate::gc_slab::DomainMajorSlabCache::new(),
        }
    }

    /// Returns this domain's identifier as a target-width `usize`.
    ///
    /// # Returns
    /// Zero-based domain identifier.
    #[must_use]
    pub fn domain_id_usize(&self) -> usize {
        usize::try_from(self.domain_id).unwrap_or(0)
    }

    /// Returns this domain's strongly typed [`DomainId`].
    ///
    /// # Returns
    /// [`DomainId`] wrapper for `self.domain_id`.
    #[must_use]
    pub fn domain_id_typed(&self) -> DomainId {
        DomainId(self.domain_id_usize())
    }

    /// Returns the baseline non-interrupted `young_limit` address (`young_start`).
    ///
    /// # Returns
    /// 64-bit address of `young_start`.
    #[must_use]
    pub const fn normal_young_limit(&self) -> u64 {
        self.young_start.raw()
    }

    /// Triggers an asynchronous safepoint/GC interrupt on this domain (`young_limit = u64::MAX`).
    pub fn signal_interrupt(&self) {
        self.young_limit
            .store(STW_INTERRUPT_LIMIT, Ordering::SeqCst);
    }

    /// Clears a pending safepoint interrupt by restoring `young_limit` to `young_start`.
    pub fn clear_interrupt(&self) {
        self.young_limit
            .store(self.normal_young_limit(), Ordering::SeqCst);
    }

    /// Checks whether an STW or GC interrupt is currently pending (`young_limit == u64::MAX`).
    ///
    /// # Returns
    /// `true` if `young_limit == STW_INTERRUPT_LIMIT`.
    #[must_use]
    pub fn is_interrupted(&self) -> bool {
        self.young_limit.load(Ordering::SeqCst) == STW_INTERRUPT_LIMIT
    }
}

/// Strongly typed non-negative domain identifier (`0` is the initial main domain).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DomainId(pub usize);

///Strongly typed `Domain.DLS` key identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DlsKeyId(pub usize);

/// Outcome produced by a spawned domain's entry thunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DomainOutcome {
    /// Domain finished normally returning a [`RuntimeValue`].
    Returned(RuntimeValue),
    /// Domain terminated with an uncaught OCaml exception [`RuntimeValue`].
    Raised(RuntimeValue),
}

/// Lazy initializer callback for a `Domain.DLS` key when first accessed on a domain.
pub type DlsInitFn = fn() -> RuntimeValue;

/// Optional parent-to-child state splitting callback for `Domain.DLS.new_key ?split_from_parent`.
pub type DlsSplitFn = fn(RuntimeValue) -> RuntimeValue;

/// Registered `Domain.DLS` key descriptor.
#[derive(Clone, Copy, Debug)]
struct DlsKeyEntry {
    /// Default initializer run when a domain reads an unpopulated key.
    init: DlsInitFn,
    /// Optional transformation inheriting a parent domain's value upon `Domain.spawn`.
    split_from_parent: Option<DlsSplitFn>,
}

/// Interior state of [`DomainLocalStorage`].
#[derive(Debug, Default)]
struct DlsState {
    /// Registered key descriptors indexed by [`DlsKeyId`].
    keys: BTreeMap<DlsKeyId, DlsKeyEntry>,
    /// Per-domain isolated `(DomainId -> (DlsKeyId -> RuntimeValue))` storage maps.
    per_domain: BTreeMap<DomainId, BTreeMap<DlsKeyId, RuntimeValue>>,
}

/// Domain-local storage (`Domain.DLS`) registry supporting isolated slots and `split_from_parent`.
#[derive(Debug, Default)]
pub struct DomainLocalStorage {
    /// Synchronized DLS metadata and per-domain value tables.
    state: Mutex<DlsState>,
}

impl DomainLocalStorage {
    /// Creates an empty [`DomainLocalStorage`] registry.
    ///
    /// # Returns
    /// Fresh [`DomainLocalStorage`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocates a new `Domain.DLS` key with `init` and optional `split_from_parent` hook.
    ///
    /// # Arguments
    /// * `init` - Thunk producing the initial value on domains with no inherited/explicit binding.
    /// * `split_from_parent` - Optional splitter computing a child domain's initial value from its parent.
    ///
    /// # Returns
    /// Newly registered [`DlsKeyId`].
    #[must_use]
    pub fn new_key(&self, init: DlsInitFn, split_from_parent: Option<DlsSplitFn>) -> DlsKeyId {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = DlsKeyId(guard.keys.len());
        guard.keys.insert(
            id,
            DlsKeyEntry {
                init,
                split_from_parent,
            },
        );
        drop(guard);
        id
    }

    /// Reads `key` on `domain`, lazily computing and caching `(key.init)()` if unset on `domain`.
    ///
    /// # Arguments
    /// * `domain` - Calling [`DomainId`].
    /// * `key` - Target [`DlsKeyId`].
    ///
    /// # Returns
    /// Domain-local [`RuntimeValue`] bound to `key`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `key` is not registered.
    pub fn get(&self, domain: DomainId, key: DlsKeyId) -> OlangResult<RuntimeValue> {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = guard
            .keys
            .get(&key)
            .copied()
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "dls",
                reason: format!("unknown Domain.DLS key {}", key.0),
            })?;
        if let Some(existing) = guard
            .per_domain
            .get(&domain)
            .and_then(|tbl| tbl.get(&key))
            .copied()
        {
            drop(guard);
            return Ok(existing);
        }
        drop(guard);

        let computed = (entry.init)();
        let mut guard2 = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = guard2
            .per_domain
            .entry(domain)
            .or_default()
            .entry(key)
            .or_insert(computed);
        let result = *slot;
        drop(guard2);
        Ok(result)
    }

    /// Updates `key` on `domain` to `val` without affecting any other domain.
    ///
    /// # Arguments
    /// * `domain` - Calling [`DomainId`].
    /// * `key` - Target [`DlsKeyId`].
    /// * `val` - Replacement [`RuntimeValue`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `key` is not registered.
    pub fn set(&self, domain: DomainId, key: DlsKeyId, val: RuntimeValue) -> OlangResult<()> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !guard.keys.contains_key(&key) {
            return Err(OlangError::RuntimeFault {
                subsystem: "dls",
                reason: format!("unknown Domain.DLS key {}", key.0),
            });
        }
        guard.per_domain.entry(domain).or_default().insert(key, val);
        drop(guard);
        Ok(())
    }

    /// Computes and installs `split_from_parent` values from `parent` into `child` prior to spawn.
    ///
    /// Per `specs/07-domains-atomics-and-memory-model.md`, keys carrying `split_from_parent` read
    /// (and lazily initialize if needed) the parent domain's value before running `split_fn` on the
    /// parent domain and seeding `child`'s isolated map.
    ///
    /// # Arguments
    /// * `parent` - Spawning parent [`DomainId`].
    /// * `child` - Newly allocated child [`DomainId`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on key lookup failure.
    pub fn split_for_child(&self, parent: DomainId, child: DomainId) -> OlangResult<()> {
        let split_keys: Vec<(DlsKeyId, DlsSplitFn)> = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .keys
            .iter()
            .filter_map(|(&k, entry)| entry.split_from_parent.map(|f| (k, f)))
            .collect();

        let mut inherited = BTreeMap::new();
        for (key, split_fn) in split_keys {
            let parent_val = self.get(parent, key)?;
            let child_val = split_fn(parent_val);
            inherited.insert(key, child_val);
        }

        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .per_domain
            .insert(child, inherited);
        Ok(())
    }

    /// Snapshots all live [`RuntimeValue`] roots stored in `domain`'s DLS table for GC root scanning.
    ///
    /// # Arguments
    /// * `domain` - Target [`DomainId`].
    ///
    /// # Returns
    /// Vector of `(DlsKeyId, RuntimeValue)` entries currently populated on `domain`.
    #[must_use]
    pub fn domain_roots(&self, domain: DomainId) -> Vec<(DlsKeyId, RuntimeValue)> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .per_domain
            .get(&domain)
            .map_or_default(|tbl| tbl.iter().map(|(&k, &v)| (k, v)).collect())
    }
}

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

/// Entry function signature executed on a spawned domain (`(domain_id, context_arg) -> DomainOutcome`).
pub type DomainBodyFn = fn(DomainId, usize) -> DomainOutcome;

/// Joinable handle returned by [`DomainManager::spawn`].
#[derive(Debug)]
pub struct DomainHandle {
    /// Assigned child [`DomainId`].
    id: DomainId,
    /// Underlying [`OsSyncPort`] thread identifier (`None` once joined).
    thread_id: Mutex<Option<SyncThreadId>>,
    /// Cached [`DomainOutcome`] populated before the child thread exits (supporting idempotent `join`).
    outcome: Arc<Mutex<Option<DomainOutcome>>>,
}

impl DomainHandle {
    /// Returns the child domain's unique [`DomainId`].
    ///
    /// # Returns
    /// Child [`DomainId`].
    #[must_use]
    pub const fn id(&self) -> DomainId {
        self.id
    }
}

/// Pinned domain slot retaining the minor heap arena and `Box<CamlDomainState>` at a stable address.
#[derive(Debug)]
struct ManagedDomainSlot {
    /// Minor heap arena allocated via `OsMemoryPort`.
    minor_arena: ArenaRegion,
    /// Heap-pinned `CamlDomainState` whose address is registered with `StwCoordinator`.
    state: Box<CamlDomainState>,
}

/// Launch context registered in [`DomainManager`] for a newly spawned child thread.
struct PendingSpawnEntry<M: OsMemoryPort, S: OsSyncPort> {
    /// Owning [`DomainManager`] `Arc`.
    manager: Arc<DomainManager<M, S>>,
    /// Assigned child [`DomainId`].
    child_id: DomainId,
    /// Entry body function pointer.
    body: DomainBodyFn,
    /// Caller-supplied `usize` argument word.
    arg: usize,
    /// Outcome sink shared with [`DomainHandle`].
    outcome_slot: Arc<Mutex<Option<DomainOutcome>>>,
}

/// Global launch table bridging `fn(usize) -> u64` [`ThreadTask`] callbacks without `Box<dyn ...>`.
static SPAWN_TOKEN_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Multicore domain lifecycle, DLS, STW, and synchronization manager parameterized over OS ports.
#[derive(Debug)]
pub struct DomainManager<M: OsMemoryPort, S: OsSyncPort> {
    /// Backing memory arena provider.
    memory: M,
    /// Backing thread/mutex/condvar synchronization provider.
    sync: S,
    /// Minor heap byte size allocated per domain.
    minor_heap_bytes: usize,
    /// Per-domain DLS registry.
    dls: DomainLocalStorage,
    /// Stop-The-World safepoint coordinator.
    stw: StwCoordinator,
    /// Pinned [`ManagedDomainSlot`] entries indexed by [`DomainId`].
    slots: Mutex<BTreeMap<DomainId, ManagedDomainSlot>>,
}

impl<M: OsMemoryPort + 'static, S: OsSyncPort + 'static> DomainManager<M, S> {
    /// Initializes a [`DomainManager`] and attaches the root main domain (`DomainId(0)`).
    ///
    /// # Arguments
    /// * `memory` - [`OsMemoryPort`] implementation.
    /// * `sync` - [`OsSyncPort`] implementation.
    /// * `minor_heap_bytes` - Minor heap arena size per domain (`>= 64` and multiple of `8`).
    ///
    /// # Returns
    /// Shared `Arc<DomainManager<M, S>>` with `DomainId(0)` active in `Mutator` mode.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `minor_heap_bytes < 64`, not word-aligned, or main domain arena allocation fails.
    pub fn new(memory: M, sync: S, minor_heap_bytes: usize) -> OlangResult<Arc<Self>> {
        if minor_heap_bytes < 64 || (minor_heap_bytes & 7) != 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "domain",
                reason: format!(
                    "minor_heap_bytes {minor_heap_bytes} must be >= 64 and a multiple of 8"
                ),
            });
        }
        let main_id = DomainId(0);
        let main_arena = memory.allocate_arena(minor_heap_bytes, 16)?;
        let main_state = Box::new(CamlDomainState::from_minor_arena(main_id, main_arena));
        let stw = StwCoordinator::new();
        stw.register_domain(main_id, &main_state);

        let mut map = BTreeMap::new();
        map.insert(
            main_id,
            ManagedDomainSlot {
                minor_arena: main_arena,
                state: main_state,
            },
        );
        Ok(Arc::new(Self {
            memory,
            sync,
            minor_heap_bytes,
            dls: DomainLocalStorage::new(),
            stw,
            slots: Mutex::new(map),
        }))
    }

    /// Borrows the underlying [`OsMemoryPort`].
    ///
    /// # Returns
    /// Reference to `M`.
    #[must_use]
    pub const fn memory_port(&self) -> &M {
        &self.memory
    }

    /// Borrows the underlying [`OsSyncPort`].
    ///
    /// # Returns
    /// Reference to `S`.
    #[must_use]
    pub const fn sync_port(&self) -> &S {
        &self.sync
    }

    /// Borrows the [`DomainLocalStorage`] registry (`Domain.DLS`).
    ///
    /// # Returns
    /// Reference to [`DomainLocalStorage`].
    #[must_use]
    pub const fn dls(&self) -> &DomainLocalStorage {
        &self.dls
    }

    /// Borrows the [`StwCoordinator`].
    ///
    /// # Returns
    /// Reference to [`StwCoordinator`].
    #[must_use]
    pub const fn stw(&self) -> &StwCoordinator {
        &self.stw
    }

    /// Returns a raw pointer to `domain`'s pinned [`CamlDomainState`].
    ///
    /// # Arguments
    /// * `domain` - Target [`DomainId`].
    ///
    /// # Returns
    /// Non-null `*mut CamlDomainState` valid for the lifetime of `domain`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `domain` is unknown.
    pub fn domain_state_ptr(&self, domain: DomainId) -> OlangResult<*mut CamlDomainState> {
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = guard
            .get_mut(&domain)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "domain",
                reason: format!("unknown domain {}", domain.0),
            })?;
        let ptr = core::ptr::from_mut::<CamlDomainState>(&mut *slot.state);
        drop(guard);
        Ok(ptr)
    }

    /// Child thread bootstrap entry converting the boxed [`PendingSpawnEntry`] address back into execution.
    ///
    /// # Arguments
    /// * `raw_ptr_addr` - Heap pointer address produced by `Box::into_raw`.
    ///
    /// # Returns
    /// `0` on `Returned`, `1` on `Raised`.
    fn child_thread_entry(raw_ptr_addr: usize) -> u64 {
        let ptr = std::ptr::with_exposed_provenance_mut::<PendingSpawnEntry<M, S>>(raw_ptr_addr);
        // SAFETY: `ptr` was allocated immediately prior in `DomainManager::spawn` via `Box::into_raw`
        // and transferred uniquely to this thread.
        let pending = unsafe { Box::from_raw(ptr) };
        let outcome = (pending.body)(pending.child_id, pending.arg);
        *pending
            .outcome_slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(outcome);
        let _ = pending.manager.stw.unregister_domain(pending.child_id);
        match outcome {
            DomainOutcome::Returned(_) => 0,
            DomainOutcome::Raised(_) => 1,
        }
    }

    /// Spawns a parallel child domain inheriting `parent`'s `split_from_parent` DLS keys (`Domain.spawn`).
    ///
    /// # Arguments
    /// * `self` - Shared `Arc<Self>` manager.
    /// * `parent` - Spawning parent [`DomainId`].
    /// * `body` - Child domain entry function.
    /// * `arg` - Caller context word forwarded to `body`.
    ///
    /// # Returns
    /// Joinable [`DomainHandle`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if minor-heap allocation, DLS split, or OS thread spawn fails.
    pub fn spawn(
        self: &Arc<Self>,
        parent: DomainId,
        body: DomainBodyFn,
        arg: usize,
    ) -> OlangResult<DomainHandle> {
        let child_arena = self.memory.allocate_arena(self.minor_heap_bytes, 16)?;
        let child_id = {
            let mut guard = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let id = DomainId(guard.len());
            let child_state = Box::new(CamlDomainState::from_minor_arena(id, child_arena));
            self.stw.register_domain(id, &child_state);
            guard.insert(
                id,
                ManagedDomainSlot {
                    minor_arena: child_arena,
                    state: child_state,
                },
            );
            drop(guard);
            id
        };

        self.dls.split_for_child(parent, child_id)?;
        let outcome_slot = Arc::new(Mutex::new(None));
        let pending = Box::new(PendingSpawnEntry {
            manager: Arc::clone(self),
            child_id,
            body,
            arg,
            outcome_slot: Arc::clone(&outcome_slot),
        });
        let raw_addr = Box::into_raw(pending).expose_provenance();
        let _ = SPAWN_TOKEN_COUNTER.fetch_add(1, Ordering::Relaxed);

        match self.sync.spawn_thread(ThreadTask {
            entry: Self::child_thread_entry,
            arg: raw_addr,
        }) {
            Ok(tid) => Ok(DomainHandle {
                id: child_id,
                thread_id: Mutex::new(Some(tid)),
                outcome: outcome_slot,
            }),
            Err(err) => {
                // Reclaim `PendingSpawnEntry` and release `child_arena` cleanly on spawn failure!
                let reclaim_ptr =
                    std::ptr::with_exposed_provenance_mut::<PendingSpawnEntry<M, S>>(raw_addr);
                // SAFETY: `spawn_thread` failed before running `child_thread_entry`, so `reclaim_ptr` is still uniquely owned here.
                let _ = unsafe { Box::from_raw(reclaim_ptr) };
                let _ = self.stw.unregister_domain(child_id);
                let _ = self
                    .slots
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .remove(&child_id);
                // SAFETY: `child_id` never executed and is now unregistered; releasing `child_arena` is sound.
                let _ = unsafe { self.memory.release_arena(child_arena) };
                Err(err)
            }
        }
    }

    /// Joins `handle` from `caller_domain`, cooperating with STW while waiting (`Domain.join`).
    ///
    /// Calling `join` multiple times on the same [`DomainHandle`] is idempotent: subsequent calls
    /// return the cached value or re-raise the cached child exception immediately.
    ///
    /// # Arguments
    /// * `caller_domain` - Joining caller [`DomainId`].
    /// * `handle` - Target [`DomainHandle`].
    ///
    /// # Returns
    /// `Ok(DomainOutcome::Returned(v))` or `Ok(DomainOutcome::Raised(exn))`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on self-join or underlying OS join fault.
    pub fn join(
        &self,
        caller_domain: DomainId,
        handle: &DomainHandle,
    ) -> OlangResult<DomainOutcome> {
        if caller_domain == handle.id {
            return Err(OlangError::RuntimeFault {
                subsystem: "domain",
                reason: format!("domain {} attempted to Domain.join itself", caller_domain.0),
            });
        }
        let maybe_tid = handle
            .thread_id
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(tid) = maybe_tid {
            self.stw.enter_blocking_section(caller_domain)?;
            let join_res = self.sync.join_thread(tid);
            let leave_res = self.stw.leave_blocking_section(caller_domain);
            join_res?;
            leave_res?;
        }
        let out = handle
            .outcome
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .unwrap_or(DomainOutcome::Returned(RuntimeValue::UNIT));
        Ok(out)
    }
}

impl<M: OsMemoryPort, S: OsSyncPort> Drop for DomainManager<M, S> {
    fn drop(&mut self) {
        let guard = self
            .slots
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let arenas: Vec<ArenaRegion> = guard.values().map(|slot| slot.minor_arena).collect();
        guard.clear();
        for arena in arenas {
            // SAFETY: `DomainManager` is dropping with exclusive `&mut self`, so all `CamlDomainState`
            // boxes have been cleared and no mutators remain active.
            let _ = unsafe { self.memory.release_arena(arena) };
        }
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
