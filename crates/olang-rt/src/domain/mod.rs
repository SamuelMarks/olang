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
use std::sync::{Arc, Mutex};

use olang_error::{OlangError, OlangResult};

use crate::ports::{ArenaRegion, OsMemoryPort, OsSyncPort, SyncThreadId, ThreadTask};
use crate::value::RuntimeValue;

/// Stop-the-world safepoint coordinator and domain-aware synchronization primitives.
mod stw_and_sync;
pub use stw_and_sync::{
    BinarySemaphore, BinarySemaphoreInit, CountingSemaphore, DomainCondition, DomainExecMode,
    DomainMutex, StwCoordinator,
};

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
/// Byte offset of `fiber_tail_elig` inside [`CamlDomainState`] (`96`).
pub const OFFSET_FIBER_TAIL_ELIG: usize = core::mem::offset_of!(CamlDomainState, fiber_tail_elig);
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
    /// Offset `96`: Dynamic tail-resumption eligibility word (`1` in exact tail position of a fiber handler clause, `0` otherwise).
    pub fiber_tail_elig: u64,
    /// Offset `104`: Thread-local active `BiBOP` slab cache per [`crate::gc_slab::PoolSizeClass`].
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
    assert!(OFFSET_FIBER_TAIL_ELIG == 96);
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
            fiber_tail_elig: 0,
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
