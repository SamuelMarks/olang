// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Non-moving size-segregated major GC and OCaml 5.5 pacing slices.
//!
//! Supports `Lazy_tag`/`Forward_tag` shortcutting, `Weak` array clearing, chained `Ephemeron`
//! fixed-point liveness marking, and ordered `Gc.finalise` / `Gc.finalise_last` queues.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, Wosize};

use crate::domain::CamlRootsBlock;
use crate::domain::{DomainId, DomainOutcome};
use crate::frametable::StackMapArch;
use crate::gc_minor::{FrametableRegistry, collect_c_local_roots};
pub use crate::gc_slab::{
    DomainMajorSlabCache, EMPTY_SLAB_FREELIST, LargeBlockEntry, LargeBlockList, MAX_POOL_WOSIZE,
    NUM_POOL_SIZE_CLASSES, PoolSizeClass, SLAB_ALIGN_MASK, SLAB_BITMAP_WORDS, SLAB_HEADER_WORDS,
    SLAB_SIZE_BYTES, SlabHeader, SlabMarkBitmap, SlabSlotState,
};
use crate::ports::{ArenaRegion, OsMemoryPort};
use crate::value::{DecodedHeader, RuntimeValue};

/// Tri-color mark status tracked per major-heap block during a major GC cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarkColor {
    /// Unvisited candidate block (swept if still `White` when marking finishes).
    White,
    /// Reachable block queued on the mark stack whose fields await scanning.
    Gray,
    /// Reachable block whose scannable fields have been traversed.
    Black,
}

/// Active phase of the incremental non-moving major collector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MajorGcPhase {
    /// No major collection cycle is currently active.
    Idle,
    /// Tri-color root/heap marking and ephemeron fixed-point convergence are active.
    Marking,
    /// Unmarked (`White`) pool slots and large arenas are being reclaimed.
    Sweeping,
}

/// Pacing slice mode for [`MajorHeap::major_slice`], including **OCaml 5.5** `SweepOnly` and `Idle` modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MajorSliceMode {
    /// Standard mutator pacing slice: starts a cycle if `Idle` and performs mark + sweep work.
    Standard {
        /// Maximum blocks to process in this slice.
        work_budget: usize,
    },
    /// **OCaml 5.5 `sweep-only` slice**: advances pending `Sweeping` work only; never starts or advances marking.
    SweepOnly {
        /// Maximum blocks to sweep in this slice.
        work_budget: usize,
    },
    /// **OCaml 5.5 `idle` slice**: opportunistically advances an already-active cycle without starting a new one.
    Idle {
        /// Maximum blocks to process while opportunistic work remains.
        work_budget: usize,
    },
}

/// Optional C finalizer hook invoked when a `Custom_tag` (`255`) block is swept.
pub type CustomFinalizeFn = unsafe extern "C" fn(i64);

/// Strongly typed handle to a managed `Weak` array registered in [`MajorHeap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WeakArrayId(pub u64);

/// Managed `Weak` array entry cleared across major GC when target blocks are unmarked.
#[derive(Debug)]
struct WeakArrayEntry {
    /// Heap block representing this `Weak.t` value (`Structured(0)`).
    owner_block: RuntimeValue,
    /// Optional weak target slots (`None` when empty or cleared by major GC).
    slots: Vec<Option<RuntimeValue>>,
}

/// Strongly typed handle to a managed `Ephemeron` (`K1` / `K2` / `Kn`) registered in [`MajorHeap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EphemeronId(pub u64);

/// Managed `Ephemeron` entry participating in chained fixed-point liveness marking.
#[derive(Debug)]
struct EphemeronEntry {
    /// Heap block representing this `raw_ephem` value.
    owner_block: RuntimeValue,
    /// Weak key slots (`None` when unset or cleared by major GC).
    keys: Vec<Option<RuntimeValue>>,
    /// Associated value slot retained iff all populated `keys` remain live.
    data: Option<RuntimeValue>,
    /// Whether `data` has already been shaded during the current marking cycle.
    data_contributed_in_cycle: bool,
}

/// Opaque callback token identifying a registered OCaml finalizer closure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FinalizerCallbackId(pub u64);

/// Queued runnable finalizer notification produced by major GC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunnableFinalizer {
    /// First-pass `Gc.finalise` callback receiving the resurrected target `value`.
    FirstPass {
        /// Registered callback identifier.
        callback: FinalizerCallbackId,
        /// Resurrected target heap block passed to `callback`.
        target: RuntimeValue,
    },
    /// Last-pass `Gc.finalise_last` callback invoked with `()` right before sweeping `target`.
    LastPass {
        /// Registered callback identifier.
        callback: FinalizerCallbackId,
    },
}

/// Pending registered finalizer record.
#[derive(Clone, Copy, Debug)]
struct RegisteredFinalizer {
    /// Callback token.
    callback: FinalizerCallbackId,
    /// Monitored major-heap target block.
    target: RuntimeValue,
}

///Forcing mode distinguishing `Lazy.force` (caches exceptions) from `Lazy.force_val` (leaves `Undefined` on exception).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LazyForceMode {
    /// Re-raises the same cached exception on subsequent `Lazy.force` calls.
    CacheExceptions,
    /// Leaves the lazy block in the `Lazy.Undefined` state if the thunk raises (`Lazy.force_val`).
    UncachedExceptions,
}

/// Result of forcing a managed `Lazy.t` block via [`MajorHeap::force_lazy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LazyEvalOutcome {
    /// Thunk evaluated (or was already forced) to a value.
    Value(RuntimeValue),
    /// Thunk raised an exception on this call (or re-raised a cached exception).
    RaisedExn(RuntimeValue),
    /// Re-entrant single-domain cycle detected (`Lazy.Undefined`).
    UndefinedFault,
    /// Unsynchronized concurrent multi-domain contention detected (`CamlinternalLazy.RacyLazy`).
    RacyLazyFault,
}

/// Atomic/synchronized per-block `Lazy` lifecycle state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LazyLifecycle {
    /// Not yet forced; holds the deferred thunk closure [`RuntimeValue`].
    Unforced(RuntimeValue),
    /// Currently being evaluated by the specified [`DomainId`].
    ClaimedBy(DomainId),
    /// Failed with cached exception [`RuntimeValue`] (`Lazy.force`).
    ForcedExn(RuntimeValue),
    /// Poisoned into `Lazy.Undefined` after an uncached exception (`Lazy.force_val`).
    PoisonedUndefined,
}

/// Summary metrics returned by a completed major collection or slice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MajorGcStats {
    /// Total words allocated directly or promoted into the major heap.
    pub major_allocated_words: u64,
    /// Number of completed major GC cycles.
    pub major_collections: u64,
    /// Number of currently live major blocks.
    pub live_blocks: usize,
    /// Number of currently live payload words across major blocks.
    pub live_words: usize,
    /// Number of blocks reclaimed during the most recent sweep operation.
    pub last_swept_blocks: usize,
}

/// Non-moving `BiBOP` slab/bitmap major heap collector parameterized over [`OsMemoryPort`].
#[derive(Debug)]
pub struct MajorHeap<M: OsMemoryPort> {
    /// Underlying OS/simulated arena provider.
    memory: M,
    /// Active `32 KiB`-aligned `BiBOP` slab base addresses (`addr & SLAB_ALIGN_MASK`).
    slab_bases: BTreeSet<usize>,
    /// Shared per-class freelist of unclaimed slabs that currently have available slots.
    partial_slabs: [Vec<usize>; NUM_POOL_SIZE_CLASSES],
    /// Lowest mapped `slab_base` address for $O(1)$ range rejection (`usize::MAX` when empty).
    min_slab_addr: usize,
    /// One-past-highest mapped slab byte address (`0` when empty).
    max_slab_end: usize,
    /// Dedicated fallback list strictly for oversized blocks (`wosize > 128` words).
    large_blocks: LargeBlockList,
    /// Scannable major blocks allocated directly via [`Self::alloc_shr`] since the last minor/major scan
    /// whose fields may have been initialized via `oml.store_init` without `caml_modify`.
    dirty_direct_shr_blocks: Vec<u64>,
    /// Optional `Custom_tag` C finalizer hooks keyed by `field0` address (`0` entries for pure OCaml blocks).
    custom_finalizers: BTreeMap<u64, CustomFinalizeFn>,
    /// Current incremental collection phase (`Idle`, `Marking`, `Sweeping`).
    phase: MajorGcPhase,
    /// Gray worklist of major block `RuntimeValue`s awaiting field scanning.
    gray_stack: Vec<RuntimeValue>,
    /// Snapshot of active `slab_base` addresses stepped during incremental `MajorGcPhase::Sweeping`.
    sweep_slabs: Vec<usize>,
    /// Current index inside `sweep_slabs` (`0..=sweep_slabs.len()`).
    sweep_slab_idx: usize,
    /// Next bitmap word index (`0..=SLAB_BITMAP_WORDS`) inside `sweep_slabs[sweep_slab_idx]`.
    sweep_word_idx: usize,
    /// Remaining `u64::trailing_zeros` even-bit occupancy mask of the active bitmap word.
    sweep_word_occ: u64,
    /// Snapshot of oversized (`> 128`-word) `(addr, entry)` pairs queued for incremental sweeping.
    sweep_large_entries: VecDeque<(u64, LargeBlockEntry)>,
    /// Monotonic identifier counter for weak arrays and ephemerons.
    next_special_id: u64,
    /// Registered `Weak` arrays.
    weak_arrays: BTreeMap<WeakArrayId, WeakArrayEntry>,
    /// Registered `Ephemeron` (`K1`/`K2`/`Kn`) blocks.
    ephemerons: BTreeMap<EphemeronId, EphemeronEntry>,
    /// Registered `Lazy` lifecycle table keyed by lazy block `RuntimeValue::raw()`.
    lazy_states: BTreeMap<u64, LazyLifecycle>,
    /// Pending first-pass `Gc.finalise` registrations in FIFO order.
    first_finalisers: VecDeque<RegisteredFinalizer>,
    /// Pending last-pass `Gc.finalise_last` registrations in FIFO order.
    last_finalisers: VecDeque<RegisteredFinalizer>,
    /// Ordered queue of ready-to-run finalizers populated across GC cycles.
    runnable_finalisers: VecDeque<RunnableFinalizer>,
    /// Live payload word baseline recorded at the end of the previous completed major GC cycle.
    live_words_after_last_major: usize,
    /// Cumulative major heap statistics.
    stats: MajorGcStats,
}

impl<M: OsMemoryPort> MajorHeap<M> {
    /// Creates an empty [`MajorHeap`] backed by `memory`.
    ///
    /// # Arguments
    /// * `memory` - [`OsMemoryPort`] arena allocator.
    ///
    /// # Returns
    /// Initialized [`MajorHeap`] in [`MajorGcPhase::Idle`].
    #[must_use]
    pub fn new(memory: M) -> Self {
        Self {
            memory,
            slab_bases: BTreeSet::new(),
            partial_slabs: core::array::from_fn(|_| Vec::new()),
            min_slab_addr: usize::MAX,
            max_slab_end: 0,
            large_blocks: LargeBlockList::default(),
            dirty_direct_shr_blocks: Vec::new(),
            custom_finalizers: BTreeMap::new(),
            phase: MajorGcPhase::Idle,
            gray_stack: Vec::new(),
            sweep_slabs: Vec::new(),
            sweep_slab_idx: 0,
            sweep_word_idx: 0,
            sweep_word_occ: 0,
            sweep_large_entries: VecDeque::new(),
            next_special_id: 1,
            weak_arrays: BTreeMap::new(),
            ephemerons: BTreeMap::new(),
            lazy_states: BTreeMap::new(),
            first_finalisers: VecDeque::new(),
            last_finalisers: VecDeque::new(),
            runnable_finalisers: VecDeque::new(),
            live_words_after_last_major: 0,
            stats: MajorGcStats::default(),
        }
    }

    /// Borrows the underlying [`OsMemoryPort`].
    ///
    /// # Returns
    /// Reference to `M`.
    #[must_use]
    pub const fn memory_port(&self) -> &M {
        &self.memory
    }

    /// Returns the current [`MajorGcPhase`].
    ///
    /// # Returns
    /// Active [`MajorGcPhase`].
    #[must_use]
    pub const fn phase(&self) -> MajorGcPhase {
        self.phase
    }

    /// Returns a snapshot of [`MajorGcStats`].
    ///
    /// # Returns
    /// Current [`MajorGcStats`].
    #[must_use]
    pub const fn stats(&self) -> MajorGcStats {
        self.stats
    }

    /// Returns the number of currently mapped `32 KiB` `BiBOP` slabs in this [`MajorHeap`].
    ///
    /// # Returns
    /// Active `32 KiB` slab count.
    #[must_use]
    pub fn slab_count(&self) -> usize {
        self.slab_bases.len()
    }

    /// Checks whether promoted/major live words exceed the `space_overhead_pct` threshold since the
    /// last completed major collection (default minimum baseline `65,536` words = `512 KiB`).
    ///
    /// # Arguments
    /// * `space_overhead_pct` - Configured `Gc.space_overhead` percentage (e.g. `120`).
    ///
    /// # Returns
    /// `true` when `phase == Idle` and an automatic major GC cycle should run.
    #[must_use]
    pub fn should_trigger_auto_major(&self, space_overhead_pct: usize) -> bool {
        let baseline = self.live_words_after_last_major.max(65_536);
        let growth = baseline
            .saturating_mul(space_overhead_pct)
            .checked_div(100)
            .unwrap_or(262_144)
            .max(131_072);
        self.phase == MajorGcPhase::Idle && self.stats.live_words > baseline.saturating_add(growth)
    }

    /// Resolves raw `addr` in $O(1)$ bit-masked arithmetic (`addr & SLAB_ALIGN_MASK`) to its
    /// enclosing `(*mut SlabHeader, slot_idx)` when `addr` is a live small/medium slab slot.
    ///
    /// # Arguments
    /// * `addr` - Candidate 64-bit `RuntimeValue` address.
    ///
    /// # Returns
    /// `Some((slab_ptr, slot_idx))` if `addr` is a live slab block, else `None`.
    #[must_use]
    fn lookup_slab_slot(&self, addr: u64) -> Option<(*mut SlabHeader, u16)> {
        let addr_usize = usize::try_from(addr).unwrap_or(usize::MAX);
        if addr_usize < self.min_slab_addr || addr_usize >= self.max_slab_end {
            return None;
        }
        let slab_base = addr_usize & SLAB_ALIGN_MASK;
        if !self.slab_bases.contains(&slab_base) {
            return None;
        }
        let slab_ptr = core::ptr::with_exposed_provenance_mut::<SlabHeader>(slab_base);
        // SAFETY: `slab_base` is a registered live `32 KiB` slab initialized via `SlabHeader::init_in_region`.
        let slot_idx = unsafe { (*slab_ptr).resolve_live_slot(addr_usize) }?;
        Some((slab_ptr, slot_idx))
    }

    /// Returns a mutable reference to the shared partial-slab list for `class` without indexing.
    ///
    /// # Arguments
    /// * `class` - Validated [`PoolSizeClass`].
    ///
    /// # Returns
    /// Mutable reference to `self.partial_slabs[class.index()]`.
    fn partial_list_mut(&mut self, class: PoolSizeClass) -> &mut Vec<usize> {
        let idx = class.index();
        let [first, rest @ ..] = &mut self.partial_slabs;
        if idx == 0 {
            first
        } else {
            rest.get_mut(idx.saturating_sub(1)).unwrap_or(first)
        }
    }

    /// Checks whether `val` is a currently live managed block in this [`MajorHeap`].
    ///
    /// # Arguments
    /// * `val` - Candidate [`RuntimeValue`].
    ///
    /// # Returns
    /// `true` if `val` is a live `BiBOP` slab slot or [`LargeBlockList`] entry.
    #[must_use]
    pub fn contains_block(&self, val: RuntimeValue) -> bool {
        val.is_block() && self.has_block_raw(val.raw())
    }

    /// Checks whether raw 64-bit word `addr` is a registered live major-heap block address.
    ///
    /// # Arguments
    /// * `addr` - Candidate 64-bit word read from a machine stack frame.
    ///
    /// # Returns
    /// `true` if `addr` is a live `BiBOP` slab slot or [`LargeBlockList`] entry.
    #[must_use]
    pub fn has_block_raw(&self, addr: u64) -> bool {
        self.lookup_slab_slot(addr).is_some() || self.large_blocks.entries.contains_key(&addr)
    }

    /// Returns a snapshot of all currently live managed block addresses across slabs and large blocks.
    ///
    /// # Returns
    /// Vector of raw 64-bit `RuntimeValue` block addresses.
    #[must_use]
    pub fn live_block_addresses(&self) -> Vec<u64> {
        let mut out = Vec::with_capacity(self.stats.live_blocks);
        for &slab_base in &self.slab_bases {
            let slab_ptr = core::ptr::with_exposed_provenance_mut::<SlabHeader>(slab_base);
            for w_idx in 0..SLAB_BITMAP_WORDS {
                // SAFETY: `slab_base` is a live initialized `SlabHeader`.
                let mut occ = unsafe { (*slab_ptr).bitmap.occupied_even_bits(w_idx) };
                let word_base = u16::try_from(w_idx.saturating_mul(32)).unwrap_or(0);
                while occ != 0 {
                    let bit_pos = occ.trailing_zeros();
                    occ &= occ.wrapping_sub(1);
                    let slot_idx =
                        word_base.saturating_add(u16::try_from(bit_pos >> 1).unwrap_or(0));
                    // SAFETY: `slot_idx < capacity_slots` inside `slab_ptr`.
                    let f0_ptr = unsafe { (*slab_ptr).slot_header_ptr(slot_idx).add(1) };
                    out.push(u64::try_from(f0_ptr.expose_provenance()).unwrap_or(0));
                }
            }
        }
        out.extend(self.large_blocks.entries.keys().copied());
        out
    }

    /// Allocates and registers a fresh `32 KiB`-aligned `BiBOP` slab for `class`.
    ///
    /// # Arguments
    /// * `class` - Target [`PoolSizeClass`].
    ///
    /// # Returns
    /// `32 KiB`-aligned `slab_base` address.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `OsMemoryPort::allocate_arena` fails.
    fn allocate_fresh_slab(&mut self, class: PoolSizeClass) -> OlangResult<usize> {
        let region = self
            .memory
            .allocate_arena(SLAB_SIZE_BYTES, SLAB_SIZE_BYTES)?;
        let base_addr = region.word_ptr().expose_provenance();
        // SAFETY: `region` is a newly allocated `32 KiB` arena aligned to `SLAB_SIZE_BYTES`.
        let _ = unsafe { SlabHeader::init_in_region(region, class) };
        self.slab_bases.insert(base_addr);
        self.min_slab_addr = self.min_slab_addr.min(base_addr);
        let end_addr = base_addr.saturating_add(SLAB_SIZE_BYTES);
        self.max_slab_end = self.max_slab_end.max(end_addr);
        Ok(base_addr)
    }

    /// Pops or allocates an unclaimed slab with free space for `class`, setting `claimed_flag = 1`
    /// for exclusive lock-free allocation by a domain's [`DomainMajorSlabCache`], and allocates one
    /// initial `White` slot from that claimed slab.
    ///
    /// # Arguments
    /// * `class` - Requested [`PoolSizeClass`].
    /// * `prev_claimed` - Optional exhausted slab previously claimed by the domain.
    ///
    /// # Returns
    /// Pair `(claimed_slab_base, first_slot_header_ptr)`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if allocating a fresh `32 KiB` slab fails.
    pub fn claim_and_alloc_slot_for_domain(
        &mut self,
        class: PoolSizeClass,
        prev_claimed: Option<usize>,
    ) -> OlangResult<(usize, *mut u64)> {
        if let Some(old_base) = prev_claimed {
            let old_ptr = core::ptr::with_exposed_provenance_mut::<SlabHeader>(old_base);
            // SAFETY: `old_base` is a registered live `SlabHeader` previously removed from `partial_slabs`.
            unsafe {
                (*old_ptr).claimed_flag = 0;
                if (*old_ptr).has_free_space() {
                    self.partial_list_mut(class).push(old_base);
                }
            }
        }
        if let Some(cand) = self.partial_list_mut(class).pop() {
            let cptr = core::ptr::with_exposed_provenance_mut::<SlabHeader>(cand);
            // SAFETY: `cand` is an unclaimed live `SlabHeader` with free space from `partial_slabs`.
            let hdr_ptr = unsafe {
                let p = (*cptr).alloc_slot_nonfull(SlabSlotState::White);
                (*cptr).claimed_flag = 1;
                p
            };
            return Ok((cand, hdr_ptr));
        }
        let fresh_base = self.allocate_fresh_slab(class)?;
        let fresh_ptr = core::ptr::with_exposed_provenance_mut::<SlabHeader>(fresh_base);
        // SAFETY: `fresh_base` was just initialized with `capacity_slots >= 30` and is now claimed.
        let hdr_ptr = unsafe {
            (*fresh_ptr).claimed_flag = 1;
            (*fresh_ptr).alloc_first_slot_in_fresh(SlabSlotState::White)
        };
        Ok((fresh_base, hdr_ptr))
    }

    /// Commits any pending lock-free allocation counters from `cache` into `self.stats`.
    ///
    /// # Arguments
    /// * `cache` - Domain-local [`DomainMajorSlabCache`].
    pub fn flush_domain_cache_stats(&mut self, cache: &mut DomainMajorSlabCache) {
        let (words, blocks) = cache.take_unflushed_stats();
        self.record_domain_local_alloc(words, blocks);
    }

    /// Releases all claimed slabs from `cache` back to the shared per-class partial lists (`claimed_flag = 0`)
    /// after flushing pending allocation counters.
    ///
    /// # Arguments
    /// * `cache` - Domain-local [`DomainMajorSlabCache`] being flushed or torn down.
    pub fn release_domain_slabs(&mut self, cache: &mut DomainMajorSlabCache) {
        self.flush_domain_cache_stats(cache);
        for base in cache.take_all_claimed_slabs() {
            let sptr = core::ptr::with_exposed_provenance_mut::<SlabHeader>(base);
            // SAFETY: `base` is a live registered `SlabHeader` previously claimed from `self`.
            unsafe {
                (*sptr).claimed_flag = 0;
                let cls = (*sptr).size_class();
                if (*sptr).has_free_space() {
                    self.partial_list_mut(cls).push(base);
                }
            }
        }
    }

    /// Allocates a major block for Cheney promotion using `cache` (`DomainMajorSlabCache`) when
    /// `self.phase == MajorGcPhase::Idle` and `1 <= wosize <= MAX_POOL_WOSIZE`, falling back to
    /// [`Self::alloc_shr`] for atoms (`0`), oversized blocks (`> 128` words), or active `Marking`/`Sweeping`.
    ///
    /// # Arguments
    /// * `cache` - Promoting domain's [`DomainMajorSlabCache`].
    /// * `wosize` - Block payload word count.
    /// * `tag` - OCaml [`BlockTag`].
    /// * `fill_word` - Initial 64-bit payload word.
    ///
    /// # Returns
    /// Newly allocated major-heap [`RuntimeValue`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on arena allocation failure.
    pub fn alloc_shr_with_domain_cache(
        &mut self,
        cache: &mut DomainMajorSlabCache,
        wosize: Wosize,
        tag: BlockTag,
        fill_word: u64,
    ) -> OlangResult<RuntimeValue> {
        let words_usize = usize::try_from(wosize.words()).unwrap_or(usize::MAX);
        if self.phase == MajorGcPhase::Idle
            && let Some(class) = PoolSizeClass::from_wosize(words_usize)
        {
            // SAFETY: `self.phase == MajorGcPhase::Idle` guarantees no concurrent slab sweep.
            if let Some(fast_val) = unsafe { cache.try_alloc_local_fast(wosize, tag, fill_word)? } {
                self.flush_domain_cache_stats(cache);
                return Ok(fast_val);
            }
            self.flush_domain_cache_stats(cache);
            let prev = cache.claimed_slab(class);
            let (slab_base, hdr_ptr) = self.claim_and_alloc_slot_for_domain(class, prev)?;
            let _ = cache.install_claimed_slab(class, slab_base);
            let header = GcHeaderWord::encode(wosize, GcColor::Zero, tag);
            // SAFETY: `hdr_ptr` points to a fresh disjoint slot in `slab_base`.
            let val = unsafe { RuntimeValue::init_block_at(hdr_ptr, header, fill_word)? };
            self.record_domain_local_alloc(wosize.words(), 1);
            return Ok(val);
        }
        self.alloc_shr(wosize, tag, fill_word, None)
    }

    /// Returns `true` if any scannable blocks allocated directly via [`Self::alloc_shr`] await minor-GC scanning.
    ///
    /// # Returns
    /// `true` when `dirty_direct_shr_blocks` is non-empty.
    #[must_use]
    pub const fn has_dirty_direct_shr_blocks(&self) -> bool {
        !self.dirty_direct_shr_blocks.is_empty()
    }

    /// Drains the list of scannable blocks allocated directly via [`Self::alloc_shr`] since the last minor/major scan.
    ///
    /// # Returns
    /// Vector of raw 64-bit `RuntimeValue` block addresses.
    pub fn take_dirty_direct_shr_blocks(&mut self) -> Vec<u64> {
        core::mem::take(&mut self.dirty_direct_shr_blocks)
    }

    /// Commits batched allocation statistics from lock-free [`DomainMajorSlabCache`] promotions.
    ///
    /// # Arguments
    /// * `allocated_words` - Sum of payload words allocated directly in domain-claimed slabs.
    /// * `allocated_blocks` - Number of blocks allocated directly in domain-claimed slabs.
    pub fn record_domain_local_alloc(&mut self, allocated_words: u64, allocated_blocks: usize) {
        self.stats.major_allocated_words = self
            .stats
            .major_allocated_words
            .saturating_add(allocated_words);
        self.stats.live_blocks = self.stats.live_blocks.saturating_add(allocated_blocks);
        let words_usize = usize::try_from(allocated_words).unwrap_or(usize::MAX);
        self.stats.live_words = self.stats.live_words.saturating_add(words_usize);
    }

    /// Allocates a slot from an unclaimed shared `partial_slabs` entry for `class` (allocating a
    /// fresh `32 KiB` slab if needed).
    ///
    /// # Arguments
    /// * `class` - Target [`PoolSizeClass`].
    /// * `born_slot` - Initial [`SlabSlotState`] (`White` or `Black`).
    ///
    /// # Returns
    /// Pointer to the allocated slot's OCaml header word.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if slab arena allocation fails.
    fn alloc_shared_slab_slot(
        &mut self,
        class: PoolSizeClass,
        born_slot: SlabSlotState,
    ) -> OlangResult<*mut u64> {
        if let Some(&slab_base) = self.partial_list_mut(class).last() {
            let slab_ptr = core::ptr::with_exposed_provenance_mut::<SlabHeader>(slab_base);
            // SAFETY: `slab_base` is an unclaimed live `SlabHeader` with free space in `partial_slabs`.
            let hdr_ptr = unsafe { (*slab_ptr).alloc_slot_nonfull(born_slot) };
            if unsafe { !(*slab_ptr).has_free_space() } {
                let _ = self.partial_list_mut(class).pop();
            }
            return Ok(hdr_ptr);
        }

        let fresh_base = self.allocate_fresh_slab(class)?;
        self.partial_list_mut(class).push(fresh_base);
        let fresh_ptr = core::ptr::with_exposed_provenance_mut::<SlabHeader>(fresh_base);
        // SAFETY: `fresh_base` was just initialized with `capacity_slots >= 30`.
        Ok(unsafe { (*fresh_ptr).alloc_first_slot_in_fresh(born_slot) })
    }

    /// Allocates a non-moving major heap block with `wosize` words and `tag`.
    ///
    /// Zero-sized requests (`wosize == 0`) return the preallocated static [`RuntimeValue::atom`].
    /// Small/medium blocks (`1..=128` words) allocate in `32 KiB` `BiBOP` slabs with 2-bit inline
    /// bitmaps; oversized blocks (`> 128` words) allocate in [`LargeBlockList`].
    /// Blocks allocated while `phase == MajorGcPhase::Marking` are born `Black` (`GcColor::Two`).
    ///
    /// # Arguments
    /// * `wosize` - Validated payload word count.
    /// * `tag` - Block [`BlockTag`].
    /// * `fill_word` - Initial 64-bit word written to payload slots.
    /// * `custom_finalize` - Optional C finalizer hook for `Custom_tag` blocks.
    ///
    /// # Returns
    /// Newly allocated major-heap [`RuntimeValue`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `wosize` overflows `usize` or arena allocation fails.
    pub fn alloc_shr(
        &mut self,
        wosize: Wosize,
        tag: BlockTag,
        fill_word: u64,
        custom_finalize: Option<CustomFinalizeFn>,
    ) -> OlangResult<RuntimeValue> {
        if wosize.words() == 0 {
            return Ok(RuntimeValue::atom(tag));
        }
        let words_usize = usize::try_from(wosize.words()).unwrap_or(usize::MAX);
        let (born_mark, born_slot, born_hdr_color) = if self.phase == MajorGcPhase::Marking {
            (MarkColor::Black, SlabSlotState::Black, GcColor::Two)
        } else {
            (MarkColor::White, SlabSlotState::White, GcColor::Zero)
        };
        let header = GcHeaderWord::encode(wosize, born_hdr_color, tag);

        let val = if let Some(class) = PoolSizeClass::from_wosize(words_usize) {
            let header_ptr = self.alloc_shared_slab_slot(class, born_slot)?;
            // SAFETY: `header_ptr` points to a fresh disjoint slab slot of `>= words_usize + 1` words.
            let v = unsafe { RuntimeValue::init_block_at(header_ptr, header, fill_word)? };
            if let Some(fin_fn) = custom_finalize {
                self.custom_finalizers.insert(v.raw(), fin_fn);
            }
            v
        } else {
            let total_bytes = words_usize.saturating_add(1).saturating_mul(8);
            let region = self.memory.allocate_arena(total_bytes, 16)?;
            // SAFETY: `region.word_ptr()` holds `words_usize + 1` freshly mapped 64-bit words.
            let v = unsafe { RuntimeValue::init_block_at(region.word_ptr(), header, fill_word)? };
            self.large_blocks.entries.insert(
                v.raw(),
                LargeBlockEntry {
                    color: born_mark,
                    wosize_words: words_usize,
                    region,
                    custom_finalize,
                },
            );
            v
        };

        if DecodedHeader::from_raw(header.raw()).is_scannable() {
            self.dirty_direct_shr_blocks.push(val.raw());
        }
        self.stats.major_allocated_words = self
            .stats
            .major_allocated_words
            .saturating_add(wosize.words());
        self.stats.live_blocks = self.stats.live_blocks.saturating_add(1);
        self.stats.live_words = self.stats.live_words.saturating_add(words_usize);
        Ok(val)
    }

    /// Allocates and initializes an immutable `String_tag` (`252`) block in the major heap.
    ///
    /// # Arguments
    /// * `bytes` - Exact byte payload to copy.
    ///
    /// # Returns
    /// Newly allocated major-heap string [`RuntimeValue`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] or [`OlangError::IntegerOutOfRange`] on allocation failure.
    pub fn alloc_string(&mut self, bytes: &[u8]) -> OlangResult<RuntimeValue> {
        let (wosize, _) = crate::value::compute_string_layout(bytes.len())?;
        let blk = self.alloc_shr(wosize, BlockTag::String, 0, None)?;
        // SAFETY: `blk` was just allocated with `compute_string_layout(bytes.len())` words and `BlockTag::String`.
        unsafe { blk.init_string_bytes(bytes)? };
        Ok(blk)
    }

    /// Allocates a boxed `Double_tag` (`253`) float in the major heap.
    ///
    /// # Arguments
    /// * `val` - IEEE-754 `f64` value to box.
    ///
    /// # Returns
    /// Newly allocated `Double_tag` [`RuntimeValue`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on allocation failure.
    pub fn alloc_double(&mut self, val: f64) -> OlangResult<RuntimeValue> {
        let one = Wosize::new(1)?;
        self.alloc_shr(one, BlockTag::Double, val.to_bits(), None)
    }

    /// Allocates an unforced `Lazy_tag` (`246`) block wrapping `thunk` in the major heap.
    ///
    /// # Arguments
    /// * `thunk` - Deferred closure [`RuntimeValue`].
    ///
    /// # Returns
    /// Allocated `Lazy_tag` [`RuntimeValue`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on allocation failure.
    pub fn alloc_lazy(&mut self, thunk: RuntimeValue) -> OlangResult<RuntimeValue> {
        let one = Wosize::new(1)?;
        let blk = self.alloc_shr(one, BlockTag::Lazy, thunk.raw(), None)?;
        self.lazy_states
            .insert(blk.raw(), LazyLifecycle::Unforced(thunk));
        Ok(blk)
    }

    /// Tests whether `lazy_val` is already evaluated (`CamlinternalLazy.is_val`).
    ///
    /// # Arguments
    /// * `lazy_val` - Immediate, `Forward_tag`, or `Lazy_tag` [`RuntimeValue`].
    ///
    /// # Returns
    /// `true` if `lazy_val` does not require forcing.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `lazy_val` is a malformed block pointer.
    ///
    /// # Safety
    /// Caller must ensure `lazy_val` points to a live heap block when `is_block()`.
    pub unsafe fn lazy_is_val(&self, lazy_val: RuntimeValue) -> OlangResult<bool> {
        if lazy_val.is_immediate() {
            return Ok(true);
        }
        // SAFETY: Caller guarantees `lazy_val` is a live block.
        let hdr = unsafe { lazy_val.read_header()? };
        Ok(hdr.tag != BlockTag::Lazy)
    }

    /// Checks whether `lazy_val` has an active lifecycle entry in `self.lazy_states`.
    ///
    /// # Arguments
    /// * `lazy_val` - Target [`RuntimeValue`].
    ///
    /// # Returns
    /// `true` iff `lazy_val` is registered in `self.lazy_states`.
    #[must_use]
    pub fn is_registered_lazy(&self, lazy_val: RuntimeValue) -> bool {
        self.lazy_states.contains_key(&lazy_val.raw())
    }

    /// Ensures a promoted `Lazy_tag` block has a `LazyLifecycle::Unforced(thunk)` entry in `self.lazy_states`.
    ///
    /// # Arguments
    /// * `lazy_val` - Target [`RuntimeValue`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on malformed block headers.
    ///
    /// # Safety
    /// Caller must ensure `lazy_val` is a valid live `RuntimeValue`.
    pub unsafe fn ensure_lazy_registered(&mut self, lazy_val: RuntimeValue) -> OlangResult<()> {
        if lazy_val.is_immediate() {
            return Ok(());
        }
        // SAFETY: Caller guarantees `lazy_val` is valid.
        let shortcut = unsafe { lazy_val.shortcut_forward()? };
        if shortcut.is_immediate() || self.lazy_states.contains_key(&shortcut.raw()) {
            return Ok(());
        }
        // SAFETY: `shortcut` is a live block.
        let hdr = unsafe { shortcut.read_header()? };
        if hdr.tag == BlockTag::Lazy && hdr.wosize_words >= 1 {
            // SAFETY: Reading thunk field 0 of `Lazy_tag` block.
            let thunk = unsafe { shortcut.read_field(0)? };
            self.lazy_states
                .insert(shortcut.raw(), LazyLifecycle::Unforced(thunk));
        }
        Ok(())
    }

    /// Attempts to claim an unforced `Lazy_tag` block on `domain` prior to thunk evaluation.
    ///
    /// Detecting same-domain re-entrancy returns [`LazyEvalOutcome::UndefinedFault`] (`Lazy.Undefined`),
    /// and cross-domain unsynchronized contention returns [`LazyEvalOutcome::RacyLazyFault`]
    /// (`CamlinternalLazy.RacyLazy`).
    ///
    /// # Arguments
    /// * `domain` - Forcing [`DomainId`].
    /// * `lazy_val` - Target [`RuntimeValue`].
    ///
    /// # Returns
    /// `Ok(Err(thunk))` when `domain` newly claimed `lazy_val` and must evaluate `thunk`, or
    /// `Ok(Ok(outcome))` when an immediate/cached/fault result is already determined.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `lazy_val` is a malformed block.
    ///
    /// # Safety
    /// Caller must ensure `lazy_val` is a live heap block when `is_block()`.
    pub unsafe fn claim_lazy(
        &mut self,
        domain: DomainId,
        lazy_val: RuntimeValue,
    ) -> OlangResult<Result<LazyEvalOutcome, RuntimeValue>> {
        if lazy_val.is_immediate() {
            return Ok(Ok(LazyEvalOutcome::Value(lazy_val)));
        }
        // SAFETY: Caller guarantees `lazy_val` is a live block.
        let shortcut = unsafe { lazy_val.shortcut_forward()? };
        if shortcut.is_immediate() {
            return Ok(Ok(LazyEvalOutcome::Value(shortcut)));
        }
        // SAFETY: `shortcut` is a live block.
        let hdr = unsafe { shortcut.read_header()? };
        if hdr.tag != BlockTag::Lazy {
            return Ok(Ok(LazyEvalOutcome::Value(shortcut)));
        }
        let Some(&state) = self.lazy_states.get(&shortcut.raw()) else {
            return Err(OlangError::RuntimeFault {
                subsystem: "lazy",
                reason: format!("unregistered Lazy_tag block 0x{:016x}", shortcut.raw()),
            });
        };
        match state {
            LazyLifecycle::ForcedExn(exn) => Ok(Ok(LazyEvalOutcome::RaisedExn(exn))),
            LazyLifecycle::PoisonedUndefined => Ok(Ok(LazyEvalOutcome::UndefinedFault)),
            LazyLifecycle::ClaimedBy(owner) => {
                if owner == domain {
                    Ok(Ok(LazyEvalOutcome::UndefinedFault))
                } else {
                    Ok(Ok(LazyEvalOutcome::RacyLazyFault))
                }
            }
            LazyLifecycle::Unforced(thunk) => {
                self.lazy_states
                    .insert(shortcut.raw(), LazyLifecycle::ClaimedBy(domain));
                Ok(Err(thunk))
            }
        }
    }

    /// Completes a claimed `Lazy_tag` evaluation, transitioning to `Forward_tag` (`250`) on success.
    ///
    /// # Arguments
    /// * `lazy_val` - Claimed `Lazy_tag` [`RuntimeValue`].
    /// * `outcome` - Evaluation result (`Returned(v)` or `Raised(exn)`).
    /// * `mode` - [`LazyForceMode::CacheExceptions`] (`force`) or [`LazyForceMode::UncachedExceptions`] (`force_val`).
    ///
    /// # Returns
    /// Final [`LazyEvalOutcome`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `lazy_val` was not a live `Lazy_tag` block.
    ///
    /// # Safety
    /// Caller must ensure `lazy_val` is a live mutable `Lazy_tag` block.
    pub unsafe fn complete_lazy(
        &mut self,
        lazy_val: RuntimeValue,
        outcome: DomainOutcome,
        mode: LazyForceMode,
    ) -> OlangResult<LazyEvalOutcome> {
        match outcome {
            DomainOutcome::Returned(val) => {
                // SAFETY: Caller guarantees `lazy_val` is a live `Lazy_tag` (`wosize = 1`) block.
                unsafe {
                    lazy_val.write_field_init(0, val)?;
                    let old_hdr = lazy_val.read_header()?;
                    lazy_val.write_raw_header(old_hdr.with_tag_raw(BlockTag::Forward))?;
                }
                if self.phase == MajorGcPhase::Marking {
                    // Shade `val` to maintain the tri-color write-barrier invariant!
                    // SAFETY: `val` is a live runtime value returned by the evaluator.
                    unsafe { self.shade_value(val)? };
                }
                self.lazy_states.remove(&lazy_val.raw());
                Ok(LazyEvalOutcome::Value(val))
            }
            DomainOutcome::Raised(exn) => {
                match mode {
                    LazyForceMode::CacheExceptions => {
                        // SAFETY: Store `exn` in field 0 so GC keeps the cached exception live!
                        unsafe { lazy_val.write_field_init(0, exn)? };
                        if self.phase == MajorGcPhase::Marking {
                            // SAFETY: `exn` is a live exception value.
                            unsafe { self.shade_value(exn)? };
                        }
                        self.lazy_states
                            .insert(lazy_val.raw(), LazyLifecycle::ForcedExn(exn));
                    }
                    LazyForceMode::UncachedExceptions => {
                        // SAFETY: Clear field 0 to `UNIT` so thunk closure can be collected.
                        unsafe { lazy_val.write_field_init(0, RuntimeValue::UNIT)? };
                        self.lazy_states
                            .insert(lazy_val.raw(), LazyLifecycle::PoisonedUndefined);
                    }
                }
                Ok(LazyEvalOutcome::RaisedExn(exn))
            }
        }
    }

    /// Evaluates `lazy_val` end-to-end on `domain` using `eval_fn` (`Lazy.force` / `Lazy.force_val`).
    ///
    /// # Arguments
    /// * `domain` - Executing [`DomainId`].
    /// * `lazy_val` - Target [`RuntimeValue`].
    /// * `mode` - Exception caching policy ([`LazyForceMode`]).
    /// * `eval_fn` - Callback evaluating the underlying thunk if unforced.
    ///
    /// # Returns
    /// [`LazyEvalOutcome`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `lazy_val` is malformed.
    ///
    /// # Safety
    /// Caller must ensure `lazy_val` and any values returned by `eval_fn` are valid live [`RuntimeValue`]s.
    pub unsafe fn force_lazy<F>(
        &mut self,
        domain: DomainId,
        lazy_val: RuntimeValue,
        mode: LazyForceMode,
        eval_fn: F,
    ) -> OlangResult<LazyEvalOutcome>
    where
        F: FnOnce(&mut Self, RuntimeValue) -> DomainOutcome,
    {
        // SAFETY: Caller upholds liveness of `lazy_val`.
        match unsafe { self.claim_lazy(domain, lazy_val)? } {
            Ok(immediate_outcome) => Ok(immediate_outcome),
            Err(thunk) => {
                let eval_out = eval_fn(self, thunk);
                // SAFETY: `lazy_val` was verified as a live `Lazy_tag` block in `claim_lazy`.
                unsafe { self.complete_lazy(lazy_val, eval_out, mode) }
            }
        }
    }

    /// Creates a managed `Weak` array with `len` weak slots (`Weak.create`).
    ///
    /// # Arguments
    /// * `len` - Number of weak slots (`0..`).
    ///
    /// # Returns
    /// Pair `(WeakArrayId, owner_block_value)`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] or [`OlangError::IntegerOutOfRange`] on allocation failure.
    pub fn weak_create(&mut self, len: usize) -> OlangResult<(WeakArrayId, RuntimeValue)> {
        let wo_raw = u64::try_from(len.saturating_add(2)).unwrap_or(u64::MAX);
        let wosize = Wosize::new(wo_raw)?;
        let id = WeakArrayId(self.next_special_id);
        self.next_special_id = self.next_special_id.saturating_add(1);
        let id_tag = RuntimeValue::from_i64_wrapping(i64::try_from(id.0).unwrap_or(0));
        let owner = self.alloc_shr(wosize, BlockTag::AbstractNoScan, id_tag.raw(), None)?;
        self.weak_arrays.insert(
            id,
            WeakArrayEntry {
                owner_block: owner,
                slots: vec![None; len],
            },
        );
        Ok((id, owner))
    }

    /// Sets weak slot `index` of `weak_id` to `target` (`Weak.set`).
    ///
    /// # Arguments
    /// * `weak_id` - [`WeakArrayId`] handle.
    /// * `index` - Zero-based slot index.
    /// * `target` - Optional [`RuntimeValue`] to store weakly.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `weak_id` is unknown or `index` is out of bounds.
    pub fn weak_set(
        &mut self,
        weak_id: WeakArrayId,
        index: usize,
        target: Option<RuntimeValue>,
    ) -> OlangResult<()> {
        let entry = self
            .weak_arrays
            .get_mut(&weak_id)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "weak",
                reason: format!("unknown WeakArrayId {}", weak_id.0),
            })?;
        let slots_len = entry.slots.len();
        let slot = entry
            .slots
            .get_mut(index)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "weak",
                reason: format!("weak index {index} out of bounds for length {slots_len}"),
            })?;
        *slot = target;
        Ok(())
    }

    /// Reads strong `Option<RuntimeValue>` from weak slot `index` (`Weak.get`), darkening `target` if marking is active.
    ///
    /// # Arguments
    /// * `weak_id` - [`WeakArrayId`] handle.
    /// * `index` - Zero-based slot index.
    ///
    /// # Returns
    /// `Some(target)` if populated, `None` if empty or cleared by GC.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `weak_id` is unknown or `index` is out of bounds.
    ///
    /// # Safety
    /// Stored values inside `weak_id` must be valid live [`RuntimeValue`]s.
    pub unsafe fn weak_get(
        &mut self,
        weak_id: WeakArrayId,
        index: usize,
    ) -> OlangResult<Option<RuntimeValue>> {
        let entry = self
            .weak_arrays
            .get(&weak_id)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "weak",
                reason: format!("unknown WeakArrayId {}", weak_id.0),
            })?;
        let val_opt = *entry
            .slots
            .get(index)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "weak",
                reason: format!(
                    "weak index {index} out of bounds for length {}",
                    entry.slots.len()
                ),
            })?;
        if self.phase == MajorGcPhase::Marking
            && let Some(v) = val_opt
        {
            // OCaml 5 read barrier on `Weak.get`: creating a strong reference during marking shades `v`!
            // SAFETY: Caller guarantees populated weak slots refer to valid blocks.
            unsafe { self.shade_value(v)? };
        }
        Ok(val_opt)
    }

    /// Checks whether weak slot `index` is currently populated without darkening (`Weak.check`).
    ///
    /// # Arguments
    /// * `weak_id` - [`WeakArrayId`] handle.
    /// * `index` - Zero-based slot index.
    ///
    /// # Returns
    /// `true` if `Some(_)`, `false` if `None`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `weak_id` is unknown or `index` is out of bounds.
    pub fn weak_check(&self, weak_id: WeakArrayId, index: usize) -> OlangResult<bool> {
        let entry = self
            .weak_arrays
            .get(&weak_id)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "weak",
                reason: format!("unknown WeakArrayId {}", weak_id.0),
            })?;
        let slot = entry
            .slots
            .get(index)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "weak",
                reason: format!(
                    "weak index {index} out of bounds for length {}",
                    entry.slots.len()
                ),
            })?;
        Ok(slot.is_some())
    }

    /// Creates a managed `Ephemeron` (`K1` / `K2` / `Kn`) with `num_keys` weak key slots.
    ///
    /// # Arguments
    /// * `num_keys` - Number of weak key slots (`1` for `K1`, `2` for `K2`, `n` for `Kn`).
    ///
    /// # Returns
    /// Pair `(EphemeronId, owner_block_value)`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] or [`OlangError::IntegerOutOfRange`] on allocation failure.
    pub fn ephemeron_create(
        &mut self,
        num_keys: usize,
    ) -> OlangResult<(EphemeronId, RuntimeValue)> {
        let wo_raw = u64::try_from(num_keys.saturating_add(2)).unwrap_or(u64::MAX);
        let wosize = Wosize::new(wo_raw)?;
        let id = EphemeronId(self.next_special_id);
        self.next_special_id = self.next_special_id.saturating_add(1);
        let id_tag = RuntimeValue::from_i64_wrapping(i64::try_from(id.0).unwrap_or(0));
        let owner = self.alloc_shr(wosize, BlockTag::AbstractNoScan, id_tag.raw(), None)?;
        self.ephemerons.insert(
            id,
            EphemeronEntry {
                owner_block: owner,
                keys: vec![None; num_keys],
                data: None,
                data_contributed_in_cycle: false,
            },
        );
        Ok((id, owner))
    }

    /// Sets or clears key `key_idx` on `ephem_id` (`Ephemeron.K*.set_key` / `unset_key`).
    ///
    /// # Arguments
    /// * `ephem_id` - [`EphemeronId`] handle.
    /// * `key_idx` - Zero-based key index (`0..num_keys`).
    /// * `key_val` - `Some(key)` or `None`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `ephem_id` is unknown or `key_idx` is out of bounds.
    pub fn ephemeron_set_key(
        &mut self,
        ephem_id: EphemeronId,
        key_idx: usize,
        key_val: Option<RuntimeValue>,
    ) -> OlangResult<()> {
        let entry = self
            .ephemerons
            .get_mut(&ephem_id)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "ephemeron",
                reason: format!("unknown EphemeronId {}", ephem_id.0),
            })?;
        let arity = entry.keys.len();
        let slot = entry
            .keys
            .get_mut(key_idx)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "ephemeron",
                reason: format!("ephemeron key index {key_idx} out of bounds for arity {arity}"),
            })?;
        *slot = key_val;
        Ok(())
    }

    /// Reads key `key_idx` of `ephem_id` (`Ephemeron.K*.get_key`).
    ///
    /// # Arguments
    /// * `ephem_id` - [`EphemeronId`] handle.
    /// * `key_idx` - Zero-based key index.
    ///
    /// # Returns
    /// `Some(key)` if live, `None` if unset or cleared.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `ephem_id` is unknown or `key_idx` is out of bounds.
    ///
    /// # Safety
    /// Stored key values must be valid live [`RuntimeValue`]s.
    pub unsafe fn ephemeron_get_key(
        &mut self,
        ephem_id: EphemeronId,
        key_idx: usize,
    ) -> OlangResult<Option<RuntimeValue>> {
        let entry = self
            .ephemerons
            .get(&ephem_id)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "ephemeron",
                reason: format!("unknown EphemeronId {}", ephem_id.0),
            })?;
        let val_opt = *entry
            .keys
            .get(key_idx)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "ephemeron",
                reason: format!(
                    "ephemeron key index {key_idx} out of bounds for arity {}",
                    entry.keys.len()
                ),
            })?;
        if self.phase == MajorGcPhase::Marking
            && let Some(k) = val_opt
        {
            // SAFETY: Caller guarantees populated keys are valid runtime values.
            unsafe { self.shade_value(k)? };
        }
        Ok(val_opt)
    }

    /// Checks whether key `key_idx` of `ephem_id` is currently populated without shading it (`Ephemeron.K*.check_key`).
    ///
    /// Unlike [`Self::ephemeron_get_key`], querying presence does not hand a strong reference to the
    /// mutator and therefore must never shade/darken a white key during [`MajorGcPhase::Marking`].
    ///
    /// # Arguments
    /// * `ephem_id` - [`EphemeronId`] handle.
    /// * `key_idx` - Zero-based key index.
    ///
    /// # Returns
    /// `true` if key `key_idx` is currently set, `false` if unset or cleared.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `ephem_id` is unknown or `key_idx` is out of bounds.
    pub fn ephemeron_check_key(&self, ephem_id: EphemeronId, key_idx: usize) -> OlangResult<bool> {
        let entry = self
            .ephemerons
            .get(&ephem_id)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "ephemeron",
                reason: format!("unknown EphemeronId {}", ephem_id.0),
            })?;
        let val_opt = entry
            .keys
            .get(key_idx)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "ephemeron",
                reason: format!(
                    "ephemeron key index {key_idx} out of bounds for arity {}",
                    entry.keys.len()
                ),
            })?;
        Ok(val_opt.is_some())
    }

    /// Sets or clears the associated `data` value of `ephem_id` (`Ephemeron.K*.set_data` / `unset_data`).
    ///
    /// # Arguments
    /// * `ephem_id` - [`EphemeronId`] handle.
    /// * `data_val` - `Some(data)` or `None`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `ephem_id` is unknown.
    pub fn ephemeron_set_data(
        &mut self,
        ephem_id: EphemeronId,
        data_val: Option<RuntimeValue>,
    ) -> OlangResult<()> {
        let entry = self
            .ephemerons
            .get_mut(&ephem_id)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "ephemeron",
                reason: format!("unknown EphemeronId {}", ephem_id.0),
            })?;
        entry.data = data_val;
        entry.data_contributed_in_cycle = false;
        Ok(())
    }

    /// Reads the associated `data` value of `ephem_id` (`Ephemeron.K*.get_data`).
    ///
    /// # Arguments
    /// * `ephem_id` - [`EphemeronId`] handle.
    ///
    /// # Returns
    /// `Some(data)` if retained, `None` if unset or cleared by GC.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `ephem_id` is unknown.
    ///
    /// # Safety
    /// Stored data values must be valid live [`RuntimeValue`]s.
    pub unsafe fn ephemeron_get_data(
        &mut self,
        ephem_id: EphemeronId,
    ) -> OlangResult<Option<RuntimeValue>> {
        let entry = self
            .ephemerons
            .get(&ephem_id)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "ephemeron",
                reason: format!("unknown EphemeronId {}", ephem_id.0),
            })?;
        let d_opt = entry.data;
        if self.phase == MajorGcPhase::Marking
            && let Some(d) = d_opt
        {
            // SAFETY: Caller guarantees stored data is a valid runtime value.
            unsafe { self.shade_value(d)? };
        }
        Ok(d_opt)
    }

    /// Checks whether the `data` slot of `ephem_id` is currently populated without shading it (`Ephemeron.K*.check_data`).
    ///
    /// # Arguments
    /// * `ephem_id` - [`EphemeronId`] handle.
    ///
    /// # Returns
    /// `true` if `data` is currently set, `false` if unset or cleared.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `ephem_id` is unknown.
    pub fn ephemeron_check_data(&self, ephem_id: EphemeronId) -> OlangResult<bool> {
        let entry = self
            .ephemerons
            .get(&ephem_id)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "ephemeron",
                reason: format!("unknown EphemeronId {}", ephem_id.0),
            })?;
        Ok(entry.data.is_some())
    }

    /// Registers a first-pass `Gc.finalise` callback on a heap-allocated `target` block.
    ///
    /// # Arguments
    /// * `callback` - [`FinalizerCallbackId`] invoked with `target` when `target` becomes unreachable.
    /// * `target` - Monitored major-heap [`RuntimeValue`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] (`Invalid_argument "Gc.finalise"`) if `target` is an immediate
    /// or static zero-sized atom not managed by [`MajorHeap`].
    pub fn register_finalise(
        &mut self,
        callback: FinalizerCallbackId,
        target: RuntimeValue,
    ) -> OlangResult<()> {
        if !self.contains_block(target) {
            return Err(OlangError::RuntimeFault {
                subsystem: "gc-finalise",
                reason: String::from("Gc.finalise requires a heap-allocated major block"),
            });
        }
        self.first_finalisers
            .push_back(RegisteredFinalizer { callback, target });
        Ok(())
    }

    /// Registers a last-pass `Gc.finalise_last` callback on a heap-allocated `target` block.
    ///
    /// # Arguments
    /// * `callback` - [`FinalizerCallbackId`] invoked after `target` becomes unreachable (without resurrection).
    /// * `target` - Monitored major-heap [`RuntimeValue`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `target` is an immediate or unmanaged atom.
    pub fn register_finalise_last(
        &mut self,
        callback: FinalizerCallbackId,
        target: RuntimeValue,
    ) -> OlangResult<()> {
        if !self.contains_block(target) {
            return Err(OlangError::RuntimeFault {
                subsystem: "gc-finalise",
                reason: String::from("Gc.finalise_last requires a heap-allocated major block"),
            });
        }
        self.last_finalisers
            .push_back(RegisteredFinalizer { callback, target });
        Ok(())
    }

    /// Pops the next ready [`RunnableFinalizer`] in deterministic FIFO order (`FirstPass` before `LastPass`).
    ///
    /// # Returns
    /// `Some(RunnableFinalizer)` if queued, `None` when empty.
    pub fn pop_runnable_finalizer(&mut self) -> Option<RunnableFinalizer> {
        self.runnable_finalisers.pop_front()
    }

    /// Resolves `Infix_tag` (`249`) interior pointers and shortcuts `Forward_tag` (`250`) chains on `*slot_ptr`,
    /// then shades the resulting target major block `Gray` if currently `White`.
    ///
    /// # Arguments
    /// * `slot_ptr` - Mutable pointer to a root word or heap block field holding a [`RuntimeValue`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if a block header is malformed.
    ///
    /// # Safety
    /// Caller must ensure `slot_ptr` is dereferenceable and points to a valid [`RuntimeValue`].
    pub unsafe fn trace_and_shortcut_slot(&mut self, slot_ptr: *mut u64) -> OlangResult<()> {
        // SAFETY: Caller guarantees `slot_ptr` is valid for reads and writes.
        let orig = RuntimeValue::from_raw(unsafe { slot_ptr.read() });
        if orig.is_immediate() {
            return Ok(());
        }
        // Shortcut `Forward_tag (250)` chains in place!
        // SAFETY: `orig` is a live block pointer in the managed heap or atom table.
        let resolved = unsafe { orig.shortcut_forward()? };
        if resolved != orig {
            // SAFETY: Updating `slot_ptr` with the shortcut target preserves OCaml semantics.
            unsafe { slot_ptr.write(resolved.raw()) };
        }
        // SAFETY: `resolved` is a live runtime value.
        unsafe { self.shade_value(resolved) }
    }

    /// Shades `val` from `White` to `Gray` (handling `Infix_tag` interior pointers by shading the enclosing `Closure_tag`).
    ///
    /// Checks whether a known managed raw block address `addr` is marked live (`Gray` or `Black`).
    ///
    /// # Arguments
    /// * `addr` - Raw 64-bit `field0` block address.
    ///
    /// # Returns
    /// `true` if `addr` is marked `Gray` or `Black` in its `BiBOP` slab bitmap or [`LargeBlockList`].
    #[must_use]
    fn is_raw_block_marked_live(&self, addr: u64) -> bool {
        if let Some((slab_ptr, slot_idx)) = self.lookup_slab_slot(addr) {
            // SAFETY: `slab_ptr` is a live registered `SlabHeader`.
            unsafe { (*slab_ptr).bitmap.get(slot_idx) != SlabSlotState::White }
        } else {
            self.large_blocks
                .entries
                .get(&addr)
                .is_some_and(|e| e.color != MarkColor::White)
        }
    }

    /// Shades `val` from `White` to `Gray` via $O(1)$ bit-indexed `BiBOP` slab lookup (`addr & SLAB_ALIGN_MASK`)
    /// or [`LargeBlockList`] fallback (resolving `Infix_tag` interior pointers first).
    ///
    /// # Arguments
    /// * `val` - Candidate [`RuntimeValue`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `val` is a malformed `Infix_tag` block.
    ///
    /// # Safety
    /// Caller must ensure `val` is a valid [`RuntimeValue`] (immediate, static atom, or live block).
    pub unsafe fn shade_value(&mut self, val: RuntimeValue) -> OlangResult<()> {
        if !val.is_block() {
            return Ok(());
        }
        let base_block = if self.has_block_raw(val.raw()) {
            val
        } else {
            // SAFETY: Caller guarantees `val` is a live block or static atom.
            let hdr = unsafe { val.read_header()? };
            if hdr.tag == BlockTag::Infix {
                // SAFETY: `val` has `Infix_tag` inside a live enclosing `Closure_tag`.
                unsafe { val.resolve_enclosing_closure()? }
            } else {
                return Ok(());
            }
        };

        let should_gray =
            if let Some((slab_ptr, slot_idx)) = self.lookup_slab_slot(base_block.raw()) {
                // SAFETY: `slab_ptr` is a live registered `SlabHeader` under `&mut MajorHeap`.
                unsafe { (*slab_ptr).bitmap.shade_white_to_gray(slot_idx) }
            } else {
                self.large_blocks
                    .entries
                    .get_mut(&base_block.raw())
                    .is_some_and(|meta| {
                        let was_white = meta.color == MarkColor::White;
                        if was_white {
                            meta.color = MarkColor::Gray;
                        }
                        was_white
                    })
            };
        if should_gray {
            // SAFETY: `base_block` is a live managed major block.
            let hdr = unsafe { base_block.read_header()? };
            // SAFETY: Updating header color bits to `GcColor::One` (Gray).
            unsafe { base_block.write_raw_header(hdr.with_color_raw(GcColor::One))? };
            self.gray_stack.push(base_block);
        }
        Ok(())
    }

    /// Processes up to `max_blocks` entries from `gray_stack`, scanning scannable fields (`tag < 251`)
    /// and shortcutting `Forward_tag` pointers.
    ///
    /// # Arguments
    /// * `max_blocks` - Maximum gray blocks to blacken (`usize::MAX` to drain completely).
    ///
    /// # Returns
    /// Number of gray blocks blackened.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on corrupted block headers.
    ///
    /// # Safety
    /// Heap blocks on `gray_stack` must remain live and unmutated during scanning.
    unsafe fn advance_marking(&mut self, max_blocks: usize) -> OlangResult<usize> {
        let mut processed = 0_usize;
        while processed < max_blocks {
            let Some(blk) = self.gray_stack.pop() else {
                break;
            };
            if let Some((slab_ptr, slot_idx)) = self.lookup_slab_slot(blk.raw()) {
                // SAFETY: `slab_ptr` is a live registered `SlabHeader`.
                unsafe { (*slab_ptr).bitmap.set(slot_idx, SlabSlotState::Black) };
            } else {
                self.large_blocks
                    .entries
                    .entry(blk.raw())
                    .and_modify(|meta| {
                        meta.color = MarkColor::Black;
                    });
            }
            // SAFETY: `blk` is a live managed major block popped from `gray_stack`.
            let hdr: DecodedHeader = unsafe { blk.read_header()? };
            // SAFETY: Write `GcColor::Two` (`Black`) into `blk`'s header word.
            unsafe { blk.write_raw_header(hdr.with_color_raw(GcColor::Two))? };

            if hdr.is_scannable() {
                let ptr = blk.as_block_ptr()?;
                let len = usize::try_from(hdr.wosize_words).unwrap_or(0);
                let mut idx = usize::from(hdr.tag == BlockTag::Closure);
                while idx < len {
                    // SAFETY: `idx < len` inside `blk`.
                    let slot_ptr = unsafe { ptr.add(idx) };
                    // SAFETY: `slot_ptr` is within `blk`.
                    let raw_word = unsafe { slot_ptr.read() };
                    let decoded_hdr = DecodedHeader::from_raw(raw_word);
                    if hdr.tag == BlockTag::Closure && decoded_hdr.tag == BlockTag::Infix {
                        idx = idx.saturating_add(2);
                        continue;
                    }
                    // SAFETY: `slot_ptr` holds a valid `RuntimeValue` field.
                    unsafe { self.trace_and_shortcut_slot(slot_ptr)? };
                    idx = idx.saturating_add(1);
                }
            }
            processed = processed.saturating_add(1);
        }
        Ok(processed)
    }

    /// Tests whether `val` is considered live at the end of a mark pass (immediate, static atom, or `Gray`/`Black`).
    ///
    /// # Arguments
    /// * `val` - [`RuntimeValue`] to inspect.
    ///
    /// # Returns
    /// `true` if `val` is live.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on malformed `Infix_tag` / `Forward_tag`.
    ///
    /// # Safety
    /// Caller must ensure `val` is a valid runtime value.
    unsafe fn is_value_marked_live(&self, val: RuntimeValue) -> OlangResult<bool> {
        if val.is_immediate() {
            return Ok(true);
        }
        // SAFETY: Caller guarantees `val` is valid.
        let resolved = unsafe { val.shortcut_forward()? };
        if resolved.is_immediate() {
            return Ok(true);
        }
        let target = if self.has_block_raw(resolved.raw()) {
            resolved
        } else {
            // SAFETY: `resolved` is a live block or static atom.
            let hdr = unsafe { resolved.read_header()? };
            if hdr.tag == BlockTag::Infix {
                // SAFETY: `resolved` is a valid `Infix_tag`.
                unsafe { resolved.resolve_enclosing_closure()? }
            } else {
                return Ok(true);
            }
        };
        Ok(self.is_raw_block_marked_live(target.raw()))
    }

    /// Runs the **chained `Ephemeron` (`K1`/`K2`/`Kn`) fixed-point liveness loop** until convergence.
    ///
    /// An ephemeron whose `owner_block` is live contributes its `data` iff ALL populated key slots
    /// are marked live. Shading `data` may mark keys of other ephemerons, so the loop repeats until
    /// `gray_stack` is empty and no further ephemeron transitions fire!
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on corrupted block metadata.
    ///
    /// # Safety
    /// Heap values inside `self` must be valid live [`RuntimeValue`]s.
    unsafe fn converge_ephemerons_fixed_point(&mut self) -> OlangResult<()> {
        loop {
            // SAFETY: Draining `gray_stack` scans valid major blocks.
            let _ = unsafe { self.advance_marking(usize::MAX)? };

            let candidates: Vec<(
                EphemeronId,
                RuntimeValue,
                RuntimeValue,
                Vec<Option<RuntimeValue>>,
            )> = self
                .ephemerons
                .iter()
                .filter_map(|(&id, e)| {
                    (!e.data_contributed_in_cycle)
                        .then_some(e.data)
                        .flatten()
                        .map(|d| (id, e.owner_block, d, e.keys.clone()))
                })
                .collect();
            let mut newly_shaded: Vec<RuntimeValue> = Vec::new();

            for (id, owner, data_val, keys_snap) in candidates {
                // SAFETY: `owner` is managed by `self`.
                if !unsafe { self.is_value_marked_live(owner)? } {
                    continue;
                }
                let mut all_keys_live = true;
                for key_opt in &keys_snap {
                    if let Some(k) = *key_opt
                        // SAFETY: `k` is a valid key runtime value.
                        && !unsafe { self.is_value_marked_live(k)? }
                    {
                        all_keys_live = false;
                        break;
                    }
                }
                if all_keys_live {
                    self.ephemerons.entry(id).and_modify(|entry_mut| {
                        entry_mut.data_contributed_in_cycle = true;
                    });
                    newly_shaded.push(data_val);
                }
            }

            if newly_shaded.is_empty() {
                break;
            }
            for d in newly_shaded {
                // SAFETY: `d` came from a live ephemeron's `data` slot.
                unsafe { self.shade_value(d)? };
            }
        }
        Ok(())
    }

    /// Clears dead `Weak` array slots and `Ephemeron` entries after marking and resurrection converge.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on corrupted block headers.
    ///
    /// # Safety
    /// Heap blocks and registered weak/ephemeron values must be valid.
    unsafe fn clear_dead_weak_and_ephemerons(&mut self) -> OlangResult<()> {
        let weak_snaps: Vec<(WeakArrayId, RuntimeValue, Vec<Option<RuntimeValue>>)> = self
            .weak_arrays
            .iter()
            .map(|(&wid, e)| (wid, e.owner_block, e.slots.clone()))
            .collect();
        for (wid, owner, slots_snapshot) in weak_snaps {
            // SAFETY: `owner` is a managed block.
            if !unsafe { self.is_value_marked_live(owner)? } {
                self.weak_arrays.remove(&wid);
                continue;
            }
            let mut updated_slots = Vec::with_capacity(slots_snapshot.len());
            for slot_opt in slots_snapshot {
                if let Some(v) = slot_opt {
                    // SAFETY: `v` is a valid runtime value.
                    let resolved = unsafe { v.shortcut_forward()? };
                    // SAFETY: `resolved` is valid.
                    if unsafe { self.is_value_marked_live(resolved)? } {
                        updated_slots.push(Some(resolved));
                    } else {
                        updated_slots.push(None);
                    }
                } else {
                    updated_slots.push(None);
                }
            }
            self.weak_arrays.entry(wid).and_modify(|entry_mut| {
                entry_mut.slots = updated_slots;
            });
        }

        let ephem_snaps: Vec<_> = self
            .ephemerons
            .iter()
            .map(|(&eid, e)| (eid, e.owner_block, e.keys.clone(), e.data))
            .collect();
        for (eid, owner, keys_snapshot, cur_data) in ephem_snaps {
            // SAFETY: `owner` is a managed block.
            if !unsafe { self.is_value_marked_live(owner)? } {
                self.ephemerons.remove(&eid);
                continue;
            }
            let mut updated_keys = Vec::with_capacity(keys_snapshot.len());
            let mut any_key_dead = false;
            for k_opt in keys_snapshot {
                if let Some(k) = k_opt {
                    // SAFETY: `k` is a valid runtime value.
                    let resolved = unsafe { k.shortcut_forward()? };
                    // SAFETY: `resolved` is valid.
                    if unsafe { self.is_value_marked_live(resolved)? } {
                        updated_keys.push(Some(resolved));
                    } else {
                        any_key_dead = true;
                        updated_keys.push(None);
                    }
                } else {
                    updated_keys.push(None);
                }
            }
            let next_data = if any_key_dead {
                None
            } else if let Some(d) = cur_data {
                // SAFETY: `d` is live because all keys were live in fixed-point marking.
                Some(unsafe { d.shortcut_forward()? })
            } else {
                None
            };
            self.ephemerons.entry(eid).and_modify(|entry_mut| {
                entry_mut.keys = updated_keys;
                entry_mut.data = next_data;
                entry_mut.data_contributed_in_cycle = false;
            });
        }
        Ok(())
    }

    /// Finishes the marking phase: converges ephemerons, processes `Gc.finalise` (with resurrection),
    /// clears dead `Weak` / `Ephemeron` entries, enqueues `Gc.finalise_last`, and transitions to `Sweeping`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on heap invariant failure.
    ///
    /// # Safety
    /// Heap blocks and registered weak/ephemeron/finaliser values must be valid.
    unsafe fn finish_marking_into_sweeping(&mut self) -> OlangResult<()> {
        // SAFETY: Caller guarantees heap validity.
        unsafe { self.converge_ephemerons_fixed_point()? };

        let mut retained_first = VecDeque::new();
        let mut resurrected = Vec::new();
        while let Some(reg) = self.first_finalisers.pop_front() {
            // SAFETY: `reg.target` was validated on registration.
            if unsafe { self.is_value_marked_live(reg.target)? } {
                retained_first.push_back(reg);
            } else {
                self.runnable_finalisers
                    .push_back(RunnableFinalizer::FirstPass {
                        callback: reg.callback,
                        target: reg.target,
                    });
                resurrected.push(reg.target);
            }
        }
        self.first_finalisers = retained_first;

        if !resurrected.is_empty() {
            for target in resurrected {
                // SAFETY: Resurrecting `target` keeps it alive while `FirstPass` callback runs.
                unsafe { self.shade_value(target)? };
            }
            // SAFETY: Heap remains valid.
            unsafe { self.converge_ephemerons_fixed_point()? };
        }

        let mut retained_last = VecDeque::new();
        while let Some(reg) = self.last_finalisers.pop_front() {
            // SAFETY: `reg.target` was validated on registration.
            if unsafe { self.is_value_marked_live(reg.target)? } {
                retained_last.push_back(reg);
            } else {
                self.runnable_finalisers
                    .push_back(RunnableFinalizer::LastPass {
                        callback: reg.callback,
                    });
            }
        }
        self.last_finalisers = retained_last;

        // SAFETY: Marking and resurrection are complete; clear dead weak/ephemeron entries.
        unsafe { self.clear_dead_weak_and_ephemerons()? };

        let dead_lazy: BTreeSet<u64> = self
            .lazy_states
            .keys()
            .copied()
            .filter(|&addr| !self.is_raw_block_marked_live(addr))
            .collect();
        for addr in dead_lazy {
            self.lazy_states.remove(&addr);
        }

        self.sweep_slabs = self.slab_bases.iter().copied().collect();
        self.sweep_slab_idx = 0;
        self.sweep_word_idx = 0;
        self.sweep_word_occ = 0;
        self.sweep_large_entries = self
            .large_blocks
            .entries
            .iter()
            .map(|(&addr, &entry)| (addr, entry))
            .collect();
        self.stats.last_swept_blocks = 0;
        self.phase = MajorGcPhase::Sweeping;
        Ok(())
    }

    /// Finalizes a fully swept `32 KiB` slab: unmaps it via `OsMemoryPort::release_arena` if completely
    /// empty and unclaimed (`live_slots == 0 && claimed_flag == 0`), or enqueues it onto `partial_slabs`.
    ///
    /// # Arguments
    /// * `slab_base` - `32 KiB`-aligned slab base address.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `release_arena` fails when unmapping an empty slab.
    ///
    /// # Safety
    /// Caller must ensure `slab_base` has just finished bitmap sweeping at an STW safepoint.
    unsafe fn finalize_swept_slab(&mut self, slab_base: usize) -> OlangResult<()> {
        let slab_ptr = core::ptr::with_exposed_provenance_mut::<SlabHeader>(slab_base);
        // SAFETY: `slab_base` is a live registered `SlabHeader` from `sweep_slabs`.
        let (live_slots, claimed, cls, has_space) = unsafe {
            (
                (*slab_ptr).live_slots,
                (*slab_ptr).claimed_flag,
                (*slab_ptr).size_class(),
                (*slab_ptr).has_free_space(),
            )
        };
        if live_slots == 0 && claimed == 0 {
            self.partial_list_mut(cls).retain(|&b| b != slab_base);
            let _ = self.slab_bases.remove(&slab_base);
            // SAFETY: `live_slots == 0 && claimed == 0` guarantees zero live references into `backing_region`.
            let region = unsafe { (*slab_ptr).backing_region };
            unsafe { self.memory.release_arena(region)? };
        } else if has_space && claimed == 0 {
            let plist = self.partial_list_mut(cls);
            if !plist.contains(&slab_base) {
                plist.push(slab_base);
            }
        }
        Ok(())
    }

    /// Sweeps one occupied `BiBOP` slab slot (`White` -> recycle & custom finalize; survivor -> `White`).
    ///
    /// # Arguments
    /// * `slab_ptr` - Enclosing `*mut SlabHeader`.
    /// * `slot_idx` - Occupied slot index (`0..capacity_slots`).
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if resetting a surviving block header fails.
    ///
    /// # Safety
    /// `slab_ptr` must be valid and `slot_idx` must be an occupied (`!= Free`) slot.
    unsafe fn sweep_single_slab_slot(
        &mut self,
        slab_ptr: *mut SlabHeader,
        slot_idx: u16,
    ) -> OlangResult<()> {
        // SAFETY: `slab_ptr` is valid under `&mut MajorHeap`.
        let state = unsafe { (*slab_ptr).bitmap.get(slot_idx) };
        if state == SlabSlotState::White {
            // SAFETY: Recycling dead `White` slot into intrusive slab freelist.
            let (addr, exact_words) = unsafe { (*slab_ptr).recycle_swept_slot(slot_idx) };
            self.stats.live_blocks = self.stats.live_blocks.saturating_sub(1);
            self.stats.live_words = self.stats.live_words.saturating_sub(exact_words);
            self.stats.last_swept_blocks = self.stats.last_swept_blocks.saturating_add(1);
            if let Some(fin_fn) = self.custom_finalizers.remove(&addr) {
                let c_val = addr.cast_signed();
                // SAFETY: `c_val` is the valid `Custom_tag` block `value` right before reclamation.
                unsafe { fin_fn(c_val) };
            }
        } else {
            // SAFETY: Resetting surviving (`Black` / `Gray`) slot to `White` (`GcColor::Zero`) for next cycle.
            unsafe {
                (*slab_ptr).bitmap.set(slot_idx, SlabSlotState::White);
                let f0_ptr = (*slab_ptr).slot_header_ptr(slot_idx).add(1);
                let blk = RuntimeValue::from_block_ptr(f0_ptr)?;
                let hdr = blk.read_header()?;
                blk.write_raw_header(hdr.with_color_raw(GcColor::Zero))?;
            }
        }
        Ok(())
    }

    /// Sweeps one oversized (`> 128`-word) block `(addr, entry)` from [`LargeBlockList`].
    ///
    /// # Arguments
    /// * `addr` - Oversized block `field0` address.
    /// * `entry` - Snapshot [`LargeBlockEntry`] metadata at the end of marking.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `OsMemoryPort::release_arena` fails.
    ///
    /// # Safety
    /// Caller must be at an STW safepoint with no live references to `White` blocks.
    unsafe fn sweep_single_large_block(
        &mut self,
        addr: u64,
        entry: LargeBlockEntry,
    ) -> OlangResult<()> {
        if entry.color == MarkColor::White {
            self.large_blocks.entries.remove(&addr);
            self.stats.live_blocks = self.stats.live_blocks.saturating_sub(1);
            self.stats.live_words = self.stats.live_words.saturating_sub(entry.wosize_words);
            self.stats.last_swept_blocks = self.stats.last_swept_blocks.saturating_add(1);
            if let Some(fin_fn) = entry.custom_finalize {
                let c_val = addr.cast_signed();
                // SAFETY: Invoking C finalizer prior to `release_arena`.
                unsafe { fin_fn(c_val) };
            }
            // SAFETY: `addr` was unmarked and removed from `self.large_blocks`.
            unsafe { self.memory.release_arena(entry.region)? };
        } else {
            self.large_blocks.entries.entry(addr).and_modify(|e| {
                e.color = MarkColor::White;
            });
            let blk = RuntimeValue::from_raw(addr);
            // SAFETY: `blk` is a surviving live large block.
            let hdr = unsafe { blk.read_header()? };
            // SAFETY: Reset surviving header color to `GcColor::Zero`.
            unsafe { blk.write_raw_header(hdr.with_color_raw(GcColor::Zero))? };
        }
        Ok(())
    }

    /// Sweeps up to `max_blocks` occupied slab slots (via word-parallel `u64::trailing_zeros`)
    /// and [`LargeBlockList`] entries, unmapping completely empty slabs automatically.
    ///
    /// # Arguments
    /// * `max_blocks` - Maximum blocks to inspect (`usize::MAX` to finish sweeping).
    ///
    /// # Returns
    /// Number of occupied blocks inspected during this sweep step.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if releasing an empty slab or large-block arena fails.
    ///
    /// # Safety
    /// Swept `White` blocks must have no remaining live mutator references.
    unsafe fn advance_sweeping(&mut self, max_blocks: usize) -> OlangResult<usize> {
        let mut inspected = 0_usize;
        while inspected < max_blocks {
            if let Some(&slab_base) = self.sweep_slabs.get(self.sweep_slab_idx) {
                let slab_ptr = core::ptr::with_exposed_provenance_mut::<SlabHeader>(slab_base);
                while self.sweep_word_occ == 0 && self.sweep_word_idx < SLAB_BITMAP_WORDS {
                    let w_idx = self.sweep_word_idx;
                    self.sweep_word_idx = self.sweep_word_idx.saturating_add(1);
                    // SAFETY: `slab_base` is live throughout its sweep step.
                    let occ = unsafe { (*slab_ptr).bitmap.occupied_even_bits(w_idx) };
                    if occ != 0 {
                        self.sweep_word_occ = occ;
                    }
                }
                if self.sweep_word_occ == 0 {
                    // SAFETY: All 64 bitmap words of `slab_base` have been swept.
                    unsafe { self.finalize_swept_slab(slab_base)? };
                    self.sweep_slab_idx = self.sweep_slab_idx.saturating_add(1);
                    self.sweep_word_idx = 0;
                    continue;
                }
                let bit_pos = self.sweep_word_occ.trailing_zeros();
                self.sweep_word_occ &= self.sweep_word_occ.wrapping_sub(1);
                let word_base =
                    u16::try_from(self.sweep_word_idx.saturating_sub(1).saturating_mul(32))
                        .unwrap_or(0);
                let slot_idx = word_base.saturating_add(u16::try_from(bit_pos >> 1).unwrap_or(0));
                inspected = inspected.saturating_add(1);
                // SAFETY: `slot_idx` is an occupied slot in `slab_ptr`.
                unsafe { self.sweep_single_slab_slot(slab_ptr, slot_idx)? };
                continue;
            }

            let Some((large_addr, large_entry)) = self.sweep_large_entries.pop_front() else {
                break;
            };
            inspected = inspected.saturating_add(1);
            // SAFETY: Sweeping oversized block at STW safepoint.
            unsafe { self.sweep_single_large_block(large_addr, large_entry)? };
        }

        if self.sweep_slab_idx >= self.sweep_slabs.len() && self.sweep_large_entries.is_empty() {
            self.sweep_slabs.clear();
            if let (Some(&lo), Some(&hi)) = (self.slab_bases.first(), self.slab_bases.last()) {
                self.min_slab_addr = lo;
                self.max_slab_end = hi.saturating_add(SLAB_SIZE_BYTES);
            } else {
                self.min_slab_addr = usize::MAX;
                self.max_slab_end = 0;
            }
            self.phase = MajorGcPhase::Idle;
            self.live_words_after_last_major = self.stats.live_words;
            self.stats.major_collections = self.stats.major_collections.saturating_add(1);
        }
        Ok(inspected)
    }

    /// Starts a new major marking cycle by shading all `root_slots`.
    ///
    /// # Arguments
    /// * `root_slots` - Mutable pointers to root `RuntimeValue` words across domains/stacks/globals.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on malformed root headers.
    ///
    /// # Safety
    /// Every pointer in `root_slots` must be dereferenceable and hold a valid [`RuntimeValue`].
    unsafe fn start_marking_cycle(&mut self, root_slots: &[*mut u64]) -> OlangResult<()> {
        self.phase = MajorGcPhase::Marking;
        for ephem in self.ephemerons.values_mut() {
            ephem.data_contributed_in_cycle = false;
        }
        for &slot_ptr in root_slots {
            // SAFETY: Caller guarantees every `slot_ptr` is dereferenceable.
            unsafe { self.trace_and_shortcut_slot(slot_ptr)? };
        }
        // Also shade any `ForcedExn` cached exceptions in `Lazy` blocks whose owner block is reachable
        // via regular field scanning (since `ForcedExn` was already written into field 0, regular scanning
        // covers it automatically!).
        Ok(())
    }

    /// Executes an incremental major GC pacing slice (`Standard`, **OCaml 5.5** `SweepOnly`, or **OCaml 5.5** `Idle`).
    ///
    /// # Arguments
    /// * `mode` - [`MajorSliceMode`] controlling whether new cycles or mark work may run.
    /// * `root_slots` - Root `RuntimeValue` word pointers (used if `Standard` initiates a new cycle).
    ///
    /// # Returns
    /// Total work units (marked + swept blocks) performed during this slice.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on heap or arena release errors.
    ///
    /// # Safety
    /// All mutator domains must be at an STW safepoint and `root_slots` must hold valid [`RuntimeValue`] pointers.
    pub unsafe fn major_slice(
        &mut self,
        mode: MajorSliceMode,
        root_slots: &[*mut u64],
    ) -> OlangResult<usize> {
        match mode {
            MajorSliceMode::SweepOnly { work_budget } => {
                if self.phase != MajorGcPhase::Sweeping || work_budget == 0 {
                    return Ok(0);
                }
                // SAFETY: Caller is at STW safepoint and `phase == Sweeping`.
                unsafe { self.advance_sweeping(work_budget) }
            }
            MajorSliceMode::Idle { work_budget } => {
                if self.phase == MajorGcPhase::Idle || work_budget == 0 {
                    return Ok(0);
                }
                let mut done = 0_usize;
                if self.phase == MajorGcPhase::Marking {
                    // SAFETY: Caller is at STW safepoint.
                    let marked = unsafe { self.advance_marking(work_budget)? };
                    done = done.saturating_add(marked);
                    if self.gray_stack.is_empty() {
                        // SAFETY: Marking worklist drained; finalize into sweeping.
                        unsafe { self.finish_marking_into_sweeping()? };
                    }
                }
                if self.phase == MajorGcPhase::Sweeping && done < work_budget {
                    let rem = work_budget.saturating_sub(done);
                    // SAFETY: Caller is at STW safepoint.
                    let swept = unsafe { self.advance_sweeping(rem)? };
                    done = done.saturating_add(swept);
                }
                Ok(done)
            }
            MajorSliceMode::Standard { work_budget } => {
                if work_budget == 0 {
                    return Ok(0);
                }
                if self.phase == MajorGcPhase::Idle {
                    // SAFETY: Caller guarantees `root_slots` are valid.
                    unsafe { self.start_marking_cycle(root_slots)? };
                }
                let mut done = 0_usize;
                if self.phase == MajorGcPhase::Marking {
                    // SAFETY: Caller is at STW safepoint.
                    let marked = unsafe { self.advance_marking(work_budget)? };
                    done = done.saturating_add(marked);
                    if self.gray_stack.is_empty() {
                        // SAFETY: Gray stack drained; transition to sweeping.
                        unsafe { self.finish_marking_into_sweeping()? };
                    }
                }
                if self.phase == MajorGcPhase::Sweeping && done < work_budget {
                    let rem = work_budget.saturating_sub(done);
                    // SAFETY: Caller is at STW safepoint.
                    let swept = unsafe { self.advance_sweeping(rem)? };
                    done = done.saturating_add(swept);
                }
                Ok(done)
            }
        }
    }

    /// Runs a complete synchronous major collection (`Gc.full_major`), finishing any in-progress
    /// cycle first and then executing a fresh full mark-and-sweep cycle from `root_slots`.
    ///
    /// # Arguments
    /// * `root_slots` - All live root `*mut u64` slots across active domains, fibers, globals, and FFI frames.
    ///
    /// # Returns
    /// Updated [`MajorGcStats`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on heap invariant or arena release failure.
    ///
    /// # Safety
    /// Caller must ensure all mutators are paused at an STW safepoint and `root_slots` are valid.
    pub unsafe fn collect_full_major(
        &mut self,
        root_slots: &[*mut u64],
    ) -> OlangResult<MajorGcStats> {
        // Drain any already-active incremental cycle so newly dead objects since cycle start are collected!
        if self.phase == MajorGcPhase::Marking {
            // Re-shade current `root_slots` before finishing the active cycle so live roots are safe.
            for &slot_ptr in root_slots {
                // SAFETY: Caller guarantees `root_slots` are valid.
                unsafe { self.trace_and_shortcut_slot(slot_ptr)? };
            }
            // SAFETY: Caller is at STW safepoint.
            let _ = unsafe { self.advance_marking(usize::MAX)? };
            // SAFETY: Gray stack is empty.
            unsafe { self.finish_marking_into_sweeping()? };
        }
        if self.phase == MajorGcPhase::Sweeping {
            // SAFETY: Caller is at STW safepoint.
            let _ = unsafe { self.advance_sweeping(usize::MAX)? };
        }

        // Execute a fresh complete mark + ephemeron fixed-point + finaliser + sweep cycle!
        // SAFETY: Caller guarantees `root_slots` are valid.
        unsafe {
            self.start_marking_cycle(root_slots)?;
            let _ = self.advance_marking(usize::MAX)?;
            self.finish_marking_into_sweeping()?;
            let _ = self.advance_sweeping(usize::MAX)?;
        }
        self.dirty_direct_shr_blocks.clear();
        Ok(self.stats)
    }

    /// Runs a complete synchronous major collection walking native/fiber `stack_ranges` via
    /// [`FrametableRegistry`] return PCs alongside `CAMLparam*` [`CamlRootsBlock`] frames (`local_roots`).
    ///
    /// # Arguments
    /// * `frametables` - [`FrametableRegistry`] indexing `.llvm_stackmaps` return PCs.
    /// * `stack_ranges` - `(low_sp, stack_top)` native and active/suspended fiber stack intervals.
    /// * `arch` - Target [`StackMapArch`].
    /// * `local_roots` - Head of the domain's `<caml/memory.h>` `CAMLparam*` [`CamlRootsBlock`] chain.
    /// * `extra_roots` - Additional explicit `*mut u64` roots (globals, DLS, fiber handler closures).
    ///
    /// # Returns
    /// Updated [`MajorGcStats`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on corrupted `CamlRootsBlock` frames or heap invariant failure.
    ///
    /// # Safety
    /// Caller must ensure all mutators are paused at an STW safepoint and `stack_ranges`, `local_roots`,
    /// and `extra_roots` reference valid live stack/heap memory.
    pub unsafe fn collect_full_major_with_stackmaps(
        &mut self,
        frametables: &FrametableRegistry,
        stack_ranges: &[(usize, usize)],
        arch: StackMapArch,
        local_roots: *mut CamlRootsBlock,
        extra_roots: &[*mut u64],
    ) -> OlangResult<MajorGcStats> {
        let mut combined_roots = Vec::with_capacity(extra_roots.len().saturating_add(32));
        combined_roots.extend_from_slice(extra_roots);
        // SAFETY: Caller guarantees `local_roots` is null or a valid `CamlRootsBlock` chain.
        unsafe { collect_c_local_roots(local_roots, &mut combined_roots)? };
        let mut unused_derived = Vec::new();
        // SAFETY: Caller guarantees `stack_ranges` belong to pinned native/fiber stacks.
        unsafe {
            frametables.walk_native_stack_ranges(
                stack_ranges,
                arch,
                &mut combined_roots,
                &mut unused_derived,
            );
        }
        // SAFETY: `combined_roots` contains only validated `*mut u64` slots.
        unsafe { self.collect_full_major(&combined_roots) }
    }
}

impl<M: OsMemoryPort> Drop for MajorHeap<M> {
    fn drop(&mut self) {
        let large_regions: Vec<ArenaRegion> = self
            .large_blocks
            .entries
            .values()
            .map(|e| e.region)
            .collect();
        self.large_blocks.entries.clear();
        for region in large_regions {
            // SAFETY: `MajorHeap` is dropping with exclusive `&mut self`.
            let _ = unsafe { self.memory.release_arena(region) };
        }
        for plist in &mut self.partial_slabs {
            plist.clear();
        }
        let slab_bases: Vec<usize> = self.slab_bases.iter().copied().collect();
        self.slab_bases.clear();
        for base in slab_bases {
            let sptr = core::ptr::with_exposed_provenance_mut::<SlabHeader>(base);
            // SAFETY: All `32 KiB` BiBOP slabs belong exclusively to `MajorHeap` which is dropping.
            let region = unsafe { (*sptr).backing_region };
            let _ = unsafe { self.memory.release_arena(region) };
        }
    }
}
