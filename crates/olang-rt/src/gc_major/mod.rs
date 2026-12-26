// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Concurrent mutator-paced `BiBOP` major GC and evacuating `Gc.compact` collector.
//!
//! Provides Yuasa SATB deletion barriers, inline lock-free `Lazy`, and inline `Weak`/`Ephemeron`
//! $O(E)$ watched-blocker fixed-point convergence.

pub use crate::gc_slab::{
    DomainMajorSlabCache, EMPTY_SLAB_FREELIST, LargeBlockEntry, LargeBlockList, MAX_POOL_WOSIZE,
    NUM_POOL_SIZE_CLASSES, PoolSizeClass, SLAB_ALIGN_MASK, SLAB_BITMAP_WORDS, SLAB_HEADER_WORDS,
    SLAB_SIZE_BYTES, SlabHeader, SlabMarkBitmap, SlabSlotState,
};
use crate::ports::OsMemoryPort;
use crate::value::RuntimeValue;
use core::marker::PhantomData;
use olang_error::OlangResult;
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, Wosize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Multicore atomic `Lazy` header claiming, caching, poisoning, and cycle orchestration.
mod lazy_headers;
/// `DomainMarkStack`, Yuasa SATB write barrier queues, tri-color marking, and ephemeron fixpoint.
mod mark_and_ephemerons;
/// `DomainSweepCursor`, concurrent bitmap sweeping, and `BiBOP` evacuating compaction.
mod sweep_and_compact;
pub use lazy_headers::{
    atomic_set_block_tag_preserving_color, build_lazy_cached_exn_words, claim_lazy_inline_atomic,
    decode_forcing_domain_raw, encode_forcing_domain_raw, poison_lazy_inline_undefined,
};
pub use mark_and_ephemerons::DomainMarkStack;
pub use sweep_and_compact::DomainSweepCursor;

/// High 32-bit prefix encoding an active forcing [`DomainId`](crate::domain::DomainId) inside `Forcing_tag (244)` `field[0]`.
const LAZY_FORCING_DOMAIN_PREFIX: u64 = 0x2A5F_4C5A_0000_0000;

/// Tagged immediate sentinel stored in `Forcing_tag (244)` `field[0]` after an uncached `Lazy.force_val` exception.
const LAZY_POISONED_UNDEFINED_RAW: u64 = (0x2A5F_4C5B_FFFF_FFFF_u64 << 1) | 1_u64;

/// Tagged immediate sentinel stored at `field[0]` of a 2-word cached-exception wrapper inside `Forcing_tag (244)`.
const LAZY_CACHED_EXN_SENTINEL_RAW: u64 = (0x2A5F_4C5C_EEEE_EEEE_u64 << 1) | 1_u64;

/// Tagged immediate magic word stored at `field[0]` of every inline `Weak` `Abstract_tag` block.
const WEAK_INLINE_MAGIC_RAW: u64 = (0x2A5F_5745_414B_0001_u64 << 1) | 1_u64;

/// Tagged immediate magic word stored at `field[0]` of every inline `Ephemeron` `Abstract_tag` block.
const EPHEM_INLINE_MAGIC_RAW: u64 = (0x2A5F_4550_484D_0002_u64 << 1) | 1_u64;

/// Number of words in each `32 KiB` `BiBOP` slab (`4,096` words).
const WORDS_PER_SLAB: usize = SLAB_SIZE_BYTES / 8;

/// Snapshot-at-the-beginning (Yuasa deletion + promotion) major GC write-barrier mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SatbBarrierMode {
    /// No concurrent major marking cycle is active; newly allocated blocks are born `White`.
    Inactive,
    /// Concurrent major marking is active; overwritten references are shaded and new blocks are born `Black`.
    ActiveSnapshotAtTheBeginning,
}

/// Sealed trait implemented exclusively by compile-time [`MajorGcCycle`] phantom phase markers.
pub trait MajorCycleState: private_cycle_seal::Sealed {}

/// Private sealing module for [`MajorCycleState`].
mod private_cycle_seal {
    /// Internal marker trait sealing [`super::MajorCycleState`].
    pub trait Sealed {}
}

/// Phantom typestate marker for an idle major collector between cycles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Idle;
/// Phantom typestate marker for the brief initial root-snapshot STW barrier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootSnapshotStw;
/// Phantom typestate marker for concurrent mutator-interleaved marking under Yuasa SATB barriers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConcurrentMarkSatb;
/// Phantom typestate marker for the brief mark-termination & $O(E)$ ephemeron fixpoint STW barrier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EphemeronRemarkStw;
/// Phantom typestate marker for concurrent per-domain `BiBOP` bitmap sweeping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConcurrentSweep;
/// Phantom typestate marker for STW evacuating `BiBOP` slab compaction (`Gc.compact`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvacuatingCompaction;

impl private_cycle_seal::Sealed for Idle {}
impl MajorCycleState for Idle {}
impl private_cycle_seal::Sealed for RootSnapshotStw {}
impl MajorCycleState for RootSnapshotStw {}
impl private_cycle_seal::Sealed for ConcurrentMarkSatb {}
impl MajorCycleState for ConcurrentMarkSatb {}
impl private_cycle_seal::Sealed for EphemeronRemarkStw {}
impl MajorCycleState for EphemeronRemarkStw {}
impl private_cycle_seal::Sealed for ConcurrentSweep {}
impl MajorCycleState for ConcurrentSweep {}
impl private_cycle_seal::Sealed for EvacuatingCompaction {}
impl MajorCycleState for EvacuatingCompaction {}

/// Compile-time phantom-typestate token enforcing valid major-GC and compaction phase transitions.
///
/// Follows `MajorGcCycle<Idle>` -> `MajorGcCycle<RootSnapshotStw>` -> `MajorGcCycle<ConcurrentMarkSatb>`
/// -> `MajorGcCycle<EphemeronRemarkStw>` -> `MajorGcCycle<ConcurrentSweep>` -> `MajorGcCycle<Idle>`
/// (and `MajorGcCycle<Idle>` -> `MajorGcCycle<EvacuatingCompaction>` -> `MajorGcCycle<Idle>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MajorGcCycle<S: MajorCycleState> {
    /// Monotonic major-GC cycle epoch (`>= 1`).
    epoch: u64,
    /// Root slots snapshotted during Mark-Init STW.
    snapshotted_roots: usize,
    /// Gray blocks blackened across concurrent marking slices.
    marked_blocks: usize,
    /// First-pass finalizer targets resurrected during mark termination.
    resurrected_blocks: usize,
    /// Occupied slots/arenas inspected during sweeping or evacuated during compaction.
    reclaimed_or_moved_blocks: usize,
    /// Compile-time lifecycle state witness.
    _state: PhantomData<S>,
}

impl MajorGcCycle<Idle> {
    /// Constructs a [`MajorGcCycle<Idle>`] token anchored at `epoch`.
    ///
    /// # Arguments
    /// * `epoch` - Monotonic major collection cycle epoch.
    ///
    /// # Returns
    /// Fresh [`MajorGcCycle<Idle>`].
    #[must_use]
    pub const fn new(epoch: u64) -> Self {
        Self {
            epoch,
            snapshotted_roots: 0,
            marked_blocks: 0,
            resurrected_blocks: 0,
            reclaimed_or_moved_blocks: 0,
            _state: PhantomData,
        }
    }

    /// Transitions from `Idle` into the brief `RootSnapshotStw` Mark-Init handshake.
    ///
    /// # Arguments
    /// * `snapshotted_roots` - Number of domain/global root slots captured at Mark-Init STW.
    ///
    /// # Returns
    /// [`MajorGcCycle<RootSnapshotStw>`] witness.
    #[must_use]
    pub const fn begin_root_snapshot_stw(
        self,
        snapshotted_roots: usize,
    ) -> MajorGcCycle<RootSnapshotStw> {
        MajorGcCycle {
            epoch: self.epoch.saturating_add(1),
            snapshotted_roots,
            marked_blocks: 0,
            resurrected_blocks: 0,
            reclaimed_or_moved_blocks: 0,
            _state: PhantomData,
        }
    }

    /// Transitions from `Idle` into an evacuating `BiBOP` pool compaction pass (`Gc.compact`).
    ///
    /// # Returns
    /// [`MajorGcCycle<EvacuatingCompaction>`] witness.
    #[must_use]
    pub const fn enter_evacuating_compaction(self) -> MajorGcCycle<EvacuatingCompaction> {
        MajorGcCycle {
            epoch: self.epoch,
            snapshotted_roots: self.snapshotted_roots,
            marked_blocks: self.marked_blocks,
            resurrected_blocks: self.resurrected_blocks,
            reclaimed_or_moved_blocks: 0,
            _state: PhantomData,
        }
    }
}

impl MajorGcCycle<RootSnapshotStw> {
    /// Releases the Mark-Init STW barrier and enters concurrent mutator-interleaved Yuasa SATB marking.
    ///
    /// # Returns
    /// [`MajorGcCycle<ConcurrentMarkSatb>`] witness.
    #[must_use]
    pub const fn enter_concurrent_mark_satb(self) -> MajorGcCycle<ConcurrentMarkSatb> {
        MajorGcCycle {
            epoch: self.epoch,
            snapshotted_roots: self.snapshotted_roots,
            marked_blocks: 0,
            resurrected_blocks: 0,
            reclaimed_or_moved_blocks: 0,
            _state: PhantomData,
        }
    }
}

impl MajorGcCycle<ConcurrentMarkSatb> {
    /// Enters the brief Mark-Termination & $O(E)$ ephemeron fixpoint STW barrier once mark stacks drain.
    ///
    /// # Arguments
    /// * `marked_blocks` - Total gray blocks blackened during concurrent marking.
    ///
    /// # Returns
    /// [`MajorGcCycle<EphemeronRemarkStw>`] witness.
    #[must_use]
    pub const fn enter_ephemeron_remark_stw(
        self,
        marked_blocks: usize,
    ) -> MajorGcCycle<EphemeronRemarkStw> {
        MajorGcCycle {
            epoch: self.epoch,
            snapshotted_roots: self.snapshotted_roots,
            marked_blocks,
            resurrected_blocks: 0,
            reclaimed_or_moved_blocks: 0,
            _state: PhantomData,
        }
    }
}

impl MajorGcCycle<EphemeronRemarkStw> {
    /// Releases Mark-Termination STW and enters concurrent per-domain `BiBOP` bitmap sweeping.
    ///
    /// # Arguments
    /// * `resurrected_blocks` - Number of `Gc.finalise` targets resurrected before sweeping.
    ///
    /// # Returns
    /// [`MajorGcCycle<ConcurrentSweep>`] witness.
    #[must_use]
    pub const fn enter_concurrent_sweep(
        self,
        resurrected_blocks: usize,
    ) -> MajorGcCycle<ConcurrentSweep> {
        MajorGcCycle {
            epoch: self.epoch,
            snapshotted_roots: self.snapshotted_roots,
            marked_blocks: self.marked_blocks,
            resurrected_blocks,
            reclaimed_or_moved_blocks: 0,
            _state: PhantomData,
        }
    }
}

impl MajorGcCycle<ConcurrentSweep> {
    /// Completes concurrent sweeping and returns to [`MajorGcCycle<Idle>`].
    ///
    /// # Arguments
    /// * `swept_blocks` - Total dead blocks reclaimed across `BiBOP` slabs and large blocks.
    ///
    /// # Returns
    /// Completed [`MajorGcCycle<Idle>`].
    #[must_use]
    pub const fn finish_into_idle(self, swept_blocks: usize) -> MajorGcCycle<Idle> {
        MajorGcCycle {
            epoch: self.epoch,
            snapshotted_roots: self.snapshotted_roots,
            marked_blocks: self.marked_blocks,
            resurrected_blocks: self.resurrected_blocks,
            reclaimed_or_moved_blocks: swept_blocks,
            _state: PhantomData,
        }
    }
}

impl MajorGcCycle<EvacuatingCompaction> {
    /// Finishes evacuating `BiBOP` slab compaction and returns to [`MajorGcCycle<Idle>`].
    ///
    /// # Arguments
    /// * `evacuated_blocks` - Total live blocks evacuated out of sparse slabs.
    ///
    /// # Returns
    /// Completed [`MajorGcCycle<Idle>`].
    #[must_use]
    pub const fn finish_compaction_into_idle(self, evacuated_blocks: usize) -> MajorGcCycle<Idle> {
        MajorGcCycle {
            epoch: self.epoch,
            snapshotted_roots: self.snapshotted_roots,
            marked_blocks: self.marked_blocks,
            resurrected_blocks: self.resurrected_blocks,
            reclaimed_or_moved_blocks: evacuated_blocks,
            _state: PhantomData,
        }
    }
}

impl<S: MajorCycleState> MajorGcCycle<S> {
    /// Returns the monotonic major-GC cycle epoch recorded in this token.
    ///
    /// # Returns
    /// Cycle epoch counter.
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Returns the `(snapshotted_roots, marked_blocks, resurrected_blocks, reclaimed_or_moved_blocks)` metrics tuple.
    ///
    /// # Returns
    /// Four-element lifecycle metrics summary.
    #[must_use]
    pub const fn metrics(&self) -> (usize, usize, usize, usize) {
        (
            self.snapshotted_roots,
            self.marked_blocks,
            self.resurrected_blocks,
            self.reclaimed_or_moved_blocks,
        )
    }
}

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

/// Strongly typed handle to an inline `Weak` array block (`Abstract_tag = 251`) in [`MajorHeap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WeakArrayId(pub u64);

/// Strongly typed handle to an inline `Ephemeron` (`K1` / `K2` / `Kn`, `Abstract_tag = 251`) block in [`MajorHeap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EphemeronId(pub u64);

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

/// Forcing mode distinguishing `Lazy.force` (caches exceptions) from `Lazy.force_val` (leaves `Undefined` on exception).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LazyForceMode {
    /// Re-raises the same cached exception on subsequent `Lazy.force` calls.
    CacheExceptions,
    /// Leaves the lazy block in the `Lazy.Undefined` state if the thunk raises (`Lazy.force_val`).
    UncachedExceptions,
}

/// Result of forcing an inline `Lazy.t` block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LazyEvalOutcome {
    /// Thunk evaluated (or was already forced) to a value.
    Value(RuntimeValue),
    /// Thunk raised an exception on this call (or re-raised a cached exception).
    RaisedExn(RuntimeValue),
    /// Re-entrant single-domain cycle or poisoned `force_val` detected (`CamlinternalLazy.Undefined`).
    UndefinedFault,
    /// Unsynchronized concurrent multi-domain contention detected (`CamlinternalLazy.RacyLazy`).
    RacyLazyFault,
}

/// Summary metrics tracked by [`MajorHeap`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MajorGcStats {
    /// Total words allocated directly or promoted into the major heap.
    pub major_allocated_words: u64,
    /// Number of completed major GC cycles.
    pub major_collections: u64,
    /// Number of explicit forced major collections (`Gc.major` / `Gc.full_major` / `Gc.compact`).
    pub forced_major_collections: u64,
    /// Number of completed evacuating pool compactions (`Gc.compact`).
    pub compactions: u64,
    /// High-water mark of total mapped major-heap words (`top_heap_words`).
    pub top_heap_words: usize,
    /// Number of currently live major blocks.
    pub live_blocks: usize,
    /// Number of currently live payload words across major blocks.
    pub live_words: usize,
    /// Number of blocks reclaimed during the most recent sweep operation.
    pub last_swept_blocks: usize,
}

/// Exact heap geometry snapshot computed for OCaml 5.5 `Gc.stat` and cached for lock-free `Gc.quick_stat`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GcHeapStatSnapshot {
    /// Total mapped words across all `32 KiB` `BiBOP` slabs and `LargeBlockList` arenas (`heap_words`).
    pub heap_words: usize,
    /// Number of mapped `32 KiB` slabs plus oversized arenas (`heap_chunks`).
    pub heap_chunks: usize,
    /// Total live payload words across major blocks (`live_words`).
    pub live_words: usize,
    /// Total live major blocks (`live_blocks`).
    pub live_blocks: usize,
    /// Total free payload words across available `BiBOP` slab slots (`free_words`).
    pub free_words: usize,
    /// Total free `BiBOP` slab slots (`free_blocks`).
    pub free_blocks: usize,
    /// Largest single free slot word capacity currently available without mapping a new slab (`largest_free`).
    pub largest_free: usize,
    /// Unusable tail-padding words across active `32 KiB` slabs (`fragments`).
    pub fragments: usize,
    /// Completed evacuating compaction count (`compactions`).
    pub compactions: u64,
    /// Historical maximum of `heap_words` (`top_heap_words`).
    pub top_heap_words: usize,
    /// Completed major GC cycle count (`major_collections`).
    pub major_collections: u64,
    /// Explicit forced major GC count (`forced_major_collections`).
    pub forced_major_collections: u64,
    /// Cumulative major-allocated words (`major_words`).
    pub major_allocated_words: u64,
}

/// Non-moving `BiBOP` slab/bitmap major heap collector with inline `Lazy`/`Weak`/`Ephemeron` and evacuating compaction.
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
    /// Scannable major blocks allocated directly via [`Self::alloc_shr`] since the last minor/major scan.
    dirty_direct_shr_blocks: Vec<u64>,
    /// Optional `Custom_tag` C finalizer hooks keyed by `field0` address (`0` entries for pure OCaml blocks).
    custom_finalizers: BTreeMap<u64, CustomFinalizeFn>,
    /// Current incremental collection phase (`Idle`, `Marking`, `Sweeping`).
    phase: MajorGcPhase,
    /// Monotonic marking epoch counter (`>= 1`) stamping inline ephemeron cycle contributions without reset passes.
    mark_epoch: u64,
    /// Central gray worklist (supplemented by per-domain [`DomainMarkStack`] work-stealing queues).
    gray_stack: Vec<RuntimeValue>,
    /// Default slab sweep cursor used by single-domain / direct [`Self::major_slice`] calls.
    sweep_cursor: DomainSweepCursor,
    /// Snapshot of oversized (`> 128`-word) `(addr, entry)` pairs queued for incremental sweeping.
    sweep_large_entries: VecDeque<(u64, LargeBlockEntry)>,
    /// Flat list of live inline `Weak` `Abstract_tag` owner block addresses (`0` heap maps).
    weak_blocks: Vec<u64>,
    /// Flat list of live inline `Ephemeron` `Abstract_tag` owner block addresses (`0` heap maps).
    ephemeron_blocks: Vec<u64>,
    /// Pending first-pass `Gc.finalise` registrations in FIFO order.
    first_finalisers: VecDeque<RegisteredFinalizer>,
    /// Pending last-pass `Gc.finalise_last` registrations in FIFO order.
    last_finalisers: VecDeque<RegisteredFinalizer>,
    /// Ordered queue of ready-to-run finalizers populated across GC cycles.
    runnable_finalisers: VecDeque<RunnableFinalizer>,
    /// Live payload word baseline recorded at the end of the previous completed major GC cycle.
    live_words_after_last_major: usize,
    /// Nesting depth of active OCaml 5.4 `Gc.ramp_up` phases suspending automatic major pacing.
    ramp_up_depth: u32,
    /// Deferred ramp-up live words discounted from auto-major threshold until `Gc.ramp_down`.
    deferred_ramp_words: usize,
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
            mark_epoch: 1,
            gray_stack: Vec::new(),
            sweep_cursor: DomainSweepCursor::new(),
            sweep_large_entries: VecDeque::new(),
            weak_blocks: Vec::new(),
            ephemeron_blocks: Vec::new(),
            first_finalisers: VecDeque::new(),
            last_finalisers: VecDeque::new(),
            runnable_finalisers: VecDeque::new(),
            live_words_after_last_major: 0,
            ramp_up_depth: 0,
            deferred_ramp_words: 0,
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

    /// Returns the active [`SatbBarrierMode`] derived from [`Self::phase`].
    ///
    /// # Returns
    /// [`SatbBarrierMode::ActiveSnapshotAtTheBeginning`] during `Marking`, else [`SatbBarrierMode::Inactive`].
    #[must_use]
    pub const fn satb_barrier_mode(&self) -> SatbBarrierMode {
        match self.phase {
            MajorGcPhase::Marking => SatbBarrierMode::ActiveSnapshotAtTheBeginning,
            MajorGcPhase::Idle | MajorGcPhase::Sweeping => SatbBarrierMode::Inactive,
        }
    }

    /// Returns a snapshot of [`MajorGcStats`].
    ///
    /// # Returns
    /// Current [`MajorGcStats`].
    #[must_use]
    pub const fn stats(&self) -> MajorGcStats {
        self.stats
    }

    /// Increments `forced_major_collections` when an explicit `Gc.major` / `Gc.full_major` / `Gc.compact` runs.
    pub const fn note_forced_major_collection(&mut self) {
        self.stats.forced_major_collections = self.stats.forced_major_collections.saturating_add(1);
    }

    /// Begins an OCaml 5.4 `Gc.ramp_up` phase suspending automatic major-GC pacing and returning
    /// the current `major_allocated_words` baseline.
    ///
    /// # Returns
    /// Baseline `major_allocated_words` at ramp-up entry.
    pub const fn begin_ramp_up(&mut self) -> u64 {
        self.ramp_up_depth = self.ramp_up_depth.saturating_add(1);
        self.stats.major_allocated_words
    }

    /// Finishes an OCaml 5.4 `Gc.ramp_up` phase started at `start_major_words`, recording the
    /// newly accumulated words as deferred ramp debt and returning that word delta.
    ///
    /// # Arguments
    /// * `start_major_words` - Baseline returned by [`Self::begin_ramp_up`].
    ///
    /// # Returns
    /// Deferred word delta accumulated during the ramp-up callback.
    pub fn end_ramp_up(&mut self, start_major_words: u64) -> usize {
        self.ramp_up_depth = self.ramp_up_depth.saturating_sub(1);
        let delta_u64 = self
            .stats
            .major_allocated_words
            .saturating_sub(start_major_words);
        let delta = usize::try_from(delta_u64).unwrap_or(usize::MAX);
        self.deferred_ramp_words = self.deferred_ramp_words.saturating_add(delta);
        delta
    }

    /// Applies OCaml 5.4 `Gc.ramp_down`, releasing `ramp_words` of deferred ramp-up pacing credit.
    ///
    /// # Arguments
    /// * `ramp_words` - Word count previously returned by `Gc.ramp_up`.
    pub const fn ramp_down(&mut self, ramp_words: usize) {
        self.deferred_ramp_words = self.deferred_ramp_words.saturating_sub(ramp_words);
    }

    /// Returns the number of currently mapped `32 KiB` `BiBOP` slabs in this [`MajorHeap`].
    ///
    /// # Returns
    /// Active `32 KiB` slab count.
    #[must_use]
    pub const fn slab_count(&self) -> usize {
        self.slab_bases.len()
    }

    /// Returns `true` when the central `gray_stack` holds zero unblackened blocks.
    ///
    /// # Returns
    /// `true` if `self.gray_stack` is empty.
    #[must_use]
    pub const fn central_gray_is_empty(&self) -> bool {
        self.gray_stack.is_empty()
    }

    /// Returns `true` when both the central `sweep_cursor` and `sweep_large_entries` have finished sweeping.
    ///
    /// # Returns
    /// `true` if no central slab or oversized-block sweep work remains.
    #[must_use]
    pub const fn central_sweep_is_finished(&self) -> bool {
        self.sweep_cursor.is_finished() && self.sweep_large_entries.is_empty()
    }

    /// Estimates remaining mark + sweep work units in the active major GC cycle (`0` when `Idle`).
    ///
    /// # Arguments
    /// * `extra_domain_gray` - Sum of queued blocks across per-domain [`DomainMarkStack`]s.
    /// * `extra_domain_sweep_slabs` - Sum of remaining slabs across per-domain [`DomainSweepCursor`]s.
    ///
    /// # Returns
    /// Remaining work budget estimate returned by `Gc.major_slice`.
    #[must_use]
    pub fn remaining_work_estimate(
        &self,
        extra_domain_gray: usize,
        extra_domain_sweep_slabs: usize,
    ) -> usize {
        match self.phase {
            MajorGcPhase::Idle => 0,
            MajorGcPhase::Marking => self
                .gray_stack
                .len()
                .saturating_add(extra_domain_gray)
                .saturating_add(self.slab_bases.len().saturating_mul(32))
                .saturating_add(self.large_blocks.entries.len())
                .max(1),
            MajorGcPhase::Sweeping => self
                .sweep_cursor
                .remaining_slabs()
                .saturating_add(extra_domain_sweep_slabs)
                .saturating_mul(32)
                .saturating_add(self.sweep_large_entries.len()),
        }
    }

    /// Scans active `32 KiB` `BiBOP` slabs and `LargeBlockList` to produce exact [`GcHeapStatSnapshot`]
    /// metrics for OCaml 5.5 `Gc.stat` and cached `Gc.quick_stat`.
    ///
    /// # Returns
    /// Exact [`GcHeapStatSnapshot`] across all mapped pools and oversized arenas.
    #[must_use]
    pub fn compute_heap_stat_snapshot(&mut self) -> GcHeapStatSnapshot {
        let mut free_blocks = 0_usize;
        let mut free_words = 0_usize;
        let mut largest_free = 0_usize;
        let mut fragments = 0_usize;

        for &slab_base in &self.slab_bases {
            let slab_ptr = core::ptr::with_exposed_provenance::<SlabHeader>(slab_base);
            // SAFETY: `slab_base` is a registered live `32 KiB` `SlabHeader`.
            let (cap, live, cls) = unsafe {
                (
                    usize::from((*slab_ptr).capacity_slots),
                    usize::from((*slab_ptr).live_slots),
                    (*slab_ptr).size_class(),
                )
            };
            let slot_wo = cls.slot_wosize();
            let stride = cls.stride_words();
            let avail_slots = cap.saturating_sub(live);
            free_blocks = free_blocks.saturating_add(avail_slots);
            free_words = free_words.saturating_add(avail_slots.saturating_mul(slot_wo));
            if avail_slots > 0 {
                largest_free = largest_free.max(slot_wo);
            }
            let usable = WORDS_PER_SLAB.saturating_sub(SLAB_HEADER_WORDS);
            let tail = usable.saturating_sub(cap.saturating_mul(stride));
            fragments = fragments.saturating_add(tail);
        }

        let large_words: usize = self
            .large_blocks
            .entries
            .values()
            .map(|e| e.wosize_words.saturating_add(1))
            .sum();
        let heap_words = self
            .slab_bases
            .len()
            .saturating_mul(WORDS_PER_SLAB)
            .saturating_add(large_words);
        self.stats.top_heap_words = self.stats.top_heap_words.max(heap_words);
        let heap_chunks = self
            .slab_bases
            .len()
            .saturating_add(self.large_blocks.entries.len());

        GcHeapStatSnapshot {
            heap_words,
            heap_chunks,
            live_words: self.stats.live_words,
            live_blocks: self.stats.live_blocks,
            free_words,
            free_blocks,
            largest_free,
            fragments,
            compactions: self.stats.compactions,
            top_heap_words: self.stats.top_heap_words,
            major_collections: self.stats.major_collections,
            forced_major_collections: self.stats.forced_major_collections,
            major_allocated_words: self.stats.major_allocated_words,
        }
    }

    /// Checks whether promoted/major live words exceed the `space_overhead_pct` threshold since the
    /// last completed major collection (respecting active OCaml 5.4 `Gc.ramp_up` suspension and debt).
    ///
    /// # Arguments
    /// * `space_overhead_pct` - Configured `Gc.space_overhead` percentage (e.g. `120`).
    ///
    /// # Returns
    /// `true` when `phase == Idle`, `ramp_up_depth == 0`, and an automatic major GC cycle should run.
    #[must_use]
    pub fn should_trigger_auto_major(&self, space_overhead_pct: usize) -> bool {
        if self.phase != MajorGcPhase::Idle || self.ramp_up_depth > 0 {
            return false;
        }
        let baseline = self
            .live_words_after_last_major
            .saturating_add(self.deferred_ramp_words)
            .max(65_536);
        let growth = baseline
            .saturating_mul(space_overhead_pct)
            .checked_div(100)
            .unwrap_or(262_144)
            .max(131_072);
        self.stats.live_words > baseline.saturating_add(growth)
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

    /// Recomputes `[min_slab_addr, max_slab_end)` from `self.slab_bases`.
    fn refresh_slab_address_bounds(&mut self) {
        if let (Some(&lo), Some(&hi)) = (self.slab_bases.first(), self.slab_bases.last()) {
            self.min_slab_addr = lo;
            self.max_slab_end = hi.saturating_add(SLAB_SIZE_BYTES);
        } else {
            self.min_slab_addr = usize::MAX;
            self.max_slab_end = 0;
        }
    }

    /// Updates `top_heap_words` after mapping a new `32 KiB` slab or large block arena.
    fn update_top_heap_words_fast(&mut self) {
        let large_words: usize = self
            .large_blocks
            .entries
            .values()
            .map(|e| e.wosize_words.saturating_add(1))
            .sum();
        let cur = self
            .slab_bases
            .len()
            .saturating_mul(WORDS_PER_SLAB)
            .saturating_add(large_words);
        self.stats.top_heap_words = self.stats.top_heap_words.max(cur);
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

    /// Resolves raw `addr` to its enclosing `32 KiB` `slab_base` if `addr` resides in a live `BiBOP` slab.
    ///
    /// # Arguments
    /// * `addr` - Candidate 64-bit block address.
    ///
    /// # Returns
    /// `Some(slab_base)` when `addr` addresses a live slab slot.
    #[must_use]
    pub fn enclosing_slab_base(&self, addr: u64) -> Option<usize> {
        let (slab_ptr, _) = self.lookup_slab_slot(addr)?;
        Some(slab_ptr.expose_provenance())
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
    /// Returns [`OlangError::RuntimeFault`](olang_error::OlangError::RuntimeFault) if `OsMemoryPort::allocate_arena` fails.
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
        self.update_top_heap_words_fast();
        Ok(base_addr)
    }

    /// Pops or allocates an unclaimed slab with free space for `class`, setting `claimed_flag = 1`
    /// for exclusive lock-free allocation by a domain's [`DomainMajorSlabCache`], and allocates one
    /// initial slot (`Black` during `Marking`, `White` otherwise) from that claimed slab.
    ///
    /// # Arguments
    /// * `class` - Requested [`PoolSizeClass`].
    /// * `prev_claimed` - Optional exhausted slab previously claimed by the domain.
    ///
    /// # Returns
    /// Pair `(claimed_slab_base, first_slot_header_ptr)`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`](olang_error::OlangError::RuntimeFault) if allocating a fresh `32 KiB` slab fails.
    pub fn claim_and_alloc_slot_for_domain(
        &mut self,
        class: PoolSizeClass,
        prev_claimed: Option<usize>,
    ) -> OlangResult<(usize, *mut u64)> {
        let born_slot = match self.satb_barrier_mode() {
            SatbBarrierMode::Inactive => SlabSlotState::White,
            SatbBarrierMode::ActiveSnapshotAtTheBeginning => SlabSlotState::Black,
        };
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
                let p = (*cptr).alloc_slot_nonfull(born_slot);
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
            (*fresh_ptr).alloc_first_slot_in_fresh(born_slot)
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
                    let plist = self.partial_list_mut(cls);
                    if !plist.contains(&base) {
                        plist.push(base);
                    }
                }
            }
        }
    }

    /// Allocates a major block for Cheney promotion using `cache` (`DomainMajorSlabCache`) across
    /// **all** major GC phases (`Idle`, `Marking`, and `Sweeping`).
    ///
    /// Colors newly allocated blocks `Black` during `Marking`, keeps `claimed_flag == 1` slabs
    /// disjoint from sweep cursors, and falls back to [`Self::alloc_shr`] only for atoms (`0`) and
    /// oversized blocks (`> 128` words).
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
    /// Returns [`OlangError::RuntimeFault`](olang_error::OlangError::RuntimeFault) on arena allocation failure.
    pub fn alloc_shr_with_domain_cache(
        &mut self,
        cache: &mut DomainMajorSlabCache,
        wosize: Wosize,
        tag: BlockTag,
        fill_word: u64,
    ) -> OlangResult<RuntimeValue> {
        let words_usize = usize::try_from(wosize.words()).unwrap_or(usize::MAX);
        let barrier = self.satb_barrier_mode();
        if let Some(class) = PoolSizeClass::from_wosize(words_usize) {
            // SAFETY: Claimed slabs (`claimed_flag == 1`) are never swept concurrently by `DomainSweepCursor`.
            if let Some(fast_val) =
                unsafe { cache.try_alloc_local_with_barrier(wosize, tag, fill_word, barrier)? }
            {
                self.flush_domain_cache_stats(cache);
                return Ok(fast_val);
            }
            self.flush_domain_cache_stats(cache);
            let prev = cache.claimed_slab(class);
            let (slab_base, hdr_ptr) = self.claim_and_alloc_slot_for_domain(class, prev)?;
            let _ = cache.install_claimed_slab(class, slab_base);
            let hdr_color = match barrier {
                SatbBarrierMode::Inactive => GcColor::Zero,
                SatbBarrierMode::ActiveSnapshotAtTheBeginning => GcColor::Two,
            };
            let header = GcHeaderWord::encode(wosize, hdr_color, tag);
            // SAFETY: `hdr_ptr` points to a fresh disjoint slot in `slab_base`.
            let val = unsafe { RuntimeValue::init_block_at(hdr_ptr, header, fill_word)? };
            self.record_domain_local_alloc(wosize.words(), 1);
            return Ok(val);
        }
        self.alloc_shr(wosize, tag, fill_word, None)
    }
}
