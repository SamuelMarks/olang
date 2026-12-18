// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Concurrent mutator-paced `BiBOP` major GC and evacuating `Gc.compact` collector.
//!
//! Provides Yuasa SATB deletion barriers, inline lock-free `Lazy`, and inline `Weak`/`Ephemeron`
//! $O(E)$ watched-blocker fixed-point convergence.

use core::marker::PhantomData;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, Wosize};

use crate::domain::{CamlRootsBlock, DomainId, DomainOutcome};
use crate::frametable::StackMapArch;
use crate::gc_minor::{FrametableRegistry, collect_c_local_roots};
pub use crate::gc_slab::{
    DomainMajorSlabCache, EMPTY_SLAB_FREELIST, LargeBlockEntry, LargeBlockList, MAX_POOL_WOSIZE,
    NUM_POOL_SIZE_CLASSES, PoolSizeClass, SLAB_ALIGN_MASK, SLAB_BITMAP_WORDS, SLAB_HEADER_WORDS,
    SLAB_SIZE_BYTES, SlabHeader, SlabMarkBitmap, SlabSlotState,
};
use crate::ports::{ArenaRegion, OsMemoryPort};
use crate::value::{DecodedHeader, FORCING_TAG_BYTE, RuntimeValue, ephe_none_sentinel_raw};

/// High 32-bit prefix encoding an active forcing [`DomainId`] inside `Forcing_tag (244)` `field[0]`.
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

/// Per-domain gray mark stack and Yuasa SATB buffer supporting LIFO local pops and FIFO peer work stealing.
#[derive(Debug, Default)]
pub struct DomainMarkStack {
    /// Synchronized double-ended worklist (owner pushes/pops back LIFO; thieves steal front FIFO).
    deque: Mutex<VecDeque<RuntimeValue>>,
}

impl DomainMarkStack {
    /// Creates an empty [`DomainMarkStack`].
    ///
    /// # Returns
    /// Fresh [`DomainMarkStack`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            deque: Mutex::new(VecDeque::with_capacity(256)),
        }
    }

    /// Pushes a shaded or SATB-captured [`RuntimeValue`] onto the back of this domain's mark stack.
    ///
    /// # Arguments
    /// * `val` - Block [`RuntimeValue`] awaiting marking/blackening.
    pub fn push_local(&self, val: RuntimeValue) {
        if val.is_block() {
            self.deque
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push_back(val);
        }
    }

    /// Pops the most recently pushed [`RuntimeValue`] (LIFO) for cache-hot local marking.
    ///
    /// # Returns
    /// `Some(RuntimeValue)` if non-empty, `None` when empty.
    #[must_use]
    pub fn pop_local(&self) -> Option<RuntimeValue> {
        self.deque
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop_back()
    }

    /// Steals up to `max_steal` entries (capped at half of `victim`'s queue) from the front (FIFO)
    /// of `victim` into `self`.
    ///
    /// # Arguments
    /// * `victim` - Peer domain's [`DomainMarkStack`].
    /// * `max_steal` - Maximum items to steal in one batch.
    ///
    /// # Returns
    /// Number of entries stolen into `self`.
    pub fn steal_from(&self, victim: &Self, max_steal: usize) -> usize {
        if core::ptr::eq(self, victim) || max_steal == 0 {
            return 0;
        }
        let stolen: Vec<RuntimeValue> = {
            let mut v_guard = victim
                .deque
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let half = v_guard.len().div_ceil(2);
            let count = half.min(max_steal).min(v_guard.len());
            v_guard.drain(..count).collect::<Vec<_>>()
        };
        let n = stolen.len();
        if n > 0 {
            let mut s_guard = self
                .deque
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            s_guard.extend(stolen);
        }
        n
    }

    /// Drains all queued values out of this [`DomainMarkStack`].
    ///
    /// # Returns
    /// Drained [`RuntimeValue`] vector.
    #[must_use]
    pub fn drain_all(&self) -> Vec<RuntimeValue> {
        let mut guard = self
            .deque
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.drain(..).collect()
    }

    /// Returns the number of queued entries currently in this [`DomainMarkStack`].
    ///
    /// # Returns
    /// Queued block count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.deque
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns `true` when zero entries remain in this [`DomainMarkStack`].
    ///
    /// # Returns
    /// `true` if empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Per-domain `BiBOP` slab sweep cursor enabling partitioned concurrent bitmap sweeping across domains.
#[derive(Debug, Default)]
pub struct DomainSweepCursor {
    /// Assigned `32 KiB`-aligned slab base addresses reserved (`claimed_flag == 1`) for this domain's sweep.
    slabs: Vec<usize>,
    /// Current slab index inside `slabs`.
    slab_idx: usize,
    /// Next 64-bit bitmap word index (`0..=SLAB_BITMAP_WORDS`) in `slabs[slab_idx]`.
    word_idx: usize,
    /// Remaining `u64::trailing_zeros` even-bit occupancy mask for the active bitmap word.
    word_occ: u64,
}

impl DomainSweepCursor {
    /// Creates an idle [`DomainSweepCursor`].
    ///
    /// # Returns
    /// Empty [`DomainSweepCursor`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slabs: Vec::new(),
            slab_idx: 0,
            word_idx: 0,
            word_occ: 0,
        }
    }

    /// Installs a newly partitioned batch of `32 KiB` slab base addresses onto this sweep cursor.
    ///
    /// # Arguments
    /// * `assigned_slabs` - Reserved slab base addresses to sweep.
    pub fn assign_slabs(&mut self, assigned_slabs: Vec<usize>) {
        self.slabs = assigned_slabs;
        self.slab_idx = 0;
        self.word_idx = 0;
        self.word_occ = 0;
    }

    /// Returns `true` once all assigned slabs in this cursor have finished bitmap sweeping.
    ///
    /// # Returns
    /// `true` when no sweep work remains in this cursor.
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        self.slab_idx >= self.slabs.len()
    }

    /// Returns the number of untouched + active slabs remaining in this cursor.
    ///
    /// # Returns
    /// Remaining slab count.
    #[must_use]
    pub const fn remaining_slabs(&self) -> usize {
        self.slabs.len().saturating_sub(self.slab_idx)
    }

    /// Steals up to half of `victim`'s not-yet-started trailing slabs (`> victim.slab_idx`) when `self` is finished.
    ///
    /// # Arguments
    /// * `victim` - Peer domain's [`DomainSweepCursor`].
    ///
    /// # Returns
    /// Number of untouched slabs transferred from `victim` to `self`.
    pub fn steal_untouched_from(&mut self, victim: &mut Self) -> usize {
        if !self.is_finished() {
            return 0;
        }
        let untouched_start = victim.slab_idx.saturating_add(1);
        if victim.slabs.len() <= untouched_start {
            return 0;
        }
        let untouched_count = victim.slabs.len().saturating_sub(untouched_start);
        let steal_count = untouched_count.div_ceil(2);
        let split_at = victim.slabs.len().saturating_sub(steal_count);
        let stolen = victim.slabs.split_off(split_at);
        let n = stolen.len();
        self.assign_slabs(stolen);
        n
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

/// Encodes `domain` into a tagged immediate stored in `Forcing_tag (244)` `field[0]` while forcing.
///
/// # Arguments
/// * `domain` - Owning [`DomainId`] forcing the lazy block.
///
/// # Returns
/// Tagged 64-bit immediate word carrying `LAZY_FORCING_DOMAIN_PREFIX`.
#[must_use]
pub fn encode_forcing_domain_raw(domain: DomainId) -> u64 {
    let low = u64::from(u32::try_from(domain.0).unwrap_or(u32::MAX));
    ((LAZY_FORCING_DOMAIN_PREFIX | low) << 1) | 1_u64
}

/// Decodes a tagged immediate produced by [`encode_forcing_domain_raw`] back into its [`DomainId`].
///
/// # Arguments
/// * `raw` - Candidate 64-bit word read from `Forcing_tag (244)` `field[0]`.
///
/// # Returns
/// `Some(DomainId)` iff `raw` carries `LAZY_FORCING_DOMAIN_PREFIX`.
#[must_use]
pub fn decode_forcing_domain_raw(raw: u64) -> Option<DomainId> {
    if (raw & 1) == 0 {
        return None;
    }
    let untagged = raw >> 1;
    if (untagged & 0xFFFF_FFFF_0000_0000) == LAZY_FORCING_DOMAIN_PREFIX {
        let low = usize::try_from(untagged & 0xFFFF_FFFF).unwrap_or(0);
        Some(DomainId(low))
    } else {
        None
    }
}

/// Inspects a `Forcing_tag (244)` `field[0]` word (`f0`) to determine whether it encodes a poisoned
/// `Undefined`, an active forcing [`DomainId`], or a 2-word cached-exception wrapper.
///
/// # Arguments
/// * `domain` - Calling [`DomainId`].
/// * `f0` - Raw 64-bit word loaded from `field[0]` of a `Forcing_tag (244)` block.
///
/// # Returns
/// `Ok(Some(outcome))` when `f0` is an already-published forcing/failed state, or `Ok(None)` during
/// the 1-instruction claim publication window.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on malformed block headers.
///
/// # Safety
/// Caller must ensure `f0`, if a block pointer, points to a live OCaml heap block.
unsafe fn inspect_forcing_payload(
    domain: DomainId,
    f0: u64,
) -> OlangResult<Option<LazyEvalOutcome>> {
    if f0 == LAZY_POISONED_UNDEFINED_RAW {
        return Ok(Some(LazyEvalOutcome::UndefinedFault));
    }
    if let Some(owner) = decode_forcing_domain_raw(f0) {
        return Ok(Some(if owner == domain {
            LazyEvalOutcome::UndefinedFault
        } else {
            LazyEvalOutcome::RacyLazyFault
        }));
    }
    let f0_rv = RuntimeValue::from_raw(f0);
    if f0_rv.is_block() {
        // SAFETY: Caller guarantees `f0_rv` is a live block.
        let whdr = unsafe { f0_rv.read_header()? };
        if whdr.tag == BlockTag::Structured(0)
            && whdr.wosize_words == 2
            // SAFETY: `wosize == 2` verified above.
            && unsafe { f0_rv.read_field(0)? }.raw() == LAZY_CACHED_EXN_SENTINEL_RAW
        {
            // SAFETY: `wosize == 2` verified above; field 1 holds cached exception value.
            let exn = unsafe { f0_rv.read_field(1)? };
            return Ok(Some(LazyEvalOutcome::RaisedExn(exn)));
        }
    }
    Ok(None)
}

/// Atomically claims an unforced inline `Lazy_tag (246)` block on `domain` (`Lazy_tag 246 -> Forcing_tag 244`).
///
/// Operates with **zero global mutex locking**, distinguishing single-domain cycles (`UndefinedFault`)
/// from cross-domain contention (`RacyLazyFault`).
///
/// # Arguments
/// * `domain` - Executing [`DomainId`].
/// * `lazy_val` - Candidate `Lazy.t` [`RuntimeValue`].
///
/// # Returns
/// `Ok(Err(thunk))` when `domain` won the atomic header CAS and must evaluate `thunk`, or
/// `Ok(Ok(outcome))` when an immediate/forwarded/cached/fault outcome is already determined.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `lazy_val` is a zero-sized `Lazy_tag` atom or malformed block.
///
/// # Safety
/// Caller must ensure `lazy_val` points to a live heap block when `is_block()`.
pub unsafe fn claim_lazy_inline_atomic(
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
    let field0_ptr = shortcut.as_block_ptr()?;
    // SAFETY: Every live heap block or static atom has an 8-byte-aligned header at `field0_ptr.sub(1)`.
    let hdr_atomic = unsafe { AtomicU64::from_ptr(field0_ptr.sub(1)) };
    let mut spin_budget = 0_u32;

    loop {
        let raw_hdr = hdr_atomic.load(Ordering::Acquire);
        let hdr = DecodedHeader::from_raw(raw_hdr);
        match hdr.tag {
            BlockTag::Forward => {
                // SAFETY: `shortcut` transitioned to `Forward_tag` concurrently.
                let resolved = unsafe { shortcut.shortcut_forward()? };
                return Ok(Ok(LazyEvalOutcome::Value(resolved)));
            }
            BlockTag::Lazy => {
                if hdr.wosize_words == 0 {
                    return Err(OlangError::RuntimeFault {
                        subsystem: "lazy",
                        reason: String::from("zero-word Lazy_tag atom cannot be forced"),
                    });
                }
                // SAFETY: `hdr.wosize_words >= 1` guarantees `field0_ptr` is valid.
                let field0_atomic = unsafe { AtomicU64::from_ptr(field0_ptr) };
                let thunk_raw = field0_atomic.load(Ordering::Acquire);
                let forcing_hdr = hdr.with_tag_raw(BlockTag::Structured(FORCING_TAG_BYTE));
                if hdr_atomic
                    .compare_exchange(raw_hdr, forcing_hdr, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    field0_atomic.store(encode_forcing_domain_raw(domain), Ordering::Release);
                    return Ok(Err(RuntimeValue::from_raw(thunk_raw)));
                }
            }
            BlockTag::Structured(FORCING_TAG_BYTE) if hdr.wosize_words == 1 => {
                // SAFETY: `wosize == 1` guarantees `field0_ptr` is readable.
                let field0_atomic = unsafe { AtomicU64::from_ptr(field0_ptr) };
                let f0 = field0_atomic.load(Ordering::Acquire);
                // SAFETY: `f0` resides in live `shortcut` field 0.
                if let Some(outcome) = unsafe { inspect_forcing_payload(domain, f0)? } {
                    return Ok(Ok(outcome));
                }
                if spin_budget >= 10_000 {
                    return Ok(Ok(LazyEvalOutcome::Value(shortcut)));
                }
                spin_budget = spin_budget.saturating_add(1);
                core::hint::spin_loop();
            }
            BlockTag::Structured(_)
            | BlockTag::Closure
            | BlockTag::Object
            | BlockTag::Infix
            | BlockTag::AbstractNoScan
            | BlockTag::String
            | BlockTag::Double
            | BlockTag::DoubleArray
            | BlockTag::Custom => return Ok(Ok(LazyEvalOutcome::Value(shortcut))),
        }
    }
}

/// Atomically updates `lazy_blk`'s header tag to `new_tag` while preserving concurrent GC `color` bits.
///
/// # Arguments
/// * `lazy_blk` - Live mutable heap block (`wosize >= 1`).
/// * `new_tag` - Replacement [`BlockTag`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `lazy_blk` is not a valid block pointer.
///
/// # Safety
/// Caller must ensure `lazy_blk` is a live writable heap block (not a static atom).
pub unsafe fn atomic_set_block_tag_preserving_color(
    lazy_blk: RuntimeValue,
    new_tag: BlockTag,
) -> OlangResult<()> {
    let field0_ptr = lazy_blk.as_block_ptr()?;
    // SAFETY: `field0_ptr.sub(1)` addresses `lazy_blk`'s writable 64-bit header word; its low-order
    // tag byte is disjoint from `color` and `wosize` bytes.
    let tag_byte_ptr = unsafe {
        let hdr_u8 = field0_ptr.sub(1).cast::<u8>();
        #[cfg(target_endian = "little")]
        {
            hdr_u8
        }
        #[cfg(target_endian = "big")]
        {
            hdr_u8.add(7)
        }
    };
    // SAFETY: `tag_byte_ptr` points to the 1-byte aligned tag field of the live 8-byte header word.
    unsafe { AtomicU8::from_ptr(tag_byte_ptr).store(new_tag.to_byte(), Ordering::Release) };
    Ok(())
}

/// Poison-completes an inline `Forcing_tag (244)` block into permanent `Undefined` after an uncached
/// `Lazy.force_val` exception, with zero heap allocation and zero mutex locking.
///
/// # Arguments
/// * `lazy_blk` - Claimed `Forcing_tag` block (`wosize == 1`).
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `lazy_blk` is not a valid block.
///
/// # Safety
/// Caller must own the active forcing claim on `lazy_blk`.
pub unsafe fn poison_lazy_inline_undefined(lazy_blk: RuntimeValue) -> OlangResult<()> {
    let field0_ptr = lazy_blk.as_block_ptr()?;
    // SAFETY: `lazy_blk` is a claimed 1-word lazy block.
    let field0_atomic = unsafe { AtomicU64::from_ptr(field0_ptr) };
    field0_atomic.store(LAZY_POISONED_UNDEFINED_RAW, Ordering::Release);
    // SAFETY: Ensuring header tag is `Forcing_tag (244)` while preserving GC color bits.
    unsafe {
        atomic_set_block_tag_preserving_color(lazy_blk, BlockTag::Structured(FORCING_TAG_BYTE))
    }
}

/// Returns the inline `[LAZY_CACHED_EXN_SENTINEL_RAW, exn]` payload words used to cache `exn` inside `Forcing_tag (244)`.
///
/// # Arguments
/// * `exn` - Raised exception [`RuntimeValue`].
///
/// # Returns
/// Two-word payload array `[sentinel, exn.raw()]`.
#[must_use]
pub const fn build_lazy_cached_exn_words(exn: RuntimeValue) -> [u64; 2] {
    [LAZY_CACHED_EXN_SENTINEL_RAW, exn.raw()]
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
    pub fn slab_count(&self) -> usize {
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
    pub fn central_sweep_is_finished(&self) -> bool {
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
    /// Returns [`OlangError::RuntimeFault`] if allocating a fresh `32 KiB` slab fails.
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
    /// Returns [`OlangError::RuntimeFault`] on arena allocation failure.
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
            self.update_top_heap_words_fast();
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

    /// Allocates an unforced inline `Lazy_tag` (`246`) 1-word block wrapping `thunk` with zero side-table entries.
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
        self.alloc_shr(one, BlockTag::Lazy, thunk.raw(), None)
    }

    /// Tests whether `lazy_val` is already evaluated (`CamlinternalLazy.is_val`: neither `Lazy_tag 246` nor `Forcing_tag 244`).
    ///
    /// # Arguments
    /// * `lazy_val` - Immediate, `Forward_tag`, `Forcing_tag`, or `Lazy_tag` [`RuntimeValue`].
    ///
    /// # Returns
    /// `true` if `lazy_val` is already evaluated to a value.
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
        Ok(!matches!(
            hdr.tag,
            BlockTag::Lazy | BlockTag::Structured(FORCING_TAG_BYTE)
        ))
    }

    /// Checks whether `lazy_val` is a live managed 1-word inline `Lazy_tag (246)` or `Forcing_tag (244)` suspension in `self`.
    ///
    /// # Arguments
    /// * `lazy_val` - Target [`RuntimeValue`].
    ///
    /// # Returns
    /// `true` iff `lazy_val` is a live managed block in `self` with `wosize == 1` and `Lazy_tag` / `Forcing_tag`.
    #[must_use]
    pub fn is_registered_lazy(&self, lazy_val: RuntimeValue) -> bool {
        if !self.contains_block(lazy_val) {
            return false;
        }
        // SAFETY: `self.contains_block(lazy_val)` verified `lazy_val` is a live block in `self`.
        unsafe { lazy_val.read_header() }.is_ok_and(|hdr| {
            hdr.wosize_words == 1
                && matches!(
                    hdr.tag,
                    BlockTag::Lazy | BlockTag::Structured(FORCING_TAG_BYTE)
                )
        })
    }

    /// Validates an inline `Lazy` block after promotion (`no-op` registration since state is 100% inline).
    ///
    /// # Arguments
    /// * `lazy_val` - Target [`RuntimeValue`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on malformed `Forward_tag` cycles.
    ///
    /// # Safety
    /// Caller must ensure `lazy_val` is a valid live [`RuntimeValue`].
    pub unsafe fn ensure_lazy_registered(&mut self, lazy_val: RuntimeValue) -> OlangResult<()> {
        if !lazy_val.is_immediate() {
            // SAFETY: Caller guarantees `lazy_val` is a valid live block.
            let _ = unsafe { lazy_val.shortcut_forward()? };
        }
        Ok(())
    }

    /// Claims an unforced `Lazy_tag (246)` block on `domain` via lock-free inline atomic header CAS
    /// (`Lazy_tag 246 -> Forcing_tag 244`).
    ///
    /// # Arguments
    /// * `domain` - Forcing [`DomainId`].
    /// * `lazy_val` - Target [`RuntimeValue`].
    ///
    /// # Returns
    /// `Ok(Err(thunk))` when `domain` newly claimed `lazy_val`, or `Ok(Ok(outcome))` otherwise.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `lazy_val` is a zero-word `Lazy_tag` atom or malformed block.
    ///
    /// # Safety
    /// Caller must ensure `lazy_val` is a live heap block when `is_block()`.
    pub unsafe fn claim_lazy(
        &mut self,
        domain: DomainId,
        lazy_val: RuntimeValue,
    ) -> OlangResult<Result<LazyEvalOutcome, RuntimeValue>> {
        // SAFETY: Delegating directly to lock-free inline header CAS.
        unsafe { claim_lazy_inline_atomic(domain, lazy_val) }
    }

    /// Completes a claimed `Forcing_tag (244)` evaluation inline, transitioning to `Forward_tag (250)` on value return.
    ///
    /// # Arguments
    /// * `lazy_val` - Claimed `Forcing_tag` [`RuntimeValue`].
    /// * `outcome` - Evaluation result (`Returned(v)` or `Raised(exn)`).
    /// * `mode` - [`LazyForceMode::CacheExceptions`] (`force`) or [`LazyForceMode::UncachedExceptions`] (`force_val`).
    ///
    /// # Returns
    /// Final [`LazyEvalOutcome`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `lazy_val` is not a live 1-word lazy block.
    ///
    /// # Safety
    /// Caller must ensure `lazy_val` is a live mutable 1-word block claimed via [`Self::claim_lazy`].
    pub unsafe fn complete_lazy(
        &mut self,
        lazy_val: RuntimeValue,
        outcome: DomainOutcome,
        mode: LazyForceMode,
    ) -> OlangResult<LazyEvalOutcome> {
        // SAFETY: Shortcut any outer `Forward_tag` chain to reach the claimed `Forcing_tag` cell.
        let target = unsafe { lazy_val.shortcut_forward()? };
        let field0_ptr = target.as_block_ptr()?;
        // SAFETY: `target` is a 1-word heap block.
        let field0_atomic = unsafe { AtomicU64::from_ptr(field0_ptr) };

        match outcome {
            DomainOutcome::Returned(val) => {
                if self.phase == MajorGcPhase::Marking {
                    // SAFETY: `val` is a live runtime value returned by the thunk.
                    unsafe { self.shade_value(val)? };
                }
                field0_atomic.store(val.raw(), Ordering::Release);
                // SAFETY: Atomically publishing `Forward_tag (250)` while preserving GC color bits.
                unsafe { atomic_set_block_tag_preserving_color(target, BlockTag::Forward)? };
                Ok(LazyEvalOutcome::Value(val))
            }
            DomainOutcome::Raised(exn) => {
                match mode {
                    LazyForceMode::CacheExceptions => {
                        let two = Wosize::new(2)?;
                        let wrapper = self.alloc_shr(
                            two,
                            BlockTag::Structured(0),
                            RuntimeValue::UNIT.raw(),
                            None,
                        )?;
                        let [sentinel, exn_word] = build_lazy_cached_exn_words(exn);
                        // SAFETY: `wrapper` was freshly allocated with 2 payload words.
                        unsafe {
                            wrapper.write_field_init(0, RuntimeValue::from_raw(sentinel))?;
                            wrapper.write_field_init(1, RuntimeValue::from_raw(exn_word))?;
                        }
                        if self.phase == MajorGcPhase::Marking {
                            // SAFETY: `exn` and `wrapper` are live values.
                            unsafe {
                                self.shade_value(exn)?;
                                self.shade_value(wrapper)?;
                            }
                        }
                        field0_atomic.store(wrapper.raw(), Ordering::Release);
                    }
                    LazyForceMode::UncachedExceptions => {
                        // SAFETY: Poisoning `target` inline to `LAZY_POISONED_UNDEFINED_RAW`.
                        unsafe { poison_lazy_inline_undefined(target)? };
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
                // SAFETY: `lazy_val` was claimed as a live 1-word lazy block in `claim_lazy`.
                unsafe { self.complete_lazy(lazy_val, eval_out, mode) }
            }
        }
    }

    /// Creates an inline `Weak` array block (`Abstract_tag = 251`, `wosize = len + 2`) with `len` weak slots.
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
        let owner = self.alloc_shr(
            wosize,
            BlockTag::AbstractNoScan,
            ephe_none_sentinel_raw(),
            None,
        )?;
        let ptr = owner.as_block_ptr()?;
        // SAFETY: `wosize >= 2` verified above.
        unsafe {
            ptr.write(WEAK_INLINE_MAGIC_RAW);
            ptr.add(1).write(0);
        }
        self.weak_blocks.push(owner.raw());
        Ok((WeakArrayId(owner.raw()), owner))
    }

    /// Validates `weak_id` and `index`, returning the inline `*mut u64` slot pointer `&Field(owner, 2 + index)`.
    ///
    /// # Arguments
    /// * `weak_id` - [`WeakArrayId`] inline block handle.
    /// * `index` - Zero-based weak slot index.
    ///
    /// # Returns
    /// Validated `*mut u64` weak slot pointer.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `weak_id` is not a live `Weak` block or `index` is out of bounds.
    pub fn weak_raw_slot_ptr(&self, weak_id: WeakArrayId, index: usize) -> OlangResult<*mut u64> {
        if !self.has_block_raw(weak_id.0) {
            return Err(OlangError::RuntimeFault {
                subsystem: "weak",
                reason: format!("unknown WeakArrayId {}", weak_id.0),
            });
        }
        let owner = RuntimeValue::from_raw(weak_id.0);
        let ptr = owner.as_block_ptr()?;
        // SAFETY: `self.has_block_raw(weak_id.0)` guarantees `owner` is a live block in `self`.
        let hdr = unsafe { owner.read_header()? };
        let wosize = usize::try_from(hdr.wosize_words).unwrap_or(0);
        // SAFETY: `wosize >= 1` for every managed block in `MajorHeap`.
        let magic = unsafe { ptr.read() };
        if hdr.tag != BlockTag::AbstractNoScan || wosize < 2 || magic != WEAK_INLINE_MAGIC_RAW {
            return Err(OlangError::RuntimeFault {
                subsystem: "weak",
                reason: format!("corrupted inline Weak block 0x{:016x}", weak_id.0),
            });
        }
        let cap = wosize.saturating_sub(2);
        if index >= cap {
            return Err(OlangError::RuntimeFault {
                subsystem: "weak",
                reason: format!("weak index {index} out of bounds for length {cap}"),
            });
        }
        // SAFETY: `2 + index < wosize` inside `owner`.
        Ok(unsafe { ptr.add(index.saturating_add(2)) })
    }

    /// Sets weak slot `index` of `weak_id` inline to `target` (`Weak.set`).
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
        let slot_ptr = self.weak_raw_slot_ptr(weak_id, index)?;
        let raw = target.map_or_else(ephe_none_sentinel_raw, RuntimeValue::raw);
        // SAFETY: `slot_ptr` is validated inline slot `2 + index` of `weak_id`.
        unsafe { AtomicU64::from_ptr(slot_ptr).store(raw, Ordering::Release) };
        Ok(())
    }

    /// Reads strong `Option<RuntimeValue>` from inline weak slot `index` (`Weak.get`), darkening `target` if marking.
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
        let slot_ptr = self.weak_raw_slot_ptr(weak_id, index)?;
        // SAFETY: `slot_ptr` is validated inline slot `2 + index` of `weak_id`.
        let raw = unsafe { AtomicU64::from_ptr(slot_ptr).load(Ordering::Acquire) };
        let val_opt = (raw != ephe_none_sentinel_raw()).then_some(RuntimeValue::from_raw(raw));
        if self.phase == MajorGcPhase::Marking
            && let Some(v) = val_opt
        {
            // SAFETY: Caller guarantees populated weak slots refer to valid blocks.
            unsafe { self.shade_value(v)? };
        }
        Ok(val_opt)
    }

    /// Checks whether inline weak slot `index` is currently populated without darkening (`Weak.check`).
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
        let slot_ptr = self.weak_raw_slot_ptr(weak_id, index)?;
        // SAFETY: `slot_ptr` is validated inline slot `2 + index` of `weak_id`.
        let raw = unsafe { AtomicU64::from_ptr(slot_ptr).load(Ordering::Acquire) };
        Ok(raw != ephe_none_sentinel_raw())
    }

    /// Creates an inline `Ephemeron` (`K1`/`K2`/`Kn`, `Abstract_tag = 251`, `wosize = num_keys + 3`) block.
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
        let wo_raw = u64::try_from(num_keys.saturating_add(3)).unwrap_or(u64::MAX);
        let wosize = Wosize::new(wo_raw)?;
        let owner = self.alloc_shr(
            wosize,
            BlockTag::AbstractNoScan,
            ephe_none_sentinel_raw(),
            None,
        )?;
        let ptr = owner.as_block_ptr()?;
        // SAFETY: `wosize >= 3` verified above (`field[0] = magic`, `field[1] = epoch 0`, `field[2] = data`).
        unsafe {
            ptr.write(EPHEM_INLINE_MAGIC_RAW);
            ptr.add(1).write(0);
        }
        self.ephemeron_blocks.push(owner.raw());
        Ok((EphemeronId(owner.raw()), owner))
    }

    /// Validates `ephem_id` and returns `(field0_ptr, num_keys)` for an inline `Ephemeron` block.
    ///
    /// # Arguments
    /// * `ephem_id` - [`EphemeronId`] inline block handle.
    ///
    /// # Returns
    /// Pair `(field0_ptr, num_keys)`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `ephem_id` is unknown or corrupted.
    fn ephemeron_base_and_arity(&self, ephem_id: EphemeronId) -> OlangResult<(*mut u64, usize)> {
        if !self.has_block_raw(ephem_id.0) {
            return Err(OlangError::RuntimeFault {
                subsystem: "ephemeron",
                reason: format!("unknown EphemeronId {}", ephem_id.0),
            });
        }
        let owner = RuntimeValue::from_raw(ephem_id.0);
        let ptr = owner.as_block_ptr()?;
        // SAFETY: `self.has_block_raw(ephem_id.0)` verified `owner` is a live block in `self`.
        let hdr = unsafe { owner.read_header()? };
        let wosize = usize::try_from(hdr.wosize_words).unwrap_or(0);
        // SAFETY: `wosize >= 1` for every managed block in `MajorHeap`.
        let magic = unsafe { ptr.read() };
        if hdr.tag != BlockTag::AbstractNoScan || wosize < 3 || magic != EPHEM_INLINE_MAGIC_RAW {
            return Err(OlangError::RuntimeFault {
                subsystem: "ephemeron",
                reason: format!("corrupted inline Ephemeron block 0x{:016x}", ephem_id.0),
            });
        }
        Ok((ptr, wosize.saturating_sub(3)))
    }

    /// Returns the validated inline `*mut u64` key slot pointer `&Field(owner, 3 + key_idx)`.
    ///
    /// # Arguments
    /// * `ephem_id` - [`EphemeronId`] handle.
    /// * `key_idx` - Zero-based key index (`0..num_keys`).
    ///
    /// # Returns
    /// Validated `*mut u64` key slot pointer.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `ephem_id` is unknown or `key_idx >= num_keys`.
    pub fn ephemeron_key_slot_ptr(
        &self,
        ephem_id: EphemeronId,
        key_idx: usize,
    ) -> OlangResult<*mut u64> {
        let (ptr, arity) = self.ephemeron_base_and_arity(ephem_id)?;
        if key_idx >= arity {
            return Err(OlangError::RuntimeFault {
                subsystem: "ephemeron",
                reason: format!("ephemeron key index {key_idx} out of bounds for arity {arity}"),
            });
        }
        // SAFETY: `3 + key_idx < wosize` inside `ephem_id`.
        Ok(unsafe { ptr.add(key_idx.saturating_add(3)) })
    }

    /// Returns the validated inline `*mut u64` data slot pointer `&Field(owner, 2)`.
    ///
    /// # Arguments
    /// * `ephem_id` - [`EphemeronId`] handle.
    ///
    /// # Returns
    /// Validated `*mut u64` data slot pointer.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `ephem_id` is unknown.
    pub fn ephemeron_data_slot_ptr(&self, ephem_id: EphemeronId) -> OlangResult<*mut u64> {
        let (ptr, _) = self.ephemeron_base_and_arity(ephem_id)?;
        // SAFETY: `wosize >= 3` verified in `ephemeron_base_and_arity`.
        Ok(unsafe { ptr.add(2) })
    }

    /// Sets or clears inline key `key_idx` on `ephem_id` (`Ephemeron.K*.set_key` / `unset_key`).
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
        let slot_ptr = self.ephemeron_key_slot_ptr(ephem_id, key_idx)?;
        let raw = key_val.map_or_else(ephe_none_sentinel_raw, RuntimeValue::raw);
        // SAFETY: `slot_ptr` is validated inline key slot `3 + key_idx`.
        unsafe { AtomicU64::from_ptr(slot_ptr).store(raw, Ordering::Release) };
        Ok(())
    }

    /// Reads inline key `key_idx` of `ephem_id` (`Ephemeron.K*.get_key`), shading it if marking is active.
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
        let slot_ptr = self.ephemeron_key_slot_ptr(ephem_id, key_idx)?;
        // SAFETY: `slot_ptr` is validated inline key slot `3 + key_idx`.
        let raw = unsafe { AtomicU64::from_ptr(slot_ptr).load(Ordering::Acquire) };
        let val_opt = (raw != ephe_none_sentinel_raw()).then_some(RuntimeValue::from_raw(raw));
        if self.phase == MajorGcPhase::Marking
            && let Some(k) = val_opt
        {
            // SAFETY: Caller guarantees populated keys are valid runtime values.
            unsafe { self.shade_value(k)? };
        }
        Ok(val_opt)
    }

    /// Checks whether inline key `key_idx` of `ephem_id` is populated without shading (`Ephemeron.K*.check_key`).
    ///
    /// # Arguments
    /// * `ephem_id` - [`EphemeronId`] handle.
    /// * `key_idx` - Zero-based key index.
    ///
    /// # Returns
    /// `true` if key `key_idx` is set, `false` if unset or cleared.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `ephem_id` is unknown or `key_idx` is out of bounds.
    pub fn ephemeron_check_key(&self, ephem_id: EphemeronId, key_idx: usize) -> OlangResult<bool> {
        let slot_ptr = self.ephemeron_key_slot_ptr(ephem_id, key_idx)?;
        // SAFETY: `slot_ptr` is validated inline key slot `3 + key_idx`.
        let raw = unsafe { AtomicU64::from_ptr(slot_ptr).load(Ordering::Acquire) };
        Ok(raw != ephe_none_sentinel_raw())
    }

    /// Sets or clears the inline `data` slot of `ephem_id` (`Ephemeron.K*.set_data` / `unset_data`).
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
        let (ptr, _) = self.ephemeron_base_and_arity(ephem_id)?;
        let raw = data_val.map_or_else(ephe_none_sentinel_raw, RuntimeValue::raw);
        // SAFETY: `ptr.add(1)` is `contributed_epoch` (reset to `0`) and `ptr.add(2)` is inline `data`.
        unsafe {
            AtomicU64::from_ptr(ptr.add(1)).store(0, Ordering::Release);
            AtomicU64::from_ptr(ptr.add(2)).store(raw, Ordering::Release);
        }
        Ok(())
    }

    /// Reads the inline `data` slot of `ephem_id` (`Ephemeron.K*.get_data`), shading it if marking is active.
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
        let slot_ptr = self.ephemeron_data_slot_ptr(ephem_id)?;
        // SAFETY: `slot_ptr` is validated inline `data` slot `2`.
        let raw = unsafe { AtomicU64::from_ptr(slot_ptr).load(Ordering::Acquire) };
        let d_opt = (raw != ephe_none_sentinel_raw()).then_some(RuntimeValue::from_raw(raw));
        if self.phase == MajorGcPhase::Marking
            && let Some(d) = d_opt
        {
            // SAFETY: Caller guarantees stored data is a valid runtime value.
            unsafe { self.shade_value(d)? };
        }
        Ok(d_opt)
    }

    /// Checks whether the inline `data` slot of `ephem_id` is populated without shading (`Ephemeron.K*.check_data`).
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
        let slot_ptr = self.ephemeron_data_slot_ptr(ephem_id)?;
        // SAFETY: `slot_ptr` is validated inline `data` slot `2`.
        let raw = unsafe { AtomicU64::from_ptr(slot_ptr).load(Ordering::Acquire) };
        Ok(raw != ephe_none_sentinel_raw())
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

    /// Atomically reads `*slot_ptr`, shortcuts `Forward_tag` (`250`) chains via `compare_exchange`
    /// (never clobbering a concurrent mutator `caml_modify` store!), and shades the target block `Gray`.
    ///
    /// # Arguments
    /// * `slot_ptr` - Mutable pointer to a root word or heap block field holding a [`RuntimeValue`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if a block header is malformed.
    ///
    /// # Safety
    /// Caller must ensure `slot_ptr` is 8-byte-aligned, dereferenceable, and holds a valid [`RuntimeValue`].
    pub unsafe fn trace_and_shortcut_slot(&mut self, slot_ptr: *mut u64) -> OlangResult<()> {
        // SAFETY: Caller guarantees `slot_ptr` is 8-byte-aligned and valid for atomic loads/CAS.
        let slot_atomic = unsafe { AtomicU64::from_ptr(slot_ptr) };
        let orig = RuntimeValue::from_raw(slot_atomic.load(Ordering::Acquire));
        if orig.is_immediate() {
            return Ok(());
        }
        // SAFETY: `orig` is a live block pointer in the managed heap or atom table.
        let resolved = unsafe { orig.shortcut_forward()? };
        if resolved != orig {
            let _ = slot_atomic.compare_exchange(
                orig.raw(),
                resolved.raw(),
                Ordering::AcqRel,
                Ordering::Relaxed,
            );
        }
        // SAFETY: `resolved` is a live runtime value.
        unsafe { self.shade_value(resolved) }
    }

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

    /// Checks whether raw block address `addr` is currently in the `Gray` mark state (awaiting blackening).
    ///
    /// # Arguments
    /// * `addr` - Candidate 64-bit major block address.
    ///
    /// # Returns
    /// `true` if `addr` is a live managed major block currently marked `Gray`.
    #[must_use]
    fn is_raw_block_gray(&self, addr: u64) -> bool {
        if let Some((slab_ptr, slot_idx)) = self.lookup_slab_slot(addr) {
            // SAFETY: `slab_ptr` is a live registered `SlabHeader`.
            unsafe { (*slab_ptr).bitmap.get(slot_idx) == SlabSlotState::Gray }
        } else {
            self.large_blocks
                .entries
                .get(&addr)
                .is_some_and(|e| e.color == MarkColor::Gray)
        }
    }

    /// Shades `val` from `White` to `Gray` via atomic $O(1)$ bit-indexed `BiBOP` slab lookup
    /// (`addr & SLAB_ALIGN_MASK`) or [`LargeBlockList`] fallback, pushing newly shaded blocks onto `out_gray`.
    ///
    /// # Arguments
    /// * `val` - Candidate [`RuntimeValue`].
    /// * `out_gray` - Destination gray worklist receiving `val`'s base block if newly shaded.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `val` is a malformed `Infix_tag` block.
    ///
    /// # Safety
    /// Caller must ensure `val` is a valid [`RuntimeValue`] (immediate, static atom, or live block).
    pub unsafe fn shade_value_into_vec(
        &mut self,
        val: RuntimeValue,
        out_gray: &mut Vec<RuntimeValue>,
    ) -> OlangResult<()> {
        if !val.is_block() {
            return Ok(());
        }
        // SAFETY: Shortcut `Forward_tag` chains before shading.
        let resolved = unsafe { val.shortcut_forward()? };
        if !resolved.is_block() {
            return Ok(());
        }
        let base_block = if self.has_block_raw(resolved.raw()) {
            resolved
        } else {
            // SAFETY: Caller guarantees `resolved` is a live block or static atom.
            let hdr = unsafe { resolved.read_header()? };
            if hdr.tag == BlockTag::Infix {
                // SAFETY: `resolved` has `Infix_tag` inside a live enclosing `Closure_tag`.
                let parent = unsafe { resolved.resolve_enclosing_closure()? };
                if !self.has_block_raw(parent.raw()) {
                    return Ok(());
                }
                parent
            } else {
                return Ok(());
            }
        };

        let should_gray =
            if let Some((slab_ptr, slot_idx)) = self.lookup_slab_slot(base_block.raw()) {
                // SAFETY: `slab_ptr` is a live registered `SlabHeader`.
                unsafe { (*slab_ptr).bitmap.shade_white_to_gray_atomic(slot_idx) }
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
            // SAFETY: Atomically updating header color bits to `GcColor::One` (`Gray`) while preserving concurrent tag changes.
            unsafe { set_header_color_atomic(base_block, GcColor::One)? };
            out_gray.push(base_block);
        }
        Ok(())
    }

    /// Shades `val` from `White` to `Gray`, pushing newly shaded blocks onto `self.gray_stack`.
    ///
    /// # Arguments
    /// * `val` - Candidate [`RuntimeValue`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `val` is a malformed `Infix_tag` block.
    ///
    /// # Safety
    /// Caller must ensure `val` is a valid [`RuntimeValue`].
    pub unsafe fn shade_value(&mut self, val: RuntimeValue) -> OlangResult<()> {
        let mut local = core::mem::take(&mut self.gray_stack);
        // SAFETY: Caller guarantees `val` is a valid `RuntimeValue`.
        let res = unsafe { self.shade_value_into_vec(val, &mut local) };
        self.gray_stack = local;
        res
    }

    /// Re-enqueues an entry drained from a per-domain [`DomainMarkStack`] onto central `self.gray_stack`
    /// at STW: preserves already-`Gray` blocks so their children are blackened, while shading raw
    /// `White` Yuasa SATB deletion entries (`Infix_tag` / `Forward_tag` aware).
    ///
    /// # Arguments
    /// * `val` - Entry popped from [`DomainMarkStack`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `val` is a malformed `Infix_tag` or `Forward_tag` block.
    ///
    /// # Safety
    /// Caller must ensure `val` is a valid [`RuntimeValue`] during active STW marking consolidation.
    pub unsafe fn reenqueue_domain_mark_entry(&mut self, val: RuntimeValue) -> OlangResult<()> {
        if self.is_raw_block_gray(val.raw()) {
            self.gray_stack.push(val);
            return Ok(());
        }
        // SAFETY: `val` is not yet `Gray` (either `White`, `Infix_tag`, `Forward_tag`, or already `Black`).
        unsafe { self.shade_value(val) }
    }

    /// Blackens one gray block `blk` and scans all scannable payload fields (`tag < 251`).
    ///
    /// # Arguments
    /// * `blk` - Popped gray major-heap [`RuntimeValue`].
    /// * `out_gray` - Worklist receiving newly shaded children.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on corrupted block headers.
    ///
    /// # Safety
    /// `blk` must be a live managed major-heap block.
    unsafe fn blacken_single_gray_block(
        &mut self,
        blk: RuntimeValue,
        out_gray: &mut Vec<RuntimeValue>,
    ) -> OlangResult<()> {
        if let Some((slab_ptr, slot_idx)) = self.lookup_slab_slot(blk.raw()) {
            // SAFETY: `slab_ptr` is a live registered `SlabHeader`.
            unsafe {
                (*slab_ptr)
                    .bitmap
                    .set_atomic(slot_idx, SlabSlotState::Black);
            }
        } else {
            self.large_blocks
                .entries
                .entry(blk.raw())
                .and_modify(|meta| {
                    meta.color = MarkColor::Black;
                });
        }
        // SAFETY: Atomically writing `GcColor::Two` (`Black`) while preserving concurrent `Lazy` tag CAS.
        let hdr = unsafe { set_header_color_atomic(blk, GcColor::Two)? };
        if !hdr.is_scannable() {
            return Ok(());
        }
        let ptr = blk.as_block_ptr()?;
        let len = usize::try_from(hdr.wosize_words).unwrap_or(0);
        let mut idx = usize::from(hdr.tag == BlockTag::Closure);
        while idx < len {
            // SAFETY: `idx < len` inside `blk`.
            let slot_ptr = unsafe { ptr.add(idx) };
            // SAFETY: Atomic load of 8-byte-aligned field inside `blk`.
            let raw_word = unsafe { AtomicU64::from_ptr(slot_ptr).load(Ordering::Acquire) };
            let decoded_hdr = DecodedHeader::from_raw(raw_word);
            if hdr.tag == BlockTag::Closure && decoded_hdr.tag == BlockTag::Infix {
                idx = idx.saturating_add(2);
                continue;
            }
            let child = RuntimeValue::from_raw(raw_word);
            if !child.is_immediate() {
                // SAFETY: `child` is a live block or static atom.
                let resolved = unsafe { child.shortcut_forward()? };
                if resolved != child {
                    // SAFETY: Linearizable `Forward_tag` shortcut preserving concurrent mutator updates.
                    let _ = unsafe {
                        AtomicU64::from_ptr(slot_ptr).compare_exchange(
                            raw_word,
                            resolved.raw(),
                            Ordering::AcqRel,
                            Ordering::Relaxed,
                        )
                    };
                }
                // SAFETY: `resolved` is a valid runtime value.
                unsafe { self.shade_value_into_vec(resolved, out_gray)? };
            }
            idx = idx.saturating_add(1);
        }
        Ok(())
    }

    /// Processes up to `max_blocks` entries from `self.gray_stack`.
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
    /// Heap blocks on `gray_stack` must remain live during scanning.
    pub unsafe fn advance_marking(&mut self, max_blocks: usize) -> OlangResult<usize> {
        let mut processed = 0_usize;
        let mut local_gray = core::mem::take(&mut self.gray_stack);
        while processed < max_blocks {
            let Some(blk) = local_gray.pop() else {
                break;
            };
            // SAFETY: `blk` is a live managed major block popped from `gray_stack`.
            if let Err(err) = unsafe { self.blacken_single_gray_block(blk, &mut local_gray) } {
                self.gray_stack = local_gray;
                return Err(err);
            }
            processed = processed.saturating_add(1);
        }
        self.gray_stack = local_gray;
        Ok(processed)
    }

    /// Advances concurrent mutator-paced marking by up to `max_blocks` using `local_stack` and
    /// stealing from `peer_stacks` when `local_stack` empties.
    ///
    /// # Arguments
    /// * `local_stack` - Calling domain's [`DomainMarkStack`].
    /// * `peer_stacks` - All attached domains' [`DomainMarkStack`]s for work stealing.
    /// * `max_blocks` - Work budget in blocks.
    ///
    /// # Returns
    /// Number of gray blocks blackened during this slice.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on corrupted block headers.
    ///
    /// # Safety
    /// Queued entries in `local_stack` and `peer_stacks` must be valid [`RuntimeValue`]s.
    pub unsafe fn advance_concurrent_domain_marking(
        &mut self,
        local_stack: &DomainMarkStack,
        peer_stacks: &[&DomainMarkStack],
        max_blocks: usize,
    ) -> OlangResult<usize> {
        let mut processed = 0_usize;
        let mut newly_shaded = Vec::new();
        while processed < max_blocks {
            let next_blk = local_stack
                .pop_local()
                .or_else(|| self.gray_stack.pop())
                .or_else(|| {
                    for &peer in peer_stacks {
                        if local_stack.steal_from(peer, 64) > 0 {
                            return local_stack.pop_local();
                        }
                    }
                    None
                });
            let Some(blk) = next_blk else {
                break;
            };
            // SAFETY: `blk` is a valid live candidate from a domain SATB/mark stack.
            if self.is_raw_block_gray(blk.raw()) {
                unsafe { self.blacken_single_gray_block(blk, &mut newly_shaded)? };
                processed = processed.saturating_add(1);
            } else {
                unsafe { self.shade_value_into_vec(blk, &mut newly_shaded)? };
            }
            for child in core::mem::take(&mut newly_shaded) {
                local_stack.push_local(child);
            }
        }
        Ok(processed)
    }

    /// Tests whether `val` is considered live (immediate, static atom, non-major block, or marked `Gray`/`Black`).
    ///
    /// # Arguments
    /// * `val` - [`RuntimeValue`] to inspect.
    ///
    /// # Returns
    /// `Ok(None)` if `val` is already live, or `Ok(Some(blocker_raw_addr))` if `val` resolves to an
    /// unmarked (`White`) managed major block `blocker_raw_addr`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on malformed `Infix_tag` / `Forward_tag`.
    ///
    /// # Safety
    /// Caller must ensure `val` is a valid runtime value.
    unsafe fn blocking_unmarked_major_addr(&self, val: RuntimeValue) -> OlangResult<Option<u64>> {
        if val.is_immediate() {
            return Ok(None);
        }
        // SAFETY: Caller guarantees `val` is valid.
        let resolved = unsafe { val.shortcut_forward()? };
        if resolved.is_immediate() {
            return Ok(None);
        }
        let target = if self.has_block_raw(resolved.raw()) {
            resolved
        } else {
            // SAFETY: `resolved` is a live block or static atom.
            let hdr = unsafe { resolved.read_header()? };
            if hdr.tag == BlockTag::Infix {
                // SAFETY: `resolved` is a valid `Infix_tag`.
                let parent = unsafe { resolved.resolve_enclosing_closure()? };
                if !self.has_block_raw(parent.raw()) {
                    return Ok(None);
                }
                parent
            } else {
                return Ok(None);
            }
        };
        if self.is_raw_block_marked_live(target.raw()) {
            Ok(None)
        } else {
            Ok(Some(target.raw()))
        }
    }

    /// Tests whether `val` is marked live (`blocking_unmarked_major_addr(val) == None`).
    ///
    /// # Arguments
    /// * `val` - [`RuntimeValue`] to inspect.
    ///
    /// # Returns
    /// `true` if `val` is live.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on malformed headers.
    ///
    /// # Safety
    /// Caller must ensure `val` is a valid runtime value.
    unsafe fn is_value_marked_live(&self, val: RuntimeValue) -> OlangResult<bool> {
        // SAFETY: Caller upholds `val` validity.
        Ok(unsafe { self.blocking_unmarked_major_addr(val)?.is_none() })
    }

    /// Inspects inline ephemeron `eph_addr` starting from `start_key_idx`: either fires its `data`
    /// onto `newly_shaded` if `owner` and all keys are live, or parks `(eph_addr, resume_key_idx)`
    /// on the single blocking `White` address in `waiters` ($O(1)$ watched-blocker step).
    ///
    /// # Arguments
    /// * `eph_addr` - Inline `Ephemeron` block address.
    /// * `start_key_idx` - First unchecked key index (`0..num_keys`).
    /// * `waiters` - Indexed map `blocking_block_addr -> Vec<(ephem_addr, resume_key_idx)>`.
    /// * `newly_shaded` - Output vector receiving newly contributed `data` values.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on corrupted block metadata.
    ///
    /// # Safety
    /// `eph_addr` must be a live inline ephemeron block in `self`.
    unsafe fn try_fire_or_park_inline_ephemeron(
        &self,
        eph_addr: u64,
        start_key_idx: usize,
        waiters: &mut BTreeMap<u64, Vec<(u64, usize)>>,
        newly_shaded: &mut Vec<RuntimeValue>,
    ) -> OlangResult<()> {
        let (ptr, num_keys) = self.ephemeron_base_and_arity(EphemeronId(eph_addr))?;
        // SAFETY: `wosize == num_keys + 3` verified by `ephemeron_base_and_arity`.
        let contributed_epoch = unsafe { ptr.add(1).read() };
        if contributed_epoch == self.mark_epoch {
            return Ok(());
        }
        // SAFETY: `ptr.add(2)` is inline `data`.
        let data_raw = unsafe { ptr.add(2).read() };
        if data_raw == ephe_none_sentinel_raw() {
            return Ok(());
        }
        if !self.is_raw_block_marked_live(eph_addr) {
            waiters.entry(eph_addr).or_default().push((eph_addr, 0));
            return Ok(());
        }
        let sentinel = ephe_none_sentinel_raw();
        let mut k_idx = start_key_idx;
        while k_idx < num_keys {
            // SAFETY: `3 + k_idx < wosize` inside `eph_addr`.
            let k_raw = unsafe { ptr.add(k_idx.saturating_add(3)).read() };
            if k_raw != sentinel
                // SAFETY: `k_raw` is a valid populated key `RuntimeValue`.
                && let Some(blocker) =
                    unsafe { self.blocking_unmarked_major_addr(RuntimeValue::from_raw(k_raw))? }
            {
                waiters.entry(blocker).or_default().push((eph_addr, k_idx));
                return Ok(());
            }
            k_idx = k_idx.saturating_add(1);
        }
        // All keys are live — stamp `field[1] = self.mark_epoch` and contribute `data`!
        // SAFETY: `ptr.add(1)` is writable `contributed_epoch` slot.
        unsafe { ptr.add(1).write(self.mark_epoch) };
        newly_shaded.push(RuntimeValue::from_raw(data_raw));
        Ok(())
    }

    /// Runs **$O(E + K)$ watched-blocker `Ephemeron` fixed-point liveness convergence** without
    /// $O(E^2)$ rescanning or `Vec<Option<RuntimeValue>>` cloning.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on corrupted block metadata.
    ///
    /// # Safety
    /// Heap values inside `self` must be valid live [`RuntimeValue`]s.
    unsafe fn converge_ephemerons_fixed_point(&mut self) -> OlangResult<()> {
        // SAFETY: Drain initial `gray_stack` before indexing remaining unmarked ephemeron blockers.
        let _ = unsafe { self.advance_marking(usize::MAX)? };
        if self.ephemeron_blocks.is_empty() {
            return Ok(());
        }

        let mut waiters: BTreeMap<u64, Vec<(u64, usize)>> = BTreeMap::new();
        let mut newly_shaded: Vec<RuntimeValue> = Vec::new();
        let ephem_addrs = self.ephemeron_blocks.clone();

        for eph_addr in ephem_addrs {
            // SAFETY: `eph_addr` is a live inline ephemeron block in `self.ephemeron_blocks`.
            unsafe {
                self.try_fire_or_park_inline_ephemeron(
                    eph_addr,
                    0,
                    &mut waiters,
                    &mut newly_shaded,
                )?;
            }
        }

        while !newly_shaded.is_empty() {
            for d in core::mem::take(&mut newly_shaded) {
                // SAFETY: `d` came from a live ephemeron's `data` slot.
                unsafe { self.shade_value(d)? };
            }
            while let Some(blk) = self.gray_stack.pop() {
                let mut local_children = Vec::new();
                // SAFETY: `blk` is a live gray major block.
                unsafe { self.blacken_single_gray_block(blk, &mut local_children)? };
                self.gray_stack.extend(local_children);
                if let Some(woken_list) = waiters.remove(&blk.raw()) {
                    for (woken_eph, resume_idx) in woken_list {
                        // SAFETY: `woken_eph` is a live inline ephemeron block.
                        unsafe {
                            self.try_fire_or_park_inline_ephemeron(
                                woken_eph,
                                resume_idx,
                                &mut waiters,
                                &mut newly_shaded,
                            )?;
                        }
                    }
                }
                for d in core::mem::take(&mut newly_shaded) {
                    // SAFETY: `d` came from a newly woken ephemeron's `data` slot.
                    unsafe { self.shade_value(d)? };
                }
            }
        }
        Ok(())
    }

    /// Clears dead inline `Weak` slots and dead inline `Ephemeron` key/data slots in place after marking.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on corrupted block headers.
    ///
    /// # Safety
    /// Heap blocks and inline weak/ephemeron values must be valid.
    unsafe fn clear_dead_weak_and_ephemerons(&mut self) -> OlangResult<()> {
        let sentinel = ephe_none_sentinel_raw();
        let mut surviving_weaks = Vec::with_capacity(self.weak_blocks.len());
        let old_weaks = core::mem::take(&mut self.weak_blocks);
        for w_addr in old_weaks {
            if !self.is_raw_block_marked_live(w_addr) {
                continue;
            }
            surviving_weaks.push(w_addr);
            let owner = RuntimeValue::from_raw(w_addr);
            let ptr = owner.as_block_ptr()?;
            // SAFETY: `owner` is a live marked inline `Weak` block.
            let wosize = usize::try_from(unsafe { owner.read_header()? }.wosize_words).unwrap_or(2);
            let mut idx = 2_usize;
            while idx < wosize {
                // SAFETY: `idx < wosize` inside `owner`.
                let slot_ptr = unsafe { ptr.add(idx) };
                let raw = unsafe { slot_ptr.read() };
                if raw != sentinel {
                    // SAFETY: `raw` is a valid runtime value.
                    let resolved = unsafe { RuntimeValue::from_raw(raw).shortcut_forward()? };
                    // SAFETY: Checking final mark status of `resolved`.
                    let next = if unsafe { self.is_value_marked_live(resolved)? } {
                        resolved.raw()
                    } else {
                        sentinel
                    };
                    unsafe { slot_ptr.write(next) };
                }
                idx = idx.saturating_add(1);
            }
        }
        self.weak_blocks = surviving_weaks;

        let mut surviving_ephems = Vec::with_capacity(self.ephemeron_blocks.len());
        let old_ephems = core::mem::take(&mut self.ephemeron_blocks);
        for e_addr in old_ephems {
            if !self.is_raw_block_marked_live(e_addr) {
                continue;
            }
            surviving_ephems.push(e_addr);
            let (ptr, num_keys) = self.ephemeron_base_and_arity(EphemeronId(e_addr))?;
            let mut any_key_dead = false;
            for k_idx in 0..num_keys {
                // SAFETY: `3 + k_idx < wosize` inside `e_addr`.
                let k_ptr = unsafe { ptr.add(k_idx.saturating_add(3)) };
                let k_raw = unsafe { k_ptr.read() };
                if k_raw != sentinel {
                    // SAFETY: `k_raw` is a valid runtime value.
                    let resolved = unsafe { RuntimeValue::from_raw(k_raw).shortcut_forward()? };
                    if unsafe { self.is_value_marked_live(resolved)? } {
                        unsafe { k_ptr.write(resolved.raw()) };
                    } else {
                        any_key_dead = true;
                        unsafe { k_ptr.write(sentinel) };
                    }
                }
            }
            // SAFETY: `ptr.add(2)` is inline `data`.
            let d_ptr = unsafe { ptr.add(2) };
            let d_raw = unsafe { d_ptr.read() };
            if any_key_dead {
                unsafe { d_ptr.write(sentinel) };
            } else if d_raw != sentinel {
                // SAFETY: `d_raw` is live because all keys survived fixed-point convergence.
                let resolved_d = unsafe { RuntimeValue::from_raw(d_raw).shortcut_forward()? };
                unsafe { d_ptr.write(resolved_d.raw()) };
            }
        }
        self.ephemeron_blocks = surviving_ephems;
        Ok(())
    }

    /// Finishes the marking phase at Mark-Termination STW: converges ephemerons in $O(E)$, processes
    /// `Gc.finalise` (with resurrection), clears dead inline `Weak`/`Ephemeron` slots, enqueues
    /// `Gc.finalise_last`, reserves unclaimed slabs for sweeping, and transitions to `Sweeping`.
    ///
    /// # Returns
    /// Number of resurrected first-pass finalizer targets.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on heap invariant failure.
    ///
    /// # Safety
    /// Heap blocks and registered weak/ephemeron/finaliser values must be valid at STW.
    pub unsafe fn finish_marking_into_sweeping(&mut self) -> OlangResult<usize> {
        // SAFETY: Caller guarantees heap validity at Mark-Termination STW.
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
        let resurrected_count = resurrected.len();

        if !resurrected.is_empty() {
            for target in resurrected {
                // SAFETY: Resurrecting `target` keeps it alive while `FirstPass` callback runs.
                unsafe { self.shade_value(target)? };
            }
            // SAFETY: Re-converging ephemerons after resurrection.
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

        // SAFETY: Marking and resurrection are complete; clear dead inline weak/ephemeron entries.
        unsafe { self.clear_dead_weak_and_ephemerons()? };

        // Remove all slabs from `partial_slabs` and reserve unclaimed slabs (`claimed_flag = 1`) for concurrent sweeping!
        for plist in &mut self.partial_slabs {
            plist.clear();
        }
        let mut sweepable_slabs = Vec::with_capacity(self.slab_bases.len());
        for &slab_base in &self.slab_bases {
            let slab_ptr = core::ptr::with_exposed_provenance_mut::<SlabHeader>(slab_base);
            // SAFETY: `slab_base` is a live registered `SlabHeader`.
            unsafe {
                if (*slab_ptr).claimed_flag == 0 {
                    (*slab_ptr).claimed_flag = 1;
                    sweepable_slabs.push(slab_base);
                } else {
                    let cap = (*slab_ptr).capacity_slots;
                    for slot_idx in 0..cap {
                        let st = (*slab_ptr).bitmap.get(slot_idx);
                        if matches!(st, SlabSlotState::Black | SlabSlotState::Gray) {
                            (*slab_ptr)
                                .bitmap
                                .set_atomic(slot_idx, SlabSlotState::White);
                            let f0_ptr = (*slab_ptr).slot_header_ptr(slot_idx).add(1);
                            let blk = RuntimeValue::from_block_ptr(f0_ptr)?;
                            let _ = set_header_color_atomic(blk, GcColor::Zero)?;
                        }
                    }
                }
            }
        }
        self.sweep_cursor.assign_slabs(sweepable_slabs);
        self.sweep_large_entries = self
            .large_blocks
            .entries
            .iter()
            .map(|(&addr, &entry)| (addr, entry))
            .collect();
        self.stats.last_swept_blocks = 0;
        self.phase = MajorGcPhase::Sweeping;
        if self.sweep_cursor.is_finished() && self.sweep_large_entries.is_empty() {
            self.complete_sweeping_cycle();
        }
        Ok(resurrected_count)
    }

    /// Partitions the active sweep slabs evenly across `domain_cursors` for concurrent per-domain sweeping.
    ///
    /// # Arguments
    /// * `domain_cursors` - Mutable slice of per-domain [`DomainSweepCursor`]s.
    pub fn partition_sweep_slabs_across_domains(
        &mut self,
        domain_cursors: &mut [&mut DomainSweepCursor],
    ) {
        if domain_cursors.is_empty() || self.sweep_cursor.is_finished() {
            return;
        }
        let all_slabs = core::mem::take(&mut self.sweep_cursor.slabs);
        self.sweep_cursor = DomainSweepCursor::new();
        let n_doms = domain_cursors.len();
        for (idx, cursor) in domain_cursors.iter_mut().enumerate() {
            let bucket: Vec<usize> = all_slabs
                .iter()
                .copied()
                .skip(idx)
                .step_by(n_doms)
                .collect();
            cursor.assign_slabs(bucket);
        }
    }

    /// Finalizes a fully swept `32 KiB` slab (reserved with `claimed_flag == 1` during sweep):
    /// clears `claimed_flag = 0` and either unmaps it via `OsMemoryPort::release_arena` if empty
    /// or returns it to `partial_slabs`.
    ///
    /// # Arguments
    /// * `slab_base` - `32 KiB`-aligned slab base address.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `release_arena` fails when unmapping an empty slab.
    ///
    /// # Safety
    /// Caller must ensure `slab_base` has just finished bitmap sweeping.
    unsafe fn finalize_swept_slab(&mut self, slab_base: usize) -> OlangResult<()> {
        let slab_ptr = core::ptr::with_exposed_provenance_mut::<SlabHeader>(slab_base);
        // SAFETY: `slab_base` was reserved exclusively for sweeping (`claimed_flag == 1`).
        let (live_slots, cls, has_space) = unsafe {
            (*slab_ptr).claimed_flag = 0;
            (
                (*slab_ptr).live_slots,
                (*slab_ptr).size_class(),
                (*slab_ptr).has_free_space(),
            )
        };
        if live_slots == 0 {
            let _ = self.slab_bases.remove(&slab_base);
            // SAFETY: `live_slots == 0` and `claimed_flag == 0` guarantees zero live references into `backing_region`.
            let region = unsafe { (*slab_ptr).backing_region };
            unsafe { self.memory.release_arena(region)? };
            self.refresh_slab_address_bounds();
        } else if has_space {
            self.partial_list_mut(cls).push(slab_base);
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
        // SAFETY: `slab_ptr` is exclusively reserved by the sweeping cursor (`claimed_flag == 1`).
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
                (*slab_ptr)
                    .bitmap
                    .set_atomic(slot_idx, SlabSlotState::White);
                let f0_ptr = (*slab_ptr).slot_header_ptr(slot_idx).add(1);
                let blk = RuntimeValue::from_block_ptr(f0_ptr)?;
                let _ = set_header_color_atomic(blk, GcColor::Zero)?;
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
    /// Swept `White` blocks must have no remaining live mutator references.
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
            // SAFETY: Reset surviving header color to `GcColor::Zero`.
            let _ = unsafe { set_header_color_atomic(blk, GcColor::Zero)? };
        }
        Ok(())
    }

    /// Advances bitmap sweeping on `cursor` (plus `sweep_large_entries`) by up to `max_blocks`.
    ///
    /// # Arguments
    /// * `cursor` - Domain or central [`DomainSweepCursor`].
    /// * `max_blocks` - Maximum occupied blocks to inspect.
    ///
    /// # Returns
    /// Number of occupied blocks swept in this step.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if releasing an empty slab or large arena fails.
    ///
    /// # Safety
    /// Swept `White` blocks must have no remaining live mutator references.
    pub unsafe fn advance_sweep_cursor(
        &mut self,
        cursor: &mut DomainSweepCursor,
        max_blocks: usize,
    ) -> OlangResult<usize> {
        let mut inspected = 0_usize;
        while inspected < max_blocks {
            if let Some(&slab_base) = cursor.slabs.get(cursor.slab_idx) {
                let slab_ptr = core::ptr::with_exposed_provenance_mut::<SlabHeader>(slab_base);
                while cursor.word_occ == 0 && cursor.word_idx < SLAB_BITMAP_WORDS {
                    let w_idx = cursor.word_idx;
                    cursor.word_idx = cursor.word_idx.saturating_add(1);
                    // SAFETY: `slab_base` is reserved (`claimed_flag == 1`) throughout its sweep step.
                    let occ = unsafe { (*slab_ptr).bitmap.occupied_even_bits(w_idx) };
                    if occ != 0 {
                        cursor.word_occ = occ;
                    }
                }
                if cursor.word_occ == 0 {
                    // SAFETY: All 64 bitmap words of `slab_base` have been swept.
                    unsafe { self.finalize_swept_slab(slab_base)? };
                    cursor.slab_idx = cursor.slab_idx.saturating_add(1);
                    cursor.word_idx = 0;
                    continue;
                }
                let bit_pos = cursor.word_occ.trailing_zeros();
                cursor.word_occ &= cursor.word_occ.wrapping_sub(1);
                let word_base = u16::try_from(cursor.word_idx.saturating_sub(1).saturating_mul(32))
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
            // SAFETY: Sweeping oversized block.
            unsafe { self.sweep_single_large_block(large_addr, large_entry)? };
        }
        Ok(inspected)
    }

    /// Transitions [`MajorHeap`] from `Sweeping` back to `Idle` once all sweep cursors and large entries finish.
    pub fn complete_sweeping_cycle(&mut self) {
        self.sweep_cursor = DomainSweepCursor::new();
        self.refresh_slab_address_bounds();
        self.phase = MajorGcPhase::Idle;
        self.live_words_after_last_major = self.stats.live_words;
        self.stats.major_collections = self.stats.major_collections.saturating_add(1);
    }

    /// Sweeps up to `max_blocks` from the central `sweep_cursor` and transitions to `Idle` when finished.
    ///
    /// # Arguments
    /// * `max_blocks` - Maximum blocks to inspect (`usize::MAX` to finish sweeping).
    ///
    /// # Returns
    /// Number of occupied blocks inspected.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if arena release fails.
    ///
    /// # Safety
    /// Swept `White` blocks must have no remaining live mutator references.
    unsafe fn advance_sweeping(&mut self, max_blocks: usize) -> OlangResult<usize> {
        let mut cursor = core::mem::take(&mut self.sweep_cursor);
        // SAFETY: Caller upholds sweep invariants.
        let res = unsafe { self.advance_sweep_cursor(&mut cursor, max_blocks) };
        self.sweep_cursor = cursor;
        let inspected = res?;
        if self.sweep_cursor.is_finished() && self.sweep_large_entries.is_empty() {
            self.complete_sweeping_cycle();
        }
        Ok(inspected)
    }

    /// Starts a new major marking cycle at Mark-Init STW by incrementing `mark_epoch` and shading `root_slots`.
    ///
    /// # Arguments
    /// * `root_slots` - Mutable pointers to root `RuntimeValue` words across domains/stacks/globals.
    ///
    /// # Returns
    /// [`MajorGcCycle<ConcurrentMarkSatb>`] phantom typestate witness.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on malformed root headers.
    ///
    /// # Safety
    /// Every pointer in `root_slots` must be dereferenceable and hold a valid [`RuntimeValue`].
    pub unsafe fn start_marking_cycle(
        &mut self,
        root_slots: &[*mut u64],
    ) -> OlangResult<MajorGcCycle<ConcurrentMarkSatb>> {
        let idle = MajorGcCycle::<Idle>::new(self.mark_epoch);
        let stw = idle.begin_root_snapshot_stw(root_slots.len());
        self.mark_epoch = stw.epoch();
        self.phase = MajorGcPhase::Marking;
        for &slot_ptr in root_slots {
            // SAFETY: Caller guarantees every `slot_ptr` is dereferenceable.
            unsafe { self.trace_and_shortcut_slot(slot_ptr)? };
        }
        Ok(stw.enter_concurrent_mark_satb())
    }

    /// Drains `self.gray_stack` evenly into per-domain `domain_stacks` after Mark-Init STW.
    ///
    /// # Arguments
    /// * `domain_stacks` - Slice of per-domain [`DomainMarkStack`] references.
    pub fn distribute_initial_gray_across_domains(&mut self, domain_stacks: &[&DomainMarkStack]) {
        if domain_stacks.is_empty() {
            return;
        }
        for (val, &dst) in core::mem::take(&mut self.gray_stack)
            .into_iter()
            .zip(domain_stacks.iter().cycle())
        {
            dst.push_local(val);
        }
    }

    /// Executes an incremental major GC pacing slice (`Standard`, **OCaml 5.5** `SweepOnly`, or **OCaml 5.5** `Idle`).
    ///
    /// # Arguments
    /// * `mode` - [`MajorSliceMode`] controlling whether new cycles or mark work may run.
    /// * `root_slots` - Root `RuntimeValue` word pointers (used only if `Standard` initiates a new cycle from `Idle`).
    ///
    /// # Returns
    /// Total work units (marked + swept blocks) performed during this slice.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on heap or arena release errors.
    ///
    /// # Safety
    /// If `self.phase == Idle` and `mode` is `Standard`, `root_slots` must hold valid [`RuntimeValue`] pointers.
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
                // SAFETY: `phase == Sweeping`.
                unsafe { self.advance_sweeping(work_budget) }
            }
            MajorSliceMode::Idle { work_budget } => {
                if self.phase == MajorGcPhase::Idle || work_budget == 0 {
                    return Ok(0);
                }
                // SAFETY: Advancing active cycle up to `work_budget`.
                unsafe { self.advance_active_major_slice(work_budget) }
            }
            MajorSliceMode::Standard { work_budget } => {
                if work_budget == 0 {
                    return Ok(0);
                }
                if self.phase == MajorGcPhase::Idle {
                    // SAFETY: Caller guarantees `root_slots` are valid at cycle start.
                    let _ = unsafe { self.start_marking_cycle(root_slots)? };
                }
                // SAFETY: Advancing active cycle up to `work_budget`.
                unsafe { self.advance_active_major_slice(work_budget) }
            }
        }
    }

    /// Advances an already-started `Marking` / `Sweeping` cycle by up to `work_budget` blocks.
    ///
    /// # Arguments
    /// * `work_budget` - Maximum blocks to mark and/or sweep.
    ///
    /// # Returns
    /// Work units completed.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on heap invariant failure.
    ///
    /// # Safety
    /// Heap blocks in `self` must be valid.
    unsafe fn advance_active_major_slice(&mut self, work_budget: usize) -> OlangResult<usize> {
        let mut done = 0_usize;
        if self.phase == MajorGcPhase::Marking {
            // SAFETY: Advancing marking on `self.gray_stack`.
            let marked = unsafe { self.advance_marking(work_budget)? };
            done = done.saturating_add(marked);
            if self.gray_stack.is_empty() {
                // SAFETY: Gray stack drained; finalize into sweeping.
                let _ = unsafe { self.finish_marking_into_sweeping()? };
            }
        }
        if self.phase == MajorGcPhase::Sweeping && done < work_budget {
            let rem = work_budget.saturating_sub(done);
            // SAFETY: Advancing sweeping on `self.sweep_cursor`.
            let swept = unsafe { self.advance_sweeping(rem)? };
            done = done.saturating_add(swept);
        }
        Ok(done)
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
        if self.phase == MajorGcPhase::Marking {
            for &slot_ptr in root_slots {
                // SAFETY: Caller guarantees `root_slots` are valid.
                unsafe { self.trace_and_shortcut_slot(slot_ptr)? };
            }
            // SAFETY: Caller is at STW safepoint.
            let _ = unsafe { self.advance_marking(usize::MAX)? };
            let _ = unsafe { self.finish_marking_into_sweeping()? };
        }
        if self.phase == MajorGcPhase::Sweeping {
            // SAFETY: Caller is at STW safepoint.
            let _ = unsafe { self.advance_sweeping(usize::MAX)? };
        }

        // Execute a fresh complete mark + $O(E)$ ephemeron fixed-point + finaliser + sweep cycle
        // verified by compile-time `MajorGcCycle` phantom typestates!
        // SAFETY: Caller guarantees `root_slots` are valid at STW.
        unsafe {
            let mark_cycle = self.start_marking_cycle(root_slots)?;
            let marked = self.advance_marking(usize::MAX)?;
            let remark_cycle = mark_cycle.enter_ephemeron_remark_stw(marked);
            let resurrected = self.finish_marking_into_sweeping()?;
            let sweep_cycle = remark_cycle.enter_concurrent_sweep(resurrected);
            if self.phase == MajorGcPhase::Sweeping {
                let _ = self.advance_sweeping(usize::MAX)?;
            }
            let _idle_cycle = sweep_cycle.finish_into_idle(self.stats.last_swept_blocks);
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

    /// Executes full evacuating `BiBOP` pool compaction (`Gc.compact`): runs a full major collection,
    /// evacuates surviving blocks out of sparse `32 KiB` slabs into dense target slabs with forwarding
    /// headers, rewrites all root/slab/large-block/weak/ephemeron/`Infix_tag` pointers in a single
    /// linear pass, releases emptied `32 KiB` slabs back to the OS, and increments `compactions`.
    ///
    /// # Arguments
    /// * `root_slots` - All live relocateable `*mut u64` root slots across domains and globals.
    ///
    /// # Returns
    /// Updated [`MajorGcStats`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on corrupted headers or OS arena release failure.
    ///
    /// # Safety
    /// Caller must ensure all mutators are paused at STW, all domain slab caches have been released,
    /// and every pointer in `root_slots` is a valid relocateable `*mut u64` slot.
    pub unsafe fn compact(&mut self, root_slots: &[*mut u64]) -> OlangResult<MajorGcStats> {
        let empty_pins = BTreeSet::new();
        // SAFETY: Caller upholds all `compact_with_pinned_slabs` invariants with zero pinned slabs.
        let (stats, _) = unsafe { self.compact_with_pinned_slabs(root_slots, &empty_pins)? };
        Ok(stats)
    }

    /// Executes evacuating `BiBOP` pool compaction while leaving any slab in `pinned_slabs` stationary
    /// as a dense target slab (supporting Bartlett conservative-stack pinning when C/Rust test frames
    /// hold unrooted register copies) and returning `(MajorGcStats, old_to_new_relocations)`.
    ///
    /// # Arguments
    /// * `root_slots` - All live `*mut u64` root slots across domains and globals.
    /// * `pinned_slabs` - Optional set of `32 KiB` slab base addresses kept stationary as target slabs.
    ///
    /// # Returns
    /// Pair `(MajorGcStats, relocation_map)` mapping evacuated `old_field0_addr -> new_field0_addr`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on corrupted headers or OS arena release failure.
    ///
    /// # Safety
    /// Caller must ensure all mutators are paused at STW, all domain slab caches have been released,
    /// and every pointer in `root_slots` is dereferenceable.
    pub unsafe fn compact_with_pinned_slabs(
        &mut self,
        root_slots: &[*mut u64],
        pinned_slabs: &BTreeSet<usize>,
    ) -> OlangResult<(MajorGcStats, BTreeMap<u64, u64>)> {
        // SAFETY: Run full major GC first so dead objects and completely empty slabs are already reclaimed.
        let _ = unsafe { self.collect_full_major(root_slots)? };
        let cycle = MajorGcCycle::<Idle>::new(self.mark_epoch).enter_evacuating_compaction();

        let mut relocations: BTreeMap<u64, u64> = BTreeMap::new();
        let mut emptied_slabs: Vec<usize> = Vec::new();

        for cls in (0..NUM_POOL_SIZE_CLASSES).filter_map(PoolSizeClass::from_index) {
            // SAFETY: Packing sparse movable slabs of `cls` into dense target slabs of `cls`.
            unsafe {
                self.evacuate_sparse_slabs_for_class(
                    cls,
                    pinned_slabs,
                    &mut relocations,
                    &mut emptied_slabs,
                );
            }
        }

        if !relocations.is_empty() {
            for &base in &emptied_slabs {
                let _ = self.slab_bases.remove(&base);
            }
            // SAFETY: Rewriting all root slots, finalizer targets, and surviving heap blocks in one linear pass.
            unsafe { self.rewrite_all_compacted_pointers(root_slots, &relocations)? };
            for base in emptied_slabs {
                let sptr = core::ptr::with_exposed_provenance_mut::<SlabHeader>(base);
                // SAFETY: `base` was completely evacuated and removed from `self.slab_bases`.
                let region = unsafe { (*sptr).backing_region };
                unsafe { self.memory.release_arena(region)? };
            }
            self.rebuild_partial_slab_lists();
            self.refresh_slab_address_bounds();
        }

        let _idle = cycle.finish_compaction_into_idle(relocations.len());
        self.stats.compactions = self.stats.compactions.saturating_add(1);
        let _ = self.compute_heap_stat_snapshot();
        Ok((self.stats, relocations))
    }

    /// Evacuates sparse movable slabs belonging to `cls` into dense target slabs of `cls`.
    ///
    /// # Arguments
    /// * `cls` - Target [`PoolSizeClass`].
    /// * `pinned_slabs` - Stationary slabs eligible only as evacuation destinations.
    /// * `relocations` - Output `old_addr -> new_addr` forwarding map (including `Infix_tag` interior offsets).
    /// * `emptied_slabs` - Output list of completely evacuated `32 KiB` source slab base addresses.
    ///
    /// # Safety
    /// Must run at STW with all domain slab caches released (`claimed_flag == 0`).
    unsafe fn evacuate_sparse_slabs_for_class(
        &mut self,
        cls: PoolSizeClass,
        pinned_slabs: &BTreeSet<usize>,
        relocations: &mut BTreeMap<u64, u64>,
        emptied_slabs: &mut Vec<usize>,
    ) {
        let mut pinned_targets: Vec<usize> = Vec::new();
        let mut movable: Vec<(usize, u16)> = Vec::new();
        for &base in &self.slab_bases {
            let sptr = core::ptr::with_exposed_provenance::<SlabHeader>(base);
            // SAFETY: `base` is a live `SlabHeader`.
            let (s_cls, live, claimed) = unsafe {
                (
                    (*sptr).size_class(),
                    (*sptr).live_slots,
                    (*sptr).claimed_flag,
                )
            };
            if s_cls != cls || claimed != 0 {
                continue;
            }
            if pinned_slabs.contains(&base) {
                pinned_targets.push(base);
            } else {
                movable.push((base, live));
            }
        }
        // Densest slabs first (`b.1.cmp(&a.1)`), sparsest candidate evacuation sources at the tail.
        movable.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let cap = usize::from(cls.slots_per_slab());
        let pinned_free: usize = pinned_targets
            .iter()
            .map(|&b| {
                let p = core::ptr::with_exposed_provenance::<SlabHeader>(b);
                // SAFETY: `b` is a live `SlabHeader`.
                cap.saturating_sub(usize::from(unsafe { (*p).live_slots }))
            })
            .sum();
        let movable_free_prefix: usize = movable
            .iter()
            .map(|&(_, live)| cap.saturating_sub(usize::from(live)))
            .sum();
        let mut total_free_in_all = pinned_free.saturating_add(movable_free_prefix);

        let mut target_chain: Vec<usize> = pinned_targets;
        target_chain.extend(movable.iter().map(|&(b, _)| b));
        let mut dst_cursor = 0_usize;

        while let Some(&(src_base, src_live_u16)) = movable.last() {
            let src_live = usize::from(src_live_u16);
            let src_own_free = cap.saturating_sub(src_live);
            let free_excluding_src = total_free_in_all.saturating_sub(src_own_free);
            if free_excluding_src < src_live {
                break;
            }
            let _ = movable.pop();
            let _ = target_chain.pop();
            // SAFETY: `free_excluding_src >= src_live` guarantees `target_chain` has capacity for every live slot in `src_base`.
            unsafe {
                self.evacuate_all_slots_of_slab(
                    src_base,
                    &target_chain,
                    &mut dst_cursor,
                    relocations,
                );
            }
            total_free_in_all = free_excluding_src.saturating_sub(src_live);
            emptied_slabs.push(src_base);
        }
    }

    /// Evacuates every occupied slot of `src_base` into free slots of `targets`, installing forwarding
    /// headers (`GcColor::Three`) in `src_base` and recording `old -> new` (plus `Infix_tag`) relocations.
    ///
    /// # Arguments
    /// * `src_base` - Source `32 KiB` slab base address being emptied.
    /// * `targets` - Ordered dense target slab base addresses with sufficient combined free slots.
    /// * `dst_cursor` - Current index into `targets`.
    /// * `relocations` - Output `old_addr -> new_addr` map.
    ///
    /// # Safety
    /// `targets` must be disjoint from `src_base` and have combined free space `>= src_base.live_slots`.
    unsafe fn evacuate_all_slots_of_slab(
        &mut self,
        src_base: usize,
        targets: &[usize],
        dst_cursor: &mut usize,
        relocations: &mut BTreeMap<u64, u64>,
    ) {
        let src_ptr = core::ptr::with_exposed_provenance_mut::<SlabHeader>(src_base);
        let mut src_slots: Vec<(u16, *mut u64)> = Vec::new();
        for w_idx in 0..SLAB_BITMAP_WORDS {
            // SAFETY: `src_base` is a live `SlabHeader`.
            let mut occ = unsafe { (*src_ptr).bitmap.occupied_even_bits(w_idx) };
            let word_base = u16::try_from(w_idx.saturating_mul(32)).unwrap_or(0);
            while occ != 0 {
                let bit_pos = occ.trailing_zeros();
                occ &= occ.wrapping_sub(1);
                let slot_idx = word_base.saturating_add(u16::try_from(bit_pos >> 1).unwrap_or(0));
                // SAFETY: `slot_idx` is an occupied slot in `src_ptr`.
                src_slots.push((slot_idx, unsafe { (*src_ptr).slot_header_ptr(slot_idx) }));
            }
        }
        let needed = src_slots.len();
        let mut dst_slots: Vec<*mut u64> = Vec::with_capacity(needed);
        for (idx, &dst_base) in targets.iter().enumerate().skip(*dst_cursor) {
            *dst_cursor = idx;
            let dst_slab = core::ptr::with_exposed_provenance_mut::<SlabHeader>(dst_base);
            // SAFETY: `dst_base` is a live target `SlabHeader`.
            while dst_slots.len() < needed
                && let Some(p) = unsafe { (*dst_slab).try_alloc_slot(SlabSlotState::White) }
            {
                dst_slots.push(p);
            }
            if dst_slots.len() == needed {
                break;
            }
        }

        for ((slot_idx, src_hdr), dst_hdr) in src_slots.into_iter().zip(dst_slots) {
            // SAFETY: Copying occupied slot `slot_idx` from `src_ptr` to disjoint `dst_hdr`.
            unsafe {
                let raw_hdr = src_hdr.read();
                let decoded = DecodedHeader::from_raw(raw_hdr);
                let copy_words = usize::try_from(decoded.wosize_words)
                    .unwrap_or(0)
                    .saturating_add(1);
                core::ptr::copy_nonoverlapping(src_hdr, dst_hdr, copy_words);

                let old_f0 = u64::try_from(src_hdr.add(1).expose_provenance()).unwrap_or(0);
                let new_f0 = u64::try_from(dst_hdr.add(1).expose_provenance()).unwrap_or(0);
                relocations.insert(old_f0, new_f0);
                record_closure_infix_relocations(
                    dst_hdr.add(1),
                    decoded,
                    old_f0,
                    new_f0,
                    relocations,
                );
                if let Some(fin) = self.custom_finalizers.remove(&old_f0) {
                    self.custom_finalizers.insert(new_f0, fin);
                }
                src_hdr.write(decoded.with_color_raw(GcColor::Three));
                src_hdr.add(1).write(new_f0);
                (*src_ptr).bitmap.set_atomic(slot_idx, SlabSlotState::Free);
                (*src_ptr).live_slots = (*src_ptr).live_slots.saturating_sub(1);
            }
        }
    }

    /// Rewrites all `root_slots`, finaliser registrations, inline `Weak`/`Ephemeron` lists, surviving
    /// `BiBOP` slab blocks, and `LargeBlockList` payloads in a single linear pass using `relocations`.
    ///
    /// # Arguments
    /// * `root_slots` - Deduplicated or raw `*mut u64` root slot pointers.
    /// * `relocations` - Map from evacuated `old_addr` to `new_addr`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on malformed block headers.
    ///
    /// # Safety
    /// All pointers in `root_slots` and surviving heap blocks must be valid at STW.
    unsafe fn rewrite_all_compacted_pointers(
        &mut self,
        root_slots: &[*mut u64],
        relocations: &BTreeMap<u64, u64>,
    ) -> OlangResult<()> {
        let mut unique_roots = root_slots.to_vec();
        unique_roots.sort_unstable();
        unique_roots.dedup();
        for slot_ptr in unique_roots {
            // SAFETY: `slot_ptr` is a deduplicated valid root slot.
            let cur = unsafe { slot_ptr.read() };
            if let Some(&new_addr) = relocations.get(&cur) {
                unsafe { slot_ptr.write(new_addr) };
            }
        }
        for reg in &mut self.first_finalisers {
            if let Some(&nw) = relocations.get(&reg.target.raw()) {
                reg.target = RuntimeValue::from_raw(nw);
            }
        }
        for reg in &mut self.last_finalisers {
            if let Some(&nw) = relocations.get(&reg.target.raw()) {
                reg.target = RuntimeValue::from_raw(nw);
            }
        }
        for fin in &mut self.runnable_finalisers {
            if let RunnableFinalizer::FirstPass { target, .. } = fin
                && let Some(&nw) = relocations.get(&target.raw())
            {
                *target = RuntimeValue::from_raw(nw);
            }
        }
        for w_addr in &mut self.weak_blocks {
            if let Some(&nw) = relocations.get(w_addr) {
                *w_addr = nw;
            }
        }
        for e_addr in &mut self.ephemeron_blocks {
            if let Some(&nw) = relocations.get(e_addr) {
                *e_addr = nw;
            }
        }
        let surviving_addrs = self.live_block_addresses();
        for blk_addr in surviving_addrs {
            // SAFETY: `blk_addr` is a live surviving block in `self`.
            unsafe { rewrite_single_block_fields(blk_addr, relocations)? };
        }
        Ok(())
    }

    /// Rebuilds `self.partial_slabs` cleanly from `self.slab_bases` after compaction.
    fn rebuild_partial_slab_lists(&mut self) {
        for plist in &mut self.partial_slabs {
            plist.clear();
        }
        let bases: Vec<usize> = self.slab_bases.iter().copied().collect();
        for base in bases {
            let sptr = core::ptr::with_exposed_provenance::<SlabHeader>(base);
            // SAFETY: `base` is a live `SlabHeader` in `self.slab_bases`.
            let (cls, has_space, claimed) = unsafe {
                (
                    (*sptr).size_class(),
                    (*sptr).has_free_space(),
                    (*sptr).claimed_flag,
                )
            };
            if has_space && claimed == 0 {
                self.partial_list_mut(cls).push(base);
            }
        }
    }
}

/// Atomically updates the 2-bit [`GcColor`] in `blk`'s 64-bit header word while preserving concurrent
/// `tag` updates (such as lock-free inline `Lazy` header CAS) and returning the latest [`DecodedHeader`].
///
/// # Arguments
/// * `blk` - Live mutable heap block [`RuntimeValue`].
/// * `new_color` - Replacement [`GcColor`].
///
/// # Returns
/// Latest [`DecodedHeader`] prior to applying `new_color`.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `blk` is not a valid block pointer.
///
/// # Safety
/// Caller must ensure `blk` is a live writable managed heap block.
unsafe fn set_header_color_atomic(
    blk: RuntimeValue,
    new_color: GcColor,
) -> OlangResult<DecodedHeader> {
    let f0_ptr = blk.as_block_ptr()?;
    // SAFETY: `f0_ptr.sub(1)` is the writable 64-bit header word of `blk`.
    let hdr_u64_ptr = unsafe { f0_ptr.sub(1) };
    // SAFETY: Atomic 64-bit load of `blk`'s header word.
    let prev_raw = unsafe { AtomicU64::from_ptr(hdr_u64_ptr).load(Ordering::Acquire) };
    let decoded = DecodedHeader::from_raw(prev_raw);
    let next_color_byte =
        u8::try_from((decoded.with_color_raw(new_color) >> 8) & 0xFF).unwrap_or(0);
    // SAFETY: Byte offset 1 (little-endian) / 6 (big-endian) holds `color` + immutable low 6 `wosize`
    // bits, completely disjoint from byte 0 / 7 (`tag`).
    let color_byte_ptr = unsafe {
        let hdr_u8 = hdr_u64_ptr.cast::<u8>();
        #[cfg(target_endian = "little")]
        {
            hdr_u8.add(1)
        }
        #[cfg(target_endian = "big")]
        {
            hdr_u8.add(6)
        }
    };
    // SAFETY: Wait-free atomic byte store updating the 2-bit `color` field.
    unsafe { AtomicU8::from_ptr(color_byte_ptr).store(next_color_byte, Ordering::Release) };
    Ok(decoded)
}

/// Records interior `Infix_tag (249)` pointer relocations (`old_f0 + d * 8 -> new_f0 + d * 8`) whenever
/// a `Closure_tag (247)` block containing mutually recursive `Infix_tag` headers is evacuated by `Gc.compact`.
///
/// # Arguments
/// * `dst_f0` - Field-0 pointer of the evacuated `Closure_tag` copy.
/// * `hdr` - [`DecodedHeader`] of the evacuated block.
/// * `old_f0` - Original `Closure_tag` field-0 address.
/// * `new_f0` - New `Closure_tag` field-0 address.
/// * `relocations` - Destination `old -> new` relocation table.
///
/// # Safety
/// `dst_f0` must point to `hdr.wosize_words` valid payload words.
unsafe fn record_closure_infix_relocations(
    dst_f0: *const u64,
    hdr: DecodedHeader,
    old_f0: u64,
    new_f0: u64,
    relocations: &mut BTreeMap<u64, u64>,
) {
    if hdr.tag != BlockTag::Closure {
        return;
    }
    let len = usize::try_from(hdr.wosize_words).unwrap_or(0);
    let mut idx = 1_usize;
    while idx < len {
        // SAFETY: `idx < len` inside `dst_f0`.
        let word = unsafe { dst_f0.add(idx).read() };
        let sub_hdr = DecodedHeader::from_raw(word);
        if sub_hdr.tag == BlockTag::Infix {
            let infix_field_ofs_bytes =
                u64::try_from(idx.saturating_add(1).saturating_mul(8)).unwrap_or(0);
            if sub_hdr.wosize_words.saturating_mul(8) == infix_field_ofs_bytes {
                relocations.insert(
                    old_f0.saturating_add(infix_field_ofs_bytes),
                    new_f0.saturating_add(infix_field_ofs_bytes),
                );
            }
            idx = idx.saturating_add(2);
            continue;
        }
        idx = idx.saturating_add(1);
    }
}

/// Rewrites relocated pointer fields inside a single surviving major-heap block (covering scannable
/// blocks, `Closure_tag`/`Infix_tag` payloads, and inline `Weak`/`Ephemeron` `Abstract_tag` slots).
///
/// # Arguments
/// * `blk_addr` - Field-0 raw address of a surviving major-heap block.
/// * `relocations` - Map from evacuated `old_addr` to `new_addr`.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on malformed block pointer/header.
///
/// # Safety
/// `blk_addr` must address a live surviving block in `MajorHeap`.
unsafe fn rewrite_single_block_fields(
    blk_addr: u64,
    relocations: &BTreeMap<u64, u64>,
) -> OlangResult<()> {
    let blk = RuntimeValue::from_raw(blk_addr);
    // SAFETY: `blk` is a live surviving block.
    let hdr = unsafe { blk.read_header()? };
    let ptr = blk.as_block_ptr()?;
    let len = usize::try_from(hdr.wosize_words).unwrap_or(0);
    if hdr.is_scannable() {
        let mut idx = usize::from(hdr.tag == BlockTag::Closure);
        while idx < len {
            // SAFETY: `idx < len` inside `blk`.
            let fptr = unsafe { ptr.add(idx) };
            let word = unsafe { fptr.read() };
            if hdr.tag == BlockTag::Closure && DecodedHeader::from_raw(word).tag == BlockTag::Infix
            {
                idx = idx.saturating_add(2);
                continue;
            }
            if let Some(&nw) = relocations.get(&word) {
                unsafe { fptr.write(nw) };
            }
            idx = idx.saturating_add(1);
        }
    } else if hdr.tag == BlockTag::AbstractNoScan && len >= 2 {
        // SAFETY: `len >= 2` verified above.
        let magic = unsafe { ptr.read() };
        if magic == WEAK_INLINE_MAGIC_RAW || (magic == EPHEM_INLINE_MAGIC_RAW && len >= 3) {
            let sentinel = ephe_none_sentinel_raw();
            let mut idx = 2_usize;
            while idx < len {
                // SAFETY: `idx < len` inside inline `Weak` / `Ephemeron` block.
                let fptr = unsafe { ptr.add(idx) };
                let word = unsafe { fptr.read() };
                if word != sentinel
                    && let Some(&nw) = relocations.get(&word)
                {
                    unsafe { fptr.write(nw) };
                }
                idx = idx.saturating_add(1);
            }
        }
    }
    Ok(())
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
