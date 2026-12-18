// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `Arc`-chunked persistent copy-on-write heap, mark-and-sweep GC, lossless IEEE-754 numeric
//! conversions, and OCaml 5.5 structural/physical comparison & Murmur3 hashing.

use std::collections::BTreeMap;
use std::sync::Arc;

use olang_rt::compare::{
    FloatNanPolicy, StructuralOrdering, canonical_float_hash_bits, compare_f64, hash_immediate_u30,
    murmur3_hash_bytes,
};

use crate::vm::{
    CallFrame, CapturedContinuation, HandlerEntry, HeapCell, HeapId, LazyState, PostReturnHook,
    ShallowFiberState, VmValue,
};

/// Number of [`HeapSlot`] entries per structural copy-on-write `Arc` heap chunk.
pub const COW_HEAP_CHUNK_LEN: usize = 64;

/// Default allocation count between automatic mark-and-sweep GC cycles.
pub const DEFAULT_GC_THRESHOLD: usize = 512;

/// Starting monotonic ID for user/module generative `exception` and `type +=` constructors.
pub const FIRST_GENERATIVE_EXT_CTOR_ID: u64 = 1_000;

/// Unique runtime identity token stamped onto generative `exception` and `type +=` constructors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExtCtorId(pub u64);

/// Maps well-known pervasive / `Stdlib` / `Effect` / `Sys` exception tags to canonical built-in [`ExtCtorId`]s.
///
/// # Arguments
/// * `tag` - Unqualified exception constructor name.
///
/// # Returns
/// `Some(ExtCtorId)` for built-in standard exceptions, or `None` for user-defined constructors.
#[must_use]
pub fn canonical_builtin_ext_id(tag: &str) -> Option<ExtCtorId> {
    let code = match tag {
        "Not_found" => 1,
        "Division_by_zero" => 2,
        "Invalid_argument" => 3,
        "Failure" => 4,
        "Match_failure" => 5,
        "Assert_failure" => 6,
        "End_of_file" => 7,
        "Exit" => 8,
        "Sys_error" => 9,
        "Out_of_memory" => 10,
        "Stack_overflow" => 11,
        "Undefined_recursive_module" => 12,
        "Unhandled" => 13,
        "Continuation_already_resumed" => 14,
        "Break" => 15,
        "Sys_blocked_io" => 16,
        "Undefined" => 17,
        _ => return None,
    };
    Some(ExtCtorId(code))
}

/// Single slot inside a 64-entry persistent COW chunk of [`CowHeap`].
#[derive(Clone, Debug, PartialEq)]
pub enum HeapSlot {
    /// Live or allocated mutable [`HeapCell`].
    Occupied(HeapCell),
    /// Recycled free-list slot pointing to the next available free slot index.
    Free {
        /// Optional next free slot index in [`CowHeap`].
        next_free: Option<u32>,
    },
}

impl HeapSlot {
    /// Returns `next_free` when `self` is [`HeapSlot::Free`], or `None` when [`HeapSlot::Occupied`].
    ///
    /// # Returns
    /// Next free slot index, if free.
    #[must_use]
    pub const fn next_free_index(&self) -> Option<u32> {
        match self {
            Self::Free { next_free } => *next_free,
            Self::Occupied(_) => None,
        }
    }
}

/// Requested garbage-collection cycle flavor for [`CowHeap::collect_mark_and_sweep`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GcCycleKind {
    /// Automatic allocation-paced collection.
    Automatic,
    /// `Gc.minor ()` collection.
    Minor,
    /// `Gc.major ()` collection.
    Major,
    /// `Gc.full_major ()` double-pass major collection.
    FullMajor,
    /// `Gc.compact ()` major collection plus trailing free-chunk release.
    Compact,
}

/// Cumulative allocation and collection statistics backing `Gc.stat` and `Gc.quick_stat`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GcStats {
    /// Cumulative minor words allocated since VM creation.
    pub minor_words: u64,
    /// Cumulative words promoted from minor to major cycles.
    pub promoted_words: u64,
    /// Cumulative major words allocated.
    pub major_words: u64,
    /// Total minor collections executed.
    pub minor_collections: u64,
    /// Total major collections executed.
    pub major_collections: u64,
    /// Current capacity of allocated heap chunks in machine words.
    pub heap_words: usize,
    /// Number of active 64-slot `Arc` chunks.
    pub heap_chunks: usize,
    /// Estimated word count of live reachable cells as of the last collection.
    pub live_words: usize,
    /// Count of live occupied cells.
    pub live_blocks: usize,
    /// Estimated word count of free recycled slots.
    pub free_words: usize,
    /// Count of recycled free slots on the free list.
    pub free_blocks: usize,
    /// Total heap compactions executed via `Gc.compact`.
    pub compactions: u64,
    /// Peak `heap_words` observed over the VM lifetime.
    pub top_heap_words: usize,
    /// Count of explicitly requested `Gc.major` / `Gc.full_major` / `Gc.compact` runs.
    pub forced_major_collections: u64,
    /// Number of allocations performed since the previous GC cycle.
    pub allocs_since_gc: usize,
    /// Allocation count threshold triggering the next automatic mark-and-sweep cycle.
    pub next_gc_threshold: usize,
}

impl Default for GcStats {
    fn default() -> Self {
        Self {
            minor_words: 0,
            promoted_words: 0,
            major_words: 0,
            minor_collections: 0,
            major_collections: 0,
            heap_words: 0,
            heap_chunks: 0,
            live_words: 0,
            live_blocks: 0,
            free_words: 0,
            free_blocks: 0,
            compactions: 0,
            top_heap_words: 0,
            forced_major_collections: 0,
            allocs_since_gc: 0,
            next_gc_threshold: DEFAULT_GC_THRESHOLD,
        }
    }
}

/// Tunable GC pacing configuration backing `Gc.get ()` and `Gc.set`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GcControl {
    /// Minor heap arena size in words (`262_144` default).
    pub minor_heap_size: i64,
    /// Major heap growth increment (`15` default).
    pub major_heap_increment: i64,
    /// Target free-to-live percentage (`120` default).
    pub space_overhead: i64,
    /// Verbosity bitmask (`0` default).
    pub verbose: i64,
    /// Compaction trigger overhead (`500` default).
    pub max_overhead: i64,
    /// Maximum fiber/call stack words (`134_217_728` default).
    pub stack_limit: i64,
    /// Allocation policy (`2` best-fit default).
    pub allocation_policy: i64,
    /// Smoothing window size (`1` default).
    pub window_size: i64,
    /// Custom block major pacing ratio (`44` default).
    pub custom_major_ratio: i64,
    /// Custom block minor pacing ratio (`100` default).
    pub custom_minor_ratio: i64,
    /// Custom block minor max size (`8_192` default).
    pub custom_minor_max_size: i64,
}

impl Default for GcControl {
    fn default() -> Self {
        Self {
            minor_heap_size: 262_144,
            major_heap_increment: 15,
            space_overhead: 120,
            verbose: 0,
            max_overhead: 500,
            stack_limit: 134_217_728,
            allocation_policy: 2,
            window_size: 1,
            custom_major_ratio: 44,
            custom_minor_ratio: 100,
            custom_minor_max_size: 8_192,
        }
    }
}

/// Structural `Arc`-chunked persistent copy-on-write heap with mark-and-sweep free-list recycling.
///
/// Cloning [`CowHeap`] copies only the outer chunk-pointer vector (`O(chunks)` `Arc` refcount
/// bumps), and mutating a single [`HeapCell`] clones at most one 64-slot chunk via [`Arc::make_mut`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CowHeap {
    /// Fixed 64-slot copy-on-write chunks.
    chunks: Vec<Arc<[HeapSlot; COW_HEAP_CHUNK_LEN]>>,
    /// High-water number of initialized slots (`<= chunks.len() * 64`).
    slot_len: usize,
    /// Head index of the singly linked free list of swept slots.
    free_head: Option<u32>,
    /// Live allocation and collection counters.
    stats: GcStats,
    /// Tunable `Gc.control` configuration.
    control: GcControl,
}

impl CowHeap {
    /// Creates an empty [`CowHeap`].
    ///
    /// # Returns
    /// Fresh [`CowHeap`] with default [`GcStats`] and [`GcControl`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the high-water slot count in the heap.
    ///
    /// # Returns
    /// Active slot upper bound.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.slot_len
    }

    /// Reports whether zero slots have been allocated in this heap.
    ///
    /// # Returns
    /// `true` iff `self.len() == 0`.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.slot_len == 0
    }

    /// Returns the number of allocated 64-slot `Arc` chunks.
    ///
    /// # Returns
    /// Chunk count.
    #[must_use]
    pub const fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Borrows the current [`GcStats`].
    ///
    /// # Returns
    /// Shared reference to [`GcStats`].
    #[must_use]
    pub const fn stats(&self) -> &GcStats {
        &self.stats
    }

    /// Borrows the active [`GcControl`] parameters.
    ///
    /// # Returns
    /// Shared reference to [`GcControl`].
    #[must_use]
    pub const fn control(&self) -> &GcControl {
        &self.control
    }

    /// Updates [`GcControl`] parameters (`Gc.set`).
    ///
    /// # Arguments
    /// * `control` - Replacement [`GcControl`] settings.
    pub const fn set_control(&mut self, control: GcControl) {
        self.control = control;
    }

    /// Overrides the allocation threshold before the next automatic GC cycle (`>= 1`).
    ///
    /// # Arguments
    /// * `threshold` - Desired allocation count between automatic collections.
    pub fn set_gc_threshold(&mut self, threshold: usize) {
        self.stats.next_gc_threshold = threshold.max(1);
    }

    /// Reports whether automatic mark-and-sweep should run before or after an instruction step.
    ///
    /// # Returns
    /// `true` when `allocs_since_gc >= next_gc_threshold`.
    #[must_use]
    pub const fn should_collect(&self) -> bool {
        self.stats.allocs_since_gc >= self.stats.next_gc_threshold
    }

    /// Inspects the raw [`HeapSlot`] (`Occupied` or `Free`) at `idx`.
    ///
    /// # Arguments
    /// * `idx` - Zero-based slot index.
    ///
    /// # Returns
    /// `Some(&HeapSlot)` when `idx < self.len()`, else `None`.
    #[must_use]
    pub fn slot_at(&self, idx: usize) -> Option<&HeapSlot> {
        if idx >= self.slot_len {
            return None;
        }
        let chunk_idx = idx >> 6_u32;
        let in_chunk = idx & 63_usize;
        self.chunks.get(chunk_idx)?.get(in_chunk)
    }

    /// Borrows an occupied [`HeapCell`] at `idx`.
    ///
    /// # Arguments
    /// * `idx` - Zero-based slot index.
    ///
    /// # Returns
    /// `Some(&HeapCell)` if `idx` holds [`HeapSlot::Occupied`], else `None`.
    #[must_use]
    pub fn get(&self, idx: usize) -> Option<&HeapCell> {
        match self.slot_at(idx)? {
            HeapSlot::Occupied(cell) => Some(cell),
            HeapSlot::Free { .. } => None,
        }
    }

    /// Mutably borrows the raw [`HeapSlot`] at `idx`, cloning only its 64-slot `Arc` chunk if shared.
    ///
    /// # Arguments
    /// * `idx` - Zero-based slot index.
    ///
    /// # Returns
    /// `Some(&mut HeapSlot)` when `idx < self.len()`, else `None`.
    fn slot_mut_at(&mut self, idx: usize) -> Option<&mut HeapSlot> {
        if idx >= self.slot_len {
            return None;
        }
        let chunk_idx = idx >> 6_u32;
        let in_chunk = idx & 63_usize;
        let chunk_arc = self.chunks.get_mut(chunk_idx)?;
        Arc::make_mut(chunk_arc).get_mut(in_chunk)
    }

    /// Mutably borrows an occupied [`HeapCell`] at `idx`, cloning only its 64-slot `Arc` chunk if shared.
    ///
    /// # Arguments
    /// * `idx` - Zero-based slot index.
    ///
    /// # Returns
    /// `Some(&mut HeapCell)` if `idx` holds [`HeapSlot::Occupied`], else `None`.
    pub fn get_mut(&mut self, idx: usize) -> Option<&mut HeapCell> {
        match self.slot_mut_at(idx)? {
            HeapSlot::Occupied(cell) => Some(cell),
            HeapSlot::Free { .. } => None,
        }
    }

    /// Mutably borrows the weak slot vector at `idx` when `idx` holds [`HeapCell::WeakArray`].
    ///
    /// # Arguments
    /// * `idx` - Zero-based slot index.
    ///
    /// # Returns
    /// `Some(&mut Vec<Option<VmValue>>)` if `idx` is a live `WeakArray`, else `None`.
    pub fn weak_array_mut(&mut self, idx: usize) -> Option<&mut Vec<Option<VmValue>>> {
        match self.get_mut(idx)? {
            HeapCell::WeakArray(slots) => Some(slots),
            HeapCell::Record(_)
            | HeapCell::Array(_)
            | HeapCell::Bytes(_)
            | HeapCell::Lazy(_)
            | HeapCell::Continuation(_)
            | HeapCell::ShallowContinuation(_)
            | HeapCell::Bigarray(_) => None,
        }
    }

    /// Appends `cell` at the high-water end of the heap (`self.len()`) without consulting `free_head`.
    ///
    /// Preserves direct index predictability when tests seed `snap.heap.push(...)`.
    ///
    /// # Arguments
    /// * `cell` - [`HeapCell`] to append.
    pub fn push(&mut self, cell: HeapCell) {
        let _ = self.append_at_end(cell);
    }

    /// Allocates `cell`, recycling a swept slot from `free_head` in `O(1)` when available.
    ///
    /// # Arguments
    /// * `cell` - [`HeapCell`] to store.
    ///
    /// # Returns
    /// Assigned [`HeapId`].
    pub fn alloc(&mut self, cell: HeapCell) -> HeapId {
        let words = estimate_cell_words(&cell);
        let words_u64 = u64::try_from(words).unwrap_or(1);
        self.stats.minor_words = self.stats.minor_words.saturating_add(words_u64);
        self.stats.allocs_since_gc = self.stats.allocs_since_gc.saturating_add(1);

        if let Some(free_idx_u32) = self.free_head {
            let free_idx = usize::try_from(free_idx_u32).unwrap_or(usize::MAX);
            self.free_head = self.slot_at(free_idx).and_then(HeapSlot::next_free_index);
            let _ = self
                .slot_mut_at(free_idx)
                .map(|slot| *slot = HeapSlot::Occupied(cell));
            self.stats.free_blocks = self.stats.free_blocks.saturating_sub(1);
            self.stats.free_words = self.stats.free_words.saturating_sub(4);
            self.stats.live_blocks = self.stats.live_blocks.saturating_add(1);
            self.stats.live_words = self.stats.live_words.saturating_add(words);
            return HeapId(free_idx_u32);
        }
        self.append_at_end(cell)
    }

    /// Appends `cell` at `self.slot_len`, allocating a new 64-slot `Arc` chunk when needed.
    ///
    /// # Arguments
    /// * `cell` - [`HeapCell`] to append.
    ///
    /// # Returns
    /// Newly assigned [`HeapId`].
    fn append_at_end(&mut self, cell: HeapCell) -> HeapId {
        let words = estimate_cell_words(&cell);
        let idx = self.slot_len;
        let chunk_idx = idx >> 6_u32;
        if chunk_idx >= self.chunks.len() {
            let fresh: [HeapSlot; COW_HEAP_CHUNK_LEN] =
                std::array::from_fn(|_| HeapSlot::Free { next_free: None });
            self.chunks.push(Arc::new(fresh));
            self.stats.heap_chunks = self.chunks.len();
            self.stats.heap_words = self.chunks.len().saturating_mul(256);
            self.stats.top_heap_words = self.stats.top_heap_words.max(self.stats.heap_words);
        }
        self.slot_len = self.slot_len.saturating_add(1);
        let _ = self
            .slot_mut_at(idx)
            .map(|slot| *slot = HeapSlot::Occupied(cell));
        self.stats.live_blocks = self.stats.live_blocks.saturating_add(1);
        self.stats.live_words = self.stats.live_words.saturating_add(words);
        HeapId(u32::try_from(idx).unwrap_or(u32::MAX))
    }

    /// Runs a deterministic mark-and-sweep (and optional compaction) pass from `roots`.
    ///
    /// Clears dead weak references in live [`HeapCell::WeakArray`] cells and links all unreachable
    /// slots onto `self.free_head` so long-running loops execute in bounded `O(live)` memory.
    ///
    /// # Arguments
    /// * `roots` - Directly reachable [`HeapId`] roots gathered from VM frames, stack, handlers, and globals.
    /// * `kind` - [`GcCycleKind`] (`Automatic`, `Minor`, `Major`, `FullMajor`, or `Compact`).
    pub fn collect_mark_and_sweep(&mut self, roots: &[HeapId], kind: GcCycleKind) {
        let marked = self.mark_reachable(roots);
        self.clear_dead_weak_slots(&marked);
        self.sweep_unmarked(&marked);
        if kind == GcCycleKind::Compact {
            self.compact_trailing_free();
            self.stats.compactions = self.stats.compactions.saturating_add(1);
        }
        self.record_collection_counters(kind);
    }

    /// Marks `hid` and pushes it onto `worklist` if `hid` refers to an unmarked occupied slot.
    ///
    /// # Arguments
    /// * `hid` - Candidate [`HeapId`].
    /// * `marked` - Mutable reachability bitmap.
    /// * `worklist` - Gray worklist of newly discovered live [`HeapId`]s.
    fn try_mark_slot(&self, hid: HeapId, marked: &mut [bool], worklist: &mut Vec<HeapId>) {
        let idx = usize::try_from(hid.0).unwrap_or(usize::MAX);
        if let Some(flag) = marked.get_mut(idx)
            && !*flag
            && self.get(idx).is_some()
        {
            *flag = true;
            worklist.push(hid);
        }
    }

    /// Computes the transitive reachability bitmap of `0..self.slot_len` starting from `roots`.
    ///
    /// # Arguments
    /// * `roots` - Root [`HeapId`] slice.
    ///
    /// # Returns
    /// Bitmap `marked` where `marked.get(idx) == Some(&true)` iff slot `idx` is live.
    fn mark_reachable(&self, roots: &[HeapId]) -> Vec<bool> {
        let mut marked = vec![false; self.slot_len];
        let mut worklist: Vec<HeapId> = Vec::with_capacity(roots.len());
        for &hid in roots {
            self.try_mark_slot(hid, &mut marked, &mut worklist);
        }
        while let Some(hid) = worklist.pop() {
            let idx = usize::try_from(hid.0).unwrap_or(usize::MAX);
            let mut children = Vec::new();
            let _ = self
                .get(idx)
                .map(|cell| collect_cell_heap_refs(cell, &mut children));
            for child in children {
                self.try_mark_slot(child, &mut marked, &mut worklist);
            }
        }
        marked
    }

    /// Nulls out any weak slot inside a live [`HeapCell::WeakArray`] pointing to an unmarked [`HeapId`].
    ///
    /// # Arguments
    /// * `marked` - Reachability bitmap produced by [`Self::mark_reachable`].
    fn clear_dead_weak_slots(&mut self, marked: &[bool]) {
        for idx in 0..self.slot_len {
            if marked.get(idx) != Some(&true) {
                continue;
            }
            let needs_clear = matches!(
                self.get(idx),
                Some(HeapCell::WeakArray(slots))
                    if slots.iter().any(|opt| opt.as_ref().is_some_and(|v| value_has_unmarked_root(v, marked)))
            );
            if needs_clear {
                for entry in self.weak_array_mut(idx).into_iter().flatten() {
                    if entry
                        .as_ref()
                        .is_some_and(|v| value_has_unmarked_root(v, marked))
                    {
                        *entry = None;
                    }
                }
            }
        }
    }

    /// Sweeps `0..self.slot_len`, converting unmarked slots to [`HeapSlot::Free`] and rebuilding `free_head`.
    ///
    /// # Arguments
    /// * `marked` - Reachability bitmap.
    fn sweep_unmarked(&mut self, marked: &[bool]) {
        let mut live_blocks: usize = 0;
        let mut live_words: usize = 0;
        let mut free_blocks: usize = 0;
        let mut new_free_head: Option<u32> = None;

        for rev_offset in 0..self.slot_len {
            let idx = self.slot_len.saturating_sub(1).saturating_sub(rev_offset);
            if marked.get(idx) == Some(&true) {
                let words = self.get(idx).map_or(0, estimate_cell_words);
                live_blocks = live_blocks.saturating_add(1);
                live_words = live_words.saturating_add(words);
            } else {
                let desired = HeapSlot::Free {
                    next_free: new_free_head,
                };
                if self.slot_at(idx) != Some(&desired) {
                    let _ = self.slot_mut_at(idx).map(|slot| *slot = desired);
                }
                new_free_head = u32::try_from(idx).ok();
                free_blocks = free_blocks.saturating_add(1);
            }
        }
        self.free_head = new_free_head;
        self.stats.live_blocks = live_blocks;
        self.stats.live_words = live_words;
        self.stats.free_blocks = free_blocks;
        self.stats.free_words = free_blocks.saturating_mul(4);
    }

    /// Releases trailing free slots and unused 64-slot `Arc` chunks during `Gc.compact`.
    fn compact_trailing_free(&mut self) {
        while self.slot_len > 0 {
            let last = self.slot_len.saturating_sub(1);
            if matches!(self.slot_at(last), Some(HeapSlot::Free { .. })) {
                self.slot_len = last;
            } else {
                break;
            }
        }
        let needed_chunks = self.slot_len.saturating_add(63) >> 6_u32;
        self.chunks.truncate(needed_chunks);
        self.stats.heap_chunks = self.chunks.len();
        self.stats.heap_words = self.chunks.len().saturating_mul(256);

        let mut new_head: Option<u32> = None;
        let mut free_blocks: usize = 0;
        for rev_offset in 0..self.slot_len {
            let idx = self.slot_len.saturating_sub(1).saturating_sub(rev_offset);
            if matches!(self.slot_at(idx), Some(HeapSlot::Free { .. })) {
                let _ = self.slot_mut_at(idx).map(|slot| {
                    *slot = HeapSlot::Free {
                        next_free: new_head,
                    }
                });
                new_head = u32::try_from(idx).ok();
                free_blocks = free_blocks.saturating_add(1);
            }
        }
        self.free_head = new_head;
        self.stats.free_blocks = free_blocks;
        self.stats.free_words = free_blocks.saturating_mul(4);
    }

    /// Updates GC cycle counters and adaptive `next_gc_threshold` after a collection.
    ///
    /// # Arguments
    /// * `kind` - Completed [`GcCycleKind`].
    fn record_collection_counters(&mut self, kind: GcCycleKind) {
        let promoted = u64::try_from(self.stats.live_words).unwrap_or(0);
        match kind {
            GcCycleKind::Automatic => {
                self.stats.minor_collections = self.stats.minor_collections.saturating_add(1);
                self.stats.major_collections = self.stats.major_collections.saturating_add(1);
                self.stats.promoted_words = self.stats.promoted_words.saturating_add(promoted);
                self.stats.major_words = self.stats.major_words.saturating_add(promoted);
            }
            GcCycleKind::Minor => {
                self.stats.minor_collections = self.stats.minor_collections.saturating_add(1);
                self.stats.promoted_words = self.stats.promoted_words.saturating_add(promoted);
            }
            GcCycleKind::Major => {
                self.stats.major_collections = self.stats.major_collections.saturating_add(1);
                self.stats.forced_major_collections =
                    self.stats.forced_major_collections.saturating_add(1);
                self.stats.major_words = self.stats.major_words.saturating_add(promoted);
            }
            GcCycleKind::FullMajor | GcCycleKind::Compact => {
                self.stats.minor_collections = self.stats.minor_collections.saturating_add(1);
                self.stats.major_collections = self.stats.major_collections.saturating_add(2);
                self.stats.forced_major_collections =
                    self.stats.forced_major_collections.saturating_add(1);
                self.stats.major_words = self.stats.major_words.saturating_add(promoted);
            }
        }
        self.stats.allocs_since_gc = 0;
        self.stats.next_gc_threshold = self
            .stats
            .live_blocks
            .saturating_mul(2)
            .max(DEFAULT_GC_THRESHOLD);
    }
}

/// Estimates word occupancy of a [`HeapCell`] for `Gc.stat` accounting.
///
/// # Arguments
/// * `cell` - [`HeapCell`] to measure.
///
/// # Returns
/// Estimated word size (`>= 2`).
fn estimate_cell_words(cell: &HeapCell) -> usize {
    match cell {
        HeapCell::Record(m) => m.len().saturating_add(2),
        HeapCell::Array(v) => v.len().saturating_add(2),
        HeapCell::Bytes(b) => (b.len().saturating_add(7) >> 3_u32).saturating_add(2),
        HeapCell::Lazy(_) => 3,
        HeapCell::Continuation(c) => c.frames.len().saturating_add(c.stack.len()).max(4),
        HeapCell::ShallowContinuation(_) => 4,
        HeapCell::Bigarray(ba) => ba.data.len().saturating_add(4),
        HeapCell::WeakArray(w) => w.len().saturating_add(2),
    }
}

/// Checks whether a weak array element directly points to an unmarked [`HeapId`].
///
/// # Arguments
/// * `val` - Stored [`VmValue`].
/// * `marked` - Reachability bitmap.
///
/// # Returns
/// `true` if `val` owns a direct heap handle that was not marked live.
fn value_has_unmarked_root(val: &VmValue, marked: &[bool]) -> bool {
    let direct_hid = match val {
        VmValue::Record(h)
        | VmValue::Array(h)
        | VmValue::Bytes(h)
        | VmValue::Lazy(h)
        | VmValue::Continuation(h)
        | VmValue::ShallowCont(h)
        | VmValue::Object { fields: h, .. } => Some(*h),
        VmValue::Unit
        | VmValue::Bool(_)
        | VmValue::Int(_)
        | VmValue::Int32(_)
        | VmValue::Int64(_)
        | VmValue::Nativeint(_)
        | VmValue::Float(_)
        | VmValue::Char(_)
        | VmValue::String(_)
        | VmValue::Tuple(_)
        | VmValue::Variant { .. }
        | VmValue::ExtCtor { .. }
        | VmValue::ExtVariant { .. }
        | VmValue::Closure { .. }
        | VmValue::Builtin { .. }
        | VmValue::PrintfAccum { .. }
        | VmValue::Module(_) => None,
    };
    direct_hid.is_some_and(|hid| {
        let idx = usize::try_from(hid.0).unwrap_or(usize::MAX);
        marked.get(idx) != Some(&true)
    })
}

/// Appends strong [`HeapId`] references directly reachable from `val` into `out`.
///
/// # Arguments
/// * `val` - Scanned [`VmValue`].
/// * `out` - Output [`HeapId`] collector.
pub fn collect_value_heap_refs(val: &VmValue, out: &mut Vec<HeapId>) {
    match val {
        VmValue::Record(h)
        | VmValue::Array(h)
        | VmValue::Bytes(h)
        | VmValue::Lazy(h)
        | VmValue::Continuation(h)
        | VmValue::ShallowCont(h) => out.push(*h),
        VmValue::Object {
            fields, methods, ..
        } => {
            out.push(*fields);
            for mv in methods.values() {
                collect_value_heap_refs(mv, out);
            }
        }
        VmValue::Tuple(items) => {
            for item in items {
                collect_value_heap_refs(item, out);
            }
        }
        VmValue::Variant {
            payload: Some(p), ..
        }
        | VmValue::ExtVariant {
            payload: Some(p), ..
        } => collect_value_heap_refs(p, out),
        VmValue::Closure {
            captures,
            applied_args,
            ..
        } => {
            for c in captures {
                collect_value_heap_refs(c, out);
            }
            for a in applied_args {
                collect_value_heap_refs(a, out);
            }
        }
        VmValue::Builtin { applied_args, .. } => {
            for a in applied_args {
                collect_value_heap_refs(a, out);
            }
        }
        VmValue::Module(m) => {
            for v in m.values() {
                collect_value_heap_refs(v, out);
            }
        }
        VmValue::Unit
        | VmValue::Bool(_)
        | VmValue::Int(_)
        | VmValue::Int32(_)
        | VmValue::Int64(_)
        | VmValue::Nativeint(_)
        | VmValue::Float(_)
        | VmValue::Char(_)
        | VmValue::String(_)
        | VmValue::Variant { payload: None, .. }
        | VmValue::ExtCtor { .. }
        | VmValue::ExtVariant { payload: None, .. }
        | VmValue::PrintfAccum { .. } => {}
    }
}

/// Appends strong [`HeapId`] references stored inside a [`CallFrame`] into `out`.
///
/// # Arguments
/// * `frame` - Scanned [`CallFrame`].
/// * `out` - Output [`HeapId`] collector.
pub fn collect_frame_heap_refs(frame: &CallFrame, out: &mut Vec<HeapId>) {
    for v in &frame.locals {
        collect_value_heap_refs(v, out);
    }
    for v in &frame.captures {
        collect_value_heap_refs(v, out);
    }
    collect_post_return_hooks_heap_refs(&frame.post_return, out);
}

/// Appends strong [`HeapId`] references stored inside a [`PostReturnHook`] slice into `out`.
///
/// # Arguments
/// * `hooks` - Scanned [`PostReturnHook`] slice.
/// * `out` - Output [`HeapId`] collector.
pub fn collect_post_return_hooks_heap_refs(hooks: &[PostReturnHook], out: &mut Vec<HeapId>) {
    for hook in hooks {
        match hook {
            PostReturnHook::MemoizeLazy(h) => out.push(*h),
            PostReturnHook::UnwrapEffectResult {
                eff_val, cont_id, ..
            } => {
                collect_value_heap_refs(eff_val, out);
                out.push(*cont_id);
            }
            PostReturnHook::UnwrapShallowEffectResult {
                eff_val,
                cont_id,
                shallow_clauses,
            } => {
                collect_value_heap_refs(eff_val, out);
                out.push(*cont_id);
                collect_value_heap_refs(&shallow_clauses.0, out);
                collect_value_heap_refs(&shallow_clauses.1, out);
                collect_value_heap_refs(&shallow_clauses.2, out);
            }
            PostReturnHook::RunObjectInitializers {
                self_obj,
                remaining_inits,
            } => {
                collect_value_heap_refs(self_obj, out);
                for init_fn in remaining_inits {
                    collect_value_heap_refs(init_fn, out);
                }
            }
            PostReturnHook::ApplyRemaining(extra) => {
                for v in extra {
                    collect_value_heap_refs(v, out);
                }
            }
            PostReturnHook::TraceExit(_)
            | PostReturnHook::CompleteEffectBody
            | PostReturnHook::CompleteShallowBody => {}
        }
    }
}

/// Appends strong [`HeapId`] references stored inside a [`HandlerEntry`] into `out`.
///
/// # Arguments
/// * `handler` - Scanned [`HandlerEntry`].
/// * `out` - Output [`HeapId`] collector.
pub fn collect_handler_heap_refs(handler: &HandlerEntry, out: &mut Vec<HeapId>) {
    match handler {
        HandlerEntry::Exception { .. } => {}
        HandlerEntry::Effect {
            retc, exnc, effc, ..
        }
        | HandlerEntry::ShallowEffect {
            retc, exnc, effc, ..
        } => {
            collect_value_heap_refs(retc, out);
            collect_value_heap_refs(exnc, out);
            collect_value_heap_refs(effc, out);
        }
    }
}

/// Appends strong [`HeapId`] references stored inside a [`CapturedContinuation`] into `out`.
///
/// # Arguments
/// * `cont` - Scanned [`CapturedContinuation`].
/// * `out` - Output [`HeapId`] collector.
fn collect_continuation_heap_refs(cont: &CapturedContinuation, out: &mut Vec<HeapId>) {
    for f in &cont.frames {
        collect_frame_heap_refs(f, out);
    }
    for v in &cont.stack {
        collect_value_heap_refs(v, out);
    }
    for h in &cont.handlers {
        collect_handler_heap_refs(h, out);
    }
}

/// Appends strong [`HeapId`] references directly inside `cell` (excluding weak slots of `WeakArray`) into `out`.
///
/// # Arguments
/// * `cell` - Scanned [`HeapCell`].
/// * `out` - Output [`HeapId`] collector.
fn collect_cell_heap_refs(cell: &HeapCell, out: &mut Vec<HeapId>) {
    match cell {
        HeapCell::Record(m) => {
            for v in m.values() {
                collect_value_heap_refs(v, out);
            }
        }
        HeapCell::Array(v) => {
            for elem in v {
                collect_value_heap_refs(elem, out);
            }
        }
        HeapCell::Lazy(LazyState::Unevaluated(v) | LazyState::Evaluated(v)) => {
            collect_value_heap_refs(v, out);
        }
        HeapCell::Continuation(cont) => collect_continuation_heap_refs(cont, out),
        HeapCell::ShallowContinuation(sstate) => match sstate {
            ShallowFiberState::Unstarted(f) => collect_value_heap_refs(f, out),
            ShallowFiberState::Suspended(cont) => collect_continuation_heap_refs(cont, out),
            ShallowFiberState::Consumed => {}
        },
        HeapCell::Bigarray(ba) => {
            for v in &ba.data {
                collect_value_heap_refs(v, out);
            }
        }
        HeapCell::Bytes(_) | HeapCell::WeakArray(_) => {}
    }
}

/// Converts a 64-bit signed integer `n` to IEEE-754 `f64` across the full `i64` range without `as` casts.
///
/// Decomposes `|n|` into upper and lower `u32` halves and performs a single-rounding fused multiply-add.
///
/// # Arguments
/// * `n` - Signed 64-bit integer.
///
/// # Returns
/// Nearest IEEE-754 `f64` representation of `n`.
#[must_use]
pub fn lossless_i64_to_f64(n: i64) -> f64 {
    let mag: u64 = n.unsigned_abs();
    let hi = u32::try_from(mag >> 32_u32).unwrap_or(0);
    let lo = u32::try_from(mag & 0xFFFF_FFFF_u64).unwrap_or(0);
    let abs_f = f64::from(hi).mul_add(4_294_967_296.0_f64, f64::from(lo));
    if n < 0 { -abs_f } else { abs_f }
}

/// Truncates an IEEE-754 `f64` toward zero into a 64-bit signed integer without `as` casts or rounding.
///
/// Decodes `f.to_bits()` sign, 11-bit biased exponent, and 52-bit significand:
/// - `NaN` and `|f| < 1.0` return `0`
/// - `f >= 2^63` (including `+infinity`) clamps to `i64::MAX`
/// - `f <= -2^63` (including `-infinity`) clamps to `i64::MIN`
///
/// # Arguments
/// * `f` - IEEE-754 `f64` value.
///
/// # Returns
/// Truncated-toward-zero `i64`.
#[must_use]
pub fn truncate_f64_to_i64(f: f64) -> i64 {
    if f.is_nan() {
        return 0;
    }
    let bits = f.to_bits();
    let sign_neg = (bits >> 63_u32) != 0;
    let biased_exp = u32::try_from((bits >> 52_u32) & 0x7FF_u64).unwrap_or(0);
    if biased_exp < 1023 {
        return 0;
    }
    let exp = biased_exp.saturating_sub(1023);
    let frac = bits & 0x000F_FFFF_FFFF_FFFF_u64;
    if exp >= 63 {
        return if sign_neg { i64::MIN } else { i64::MAX };
    }
    let mantissa = (1_u64 << 52_u32) | frac;
    let mag = if exp >= 52 {
        mantissa << exp.saturating_sub(52)
    } else {
        mantissa >> 52_u32.saturating_sub(exp)
    };
    let signed = i64::try_from(mag).unwrap_or(i64::MAX);
    if sign_neg {
        signed.wrapping_neg()
    } else {
        signed
    }
}

/// Truncates an IEEE-754 `f64` toward zero into a 32-bit signed integer without `as` casts.
///
/// # Arguments
/// * `f` - IEEE-754 `f64` value.
///
/// # Returns
/// Truncated-toward-zero `i32` clamped to `[i32::MIN, i32::MAX]`.
#[must_use]
pub fn truncate_f64_to_i32(f: f64) -> i32 {
    let wide = truncate_f64_to_i64(f);
    if wide > i64::from(i32::MAX) {
        i32::MAX
    } else if wide < i64::from(i32::MIN) {
        i32::MIN
    } else {
        i32::try_from(wide).unwrap_or(0)
    }
}

/// Marker error raised when structural comparison encounters a closure or continuation value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FunctionalCompareError;

/// Assigns a deterministic structural rank to non-functional [`VmValue`] variants, or returns
/// [`FunctionalCompareError`] on closures, builtins, format accumulators, and continuations.
///
/// # Arguments
/// * `v` - Candidate [`VmValue`].
///
/// # Returns
/// Variant rank byte (`0..=14`).
///
/// # Errors
/// Returns [`FunctionalCompareError`] if `v` is a functional or continuation value.
const fn classify_compare_rank(v: &VmValue) -> Result<u8, FunctionalCompareError> {
    match v {
        VmValue::Closure { .. }
        | VmValue::Builtin { .. }
        | VmValue::PrintfAccum { .. }
        | VmValue::Continuation(_)
        | VmValue::ShallowCont(_) => Err(FunctionalCompareError),
        VmValue::Unit => Ok(0),
        VmValue::Bool(_) => Ok(1),
        VmValue::Int(_) => Ok(2),
        VmValue::Int32(_) => Ok(3),
        VmValue::Int64(_) => Ok(4),
        VmValue::Nativeint(_) => Ok(5),
        VmValue::Char(_) => Ok(6),
        VmValue::Float(_) => Ok(7),
        VmValue::String(_) => Ok(8),
        VmValue::Bytes(_) => Ok(9),
        VmValue::Tuple(_) => Ok(10),
        VmValue::Variant { .. } => Ok(11),
        VmValue::ExtCtor { .. } | VmValue::ExtVariant { .. } => Ok(12),
        VmValue::Record(_) => Ok(13),
        VmValue::Array(_) => Ok(14),
        VmValue::Lazy(_) => Ok(15),
        VmValue::Object { .. } => Ok(16),
        VmValue::Module(_) => Ok(17),
    }
}

/// Compares two [`VmValue`]s structurally under `policy` (`Ieee754` for `=`, `<`, ... vs `TotalOrder` for `compare`).
///
/// Raises [`FunctionalCompareError`] (`Invalid_argument "compare: functional value"`) whenever a
/// closure, builtin, `Printf` accumulator, or delimited continuation is compared.
///
/// # Arguments
/// * `a` - Left [`VmValue`].
/// * `b` - Right [`VmValue`].
/// * `heap` - VM [`CowHeap`].
/// * `policy` - [`FloatNanPolicy`] governing `NaN` comparisons.
///
/// # Returns
/// [`StructuralOrdering`] (`Less`, `Equal`, `Greater`, or `Unordered`).
///
/// # Errors
/// Returns [`FunctionalCompareError`] when comparing functional or continuation values.
pub fn structural_compare(
    a: &VmValue,
    b: &VmValue,
    heap: &CowHeap,
    policy: FloatNanPolicy,
) -> Result<StructuralOrdering, FunctionalCompareError> {
    let ra = classify_compare_rank(a)?;
    let rb = classify_compare_rank(b)?;
    if ra != rb {
        return Ok(StructuralOrdering::from_ordering(ra.cmp(&rb)));
    }
    match (a, b) {
        (VmValue::Unit, VmValue::Unit) => Ok(StructuralOrdering::Equal),
        (VmValue::Bool(x), VmValue::Bool(y)) => Ok(StructuralOrdering::from_ordering(x.cmp(y))),
        (VmValue::Int(x), VmValue::Int(y))
        | (VmValue::Int64(x), VmValue::Int64(y))
        | (VmValue::Nativeint(x), VmValue::Nativeint(y)) => {
            Ok(StructuralOrdering::from_ordering(x.cmp(y)))
        }
        (VmValue::Int32(x), VmValue::Int32(y)) => Ok(StructuralOrdering::from_ordering(x.cmp(y))),
        (VmValue::Char(x), VmValue::Char(y)) => Ok(StructuralOrdering::from_ordering(x.cmp(y))),
        (VmValue::String(x), VmValue::String(y)) => Ok(StructuralOrdering::from_ordering(x.cmp(y))),
        (VmValue::Float(x), VmValue::Float(y)) => Ok(compare_f64(*x, *y, policy)),
        (VmValue::Object { oid: ox, .. }, VmValue::Object { oid: oy, .. }) => {
            Ok(StructuralOrdering::from_ordering(ox.cmp(oy)))
        }
        _ => structural_compare_compound(a, b, heap, policy),
    }
}

/// Compares compound/heap-backed [`VmValue`]s sharing the same rank under `policy`.
///
/// # Arguments
/// * `a` - Left compound [`VmValue`].
/// * `b` - Right compound [`VmValue`].
/// * `heap` - VM [`CowHeap`].
/// * `policy` - [`FloatNanPolicy`].
///
/// # Returns
/// [`StructuralOrdering`].
///
/// # Errors
/// Returns [`FunctionalCompareError`] if a nested element is functional.
fn structural_compare_compound(
    a: &VmValue,
    b: &VmValue,
    heap: &CowHeap,
    policy: FloatNanPolicy,
) -> Result<StructuralOrdering, FunctionalCompareError> {
    match (a, b) {
        (VmValue::Tuple(xs), VmValue::Tuple(ys)) => compare_value_slices(xs, ys, heap, policy),
        (
            VmValue::Variant {
                tag: tx,
                payload: px,
            },
            VmValue::Variant {
                tag: ty,
                payload: py,
            },
        ) => {
            if tx != ty {
                return Ok(StructuralOrdering::from_ordering(tx.cmp(ty)));
            }
            compare_opt_payload(px.as_deref(), py.as_deref(), heap, policy)
        }
        (
            VmValue::ExtVariant {
                id: ix,
                payload: px,
                ..
            },
            VmValue::ExtVariant {
                id: iy,
                payload: py,
                ..
            },
        ) => {
            if ix != iy {
                return Ok(StructuralOrdering::from_ordering(ix.0.cmp(&iy.0)));
            }
            compare_opt_payload(px.as_deref(), py.as_deref(), heap, policy)
        }
        (VmValue::ExtCtor { id: ix, .. }, VmValue::ExtCtor { id: iy, .. }) => {
            Ok(StructuralOrdering::from_ordering(ix.0.cmp(&iy.0)))
        }
        (VmValue::Bytes(bx), VmValue::Bytes(by)) => Ok(compare_heap_bytes(*bx, *by, heap)),
        (VmValue::Record(rx), VmValue::Record(ry)) => compare_heap_records(*rx, *ry, heap, policy),
        (VmValue::Array(ax), VmValue::Array(ay)) => compare_heap_arrays(*ax, *ay, heap, policy),
        (VmValue::Lazy(lx), VmValue::Lazy(ly)) => compare_heap_lazies(*lx, *ly, heap, policy),
        (VmValue::Module(mx), VmValue::Module(my)) => compare_value_maps(mx, my, heap, policy),
        _ => Ok(StructuralOrdering::Equal),
    }
}

/// Compares optional constructor payloads under `policy`.
///
/// # Arguments
/// * `px` - Left optional payload.
/// * `py` - Right optional payload.
/// * `heap` - VM [`CowHeap`].
/// * `policy` - [`FloatNanPolicy`].
///
/// # Returns
/// [`StructuralOrdering`].
///
/// # Errors
/// Returns [`FunctionalCompareError`] on nested functional values.
fn compare_opt_payload(
    px: Option<&VmValue>,
    py: Option<&VmValue>,
    heap: &CowHeap,
    policy: FloatNanPolicy,
) -> Result<StructuralOrdering, FunctionalCompareError> {
    match (px, py) {
        (None, None) => Ok(StructuralOrdering::Equal),
        (None, Some(_)) => Ok(StructuralOrdering::Less),
        (Some(_), None) => Ok(StructuralOrdering::Greater),
        (Some(vx), Some(vy)) => structural_compare(vx, vy, heap, policy),
    }
}

/// Lexicographically compares two `[VmValue]` slices under `policy`.
///
/// # Arguments
/// * `xs` - Left slice.
/// * `ys` - Right slice.
/// * `heap` - VM [`CowHeap`].
/// * `policy` - [`FloatNanPolicy`].
///
/// # Returns
/// [`StructuralOrdering`].
///
/// # Errors
/// Returns [`FunctionalCompareError`] on nested functional values.
fn compare_value_slices(
    xs: &[VmValue],
    ys: &[VmValue],
    heap: &CowHeap,
    policy: FloatNanPolicy,
) -> Result<StructuralOrdering, FunctionalCompareError> {
    for (x, y) in xs.iter().zip(ys.iter()) {
        let ord = structural_compare(x, y, heap, policy)?;
        if ord != StructuralOrdering::Equal {
            return Ok(ord);
        }
    }
    Ok(StructuralOrdering::from_ordering(xs.len().cmp(&ys.len())))
}

/// Lexicographically compares two `BTreeMap<String, VmValue>` maps under `policy`.
///
/// # Arguments
/// * `mx` - Left map.
/// * `my` - Right map.
/// * `heap` - VM [`CowHeap`].
/// * `policy` - [`FloatNanPolicy`].
///
/// # Returns
/// [`StructuralOrdering`].
///
/// # Errors
/// Returns [`FunctionalCompareError`] on nested functional values.
fn compare_value_maps(
    mx: &BTreeMap<String, VmValue>,
    my: &BTreeMap<String, VmValue>,
    heap: &CowHeap,
    policy: FloatNanPolicy,
) -> Result<StructuralOrdering, FunctionalCompareError> {
    for ((kx, vx), (ky, vy)) in mx.iter().zip(my.iter()) {
        if kx != ky {
            return Ok(StructuralOrdering::from_ordering(kx.cmp(ky)));
        }
        let vord = structural_compare(vx, vy, heap, policy)?;
        if vord != StructuralOrdering::Equal {
            return Ok(vord);
        }
    }
    Ok(StructuralOrdering::from_ordering(mx.len().cmp(&my.len())))
}

/// Compares two heap `Bytes` buffers by byte contents.
///
/// # Arguments
/// * `bx` - Left [`HeapId`].
/// * `by` - Right [`HeapId`].
/// * `heap` - VM [`CowHeap`].
///
/// # Returns
/// [`StructuralOrdering`].
fn compare_heap_bytes(bx: HeapId, by: HeapId, heap: &CowHeap) -> StructuralOrdering {
    let ix = usize::try_from(bx.0).unwrap_or(usize::MAX);
    let iy = usize::try_from(by.0).unwrap_or(usize::MAX);
    if let (Some(HeapCell::Bytes(sx)), Some(HeapCell::Bytes(sy))) = (heap.get(ix), heap.get(iy)) {
        StructuralOrdering::from_ordering(sx.cmp(sy))
    } else {
        StructuralOrdering::from_ordering(bx.0.cmp(&by.0))
    }
}

/// Compares two heap `Record` cells structurally under `policy`.
///
/// # Arguments
/// * `rx` - Left [`HeapId`].
/// * `ry` - Right [`HeapId`].
/// * `heap` - VM [`CowHeap`].
/// * `policy` - [`FloatNanPolicy`].
///
/// # Returns
/// [`StructuralOrdering`].
///
/// # Errors
/// Returns [`FunctionalCompareError`] on nested functional values.
fn compare_heap_records(
    rx: HeapId,
    ry: HeapId,
    heap: &CowHeap,
    policy: FloatNanPolicy,
) -> Result<StructuralOrdering, FunctionalCompareError> {
    let ix = usize::try_from(rx.0).unwrap_or(usize::MAX);
    let iy = usize::try_from(ry.0).unwrap_or(usize::MAX);
    if let (Some(HeapCell::Record(fx)), Some(HeapCell::Record(fy))) = (heap.get(ix), heap.get(iy)) {
        compare_value_maps(fx, fy, heap, policy)
    } else {
        Ok(StructuralOrdering::from_ordering(rx.0.cmp(&ry.0)))
    }
}

/// Compares two heap `Array` (or `Bigarray`) cells structurally under `policy`.
///
/// # Arguments
/// * `ax` - Left [`HeapId`].
/// * `ay` - Right [`HeapId`].
/// * `heap` - VM [`CowHeap`].
/// * `policy` - [`FloatNanPolicy`].
///
/// # Returns
/// [`StructuralOrdering`].
///
/// # Errors
/// Returns [`FunctionalCompareError`] on nested functional values.
fn compare_heap_arrays(
    ax: HeapId,
    ay: HeapId,
    heap: &CowHeap,
    policy: FloatNanPolicy,
) -> Result<StructuralOrdering, FunctionalCompareError> {
    let ix = usize::try_from(ax.0).unwrap_or(usize::MAX);
    let iy = usize::try_from(ay.0).unwrap_or(usize::MAX);
    match (heap.get(ix), heap.get(iy)) {
        (Some(HeapCell::Array(sx)), Some(HeapCell::Array(sy))) => {
            compare_value_slices(sx, sy, heap, policy)
        }
        (Some(HeapCell::Bigarray(bx)), Some(HeapCell::Bigarray(by))) => {
            if bx.dims != by.dims {
                return Ok(StructuralOrdering::from_ordering(bx.dims.cmp(&by.dims)));
            }
            compare_value_slices(&bx.data, &by.data, heap, policy)
        }
        _ => Ok(StructuralOrdering::from_ordering(ax.0.cmp(&ay.0))),
    }
}

/// Compares two `Lazy` cells when both are already forced, or raises [`FunctionalCompareError`] on unforced thunks.
///
/// # Arguments
/// * `lx` - Left [`HeapId`].
/// * `ly` - Right [`HeapId`].
/// * `heap` - VM [`CowHeap`].
/// * `policy` - [`FloatNanPolicy`].
///
/// # Returns
/// [`StructuralOrdering`].
///
/// # Errors
/// Returns [`FunctionalCompareError`] on unforced lazy thunks or functional payloads.
fn compare_heap_lazies(
    lx: HeapId,
    ly: HeapId,
    heap: &CowHeap,
    policy: FloatNanPolicy,
) -> Result<StructuralOrdering, FunctionalCompareError> {
    let ix = usize::try_from(lx.0).unwrap_or(usize::MAX);
    let iy = usize::try_from(ly.0).unwrap_or(usize::MAX);
    match (heap.get(ix), heap.get(iy)) {
        (
            Some(HeapCell::Lazy(LazyState::Evaluated(vx))),
            Some(HeapCell::Lazy(LazyState::Evaluated(vy))),
        ) => structural_compare(vx, vy, heap, policy),
        (Some(HeapCell::Lazy(LazyState::Unevaluated(_))), _)
        | (_, Some(HeapCell::Lazy(LazyState::Unevaluated(_)))) => Err(FunctionalCompareError),
        _ => Ok(StructuralOrdering::from_ordering(lx.0.cmp(&ly.0))),
    }
}

/// Evaluates OCaml physical identity (`==`) across immediate scalars, heap handles, and object `oid`s.
///
/// # Arguments
/// * `a` - Left [`VmValue`].
/// * `b` - Right [`VmValue`].
///
/// # Returns
/// `true` iff `a` and `b` share identical immediate representations or heap identity.
#[must_use]
pub fn phys_equal_values(a: &VmValue, b: &VmValue) -> bool {
    match (a, b) {
        (VmValue::Unit, VmValue::Unit) => true,
        (VmValue::Bool(x), VmValue::Bool(y)) => x == y,
        (VmValue::Int(x), VmValue::Int(y))
        | (VmValue::Int64(x), VmValue::Int64(y))
        | (VmValue::Nativeint(x), VmValue::Nativeint(y)) => x == y,
        (VmValue::Int32(x), VmValue::Int32(y)) => x == y,
        (VmValue::Char(x), VmValue::Char(y)) => x == y,
        (
            VmValue::Variant {
                tag: tx,
                payload: None,
            },
            VmValue::Variant {
                tag: ty,
                payload: None,
            },
        ) => tx == ty,
        (VmValue::ExtCtor { id: ix, .. }, VmValue::ExtCtor { id: iy, .. })
        | (
            VmValue::ExtVariant {
                id: ix,
                payload: None,
                ..
            },
            VmValue::ExtVariant {
                id: iy,
                payload: None,
                ..
            },
        ) => ix == iy,
        (VmValue::Object { oid: ox, .. }, VmValue::Object { oid: oy, .. }) => ox == oy,
        (VmValue::Record(x), VmValue::Record(y))
        | (VmValue::Array(x), VmValue::Array(y))
        | (VmValue::Bytes(x), VmValue::Bytes(y))
        | (VmValue::Lazy(x), VmValue::Lazy(y))
        | (VmValue::Continuation(x), VmValue::Continuation(y))
        | (VmValue::ShallowCont(x), VmValue::ShallowCont(y)) => x == y,
        _ => false,
    }
}

/// Computes a seeded 30-bit positive OCaml structural hash (`Hashtbl.seeded_hash` / `Hashtbl.hash`).
///
/// Delegates Murmur3-32 mixing and canonical IEEE-754 float normalization directly to `olang-rt`.
///
/// # Arguments
/// * `seed` - 32-bit hash seed (`0` for `Hashtbl.hash`).
/// * `val` - [`VmValue`] to hash.
/// * `heap` - VM [`CowHeap`].
///
/// # Returns
/// Non-negative 30-bit integer hash matching OCaml `Hashtbl.seeded_hash`.
#[must_use]
pub fn seeded_structural_hash(seed: u32, val: &VmValue, heap: &CowHeap) -> i64 {
    let h = mix_value_hash(seed, val, heap, 0);
    i64::from(h & 0x3FFF_FFFF_u32)
}

/// Recursively mixes `val` into Murmur3 accumulator `acc` up to `depth <= 8`.
///
/// # Arguments
/// * `acc` - Running 32-bit hash state.
/// * `val` - [`VmValue`] node.
/// * `heap` - VM [`CowHeap`].
/// * `depth` - Traversal depth.
///
/// # Returns
/// Updated 32-bit hash state.
fn mix_value_hash(acc: u32, val: &VmValue, heap: &CowHeap, depth: usize) -> u32 {
    if depth > 8 {
        return acc;
    }
    let next_d = depth.saturating_add(1);
    match val {
        VmValue::Unit => hash_immediate_u30(acc, 0),
        VmValue::Bool(b) => hash_immediate_u30(acc, u64::from(*b)),
        VmValue::Char(c) => hash_immediate_u30(acc, u64::from(*c)),
        VmValue::Int(n) | VmValue::Int64(n) | VmValue::Nativeint(n) => {
            murmur3_hash_bytes(acc, &n.to_le_bytes())
        }
        VmValue::Int32(n) => murmur3_hash_bytes(acc, &n.to_le_bytes()),
        VmValue::Float(f) => murmur3_hash_bytes(acc, &canonical_float_hash_bits(*f).to_le_bytes()),
        VmValue::String(s) => murmur3_hash_bytes(acc, s.as_bytes()),
        VmValue::Bytes(hid) => {
            let idx = usize::try_from(hid.0).unwrap_or(usize::MAX);
            if let Some(HeapCell::Bytes(bs)) = heap.get(idx) {
                murmur3_hash_bytes(acc, bs)
            } else {
                hash_immediate_u30(acc, u64::from(hid.0))
            }
        }
        VmValue::Object { oid, .. } => hash_immediate_u30(acc, *oid),
        VmValue::Tuple(items) => {
            let mut h = acc;
            for item in items.iter().take(16) {
                h = mix_value_hash(h, item, heap, next_d);
            }
            h
        }
        VmValue::Variant { tag, payload } => {
            let h = murmur3_hash_bytes(acc, tag.as_bytes());
            payload
                .as_deref()
                .map_or(h, |p| mix_value_hash(h, p, heap, next_d))
        }
        VmValue::ExtCtor { id, .. } => hash_immediate_u30(acc, id.0),
        VmValue::ExtVariant { id, payload, .. } => {
            let h = hash_immediate_u30(acc, id.0);
            payload
                .as_deref()
                .map_or(h, |p| mix_value_hash(h, p, heap, next_d))
        }
        VmValue::Record(hid) => {
            let idx = usize::try_from(hid.0).unwrap_or(usize::MAX);
            let mut h = acc;
            if let Some(HeapCell::Record(m)) = heap.get(idx) {
                for v in m.values().take(16) {
                    h = mix_value_hash(h, v, heap, next_d);
                }
            }
            h
        }
        VmValue::Array(hid) => {
            let idx = usize::try_from(hid.0).unwrap_or(usize::MAX);
            let mut h = acc;
            if let Some(HeapCell::Array(elems)) = heap.get(idx) {
                for v in elems.iter().take(16) {
                    h = mix_value_hash(h, v, heap, next_d);
                }
            }
            h
        }
        VmValue::Lazy(_)
        | VmValue::Continuation(_)
        | VmValue::ShallowCont(_)
        | VmValue::Closure { .. }
        | VmValue::Builtin { .. }
        | VmValue::PrintfAccum { .. }
        | VmValue::Module(_) => acc,
    }
}
