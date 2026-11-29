// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Non-moving size-segregated major GC and OCaml 5.5 pacing slices.
//!
//! Supports `Lazy_tag`/`Forward_tag` shortcutting, `Weak` array clearing, chained `Ephemeron`
//! fixed-point liveness marking, and ordered `Gc.finalise` / `Gc.finalise_last` queues.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, Wosize};

use crate::domain::{DomainId, DomainOutcome};
use crate::ports::{ArenaRegion, OsMemoryPort};
use crate::value::{DecodedHeader, RuntimeValue};

/// Maximum payload word count (`wosize`) served from size-segregated non-moving pools (`32` words).
pub const MAX_POOL_WOSIZE: usize = 32;

/// Number of blocks carved per newly allocated size-class pool chunk (`64` slots per chunk).
const SLOTS_PER_POOL_CHUNK: usize = 64;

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

///Backing storage classification for a non-moving major block.
#[derive(Clone, Copy, Debug)]
enum MajorStorageKind {
    /// Fixed-address slot inside a size-segregated pool chunk (`1 <= class_wosize <= MAX_POOL_WOSIZE`).
    PoolSlot {
        /// Size class word count (`1..=MAX_POOL_WOSIZE`).
        class_wosize: usize,
        /// Header pointer (`field0_ptr.sub(1)`) returned to the class free list upon sweep.
        header_ptr: *mut u64,
    },
    /// Dedicated OS arena backing a large block (`wosize > MAX_POOL_WOSIZE`).
    LargeArena {
        /// Underlying [`ArenaRegion`] released via [`OsMemoryPort::release_arena`] upon sweep.
        region: ArenaRegion,
    },
}

// SAFETY: `MajorStorageKind` raw pointers belong exclusively to the `MajorHeap` arenas and are
// accessed under synchronized `MajorHeap` borrows / STW barriers.
unsafe impl Send for MajorStorageKind {}
// SAFETY: Shared inspection of `MajorStorageKind` does not mutate underlying memory without `&mut MajorHeap`.
unsafe impl Sync for MajorStorageKind {}

/// Optional C finalizer hook invoked when a `Custom_tag` (`255`) block is swept.
pub type CustomFinalizeFn = unsafe extern "C" fn(isize);

/// Metadata tracked for each live major-heap block keyed by its field-0 address (`RuntimeValue::raw()`).
#[derive(Clone, Copy, Debug)]
struct MajorBlockMeta {
    /// Current tri-color mark state.
    color: MarkColor,
    /// Payload word count (`wosize`).
    wosize_words: usize,
    /// Pool slot vs large-block arena backing descriptor.
    storage: MajorStorageKind,
    /// Optional `Custom_tag` C finalizer invoked when swept.
    custom_finalize: Option<CustomFinalizeFn>,
}

/// Size-class pool state managing fixed-address slots for one `class_wosize` (`1..=MAX_POOL_WOSIZE`).
#[derive(Debug, Default)]
struct SizeClassPool {
    /// Backing chunk arenas retained for the lifetime of [`MajorHeap`].
    chunks: Vec<ArenaRegion>,
    /// Free list of header pointers (`*mut u64`) ready for immediate reuse.
    free_headers: Vec<*mut u64>,
}

// SAFETY: `free_headers` point into `chunks` owned by `MajorHeap`.
unsafe impl Send for SizeClassPool {}
// SAFETY: Shared references to `SizeClassPool` do not mutate raw pointers.
unsafe impl Sync for SizeClassPool {}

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

/// Non-moving size-segregated major heap collector parameterized over [`OsMemoryPort`].
#[derive(Debug)]
pub struct MajorHeap<M: OsMemoryPort> {
    /// Underlying OS/simulated arena provider.
    memory: M,
    /// Size-segregated pools keyed by `class_wosize` (`1..=MAX_POOL_WOSIZE`).
    pools: BTreeMap<usize, SizeClassPool>,
    /// Live major blocks keyed by `RuntimeValue::raw()` (`field0` address).
    blocks: BTreeMap<u64, MajorBlockMeta>,
    /// Current incremental collection phase (`Idle`, `Marking`, `Sweeping`).
    phase: MajorGcPhase,
    /// Gray worklist of major block `RuntimeValue`s awaiting field scanning.
    gray_stack: Vec<RuntimeValue>,
    /// Snapshot of `(addr, MajorBlockMeta)` entries queued for incremental sweeping during `MajorGcPhase::Sweeping`.
    sweep_queue: VecDeque<(u64, MajorBlockMeta)>,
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
            pools: BTreeMap::new(),
            blocks: BTreeMap::new(),
            phase: MajorGcPhase::Idle,
            gray_stack: Vec::new(),
            sweep_queue: VecDeque::new(),
            next_special_id: 1,
            weak_arrays: BTreeMap::new(),
            ephemerons: BTreeMap::new(),
            lazy_states: BTreeMap::new(),
            first_finalisers: VecDeque::new(),
            last_finalisers: VecDeque::new(),
            runnable_finalisers: VecDeque::new(),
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

    /// Checks whether `val` is a currently live managed block in this [`MajorHeap`].
    ///
    /// # Arguments
    /// * `val` - Candidate [`RuntimeValue`].
    ///
    /// # Returns
    /// `true` if `val` is registered in `self.blocks`.
    #[must_use]
    pub fn contains_block(&self, val: RuntimeValue) -> bool {
        val.is_block() && self.blocks.contains_key(&val.raw())
    }

    /// Checks whether raw 64-bit word `addr` is a registered live major-heap block address.
    ///
    /// # Arguments
    /// * `addr` - Candidate 64-bit word read from a machine stack frame.
    ///
    /// # Returns
    /// `true` if `addr` is registered in `self.blocks`.
    #[must_use]
    pub fn has_block_raw(&self, addr: u64) -> bool {
        addr.trailing_zeros() >= 3 && self.blocks.contains_key(&addr)
    }

    /// Returns a snapshot of all currently live managed block addresses in `self.blocks`.
    ///
    /// # Returns
    /// Vector of raw 64-bit `RuntimeValue` block addresses.
    #[must_use]
    pub fn live_block_addresses(&self) -> Vec<u64> {
        self.blocks.keys().copied().collect()
    }

    /// Allocates a non-moving major heap block with `wosize` words and `tag`.
    ///
    /// Zero-sized requests (`wosize == 0`) return the preallocated static [`RuntimeValue::atom`].
    /// Blocks Allocated while `phase == MajorGcPhase::Marking` are born `Black` (`GcColor::Two`)
    /// to satisfy the tri-color allocation invariant!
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

        let (born_mark, born_hdr_color) = if self.phase == MajorGcPhase::Marking {
            (MarkColor::Black, GcColor::Two)
        } else {
            (MarkColor::White, GcColor::Zero)
        };
        let header = GcHeaderWord::encode(wosize, born_hdr_color, tag);

        let (header_ptr, storage) = if words_usize <= MAX_POOL_WOSIZE {
            let pool = self.pools.entry(words_usize).or_default();
            let hdr_ptr = if let Some(cached) = pool.free_headers.pop() {
                cached
            } else {
                let stride_words = words_usize.saturating_add(1);
                let chunk_words = stride_words.saturating_mul(SLOTS_PER_POOL_CHUNK);
                let chunk_bytes = chunk_words.saturating_mul(8);
                let chunk = self.memory.allocate_arena(chunk_bytes, 16)?;
                let base_words = chunk.word_ptr();
                let mut slot_i = SLOTS_PER_POOL_CHUNK;
                while slot_i > 1 {
                    slot_i = slot_i.saturating_sub(1);
                    let word_ofs = slot_i.saturating_mul(stride_words);
                    // SAFETY: `word_ofs + stride_words <= chunk_words` inside newly mapped `chunk`.
                    let slot_hdr = unsafe { base_words.add(word_ofs) };
                    pool.free_headers.push(slot_hdr);
                }
                pool.chunks.push(chunk);
                base_words
            };
            (
                hdr_ptr,
                MajorStorageKind::PoolSlot {
                    class_wosize: words_usize,
                    header_ptr: hdr_ptr,
                },
            )
        } else {
            let total_bytes = words_usize.saturating_add(1).saturating_mul(8);
            let region = self.memory.allocate_arena(total_bytes, 16)?;
            (region.word_ptr(), MajorStorageKind::LargeArena { region })
        };

        // SAFETY: `header_ptr` points to a fresh disjoint allocation of `words_usize + 1` words.
        let val = unsafe { RuntimeValue::init_block_at(header_ptr, header, fill_word)? };
        self.blocks.insert(
            val.raw(),
            MajorBlockMeta {
                color: born_mark,
                wosize_words: words_usize,
                storage,
                custom_finalize,
            },
        );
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
        // Resolve `Infix_tag (249)` to its enclosing `Closure_tag (247)` block if needed.
        let base_block = if self.blocks.contains_key(&val.raw()) {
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

        let should_gray = self.blocks.get_mut(&base_block.raw()).is_some_and(|meta| {
            let was_white = meta.color == MarkColor::White;
            if was_white {
                meta.color = MarkColor::Gray;
            }
            was_white
        });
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
            self.blocks.entry(blk.raw()).and_modify(|meta| {
                meta.color = MarkColor::Black;
            });
            // SAFETY: `blk` is a live managed major block popped from `gray_stack`.
            let hdr: DecodedHeader = unsafe { blk.read_header()? };
            // SAFETY: Write `GcColor::Two` (`Black`) into `blk`'s header word.
            unsafe { blk.write_raw_header(hdr.with_color_raw(GcColor::Two))? };

            if hdr.is_scannable() {
                let ptr = blk.as_block_ptr()?;
                let len = usize::try_from(hdr.wosize_words).unwrap_or(0);
                // For `Closure_tag (247)`, word 0 is an untraced code pointer and word 1 is an
                // immediate closure-info word encoding `env_start_word`; trace from `env_start`
                // while handling `Infix_tag` headers embedded inside mutually recursive closures!
                let mut idx = usize::from(hdr.tag == BlockTag::Closure);
                while idx < len {
                    // SAFETY: `idx < len` inside `blk`.
                    let slot_ptr = unsafe { ptr.add(idx) };
                    // SAFETY: `slot_ptr` is within `blk`.
                    let raw_word = unsafe { slot_ptr.read() };
                    let decoded_hdr = DecodedHeader::from_raw(raw_word);
                    if hdr.tag == BlockTag::Closure && decoded_hdr.tag == BlockTag::Infix {
                        // Skip embedded `[Infix_header, code_ptr]` pair (`2` words); the next word
                        // is an immediate closure-info word or environment value!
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
        let target = if self.blocks.contains_key(&resolved.raw()) {
            resolved
        } else {
            // SAFETY: `resolved` is a live block or static atom.
            let hdr = unsafe { resolved.read_header()? };
            if hdr.tag == BlockTag::Infix {
                // SAFETY: `resolved` is a valid `Infix_tag`.
                unsafe { resolved.resolve_enclosing_closure()? }
            } else {
                // Static `Atom` or external block is permanently live.
                return Ok(true);
            }
        };
        Ok(self
            .blocks
            .get(&target.raw())
            .is_some_and(|meta| meta.color != MarkColor::White))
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
            .filter(|addr| {
                self.blocks
                    .get(addr)
                    .is_none_or(|meta| meta.color == MarkColor::White)
            })
            .collect();
        for addr in dead_lazy {
            self.lazy_states.remove(&addr);
        }

        self.sweep_queue = self
            .blocks
            .iter()
            .map(|(&addr, &meta)| (addr, meta))
            .collect();
        self.stats.last_swept_blocks = 0;
        self.phase = MajorGcPhase::Sweeping;
        Ok(())
    }

    /// Sweeps up to `max_blocks` entries from `sweep_queue`.
    ///
    /// Unmarked (`White`) blocks invoke optional `Custom_tag` C finalizers and return their storage
    /// to the size-class pool free list or `OsMemoryPort::release_arena`; surviving (`Black`) blocks
    /// reset their mark color to `White` (`GcColor::Zero`) for the next cycle.
    ///
    /// # Arguments
    /// * `max_blocks` - Maximum blocks to inspect (`usize::MAX` to finish sweeping).
    ///
    /// # Returns
    /// Number of blocks inspected during this sweep step.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if releasing a large-block arena fails.
    ///
    /// # Safety
    /// Swept `White` blocks must have no remaining live mutator references.
    unsafe fn advance_sweeping(&mut self, max_blocks: usize) -> OlangResult<usize> {
        let mut inspected = 0_usize;
        while inspected < max_blocks {
            let Some((addr, meta)) = self.sweep_queue.pop_front() else {
                self.phase = MajorGcPhase::Idle;
                self.stats.major_collections = self.stats.major_collections.saturating_add(1);
                break;
            };
            inspected = inspected.saturating_add(1);

            if meta.color == MarkColor::White {
                self.blocks.remove(&addr);
                self.stats.live_blocks = self.stats.live_blocks.saturating_sub(1);
                self.stats.live_words = self.stats.live_words.saturating_sub(meta.wosize_words);
                self.stats.last_swept_blocks = self.stats.last_swept_blocks.saturating_add(1);

                if let Some(fin_fn) = meta.custom_finalize {
                    let c_val = isize::try_from(addr).unwrap_or(0);
                    // SAFETY: `c_val` is the valid `Custom_tag` block `value` right before reclamation.
                    unsafe { fin_fn(c_val) };
                }

                match meta.storage {
                    MajorStorageKind::PoolSlot {
                        class_wosize,
                        header_ptr,
                    } => {
                        self.pools
                            .entry(class_wosize)
                            .or_default()
                            .free_headers
                            .push(header_ptr);
                    }
                    MajorStorageKind::LargeArena { region } => {
                        // SAFETY: `addr` was unmarked and removed from `self.blocks`.
                        unsafe { self.memory.release_arena(region)? };
                    }
                }
            } else {
                self.blocks.entry(addr).and_modify(|slot_mut| {
                    slot_mut.color = MarkColor::White;
                });
                let blk = RuntimeValue::from_raw(addr);
                // SAFETY: `blk` is a surviving live major block.
                let hdr = unsafe { blk.read_header()? };
                // SAFETY: Reset surviving block header color to `GcColor::Zero` for next cycle.
                unsafe { blk.write_raw_header(hdr.with_color_raw(GcColor::Zero))? };
            }
        }
        if self.sweep_queue.is_empty() && self.phase == MajorGcPhase::Sweeping {
            self.phase = MajorGcPhase::Idle;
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
        Ok(self.stats)
    }
}

impl<M: OsMemoryPort> Drop for MajorHeap<M> {
    fn drop(&mut self) {
        let large_regions: Vec<ArenaRegion> = self
            .blocks
            .values()
            .filter_map(|meta| match meta.storage {
                MajorStorageKind::LargeArena { region } => Some(region),
                MajorStorageKind::PoolSlot { .. } => None,
            })
            .collect();
        self.blocks.clear();
        for region in large_regions {
            // SAFETY: `MajorHeap` is dropping with exclusive `&mut self`.
            let _ = unsafe { self.memory.release_arena(region) };
        }
        for pool in self.pools.values_mut() {
            pool.free_headers.clear();
            for chunk in pool.chunks.drain(..) {
                // SAFETY: All pool slots belong to `MajorHeap` which is now dropping.
                let _ = unsafe { self.memory.release_arena(chunk) };
            }
        }
    }
}
