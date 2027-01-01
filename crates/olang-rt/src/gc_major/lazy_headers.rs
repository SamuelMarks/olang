// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Atomic multicore `Lazy` header claiming, exception caching, finalisers, and cycle drivers.

use super::{
    ConcurrentMarkSatb, CustomFinalizeFn, DomainMarkStack, FinalizerCallbackId, Idle,
    LAZY_CACHED_EXN_SENTINEL_RAW, LAZY_FORCING_DOMAIN_PREFIX, LAZY_POISONED_UNDEFINED_RAW,
    LargeBlockEntry, LazyEvalOutcome, LazyForceMode, MajorGcCycle, MajorGcPhase, MajorGcStats,
    MajorHeap, MajorSliceMode, MarkColor, PoolSizeClass, RegisteredFinalizer, RunnableFinalizer,
    SlabHeader, SlabSlotState, WEAK_INLINE_MAGIC_RAW, WeakArrayId,
};
use crate::domain::{CamlRootsBlock, DomainId, DomainOutcome};
use crate::frametable::StackMapArch;
use crate::gc_minor::{FrametableRegistry, collect_c_local_roots};
use crate::ports::OsMemoryPort;
use crate::value::{DecodedHeader, FORCING_TAG_BYTE, RuntimeValue, ephe_none_sentinel_raw};
use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, Wosize};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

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

impl<M: OsMemoryPort> MajorHeap<M> {
    /// Returns `true` if any scannable blocks allocated directly via [`Self::alloc_shr`] await minor-GC scanning.
    ///
    /// # Returns
    /// `true` when `dirty_direct_shr_blocks` is non-empty.
    #[must_use]
    pub const fn has_dirty_direct_shr_blocks(&self) -> bool {
        !self.dirty_direct_shr_blocks.is_empty()
    }

    /// Returns the number of direct-`alloc_shr` blocks currently queued for minor-GC scanning.
    ///
    /// # Returns
    /// Current length of `dirty_direct_shr_blocks`.
    #[must_use]
    pub const fn dirty_direct_shr_len(&self) -> usize {
        self.dirty_direct_shr_blocks.len()
    }

    /// Truncates `dirty_direct_shr_blocks` back to `len` entries, preserving any pre-existing
    /// dirty major blocks recorded before a batch of known-major-only startup allocations.
    ///
    /// # Arguments
    /// * `len` - Prefix length of pre-existing entries to retain.
    pub fn truncate_dirty_direct_shr_blocks(&mut self, len: usize) {
        self.dirty_direct_shr_blocks.truncate(len);
    }

    /// Checks whether raw 64-bit word `addr` addresses a currently live scannable block in this [`MajorHeap`].
    ///
    /// # Arguments
    /// * `addr` - Candidate 64-bit `RuntimeValue` block address.
    ///
    /// # Returns
    /// `true` if `addr` is a live `BiBOP` slab slot or [`LargeBlockList`](super::LargeBlockList) entry whose header tag is scannable.
    #[must_use]
    pub fn has_scannable_block_raw(&self, addr: u64) -> bool {
        if !self.has_block_raw(addr) {
            return false;
        }
        let base = core::ptr::with_exposed_provenance::<u64>(usize::try_from(addr).unwrap_or(0));
        // SAFETY: `has_block_raw(addr)` guarantees `base.sub(1)` points to a live major-heap block header.
        DecodedHeader::from_raw(unsafe { base.sub(1).read() }).is_scannable()
    }

    /// Prunes swept or non-scannable entries from `dirty_direct_shr_blocks` while retaining live
    /// scannable major-heap blocks that still await minor-GC major-to-young scanning.
    pub(super) fn prune_dead_dirty_direct_shr_blocks(&mut self) {
        let mut kept = Vec::with_capacity(self.dirty_direct_shr_blocks.len());
        for addr in core::mem::take(&mut self.dirty_direct_shr_blocks) {
            if self.has_scannable_block_raw(addr) {
                kept.push(addr);
            }
        }
        self.dirty_direct_shr_blocks = kept;
    }

    /// Drains the list of live scannable blocks allocated directly via [`Self::alloc_shr`] since the last minor scan.
    ///
    /// # Returns
    /// Vector of raw 64-bit `RuntimeValue` block addresses.
    pub fn take_dirty_direct_shr_blocks(&mut self) -> Vec<u64> {
        self.prune_dead_dirty_direct_shr_blocks();
        core::mem::take(&mut self.dirty_direct_shr_blocks)
    }

    /// Commits batched allocation statistics from lock-free [`DomainMajorSlabCache`](super::DomainMajorSlabCache) promotions.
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
