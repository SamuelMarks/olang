// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `DomainMarkStack`, Yuasa SATB barrier queues, tri-color marking slices, and ephemeron cleaning.

use super::{
    EPHEM_INLINE_MAGIC_RAW, EphemeronId, MajorGcPhase, MajorHeap, MarkColor, SlabSlotState,
};
use crate::ports::OsMemoryPort;
use crate::value::{DecodedHeader, RuntimeValue, ephe_none_sentinel_raw};
use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::{BlockTag, GcColor, Wosize};
use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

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

impl<M: OsMemoryPort> MajorHeap<M> {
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
    /// `true` if `addr` is marked `Gray` or `Black` in its `BiBOP` slab bitmap or [`LargeBlockList`](super::LargeBlockList).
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
    /// (`addr & SLAB_ALIGN_MASK`) or [`LargeBlockList`](super::LargeBlockList) fallback, pushing newly shaded blocks onto `out_gray`.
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
        // SAFETY: `ptr` points to `len` payload words of live major block `blk`.
        let infix_limit = unsafe { hdr.closure_infix_scan_limit(ptr) };
        let mut idx = usize::from(hdr.tag == BlockTag::Closure);
        while idx < len {
            // SAFETY: `idx < len` inside `blk`.
            let slot_ptr = unsafe { ptr.add(idx) };
            // SAFETY: Atomic load of 8-byte-aligned field inside `blk`.
            let raw_word = unsafe { AtomicU64::from_ptr(slot_ptr).load(Ordering::Acquire) };
            if DecodedHeader::is_embedded_infix_header_at(raw_word, idx, len, infix_limit) {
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
    pub(super) unsafe fn is_value_marked_live(&self, val: RuntimeValue) -> OlangResult<bool> {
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
    pub(super) unsafe fn converge_ephemerons_fixed_point(&mut self) -> OlangResult<()> {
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
    pub(super) unsafe fn clear_dead_weak_and_ephemerons(&mut self) -> OlangResult<()> {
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
pub(super) unsafe fn set_header_color_atomic(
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
