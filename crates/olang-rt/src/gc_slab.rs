// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Size-segregated `32 KiB` `BiBOP` slabs, inline 2-bit mark bitmaps, and thread-local domain caches.
//!
//! Replaces per-object `BTreeMap<u64, MajorBlockMeta>` metadata for small and medium major-heap
//! blocks (`1..=128` payload words) with `32 KiB`-aligned [`SlabHeader`](crate::gc_slab::SlabHeader) arenas carrying inline
//! 2-bit [`SlabMarkBitmap`](crate::gc_slab::SlabMarkBitmap) bitmaps (`Free` / `White` / `Gray` / `Black`), $O(1)$ bit-indexed marking
//! (`addr & SLAB_ALIGN_MASK`), word-parallel `u64::trailing_zeros` sweeping, empty-slab reclamation,
//! per-domain [`DomainMajorSlabCache`](crate::gc_slab::DomainMajorSlabCache) lock-free slot allocation, and [`LargeBlockList`](crate::gc_slab::LargeBlockList) fallback
//! strictly for blocks exceeding [`MAX_POOL_WOSIZE`](crate::gc_slab::MAX_POOL_WOSIZE) (`> 128` words).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use olang_error::OlangResult;
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, Wosize};

use crate::gc_major::{CustomFinalizeFn, MarkColor, SatbBarrierMode};
use crate::ports::ArenaRegion;
use crate::value::RuntimeValue;

/// Maximum payload word count (`wosize`) served from `BiBOP` `32 KiB` slabs (`128` words = `1 KiB`).
pub const MAX_POOL_WOSIZE: usize = 128;

/// Byte size and power-of-two alignment of every `BiBOP` major-heap slab (`32 KiB` = `32,768` bytes).
pub const SLAB_SIZE_BYTES: usize = 32 * 1024;

/// Bitmask (`!0x7FFF`) rounding any interior slot address down to its enclosing [`SlabHeader`].
pub const SLAB_ALIGN_MASK: usize = !(SLAB_SIZE_BYTES - 1);

/// Number of 64-bit words in one `32 KiB` slab (`4,096` words).
const SLAB_TOTAL_WORDS: usize = SLAB_SIZE_BYTES / 8;

/// Number of 64-bit words occupied by [`SlabHeader`] at the base of a slab (`74` words = `592` bytes).
pub const SLAB_HEADER_WORDS: usize = 74;

/// Number of 64-bit words in [`SlabMarkBitmap`] (`64` words = `2,048` 2-bit slot states).
pub const SLAB_BITMAP_WORDS: usize = 64;

/// Total number of size-segregated [`PoolSizeClass`] buckets covering `1..=128` words (`22`).
pub const NUM_POOL_SIZE_CLASSES: usize = 22;

/// Sentinel `u16` index indicating an empty intrusive slab freelist.
pub const EMPTY_SLAB_FREELIST: u16 = u16::MAX;

/// Validation magic word stored at offset `0` of every initialized [`SlabHeader`] (`"OLANGSLB"`).
const SLAB_HEADER_MAGIC: u64 = 0x4F4C_414E_4753_4C42;

/// Even-bit mask (`0b0101...01`) isolating low bits of all 32 2-bit slots inside a `u64` bitmap word.
const EVEN_TWO_BIT_MASK: u64 = 0x5555_5555_5555_5555;

/// Canonical maximum payload word counts (`wosize`) for each of the `22` [`PoolSizeClass`] buckets.
const CLASS_SLOT_WOSIZES: [usize; NUM_POOL_SIZE_CLASSES] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 24, 32, 48, 64, 96, 128,
];

/// Validated size-segregated `BiBOP` pool class covering `1..=128` payload words (`0..22`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PoolSizeClass(u8);

impl PoolSizeClass {
    /// Classifies a non-zero payload word count (`wosize_words`) into `Some(PoolSizeClass)` when
    /// `1 <= wosize_words <= MAX_POOL_WOSIZE`, or `None` for atoms (`0`) and large blocks (`> 128`).
    ///
    /// # Arguments
    /// * `wosize_words` - Requested block payload word count.
    ///
    /// # Returns
    /// `Some(PoolSizeClass)` for small/medium blocks, or `None` when `0` or `> 128`.
    #[must_use]
    pub const fn from_wosize(wosize_words: usize) -> Option<Self> {
        match wosize_words {
            1..=16 => {
                let [b0, ..] = wosize_words.to_le_bytes();
                Some(Self(b0.saturating_sub(1)))
            }
            17..=24 => Some(Self(16)),
            25..=32 => Some(Self(17)),
            33..=48 => Some(Self(18)),
            49..=64 => Some(Self(19)),
            65..=96 => Some(Self(20)),
            97..=128 => Some(Self(21)),
            _ => None,
        }
    }

    /// Reconstructs a [`PoolSizeClass`] from a validated `0..NUM_POOL_SIZE_CLASSES` index.
    ///
    /// # Arguments
    /// * `idx` - Zero-based class index (`0..22`).
    ///
    /// # Returns
    /// `Some(PoolSizeClass)` when `idx < NUM_POOL_SIZE_CLASSES`.
    #[must_use]
    pub const fn from_index(idx: usize) -> Option<Self> {
        if idx < NUM_POOL_SIZE_CLASSES {
            let [b0, ..] = idx.to_le_bytes();
            Some(Self(b0))
        } else {
            None
        }
    }

    /// Returns the zero-based class index (`0..NUM_POOL_SIZE_CLASSES`).
    ///
    /// # Returns
    /// Zero-based index into per-class arrays.
    #[must_use]
    pub fn index(self) -> usize {
        usize::from(self.0)
    }

    /// Returns the maximum payload word capacity (`wosize`) of each slot in this size class.
    ///
    /// # Returns
    /// Slot payload capacity in 64-bit words (`1..=128`).
    #[must_use]
    pub fn slot_wosize(self) -> usize {
        CLASS_SLOT_WOSIZES
            .get(usize::from(self.0))
            .copied()
            .unwrap_or(MAX_POOL_WOSIZE)
    }

    /// Returns the slot stride in 64-bit words (`1` header word + `slot_wosize` payload words).
    ///
    /// # Returns
    /// Total 64-bit words per slot (`2..=129`).
    #[must_use]
    pub fn stride_words(self) -> usize {
        self.slot_wosize().saturating_add(1)
    }

    /// Returns the total number of slots carved inside one `32 KiB` `BiBOP` slab for this class.
    ///
    /// # Returns
    /// Slot capacity (`31..=2,014`).
    #[must_use]
    pub fn slots_per_slab(self) -> u16 {
        let usable_words = SLAB_TOTAL_WORDS.saturating_sub(SLAB_HEADER_WORDS);
        let raw_slots = usable_words.checked_div(self.stride_words()).unwrap_or(0);
        u16::try_from(raw_slots).unwrap_or(0)
    }
}

/// 2-bit per-slot occupancy and tri-color mark state stored inline in [`SlabMarkBitmap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlabSlotState {
    /// Unallocated slot (`0b00`).
    Free,
    /// Allocated unmarked slot (`0b01`, swept if still `White` when marking finishes).
    White,
    /// Reachable slot queued on `gray_stack` (`0b10`).
    Gray,
    /// Reachable slot whose scannable fields have been traversed (`0b11`).
    Black,
}

impl SlabSlotState {
    /// Encodes `self` into its 2-bit integer representation (`0..=3`).
    ///
    /// # Returns
    /// 2-bit code (`0` = `Free`, `1` = `White`, `2` = `Gray`, `3` = `Black`).
    #[must_use]
    pub const fn to_bits(self) -> u64 {
        match self {
            Self::Free => 0,
            Self::White => 1,
            Self::Gray => 2,
            Self::Black => 3,
        }
    }

    /// Decodes the low 2 bits of `bits` into a [`SlabSlotState`].
    ///
    /// # Arguments
    /// * `bits` - Raw word whose low 2 bits encode a slot state.
    ///
    /// # Returns
    /// Decoded [`SlabSlotState`].
    #[must_use]
    pub const fn from_bits(bits: u64) -> Self {
        match bits & 0b11 {
            0 => Self::Free,
            1 => Self::White,
            2 => Self::Gray,
            _ => Self::Black,
        }
    }
}

/// Inline 512-byte bitmap storing 2 bits ([`SlabSlotState`]) for up to `2,048` slots per slab.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SlabMarkBitmap {
    /// `64` 64-bit words (`32` 2-bit slots per word).
    pub words: [u64; SLAB_BITMAP_WORDS],
}

impl SlabMarkBitmap {
    /// Creates an all-`Free` (`0`) [`SlabMarkBitmap`].
    ///
    /// # Returns
    /// Zeroed [`SlabMarkBitmap`].
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            words: [0_u64; SLAB_BITMAP_WORDS],
        }
    }

    /// Reads the [`SlabSlotState`] of `slot_idx` using an atomic `Acquire` load.
    ///
    /// # Arguments
    /// * `slot_idx` - Zero-based slot index (`< 2,048`).
    ///
    /// # Returns
    /// Current [`SlabSlotState`] (`Free` if `slot_idx >= 2,048`).
    #[must_use]
    pub fn get(&self, slot_idx: u16) -> SlabSlotState {
        let word_idx = usize::from(slot_idx >> 5);
        let shift = u32::from((slot_idx & 31) << 1);
        let word = self.words.get(word_idx).map_or(0, |slot_ref| {
            // SAFETY: `slot_ref` is an 8-byte-aligned `u64` inside `self.words` valid for `&self`.
            let atomic = unsafe { AtomicU64::from_ptr(core::ptr::from_ref(slot_ref).cast_mut()) };
            atomic.load(Ordering::Acquire)
        });
        SlabSlotState::from_bits(word >> shift)
    }

    /// Atomically updates `slot_idx` to `state` without disturbing neighboring 2-bit slots in the same word.
    ///
    /// # Arguments
    /// * `slot_idx` - Zero-based slot index (`< 2,048`).
    /// * `state` - Replacement [`SlabSlotState`].
    pub fn set(&mut self, slot_idx: u16, state: SlabSlotState) {
        self.set_atomic(slot_idx, state);
    }

    /// Atomically updates `slot_idx` to `state` via shared `&self` compare-and-exchange so concurrent
    /// markers and lock-free thread-local slab allocators never race on shared 64-bit bitmap words.
    ///
    /// # Arguments
    /// * `slot_idx` - Zero-based slot index (`< 2,048`).
    /// * `state` - Replacement [`SlabSlotState`].
    pub fn set_atomic(&self, slot_idx: u16, state: SlabSlotState) {
        let word_idx = usize::from(slot_idx >> 5);
        let shift = u32::from((slot_idx & 31) << 1);
        let Some(slot_ref) = self.words.get(word_idx) else {
            return;
        };
        // SAFETY: `slot_ref` is an 8-byte-aligned `u64` inside `self.words`.
        let atomic = unsafe { AtomicU64::from_ptr(core::ptr::from_ref(slot_ref).cast_mut()) };
        match state {
            SlabSlotState::Free => {
                let _ = atomic.fetch_and(!(0b11_u64 << shift), Ordering::AcqRel);
            }
            SlabSlotState::Black => {
                let _ = atomic.fetch_or(0b11_u64 << shift, Ordering::AcqRel);
            }
            SlabSlotState::White => {
                let _ = atomic.fetch_or(0b01_u64 << shift, Ordering::AcqRel);
                let _ = atomic.fetch_and(!(0b10_u64 << shift), Ordering::AcqRel);
            }
            SlabSlotState::Gray => {
                let _ = atomic.fetch_or(0b10_u64 << shift, Ordering::AcqRel);
                let _ = atomic.fetch_and(!(0b01_u64 << shift), Ordering::AcqRel);
            }
        }
    }

    /// Atomically transitions `slot_idx` from `White` to `Gray`.
    ///
    /// # Arguments
    /// * `slot_idx` - Target slot index.
    ///
    /// # Returns
    /// `true` iff `slot_idx` was `White` and this caller won the atomic transition to `Gray`.
    pub fn shade_white_to_gray(&mut self, slot_idx: u16) -> bool {
        self.shade_white_to_gray_atomic(slot_idx)
    }

    /// Atomically transitions `slot_idx` from `White` (`0b01`) to `Gray` (`0b10`) via shared `&self`
    /// compare-and-exchange so concurrent per-domain markers enqueue each reachable block at most once.
    ///
    /// # Arguments
    /// * `slot_idx` - Target slot index (`< 2,048`).
    ///
    /// # Returns
    /// `true` iff `slot_idx` was `White` and this thread atomically transitioned it to `Gray`.
    #[must_use]
    pub fn shade_white_to_gray_atomic(&self, slot_idx: u16) -> bool {
        let word_idx = usize::from(slot_idx >> 5);
        let shift = u32::from((slot_idx & 31) << 1);
        let Some(slot_ref) = self.words.get(word_idx) else {
            return false;
        };
        // SAFETY: `slot_ref` is an 8-byte-aligned `u64` inside `self.words`.
        let atomic = unsafe { AtomicU64::from_ptr(core::ptr::from_ref(slot_ref).cast_mut()) };
        let clear_mask = !(0b11_u64 << shift);
        let gray_bits = SlabSlotState::Gray.to_bits() << shift;
        let mut cur = atomic.load(Ordering::Acquire);
        loop {
            if SlabSlotState::from_bits(cur >> shift) != SlabSlotState::White {
                return false;
            }
            let next = (cur & clear_mask) | gray_bits;
            match atomic.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Computes the even-bit occupancy mask for bitmap word `word_idx` where bit `2 * k` is `1`
    /// iff sub-slot `k` (`0..32`) is non-`Free` (`White`, `Gray`, or `Black`).
    ///
    /// Enables word-parallel `u64::trailing_zeros` iteration (`sub_slot = occ.trailing_zeros() >> 1`).
    ///
    /// # Arguments
    /// * `word_idx` - Bitmap word index (`0..64`).
    ///
    /// # Returns
    /// Even-bit occupancy mask (`0` when all 32 slots in `word_idx` are `Free`).
    #[must_use]
    pub fn occupied_even_bits(&self, word_idx: usize) -> u64 {
        let w = self.words.get(word_idx).map_or(0, |slot_ref| {
            // SAFETY: `slot_ref` is an 8-byte-aligned `u64` inside `self.words`.
            let atomic = unsafe { AtomicU64::from_ptr(core::ptr::from_ref(slot_ref).cast_mut()) };
            atomic.load(Ordering::Acquire)
        });
        let lo = w & EVEN_TWO_BIT_MASK;
        let hi = (w >> 1) & EVEN_TWO_BIT_MASK;
        lo | hi
    }
}

/// `592`-byte (`74`-word) `BiBOP` header placed at offset `0` (`addr & SLAB_ALIGN_MASK`) of every `32 KiB` slab.
#[repr(C)]
#[derive(Debug)]
pub struct SlabHeader {
    /// Validation magic constant (`SLAB_HEADER_MAGIC`).
    pub magic: u64,
    /// `PoolSizeClass::index()` (`0..22`).
    pub class_idx: u16,
    /// Total slot capacity of this slab (`slots_per_slab`).
    pub capacity_slots: u16,
    /// Number of currently allocated (non-`Free`) slots in this slab.
    pub live_slots: u16,
    /// Monotonic bump cursor for never-yet-allocated trailing slots (`0..=capacity_slots`).
    pub bump_cursor: u16,
    /// Head slot index of the intrusive recycled-slot freelist (`EMPTY_SLAB_FREELIST` when empty).
    pub free_head: u16,
    /// Slot stride in 64-bit words (`slot_wosize + 1`).
    pub stride_words: u16,
    /// `1` while exclusively claimed by a domain's [`DomainMajorSlabCache`], `0` otherwise.
    pub claimed_flag: u16,
    /// Reserved alignment padding word keeping `slab_base_addr` 8-byte aligned.
    pub reserved_pad: u16,
    /// Exact `32 KiB`-aligned base address of this slab.
    pub slab_base_addr: u64,
    /// Backing OS/simulated [`ArenaRegion`] released when this slab is unmapped.
    pub backing_region: ArenaRegion,
    /// Inline 2-bit-per-slot occupancy and tri-color mark bitmap.
    pub bitmap: SlabMarkBitmap,
}

impl SlabHeader {
    /// Initializes a fresh [`SlabHeader`] in place at the start of a `32 KiB`-aligned `region`.
    ///
    /// # Arguments
    /// * `region` - Newly allocated `32 KiB` [`ArenaRegion`] aligned to [`SLAB_SIZE_BYTES`].
    /// * `class` - Target [`PoolSizeClass`].
    ///
    /// # Returns
    /// Mutable pointer to the initialized [`SlabHeader`] at `region.word_ptr()`.
    ///
    /// # Safety
    /// Caller must ensure `region` is a valid, exclusively owned arena of at least `SLAB_SIZE_BYTES`
    /// bytes aligned to `SLAB_SIZE_BYTES`.
    #[must_use]
    pub unsafe fn init_in_region(region: ArenaRegion, class: PoolSizeClass) -> *mut Self {
        let hdr_ptr = region.word_ptr().cast::<Self>();
        let base_u64 = u64::try_from(region.word_ptr().expose_provenance()).unwrap_or(0);
        // SAFETY: `region` has `32,768 >= 544` bytes and `32,768 >= 8` alignment.
        unsafe {
            hdr_ptr.write(Self {
                magic: SLAB_HEADER_MAGIC,
                class_idx: u16::try_from(class.index()).unwrap_or(0),
                capacity_slots: class.slots_per_slab(),
                live_slots: 0,
                bump_cursor: 0,
                free_head: EMPTY_SLAB_FREELIST,
                stride_words: u16::try_from(class.stride_words()).unwrap_or(2),
                claimed_flag: 0,
                reserved_pad: 0,
                slab_base_addr: base_u64,
                backing_region: region,
                bitmap: SlabMarkBitmap::zeroed(),
            });
        }
        hdr_ptr
    }

    /// Returns the [`PoolSizeClass`] of this slab.
    ///
    /// # Returns
    /// Owning [`PoolSizeClass`].
    #[must_use]
    pub fn size_class(&self) -> PoolSizeClass {
        PoolSizeClass::from_index(usize::from(self.class_idx)).unwrap_or(PoolSizeClass(0))
    }

    /// Computes the mutable `*mut u64` block-header word address for `slot_idx`.
    ///
    /// # Arguments
    /// * `slot_idx` - Valid slot index (`< self.capacity_slots`).
    ///
    /// # Returns
    /// Pointer to the 64-bit OCaml header word of `slot_idx`.
    ///
    /// # Safety
    /// `self` must reside inside a live `32 KiB` slab arena and `slot_idx < self.capacity_slots`.
    pub unsafe fn slot_header_ptr(&mut self, slot_idx: u16) -> *mut u64 {
        let base_words = core::ptr::from_mut(self).cast::<u64>();
        let word_ofs = SLAB_HEADER_WORDS
            .saturating_add(usize::from(slot_idx).saturating_mul(usize::from(self.stride_words)));
        // SAFETY: `68 + slot_idx * stride_words + stride_words <= 4,096` inside the `32 KiB` slab.
        unsafe { base_words.add(word_ofs) }
    }

    /// Allocates slot `0` of a freshly initialized empty slab and marks it `born_state`.
    ///
    /// # Arguments
    /// * `born_state` - Initial [`SlabSlotState`] (`White` or `Black`).
    ///
    /// # Returns
    /// Pointer to slot `0`'s OCaml header word.
    ///
    /// # Safety
    /// `self` must be a freshly initialized empty [`SlabHeader`] (`live_slots == 0 && bump_cursor == 0`).
    #[must_use]
    pub unsafe fn alloc_first_slot_in_fresh(&mut self, born_state: SlabSlotState) -> *mut u64 {
        self.bump_cursor = 1;
        self.live_slots = 1;
        self.bitmap.set(0, born_state);
        // SAFETY: Every `PoolSizeClass` has `capacity_slots >= 31 > 0`.
        unsafe { self.slot_header_ptr(0) }
    }

    /// Allocates one slot from a slab known to satisfy [`Self::has_free_space`] (`partial_slabs` invariant).
    ///
    /// # Arguments
    /// * `born_state` - Initial [`SlabSlotState`] (`White` or `Black`).
    ///
    /// # Returns
    /// Pointer to the allocated slot's OCaml header word.
    ///
    /// # Safety
    /// `self` must reside inside a live `32 KiB` slab with `self.has_free_space() == true`.
    #[must_use]
    pub unsafe fn alloc_slot_nonfull(&mut self, born_state: SlabSlotState) -> *mut u64 {
        let slot_idx = if self.free_head == EMPTY_SLAB_FREELIST {
            let idx = self.bump_cursor;
            self.bump_cursor = self.bump_cursor.saturating_add(1);
            idx
        } else {
            let idx = self.free_head;
            // SAFETY: `idx < capacity_slots` was pushed by `recycle_swept_slot`.
            let hdr_ptr = unsafe { self.slot_header_ptr(idx) };
            // SAFETY: Free slot headers store the next `u16` freelist index.
            let next_raw = unsafe { hdr_ptr.read() };
            self.free_head = u16::try_from(next_raw).unwrap_or(EMPTY_SLAB_FREELIST);
            idx
        };
        self.live_slots = self.live_slots.saturating_add(1);
        self.bitmap.set(slot_idx, born_state);
        // SAFETY: `slot_idx < self.capacity_slots`.
        unsafe { self.slot_header_ptr(slot_idx) }
    }

    /// Allocates one free slot from this slab (intrusive freelist first, then bump cursor),
    /// marking it `born_state` in `self.bitmap`.
    ///
    /// # Arguments
    /// * `born_state` - Initial [`SlabSlotState`] (`White` normally, `Black` during `Marking`).
    ///
    /// # Returns
    /// `Some(*mut u64)` pointing to the slot's header word, or `None` when the slab is full.
    ///
    /// # Safety
    /// `self` must reside inside a live `32 KiB` slab arena with exclusive mutation access.
    pub unsafe fn try_alloc_slot(&mut self, born_state: SlabSlotState) -> Option<*mut u64> {
        if !self.has_free_space() {
            return None;
        }
        // SAFETY: `self.has_free_space()` was verified above.
        Some(unsafe { self.alloc_slot_nonfull(born_state) })
    }

    /// Recycles dead slot `slot_idx` into the slab's intrusive freelist and clears its bitmap bits to `Free`.
    ///
    /// # Arguments
    /// * `slot_idx` - Occupied slot index (`< self.capacity_slots`) being swept.
    ///
    /// # Returns
    /// Tuple `(field0_addr, exact_wosize_words)` read from the slot's OCaml block header before recycling.
    ///
    /// # Safety
    /// `self` must reside inside a live `32 KiB` slab and `slot_idx` must hold an initialized OCaml block.
    pub unsafe fn recycle_swept_slot(&mut self, slot_idx: u16) -> (u64, usize) {
        // SAFETY: `slot_idx < capacity_slots` inside this slab.
        let hdr_ptr = unsafe { self.slot_header_ptr(slot_idx) };
        // SAFETY: Reading the dead block's OCaml header word to recover exact `wosize_words`.
        let old_hdr = crate::value::DecodedHeader::from_raw(unsafe { hdr_ptr.read() });
        let exact_words = usize::try_from(old_hdr.wosize_words).unwrap_or(0);
        // SAFETY: `hdr_ptr.add(1)` is `field0` of the slot.
        let field0_addr = u64::try_from(unsafe { hdr_ptr.add(1) }.expose_provenance()).unwrap_or(0);
        // Push `slot_idx` onto intrusive freelist.
        // SAFETY: Overwriting dead slot header with next free slot index.
        unsafe { hdr_ptr.write(u64::from(self.free_head)) };
        self.free_head = slot_idx;
        self.live_slots = self.live_slots.saturating_sub(1);
        self.bitmap.set(slot_idx, SlabSlotState::Free);
        (field0_addr, exact_words)
    }

    /// Checks whether `field0_addr` is the exact `field 0` address of a currently live (`!= Free`)
    /// slot in this slab, returning `Some(slot_idx)` in $O(1)$ arithmetic.
    ///
    /// # Arguments
    /// * `field0_addr` - Candidate 64-bit `RuntimeValue` address.
    ///
    /// # Returns
    /// `Some(slot_idx)` iff `field0_addr` addresses a live allocated block in `self`.
    #[must_use]
    pub fn resolve_live_slot(&self, field0_addr: usize) -> Option<u16> {
        let base = usize::try_from(self.slab_base_addr).unwrap_or(0);
        let byte_delta = field0_addr.checked_sub(base)?;
        if (byte_delta & 7) != 0 {
            return None;
        }
        let field0_word_ofs = byte_delta >> 3;
        let rel_words = field0_word_ofs.checked_sub(SLAB_HEADER_WORDS.saturating_add(1))?;
        let stride = usize::from(self.stride_words);
        let slot_idx =
            u16::try_from(rel_words.checked_div(stride).unwrap_or(usize::MAX)).unwrap_or(u16::MAX);
        if rel_words.is_multiple_of(stride)
            && slot_idx < self.capacity_slots
            && self.bitmap.get(slot_idx) != SlabSlotState::Free
        {
            Some(slot_idx)
        } else {
            None
        }
    }

    /// Returns `true` when this slab has at least one available slot (`live_slots < capacity_slots`).
    ///
    /// # Returns
    /// `true` if `try_alloc_slot` will succeed.
    #[must_use]
    pub const fn has_free_space(&self) -> bool {
        self.live_slots < self.capacity_slots
    }
}

/// Dedicated descriptor for a large non-moving major block (`wosize > MAX_POOL_WOSIZE`).
#[derive(Clone, Copy, Debug)]
pub struct LargeBlockEntry {
    /// Current tri-color mark state (`White`, `Gray`, `Black`).
    pub color: MarkColor,
    /// Exact payload word count (`> 128`).
    pub wosize_words: usize,
    /// Dedicated OS arena backing this large block.
    pub region: ArenaRegion,
    /// Optional C finalizer hook for `Custom_tag` large blocks.
    pub custom_finalize: Option<CustomFinalizeFn>,
}

// SAFETY: `LargeBlockEntry` arenas belong exclusively to `MajorHeap` and are synchronized by `MajorHeap` / STW.
unsafe impl Send for LargeBlockEntry {}
// SAFETY: Shared inspection of `LargeBlockEntry` does not mutate underlying memory without `&mut MajorHeap`.
unsafe impl Sync for LargeBlockEntry {}

/// Dedicated list/map tracking only oversized blocks (`wosize > 128` words).
#[derive(Debug, Default)]
pub struct LargeBlockList {
    /// Live oversized blocks keyed by `field0` address (`RuntimeValue::raw()`).
    pub entries: BTreeMap<u64, LargeBlockEntry>,
}

/// Per-domain thread-local active slab cache eliminating global mutex contention during minor-GC
/// Cheney promotions (`08_multicore_domains_atomics`).
#[derive(Debug)]
pub struct DomainMajorSlabCache {
    /// Exclusively claimed `32 KiB` slab base addresses indexed by `PoolSizeClass::index()`.
    active_slabs: [Option<usize>; NUM_POOL_SIZE_CLASSES],
    /// Payload words allocated via [`Self::try_alloc_local_fast`] awaiting commit to [`crate::gc_major::MajorHeap`].
    unflushed_words: u64,
    /// Block count allocated via [`Self::try_alloc_local_fast`] awaiting commit to [`crate::gc_major::MajorHeap`].
    unflushed_blocks: usize,
}

impl Default for DomainMajorSlabCache {
    fn default() -> Self {
        Self::new()
    }
}

impl DomainMajorSlabCache {
    /// Creates an empty [`DomainMajorSlabCache`] with no claimed slabs.
    ///
    /// # Returns
    /// Fresh [`DomainMajorSlabCache`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            active_slabs: [None; NUM_POOL_SIZE_CLASSES],
            unflushed_words: 0,
            unflushed_blocks: 0,
        }
    }

    /// Returns the currently claimed slab base address for `class`, if any.
    ///
    /// # Arguments
    /// * `class` - Target [`PoolSizeClass`].
    ///
    /// # Returns
    /// `Some(slab_base_addr)` if claimed.
    #[must_use]
    pub fn claimed_slab(&self, class: PoolSizeClass) -> Option<usize> {
        self.active_slabs.get(class.index()).copied().flatten()
    }

    /// Drains and resets the domain-local `(unflushed_words, unflushed_blocks)` allocation counters.
    ///
    /// # Returns
    /// Tuple `(allocated_words, allocated_blocks)` accumulated since the previous flush.
    pub const fn take_unflushed_stats(&mut self) -> (u64, usize) {
        let words = self.unflushed_words;
        let blocks = self.unflushed_blocks;
        self.unflushed_words = 0;
        self.unflushed_blocks = 0;
        (words, blocks)
    }

    /// Attempts to allocate and initialize a small/medium major block directly from this domain's
    /// thread-local claimed slab with **zero global mutex locking** (`White` / `GcColor::Zero`).
    ///
    /// # Arguments
    /// * `wosize` - Non-zero block payload word count.
    /// * `tag` - OCaml [`BlockTag`].
    /// * `fill_word` - Initial payload word written into all `wosize` slots.
    ///
    /// # Returns
    /// `Ok(Some(RuntimeValue))` on lock-free local slab hit, `Ok(None)` on miss/full/large.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::RuntimeFault`] if block header initialization fails.
    ///
    /// # Safety
    /// Caller must run on the owning mutator domain while the claimed slab is not being swept.
    pub unsafe fn try_alloc_local_fast(
        &mut self,
        wosize: Wosize,
        tag: BlockTag,
        fill_word: u64,
    ) -> OlangResult<Option<RuntimeValue>> {
        // SAFETY: Forwarding to barrier-aware fast path with `SatbBarrierMode::Inactive`.
        unsafe {
            self.try_alloc_local_with_barrier(wosize, tag, fill_word, SatbBarrierMode::Inactive)
        }
    }

    /// Attempts to allocate and initialize a small/medium major block directly from this domain's
    /// thread-local claimed slab with **zero global mutex locking**, coloring the newly allocated
    /// block `Black` (`GcColor::Two`) when `barrier_mode == SatbBarrierMode::ActiveSnapshotAtTheBeginning`
    /// and `White` (`GcColor::Zero`) when `barrier_mode == SatbBarrierMode::Inactive`.
    ///
    /// # Arguments
    /// * `wosize` - Non-zero block payload word count.
    /// * `tag` - OCaml [`BlockTag`].
    /// * `fill_word` - Initial payload word written into all `wosize` slots.
    /// * `barrier_mode` - Active [`SatbBarrierMode`] determining born slot and header colors.
    ///
    /// # Returns
    /// `Ok(Some(RuntimeValue))` on lock-free local slab hit, `Ok(None)` on miss/full/large.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::RuntimeFault`] if block header initialization fails.
    ///
    /// # Safety
    /// Caller must run on the owning mutator domain while claimed slabs have `claimed_flag == 1`
    /// (preventing concurrent sweeping of claimed slabs).
    pub unsafe fn try_alloc_local_with_barrier(
        &mut self,
        wosize: Wosize,
        tag: BlockTag,
        fill_word: u64,
        barrier_mode: SatbBarrierMode,
    ) -> OlangResult<Option<RuntimeValue>> {
        let words_usize = usize::try_from(wosize.words()).unwrap_or(usize::MAX);
        let Some(class) = PoolSizeClass::from_wosize(words_usize) else {
            return Ok(None);
        };
        let Some(slab_base) = self.claimed_slab(class) else {
            return Ok(None);
        };
        let (born_slot, born_hdr_color) = match barrier_mode {
            SatbBarrierMode::Inactive => (SlabSlotState::White, GcColor::Zero),
            SatbBarrierMode::ActiveSnapshotAtTheBeginning => (SlabSlotState::Black, GcColor::Two),
        };
        let slab_ptr = core::ptr::with_exposed_provenance_mut::<SlabHeader>(slab_base);
        // SAFETY: `slab_base` is exclusively claimed by this domain (`claimed_flag == 1`).
        let Some(hdr_ptr) = (unsafe { (*slab_ptr).try_alloc_slot(born_slot) }) else {
            return Ok(None);
        };
        let header = GcHeaderWord::encode(wosize, born_hdr_color, tag);
        let val = match words_usize {
            1 => {
                // SAFETY: `hdr_ptr` points to an 8-byte-aligned fresh slot with 1 payload word.
                let f0 = unsafe {
                    hdr_ptr.write(header.raw());
                    let payload = hdr_ptr.add(1);
                    payload.write(fill_word);
                    payload
                };
                RuntimeValue::from_raw(u64::try_from(f0.expose_provenance()).unwrap_or(0))
            }
            2 => {
                // SAFETY: `hdr_ptr` points to an 8-byte-aligned fresh slot with 2 payload words.
                let f0 = unsafe {
                    hdr_ptr.write(header.raw());
                    let payload = hdr_ptr.add(1);
                    payload.write(fill_word);
                    hdr_ptr.add(2).write(fill_word);
                    payload
                };
                RuntimeValue::from_raw(u64::try_from(f0.expose_provenance()).unwrap_or(0))
            }
            3 => {
                // SAFETY: `hdr_ptr` points to an 8-byte-aligned fresh slot with 3 payload words.
                let f0 = unsafe {
                    hdr_ptr.write(header.raw());
                    let payload = hdr_ptr.add(1);
                    payload.write(fill_word);
                    hdr_ptr.add(2).write(fill_word);
                    hdr_ptr.add(3).write(fill_word);
                    payload
                };
                RuntimeValue::from_raw(u64::try_from(f0.expose_provenance()).unwrap_or(0))
            }
            // SAFETY: `hdr_ptr` points to a fresh disjoint slot of `>= words_usize + 1` words.
            _ => unsafe { RuntimeValue::init_block_at(hdr_ptr, header, fill_word)? },
        };
        self.unflushed_words = self.unflushed_words.saturating_add(wosize.words());
        self.unflushed_blocks = self.unflushed_blocks.saturating_add(1);
        Ok(Some(val))
    }

    /// Installs `new_slab_base` as the domain's active claimed slab for `class`, returning any
    /// previously claimed slab base address.
    ///
    /// # Arguments
    /// * `class` - [`PoolSizeClass`] bucket.
    /// * `new_slab_base` - `32 KiB`-aligned base address of a slab with `claimed_flag == 1`.
    ///
    /// # Returns
    /// Previous `Option<usize>` slab base address.
    pub fn install_claimed_slab(
        &mut self,
        class: PoolSizeClass,
        new_slab_base: usize,
    ) -> Option<usize> {
        let idx = class.index();
        let [first, rest @ ..] = &mut self.active_slabs;
        let slot = if idx == 0 {
            first
        } else {
            rest.get_mut(idx.saturating_sub(1)).unwrap_or(first)
        };
        slot.replace(new_slab_base)
    }

    /// Drains and returns all claimed slab base addresses held by this domain cache (used upon
    /// domain termination or before full-heap compaction/reclamation).
    ///
    /// # Returns
    /// Vector of drained `32 KiB` slab base addresses.
    pub fn take_all_claimed_slabs(&mut self) -> Vec<usize> {
        let mut out = Vec::new();
        for slot in &mut self.active_slabs {
            if let Some(base) = slot.take() {
                out.push(base);
            }
        }
        out
    }
}
