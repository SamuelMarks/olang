// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room `Runtime_events` ring buffer and `OSEC-2026-25` / `OSEC-2026-26` cursor reader.
//!
//! Provides per-domain power-of-two ring buffers, lifecycle/phase/counter/alloc/user event
//! writers, and bounds-checked monotonic cursor polling guaranteeing safety and termination.

use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::time::Instant;

use olang_error::{OlangError, OlangResult};

/// Returns a monotonically non-decreasing nanosecond timestamp relative to the process `Runtime_events` epoch (`>= 1`).
///
/// # Returns
/// Monotonic elapsed nanoseconds since first `Runtime_events` clock query (`>= 1`).
#[must_use]
pub fn monotonic_now_ns() -> u64 {
    static PROCESS_EPOCH: OnceLock<Instant> = OnceLock::new();
    let elapsed = PROCESS_EPOCH.get_or_init(Instant::now).elapsed().as_nanos();
    u64::try_from(elapsed).unwrap_or(u64::MAX).max(1)
}

/// Minimum valid ring-buffer capacity in 64-bit words (`8` words = `64` bytes).
pub const MIN_RING_WORDS: usize = 8;

/// Maximum valid ring-buffer capacity in 64-bit words (`1 << 20` words = `8 MiB`).
pub const MAX_RING_WORDS: usize = 1 << 20;

/// Maximum user-event payload size in bytes (`1024` bytes, matching `Runtime_events.User`).
pub const MAX_USER_PAYLOAD_BYTES: usize = 1024;

/// Maximum valid `runtime_phase` ordinal (`0..=46`).
pub const MAX_PHASE_ORDINAL: u32 = 46;

/// Maximum valid `runtime_counter` ordinal (`0..=16`).
pub const MAX_COUNTER_ORDINAL: u32 = 16;

/// Wire `kind` nibble for lifecycle events (`0`).
pub const EVENT_KIND_LIFECYCLE: u8 = 0;
/// Wire `kind` nibble for runtime phase `Begin` events (`1`).
pub const EVENT_KIND_BEGIN: u8 = 1;
/// Wire `kind` nibble for runtime phase `End` events (`2`).
pub const EVENT_KIND_END: u8 = 2;
/// Wire `kind` nibble for runtime counter events (`3`).
pub const EVENT_KIND_COUNTER: u8 = 3;
/// Wire `kind` nibble for minor-allocation size-bucket events (`4`).
pub const EVENT_KIND_ALLOC: u8 = 4;
/// Wire `kind` nibble for custom `Runtime_events.User` events (`5`).
pub const EVENT_KIND_USER: u8 = 5;
/// Wire `kind` nibble for end-of-ring wrap padding frames (`15`).
pub const EVENT_KIND_WRAP: u8 = 15;

/// Lifecycle event kind matching `Runtime_events.lifecycle`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LifecycleKind {
    /// `EV_RING_START` (`0`).
    RingStart,
    /// `EV_RING_STOP` (`1`).
    RingStop,
    /// `EV_RING_PAUSE` (`2`).
    RingPause,
    /// `EV_RING_RESUME` (`3`).
    RingResume,
    /// `EV_FORK_PARENT` (`4`).
    ForkParent,
    /// `EV_FORK_CHILD` (`5`).
    ForkChild,
    /// `EV_DOMAIN_SPAWN` (`6`).
    DomainSpawn,
    /// `EV_DOMAIN_TERMINATE` (`7`).
    DomainTerminate,
}

impl LifecycleKind {
    /// Converts a [`LifecycleKind`] to its 20-bit wire `sub_id` (`0..=7`).
    ///
    /// # Returns
    /// Wire `sub_id`.
    #[must_use]
    pub const fn to_sub_id(self) -> u32 {
        match self {
            Self::RingStart => 0,
            Self::RingStop => 1,
            Self::RingPause => 2,
            Self::RingResume => 3,
            Self::ForkParent => 4,
            Self::ForkChild => 5,
            Self::DomainSpawn => 6,
            Self::DomainTerminate => 7,
        }
    }

    /// Decodes a wire `sub_id` into a [`LifecycleKind`].
    ///
    /// # Arguments
    /// * `sub_id` - Wire sub-identifier.
    ///
    /// # Returns
    /// `Some(kind)` for `0..=7`, or `None` otherwise.
    #[must_use]
    pub const fn from_sub_id(sub_id: u32) -> Option<Self> {
        match sub_id {
            0 => Some(Self::RingStart),
            1 => Some(Self::RingStop),
            2 => Some(Self::RingPause),
            3 => Some(Self::RingResume),
            4 => Some(Self::ForkParent),
            5 => Some(Self::ForkChild),
            6 => Some(Self::DomainSpawn),
            7 => Some(Self::DomainTerminate),
            _ => None,
        }
    }
}

/// Decoded event delivered by [`poll_ring_slice`] / [`RuntimeEventsHub::read_poll`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodedRuntimeEvent {
    /// Ring/domain/fork lifecycle transition with optional integer argument (e.g. child PID/domain).
    Lifecycle {
        /// Emitting domain identifier.
        domain_id: usize,
        /// Monotonic nanosecond timestamp.
        timestamp_ns: u64,
        /// Lifecycle transition kind.
        kind: LifecycleKind,
        /// Optional positive integer argument (`None` when `low_arg == 0`).
        argument: Option<u32>,
    },
    /// Runtime phase `Begin` transition.
    PhaseBegin {
        /// Emitting domain identifier.
        domain_id: usize,
        /// Monotonic nanosecond timestamp.
        timestamp_ns: u64,
        /// Validated phase ordinal (`0..=46`).
        phase_ordinal: u32,
    },
    /// Runtime phase `End` transition.
    PhaseEnd {
        /// Emitting domain identifier.
        domain_id: usize,
        /// Monotonic nanosecond timestamp.
        timestamp_ns: u64,
        /// Validated phase ordinal (`0..=46`).
        phase_ordinal: u32,
    },
    /// Runtime counter sample.
    Counter {
        /// Emitting domain identifier.
        domain_id: usize,
        /// Monotonic nanosecond timestamp.
        timestamp_ns: u64,
        /// Validated counter ordinal (`0..=16`).
        counter_ordinal: u32,
        /// Sampled counter value.
        value: u64,
    },
    /// Minor-heap allocation size-bucket counts (`1..=20` buckets).
    Alloc {
        /// Emitting domain identifier.
        domain_id: usize,
        /// Monotonic nanosecond timestamp.
        timestamp_ns: u64,
        /// Sampled bucket counts.
        buckets: Vec<u64>,
    },
    /// Custom `Runtime_events.User` event with raw encoded bytes.
    User {
        /// Emitting domain identifier.
        domain_id: usize,
        /// Monotonic nanosecond timestamp.
        timestamp_ns: u64,
        /// Registered 20-bit user event identifier.
        event_id: u32,
        /// Validated payload byte vector (`len <= 1024`).
        payload: Vec<u8>,
    },
    /// Overwritten-event notification emitted when `tail_word` has advanced past the consumer cursor.
    LostEvents {
        /// Emitting domain identifier.
        domain_id: usize,
        /// Number of overwritten words skipped to resynchronize with `tail_word`.
        lost_words: u64,
    },
}

/// Encodes a 64-bit `Runtime_events` frame header word matching `stdlib/runtime_events.ml`.
///
/// Layout: `[ev_words : 10b (54..63) | kind : 4b (50..53) | sub_id : 20b (30..49) | low_arg : 30b (0..29)]`.
///
/// # Arguments
/// * `ev_words` - Total 64-bit words in the frame (`2..=1023`).
/// * `kind` - 4-bit event kind (`0..=15`).
/// * `sub_id` - 20-bit sub-identifier.
/// * `low_arg` - 30-bit immediate argument or byte length.
///
/// # Returns
/// Packed 64-bit header word.
#[must_use]
pub fn pack_event_header(ev_words: u16, kind: u8, sub_id: u32, low_arg: u32) -> u64 {
    let w = u64::from(ev_words & 0x03FF) << 54;
    let k = u64::from(kind & 0x0F) << 50;
    let s = u64::from(sub_id & 0x000F_FFFF) << 30;
    let a = u64::from(low_arg & 0x3FFF_FFFF);
    w | k | s | a
}

/// Immutable snapshot of one domain's ring buffer matching `Runtime_events.ring_view`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RingViewSnapshot {
    /// Domain identifier (`>= 0`).
    pub domain_id: usize,
    /// Power-of-two capacity in 64-bit words (`>= 8`).
    pub cap_words: usize,
    /// Oldest retained monotonic word offset (`tail_word <= head_word`).
    pub tail_word: u64,
    /// Next write monotonic word offset (`head_word - tail_word <= cap_words`).
    pub head_word: u64,
    /// Raw little-endian ring byte buffer (`len == cap_words * 8`).
    pub payload: Vec<u8>,
}

/// Recording state of a [`DomainEventRing`] or [`RuntimeEventsHub`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingStatus {
    /// Ring is actively recording events.
    Active,
    /// Ring is paused (`Runtime_events.pause`); new writes are dropped cleanly.
    Paused,
    /// Ring is stopped.
    Stopped,
}

/// Per-domain power-of-two ring buffer maintaining frame-aligned `tail_word` and `head_word` cursors.
#[derive(Clone, Debug)]
pub struct DomainEventRing {
    /// Owning domain identifier.
    domain_id: usize,
    /// Power-of-two ring capacity in 64-bit words.
    cap_words: usize,
    /// Oldest unread monotonic word offset pointing to a valid frame header.
    tail_word: u64,
    /// Next write monotonic word offset.
    head_word: u64,
    /// Recording state.
    status: RingStatus,
    /// Backing little-endian byte buffer of length `cap_words * 8`.
    bytes: Vec<u8>,
}

impl DomainEventRing {
    /// Allocates a power-of-two [`DomainEventRing`] of `cap_words` 64-bit words.
    ///
    /// # Arguments
    /// * `domain_id` - Owning domain identifier.
    /// * `cap_words` - Power-of-two capacity in `[MIN_RING_WORDS, MAX_RING_WORDS]`.
    ///
    /// # Returns
    /// Active [`DomainEventRing`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `cap_words` is not a power of two or out of range (`OSEC-2026-25`).
    pub fn new(domain_id: usize, cap_words: usize) -> OlangResult<Self> {
        if !(MIN_RING_WORDS..=MAX_RING_WORDS).contains(&cap_words) || !cap_words.is_power_of_two() {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!(
                    "ring capacity {cap_words} words must be a power of two in [{MIN_RING_WORDS}, {MAX_RING_WORDS}] (OSEC-2026-25)"
                ),
            });
        }
        Ok(Self {
            domain_id,
            cap_words,
            tail_word: 0,
            head_word: 0,
            status: RingStatus::Active,
            bytes: vec![0_u8; cap_words.saturating_mul(8)],
        })
    }

    /// Returns the current [`RingStatus`].
    ///
    /// # Returns
    /// Current [`RingStatus`].
    #[must_use]
    pub const fn status(&self) -> RingStatus {
        self.status
    }

    /// Transitions the ring to [`RingStatus::Paused`] or [`RingStatus::Active`].
    ///
    /// # Arguments
    /// * `status` - New [`RingStatus`].
    pub const fn set_status(&mut self, status: RingStatus) {
        self.status = status;
    }

    /// Produces an immutable [`RingViewSnapshot`] for cursor consumers.
    ///
    /// # Returns
    /// Cloned [`RingViewSnapshot`].
    #[must_use]
    pub fn snapshot(&self) -> RingViewSnapshot {
        RingViewSnapshot {
            domain_id: self.domain_id,
            cap_words: self.cap_words,
            tail_word: self.tail_word,
            head_word: self.head_word,
            payload: self.bytes.clone(),
        }
    }

    /// Reads the 64-bit little-endian word at physical `slot_idx`.
    ///
    /// # Arguments
    /// * `slot_idx` - Physical ring word index (`< cap_words`).
    ///
    /// # Returns
    /// Decoded `u64` word.
    fn read_slot_word(&self, slot_idx: usize) -> u64 {
        let byte_ofs = slot_idx.saturating_mul(8);
        self.bytes
            .get(byte_ofs..)
            .and_then(<[u8]>::first_chunk::<8>)
            .copied()
            .map_or(0, u64::from_le_bytes)
    }

    /// Writes `word` in little-endian order at physical `slot_idx`.
    ///
    /// # Arguments
    /// * `slot_idx` - Physical ring word index (`< cap_words`).
    /// * `word` - 64-bit word to store.
    fn write_slot_word(&mut self, slot_idx: usize, word: u64) {
        let byte_ofs = slot_idx.saturating_mul(8);
        for (dst, src) in self.bytes.iter_mut().skip(byte_ofs).zip(word.to_le_bytes()) {
            *dst = src;
        }
    }

    /// Advances `tail_word` by whole live frames until at least `needed_words` of free capacity exist.
    ///
    /// # Arguments
    /// * `needed_words` - Contiguous words about to be appended at `head_word`.
    fn reclaim_until_space(&mut self, needed_words: usize) {
        let cap_u64 = u64::try_from(self.cap_words).unwrap_or(0);
        let needed_u64 = u64::try_from(needed_words).unwrap_or(0);
        let mask = self.cap_words.saturating_sub(1);
        while self
            .head_word
            .saturating_add(needed_u64)
            .saturating_sub(self.tail_word)
            > cap_u64
        {
            let mask_u64 = u64::try_from(mask).unwrap_or(0);
            let slot = usize::try_from(self.tail_word & mask_u64).unwrap_or(0);
            let hdr = self.read_slot_word(slot);
            let frame_words = (hdr >> 54).max(2);
            self.tail_word = self
                .tail_word
                .saturating_add(frame_words)
                .min(self.head_word);
        }
    }

    /// Reserves a contiguous non-wrapping span of `ev_words` words (emitting a `KIND_WRAP` frame if needed
    /// and never leaving a 1-word orphan gap before the physical ring end).
    ///
    /// # Arguments
    /// * `ev_words` - Requested frame word count (`2 <= ev_words <= cap_words / 2`).
    /// * `timestamp_ns` - Timestamp recorded in any emitted wrap-padding record.
    ///
    /// # Returns
    /// Physical `slot_idx` where the caller's `ev_words`-word frame begins, after advancing `head_word`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `ev_words` cannot fit in half the ring (`OSEC-2026-25`).
    fn reserve_contiguous_slots(
        &mut self,
        ev_words: usize,
        timestamp_ns: u64,
    ) -> OlangResult<usize> {
        if ev_words > self.cap_words / 2 {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!(
                    "event frame of {ev_words} words invalid for ring cap {} (OSEC-2026-25)",
                    self.cap_words
                ),
            });
        }
        let mask_u64 = u64::try_from(self.cap_words.saturating_sub(1)).unwrap_or(0);
        let cur_slot = usize::try_from(self.head_word & mask_u64).unwrap_or(0);
        let rem_to_end = self.cap_words.saturating_sub(cur_slot);
        // Never leave `rem_to_end == 1` after an event write so every wrap record has `>= 2` words!
        if rem_to_end < ev_words || rem_to_end == ev_words.saturating_add(1) {
            self.reclaim_until_space(rem_to_end);
            let wrap_hdr = emit_header_checked(rem_to_end, EVENT_KIND_WRAP, 0, 0);
            self.write_slot_word(cur_slot, wrap_hdr);
            self.write_slot_word(cur_slot.saturating_add(1), timestamp_ns);
            self.head_word = self
                .head_word
                .saturating_add(u64::try_from(rem_to_end).unwrap_or(0));
        }
        let target_slot = usize::try_from(self.head_word & mask_u64).unwrap_or(0);
        self.reclaim_until_space(ev_words);
        self.head_word = self
            .head_word
            .saturating_add(u64::try_from(ev_words).unwrap_or(0));
        Ok(target_slot)
    }

    /// Emits a [`LifecycleKind`] event into the ring when [`RingStatus::Active`].
    ///
    /// # Arguments
    /// * `timestamp_ns` - Monotonic timestamp.
    /// * `kind` - [`LifecycleKind`].
    /// * `argument` - Optional positive integer argument (`0` reserved for `None` on wire).
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if ring reservation fails.
    pub fn emit_lifecycle(
        &mut self,
        timestamp_ns: u64,
        kind: LifecycleKind,
        argument: Option<u32>,
    ) -> OlangResult<()> {
        if self.status != RingStatus::Active {
            return Ok(());
        }
        let slot = self.reserve_contiguous_slots(2, timestamp_ns)?;
        let low = argument.unwrap_or(0) & 0x3FFF_FFFF;
        self.write_slot_word(
            slot,
            emit_header_checked(2, EVENT_KIND_LIFECYCLE, kind.to_sub_id(), low),
        );
        self.write_slot_word(slot.saturating_add(1), timestamp_ns);
        Ok(())
    }

    /// Emits a runtime phase `Begin` or `End` event into the ring.
    ///
    /// # Arguments
    /// * `timestamp_ns` - Monotonic timestamp.
    /// * `edge` - [`PhaseEdge::Begin`] or [`PhaseEdge::End`].
    /// * `phase_ordinal` - Phase ordinal in `0..=MAX_PHASE_ORDINAL`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `phase_ordinal > MAX_PHASE_ORDINAL`.
    pub fn emit_phase(
        &mut self,
        timestamp_ns: u64,
        edge: PhaseEdge,
        phase_ordinal: u32,
    ) -> OlangResult<()> {
        if phase_ordinal > MAX_PHASE_ORDINAL {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!("phase ordinal {phase_ordinal} exceeds {MAX_PHASE_ORDINAL}"),
            });
        }
        if self.status != RingStatus::Active {
            return Ok(());
        }
        let slot = self.reserve_contiguous_slots(2, timestamp_ns)?;
        let kind = match edge {
            PhaseEdge::Begin => EVENT_KIND_BEGIN,
            PhaseEdge::End => EVENT_KIND_END,
        };
        self.write_slot_word(slot, emit_header_checked(2, kind, phase_ordinal, 0));
        self.write_slot_word(slot.saturating_add(1), timestamp_ns);
        Ok(())
    }

    /// Emits a 3-word runtime counter event into the ring.
    ///
    /// # Arguments
    /// * `timestamp_ns` - Monotonic timestamp.
    /// * `counter_ordinal` - Counter ordinal in `0..=MAX_COUNTER_ORDINAL`.
    /// * `value` - Sampled 64-bit counter value.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `counter_ordinal > MAX_COUNTER_ORDINAL`.
    pub fn emit_counter(
        &mut self,
        timestamp_ns: u64,
        counter_ordinal: u32,
        value: u64,
    ) -> OlangResult<()> {
        if counter_ordinal > MAX_COUNTER_ORDINAL {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!("counter ordinal {counter_ordinal} exceeds {MAX_COUNTER_ORDINAL}"),
            });
        }
        if self.status != RingStatus::Active {
            return Ok(());
        }
        let slot = self.reserve_contiguous_slots(3, timestamp_ns)?;
        self.write_slot_word(
            slot,
            emit_header_checked(3, EVENT_KIND_COUNTER, counter_ordinal, 0),
        );
        self.write_slot_word(slot.saturating_add(1), timestamp_ns);
        self.write_slot_word(slot.saturating_add(2), value);
        Ok(())
    }

    /// Emits a minor-allocation bucket array event (`2 + buckets.len()` words).
    ///
    /// # Arguments
    /// * `timestamp_ns` - Monotonic timestamp.
    /// * `buckets` - Non-empty slice of bucket counts (`1..=20`).
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `buckets` is empty or exceeds ring frame limits.
    pub fn emit_alloc(&mut self, timestamp_ns: u64, buckets: &[u64]) -> OlangResult<()> {
        if buckets.is_empty() || buckets.len() > 20 {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!("alloc bucket count {} must be in 1..=20", buckets.len()),
            });
        }
        if self.status != RingStatus::Active {
            return Ok(());
        }
        let ev_words = buckets.len().saturating_add(2);
        let slot = self.reserve_contiguous_slots(ev_words, timestamp_ns)?;
        self.write_slot_word(slot, emit_header_checked(ev_words, EVENT_KIND_ALLOC, 0, 0));
        self.write_slot_word(slot.saturating_add(1), timestamp_ns);
        for (idx, &val) in buckets.iter().enumerate() {
            self.write_slot_word(slot.saturating_add(2).saturating_add(idx), val);
        }
        Ok(())
    }

    /// Emits a custom `Runtime_events.User` event (`OSEC-2026-25` bounded payload `<= 1024` bytes).
    ///
    /// # Arguments
    /// * `timestamp_ns` - Monotonic timestamp.
    /// * `event_id` - Registered 20-bit user event identifier.
    /// * `payload` - Encoded user payload bytes (`len <= MAX_USER_PAYLOAD_BYTES`).
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `payload.len() > MAX_USER_PAYLOAD_BYTES` or exceeds ring capacity.
    pub fn emit_user(
        &mut self,
        timestamp_ns: u64,
        event_id: u32,
        payload: &[u8],
    ) -> OlangResult<()> {
        if payload.len() > MAX_USER_PAYLOAD_BYTES {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!(
                    "user payload {} exceeds MAX_USER_PAYLOAD_BYTES={MAX_USER_PAYLOAD_BYTES} (OSEC-2026-25)",
                    payload.len()
                ),
            });
        }
        if self.status != RingStatus::Active {
            return Ok(());
        }
        let payload_words = payload.len().div_ceil(8);
        let ev_words = payload_words.saturating_add(2);
        let slot = self.reserve_contiguous_slots(ev_words, timestamp_ns)?;
        let len_u32 = u32::try_from(payload.len()).unwrap_or(0);
        self.write_slot_word(
            slot,
            emit_header_checked(ev_words, EVENT_KIND_USER, event_id, len_u32),
        );
        self.write_slot_word(slot.saturating_add(1), timestamp_ns);
        for w in 0..payload_words {
            self.write_slot_word(slot.saturating_add(2).saturating_add(w), 0);
        }
        let byte_start = slot.saturating_add(2).saturating_mul(8);
        for (dst, &src) in self.bytes.iter_mut().skip(byte_start).zip(payload.iter()) {
            *dst = src;
        }
        Ok(())
    }
}

/// Phase boundary direction (`Begin` vs `End`) for [`DomainEventRing::emit_phase`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseEdge {
    /// Entering a runtime phase (`EVENT_KIND_BEGIN`).
    Begin,
    /// Exiting a runtime phase (`EVENT_KIND_END`).
    End,
}

/// Packs a 64-bit event header word without `as` casts.
///
/// # Arguments
/// * `ev_words` - Total words in the frame (`2..=1023`).
/// * `kind` - 4-bit event kind (`0..=15`).
/// * `sub_id` - 20-bit sub-identifier.
/// * `low_arg` - 30-bit immediate/length argument.
///
/// # Returns
/// Packed 64-bit header word.
#[must_use]
pub fn emit_header_checked(ev_words: usize, kind: u8, sub_id: u32, low_arg: u32) -> u64 {
    let w = u64::try_from(ev_words & 0x3FF).unwrap_or(0) << 54;
    let k = u64::from(kind & 0x0F) << 50;
    let s = u64::from(sub_id & 0x000F_FFFF) << 30;
    let a = u64::from(low_arg & 0x3FFF_FFFF);
    w | k | s | a
}

/// Validates a [`RingViewSnapshot`] against **OCaml 5.5.2 `OSEC-2026-25`** geometry and cursor bounds.
///
/// # Arguments
/// * `view` - Candidate [`RingViewSnapshot`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `cap_words` is not a valid power of two, `payload` is undersized,
/// `tail_word > head_word`, or `head_word - tail_word > cap_words`.
pub fn validate_ring_view(view: &RingViewSnapshot) -> OlangResult<()> {
    if !(MIN_RING_WORDS..=MAX_RING_WORDS).contains(&view.cap_words)
        || !view.cap_words.is_power_of_two()
    {
        return Err(OlangError::RuntimeFault {
            subsystem: "runtime-events",
            reason: format!("invalid ring cap_words={} (OSEC-2026-25)", view.cap_words),
        });
    }
    let req_bytes = view.cap_words.saturating_mul(8);
    if view.payload.len() < req_bytes {
        return Err(OlangError::RuntimeFault {
            subsystem: "runtime-events",
            reason: format!(
                "undersized ring payload {} < {req_bytes} (OSEC-2026-25)",
                view.payload.len()
            ),
        });
    }
    let cap_u64 = u64::try_from(view.cap_words).unwrap_or(0);
    if view.tail_word > view.head_word || view.head_word.saturating_sub(view.tail_word) > cap_u64 {
        return Err(OlangError::RuntimeFault {
            subsystem: "runtime-events",
            reason: format!(
                "corrupted ring cursors tail={} head={} cap={} (OSEC-2026-25)",
                view.tail_word, view.head_word, view.cap_words
            ),
        });
    }
    Ok(())
}

/// Reads a little-endian `u64` from `buf[byte_ofs .. byte_ofs + 8]`.
///
/// # Arguments
/// * `buf` - Source ring byte slice (`len >= byte_ofs + 8`).
/// * `byte_ofs` - Byte offset.
///
/// # Returns
/// Decoded `u64`.
fn read_le_u64_inbounds(buf: &[u8], byte_ofs: usize) -> u64 {
    buf.get(byte_ofs..)
        .and_then(<[u8]>::first_chunk::<8>)
        .copied()
        .map_or(0, u64::from_le_bytes)
}

/// Decodes one validated non-wrap event frame from `frame_slice`.
///
/// # Arguments
/// * `domain_id` - Emitting domain identifier.
/// * `frame_slice` - Validated frame byte slice (`len == ev_words * 8 >= 16`).
/// * `hdr` - Frame header word.
/// * `timestamp_ns` - Frame timestamp word.
///
/// # Returns
/// `Some(event)` for recognized event kinds, or `None` for padding/unassigned kinds.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if a user event's `payload_len` exceeds `MAX_USER_PAYLOAD_BYTES`
/// or `16 + payload_len > frame_slice.len()` (`OSEC-2026-25`).
fn decode_ring_frame(
    domain_id: usize,
    frame_slice: &[u8],
    hdr: u64,
    timestamp_ns: u64,
) -> OlangResult<Option<DecodedRuntimeEvent>> {
    let ev_words = usize::try_from(hdr >> 54).unwrap_or(0);
    let ev_kind = u8::try_from((hdr >> 50) & 0x0F).unwrap_or(0);
    let sub_id = u32::try_from((hdr >> 30) & 0x000F_FFFF).unwrap_or(0);
    let low_arg = u32::try_from(hdr & 0x3FFF_FFFF).unwrap_or(0);

    match ev_kind {
        EVENT_KIND_LIFECYCLE => {
            Ok(
                LifecycleKind::from_sub_id(sub_id).map(|kind| DecodedRuntimeEvent::Lifecycle {
                    domain_id,
                    timestamp_ns,
                    kind,
                    argument: (low_arg != 0).then_some(low_arg),
                }),
            )
        }
        EVENT_KIND_BEGIN => Ok((sub_id <= MAX_PHASE_ORDINAL).then_some(
            DecodedRuntimeEvent::PhaseBegin {
                domain_id,
                timestamp_ns,
                phase_ordinal: sub_id,
            },
        )),
        EVENT_KIND_END => Ok((sub_id <= MAX_PHASE_ORDINAL).then_some(
            DecodedRuntimeEvent::PhaseEnd {
                domain_id,
                timestamp_ns,
                phase_ordinal: sub_id,
            },
        )),
        EVENT_KIND_COUNTER => {
            if sub_id > MAX_COUNTER_ORDINAL {
                return Ok(None);
            }
            let value = if ev_words >= 3 {
                read_le_u64_inbounds(frame_slice, 16)
            } else {
                u64::from(low_arg)
            };
            Ok(Some(DecodedRuntimeEvent::Counter {
                domain_id,
                timestamp_ns,
                counter_ordinal: sub_id,
                value,
            }))
        }
        EVENT_KIND_ALLOC => {
            let count = ev_words.saturating_sub(2);
            let mut buckets = Vec::with_capacity(count);
            for k in 0..count {
                buckets.push(read_le_u64_inbounds(
                    frame_slice,
                    16usize.saturating_add(k.saturating_mul(8)),
                ));
            }
            Ok(Some(DecodedRuntimeEvent::Alloc {
                domain_id,
                timestamp_ns,
                buckets,
            }))
        }
        EVENT_KIND_USER => {
            let payload_len = usize::try_from(low_arg).unwrap_or(0);
            let end = 16usize.saturating_add(payload_len);
            let Some(slice) = frame_slice
                .get(16..end)
                .filter(|s| s.len() <= MAX_USER_PAYLOAD_BYTES)
            else {
                return Err(OlangError::RuntimeFault {
                    subsystem: "runtime-events",
                    reason: format!(
                        "user payload length {payload_len} exceeds frame_bytes {} (OSEC-2026-25)",
                        frame_slice.len()
                    ),
                });
            };
            Ok(Some(DecodedRuntimeEvent::User {
                domain_id,
                timestamp_ns,
                event_id: sub_id,
                payload: slice.to_vec(),
            }))
        }
        _ => Ok(None),
    }
}

/// Polls up to `max_events` from `view` starting at `*cursor_word`, enforcing **OCaml 5.5.2
/// `OSEC-2026-25` & `OSEC-2026-26`** bounds checks and strict `>= 2`-word monotonic cursor advance.
///
/// # Arguments
/// * `view` - Ring snapshot to consume.
/// * `cursor_word` - Mutable consumer word cursor for `view.domain_id` (updated in place).
/// * `max_events` - Maximum non-padding events to decode in this poll (`None` uses `view.cap_words`).
/// * `out_events` - Output vector receiving decoded events (including `LostEvents` if overwritten).
///
/// # Returns
/// Count of decoded events appended (excluding `LostEvents` and `KIND_WRAP` padding records).
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on any malformed ring geometry, non-advancing `ev_words < 2`,
/// frame overrun across ring end, or out-of-bounds user payload (`OSEC-2026-25`, `OSEC-2026-26`).
pub fn poll_ring_slice(
    view: &RingViewSnapshot,
    cursor_word: &mut u64,
    max_events: Option<usize>,
    out_events: &mut Vec<DecodedRuntimeEvent>,
) -> OlangResult<usize> {
    validate_ring_view(view)?;
    let budget = max_events.unwrap_or(view.cap_words).min(view.cap_words);
    if budget == 0 {
        return Ok(0);
    }

    if *cursor_word > view.head_word {
        return Err(OlangError::RuntimeFault {
            subsystem: "runtime-events",
            reason: format!(
                "consumer cursor {} ahead of producer head {} (OSEC-2026-26)",
                *cursor_word, view.head_word
            ),
        });
    }
    if *cursor_word < view.tail_word {
        let lost_words = view.tail_word.saturating_sub(*cursor_word);
        out_events.push(DecodedRuntimeEvent::LostEvents {
            domain_id: view.domain_id,
            lost_words,
        });
        *cursor_word = view.tail_word;
    }

    let mask_u64 = u64::try_from(view.cap_words.saturating_sub(1)).unwrap_or(0);
    let ring_bytes = view.cap_words.saturating_mul(8);
    let ring_slice = view
        .payload
        .get(..ring_bytes)
        .unwrap_or(view.payload.as_slice());
    let mut consumed = 0_usize;

    while consumed < budget && *cursor_word < view.head_word {
        let rem_words = view.head_word.saturating_sub(*cursor_word);
        if rem_words < 2 {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: String::from("truncated trailing 1-word fragment in ring (OSEC-2026-26)"),
            });
        }
        let slot_idx = usize::try_from(*cursor_word & mask_u64).unwrap_or(0);
        let byte_ofs = slot_idx.saturating_mul(8);
        let Some(hdr_slice) = ring_slice.get(byte_ofs..byte_ofs.saturating_add(16)) else {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: String::from("event header crosses physical ring end (OSEC-2026-25)"),
            });
        };
        let hdr = read_le_u64_inbounds(hdr_slice, 0);
        let ts = read_le_u64_inbounds(hdr_slice, 8);
        let ev_words = usize::try_from(hdr >> 54).unwrap_or(0);
        let ev_words_u64 = u64::try_from(ev_words).unwrap_or(0);
        let ev_kind = u8::try_from((hdr >> 50) & 0x0F).unwrap_or(0);

        // OSEC-2026-26: Every iteration strictly advances `*cursor_word` by `ev_words >= 2`,
        // bounding loop iterations by `(head_word - tail_word) / 2 <= cap_words / 2`!
        if ev_words < 2 || ev_words_u64 > rem_words {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!(
                    "invalid or non-advancing event ev_words={ev_words} rem={rem_words} (OSEC-2026-26)"
                ),
            });
        }
        let frame_bytes = ev_words.saturating_mul(8);
        let Some(frame_slice) = ring_slice.get(byte_ofs..byte_ofs.saturating_add(frame_bytes))
        else {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: String::from("event frame straddles physical ring boundary (OSEC-2026-25)"),
            });
        };

        if ev_kind != EVENT_KIND_WRAP
            && let Some(ev) = decode_ring_frame(view.domain_id, frame_slice, hdr, ts)?
        {
            out_events.push(ev);
            consumed = consumed.saturating_add(1);
        }
        *cursor_word = cursor_word.saturating_add(ev_words_u64);
    }
    Ok(consumed)
}

/// Opaque cursor handle ID managed by [`RuntimeEventsHub`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CursorId(pub u64);

/// Multi-domain `Runtime_events` coordinator managing per-domain rings and consumer cursors.
#[derive(Debug)]
pub struct RuntimeEventsHub {
    /// Default ring capacity in words for newly spawned domains.
    default_cap_words: usize,
    /// Global recording state.
    status: RingStatus,
    /// Per-domain event rings keyed by `domain_id`.
    rings: BTreeMap<usize, DomainEventRing>,
    /// Live consumer cursors mapping `CursorId -> (domain_id -> next_word)`.
    cursors: BTreeMap<CursorId, BTreeMap<usize, u64>>,
    /// Monotonic allocator for [`CursorId`].
    next_cursor_id: u64,
}

impl RuntimeEventsHub {
    /// Constructs a stopped [`RuntimeEventsHub`] with a 1024-word default ring capacity.
    ///
    /// # Returns
    /// Stopped [`RuntimeEventsHub`].
    #[must_use]
    pub const fn with_default_capacity() -> Self {
        Self {
            default_cap_words: 1024,
            status: RingStatus::Stopped,
            rings: BTreeMap::new(),
            cursors: BTreeMap::new(),
            next_cursor_id: 1,
        }
    }

    /// Creates an initially stopped [`RuntimeEventsHub`] with validated `default_cap_words`.
    ///
    /// # Arguments
    /// * `default_cap_words` - Power-of-two capacity in `[MIN_RING_WORDS, MAX_RING_WORDS]`.
    ///
    /// # Returns
    /// Stopped [`RuntimeEventsHub`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `default_cap_words` is invalid (`OSEC-2026-25`).
    pub fn new(default_cap_words: usize) -> OlangResult<Self> {
        let _ = DomainEventRing::new(0, default_cap_words)?;
        Ok(Self {
            default_cap_words,
            status: RingStatus::Stopped,
            rings: BTreeMap::new(),
            cursors: BTreeMap::new(),
            next_cursor_id: 1,
        })
    }

    /// Starts ring recording (`Runtime_events.start`), creating domain `0`'s ring if absent.
    ///
    /// # Arguments
    /// * `timestamp_ns` - Startup timestamp.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on ring initialization failure.
    pub fn start(&mut self, timestamp_ns: u64) -> OlangResult<()> {
        self.status = RingStatus::Active;
        if !self.rings.contains_key(&0) {
            self.rings
                .insert(0, DomainEventRing::new(0, self.default_cap_words)?);
        }
        for ring in self.rings.values_mut() {
            ring.set_status(RingStatus::Active);
            ring.emit_lifecycle(timestamp_ns, LifecycleKind::RingStart, None)?;
        }
        Ok(())
    }

    /// Pauses all domain rings (`Runtime_events.pause`).
    ///
    /// # Arguments
    /// * `timestamp_ns` - Pause timestamp.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if lifecycle emission fails.
    pub fn pause(&mut self, timestamp_ns: u64) -> OlangResult<()> {
        if self.status == RingStatus::Active {
            for ring in self.rings.values_mut() {
                ring.emit_lifecycle(timestamp_ns, LifecycleKind::RingPause, None)?;
                ring.set_status(RingStatus::Paused);
            }
            self.status = RingStatus::Paused;
        }
        Ok(())
    }

    /// Resumes paused domain rings (`Runtime_events.resume`).
    ///
    /// # Arguments
    /// * `timestamp_ns` - Resume timestamp.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if lifecycle emission fails.
    pub fn resume(&mut self, timestamp_ns: u64) -> OlangResult<()> {
        if self.status == RingStatus::Paused {
            self.status = RingStatus::Active;
            for ring in self.rings.values_mut() {
                ring.set_status(RingStatus::Active);
                ring.emit_lifecycle(timestamp_ns, LifecycleKind::RingResume, None)?;
            }
        }
        Ok(())
    }

    /// Returns a mutable reference to `domain_id`'s ring, lazily creating it when active/paused.
    ///
    /// # Arguments
    /// * `domain_id` - Domain identifier.
    ///
    /// # Returns
    /// Mutable reference to [`DomainEventRing`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if the hub has not been started yet.
    pub fn domain_ring_mut(&mut self, domain_id: usize) -> OlangResult<&mut DomainEventRing> {
        if self.status == RingStatus::Stopped {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: String::from("Runtime_events has not been started"),
            });
        }
        match self.rings.entry(domain_id) {
            std::collections::btree_map::Entry::Occupied(occ) => Ok(occ.into_mut()),
            std::collections::btree_map::Entry::Vacant(vac) => {
                let mut ring = DomainEventRing::new(domain_id, self.default_cap_words)?;
                ring.set_status(self.status);
                Ok(vac.insert(ring))
            }
        }
    }

    /// Allocates a new consumer [`CursorId`] (`Runtime_events.create_cursor`).
    ///
    /// # Returns
    /// Fresh [`CursorId`].
    pub fn create_cursor(&mut self) -> CursorId {
        let id = CursorId(self.next_cursor_id);
        self.next_cursor_id = self.next_cursor_id.saturating_add(1);
        let mut init_positions = BTreeMap::new();
        for (&dom_id, ring) in &self.rings {
            init_positions.insert(dom_id, ring.tail_word);
        }
        self.cursors.insert(id, init_positions);
        id
    }

    /// Frees a consumer [`CursorId`] (`Runtime_events.free_cursor`); idempotent if already freed.
    ///
    /// # Arguments
    /// * `cursor` - [`CursorId`] to release.
    pub fn free_cursor(&mut self, cursor: CursorId) {
        self.cursors.remove(&cursor);
    }

    /// Snapshots all registered domain rings along with `cursor`'s current read position per domain.
    ///
    /// # Arguments
    /// * `cursor` - Live [`CursorId`].
    ///
    /// # Returns
    /// Vector of `(cursor_word, RingViewSnapshot)` pairs ordered by `domain_id`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `cursor` has been freed or is unknown.
    pub fn snapshot_for_cursor(
        &self,
        cursor: CursorId,
    ) -> OlangResult<Vec<(u64, RingViewSnapshot)>> {
        let Some(pos_map) = self.cursors.get(&cursor) else {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!("Runtime_events cursor {} is closed or invalid", cursor.0),
            });
        };
        let mut out = Vec::with_capacity(self.rings.len());
        for (&dom_id, ring) in &self.rings {
            let snap = ring.snapshot();
            let cur_pos = pos_map.get(&dom_id).copied().unwrap_or(snap.tail_word);
            out.push((cur_pos, snap));
        }
        Ok(out)
    }

    /// Advances `cursor`'s saved position for `domain_id` monotonically to `new_word`.
    ///
    /// # Arguments
    /// * `cursor` - Live [`CursorId`].
    /// * `domain_id` - Domain identifier.
    /// * `new_word` - Updated monotonic word cursor.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `cursor` is closed or `new_word` regresses (`OSEC-2026-26`).
    pub fn advance_cursor(
        &mut self,
        cursor: CursorId,
        domain_id: usize,
        new_word: u64,
    ) -> OlangResult<()> {
        let Some(pos_map) = self.cursors.get_mut(&cursor) else {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!("Runtime_events cursor {} is closed or invalid", cursor.0),
            });
        };
        let prev = pos_map.get(&domain_id).copied().unwrap_or(0);
        if new_word < prev {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!(
                    "non-monotonic cursor regression {new_word} < {prev} (OSEC-2026-26)"
                ),
            });
        }
        pos_map.insert(domain_id, new_word);
        Ok(())
    }

    /// Polls all domain rings through `cursor` up to `max_events` per domain (`Runtime_events.read_poll`).
    ///
    /// # Arguments
    /// * `cursor` - Live [`CursorId`].
    /// * `max_events` - Optional per-domain event budget.
    /// * `out_events` - Output vector receiving decoded events.
    ///
    /// # Returns
    /// Total count of non-padding events consumed across all domains.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `cursor` is closed or any ring fails `OSEC-2026-25`/`26`.
    pub fn read_poll(
        &mut self,
        cursor: CursorId,
        max_events: Option<usize>,
        out_events: &mut Vec<DecodedRuntimeEvent>,
    ) -> OlangResult<usize> {
        let snapshots = self.snapshot_for_cursor(cursor)?;
        let mut total = 0_usize;
        for (mut cur_word, view) in snapshots {
            let n = poll_ring_slice(&view, &mut cur_word, max_events, out_events)?;
            self.advance_cursor(cursor, view.domain_id, cur_word)?;
            total = total.saturating_add(n);
        }
        Ok(total)
    }
}
