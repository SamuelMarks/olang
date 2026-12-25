// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `OSEC-2026-25` / `OSEC-2026-26` ring validation, cursor frame decoder, and `RuntimeEventsHub`.

use super::{
    DecodedRuntimeEvent, DomainEventRing, EVENT_KIND_ALLOC, EVENT_KIND_BEGIN, EVENT_KIND_COUNTER,
    EVENT_KIND_END, EVENT_KIND_LIFECYCLE, EVENT_KIND_USER, EVENT_KIND_WRAP, EVENTS_MMAP_FILE_MAGIC,
    EVENTS_MMAP_HEADER_BYTES, EVENTS_RING_DIR_ENTRY_BYTES, EventsMmapBackend, EventsStartupPolicy,
    EventsTeardownPolicy, INITIAL_MMAP_DIR_SLOTS, LifecycleKind, MAX_COUNTER_ORDINAL,
    MAX_PHASE_ORDINAL, MAX_RING_WORDS, MAX_USER_PAYLOAD_BYTES, MIN_RING_WORDS, PhaseEdge,
    RingStatus, RuntimeCounter, RuntimeEventsEnvConfig, RuntimePhase, encode_mmap_events_image,
    events_path_for_dir_and_pid,
};
use olang_error::{OlangError, OlangResult};
use olang_ports::mmap::{MmapAccessMode, MmapRegionId};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Zero-copy borrowed view of one domain's ring buffer avoiding `8 MiB` `Vec<u8>` clones during `read_poll`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BorrowedRingView<'a> {
    /// Domain identifier (`>= 0`).
    pub domain_id: usize,
    /// Power-of-two capacity in 64-bit words (`>= 8`).
    pub cap_words: usize,
    /// Oldest retained monotonic word offset (`tail_word <= head_word`).
    pub tail_word: u64,
    /// Next write monotonic word offset (`head_word - tail_word <= cap_words`).
    pub head_word: u64,
    /// Borrowed little-endian ring byte slice (`len >= cap_words * 8`).
    pub payload: &'a [u8],
}

/// Immutable owned snapshot of one domain's ring buffer matching `Runtime_events.ring_view`.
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

impl RingViewSnapshot {
    /// Borrows this owned snapshot as a zero-copy [`BorrowedRingView`].
    ///
    /// # Returns
    /// Borrowed view over `self.payload`.
    #[must_use]
    pub fn as_borrowed(&self) -> BorrowedRingView<'_> {
        BorrowedRingView {
            domain_id: self.domain_id,
            cap_words: self.cap_words,
            tail_word: self.tail_word,
            head_word: self.head_word,
            payload: &self.payload,
        }
    }
}

/// Validates a [`BorrowedRingView`] against **OCaml 5.5.2 `OSEC-2026-25`** geometry and cursor bounds.
///
/// # Arguments
/// * `view` - Candidate [`BorrowedRingView`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `cap_words` is not a valid power of two, `payload` is undersized,
/// `tail_word > head_word`, or `head_word - tail_word > cap_words`.
pub fn validate_borrowed_ring_view(view: &BorrowedRingView<'_>) -> OlangResult<()> {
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

/// Validates a [`RingViewSnapshot`] against **OCaml 5.5.2 `OSEC-2026-25`** geometry and cursor bounds.
///
/// # Arguments
/// * `view` - Candidate [`RingViewSnapshot`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on invalid ring geometry or cursors.
pub fn validate_ring_view(view: &RingViewSnapshot) -> OlangResult<()> {
    validate_borrowed_ring_view(&view.as_borrowed())
}

/// Reads a little-endian `u64` from `buf[byte_ofs .. byte_ofs + 8]`.
///
/// # Arguments
/// * `buf` - Source byte slice.
/// * `byte_ofs` - Starting byte offset.
///
/// # Returns
/// Decoded 64-bit little-endian integer (`0` if out of bounds).
fn read_le_u64_inbounds(buf: &[u8], byte_ofs: usize) -> u64 {
    buf.get(byte_ofs..)
        .and_then(<[u8]>::first_chunk::<8>)
        .copied()
        .map_or(0, u64::from_le_bytes)
}

/// Decodes one validated non-wrap event frame from `frame_slice`.
///
/// # Arguments
/// * `domain_id` - Owning domain identifier.
/// * `frame_slice` - Contiguous frame byte slice (`len == ev_words * 8`).
/// * `hdr` - Packed 64-bit header word.
/// * `timestamp_ns` - Monotonic nanosecond timestamp from word `1`.
///
/// # Returns
/// `Ok(Some(event))` for recognized frames, `Ok(None)` for unknown/reserved ordinals.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if a `User` payload exceeds `frame_slice` (`OSEC-2026-25`).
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

/// Polls up to `max_events` from a zero-copy [`BorrowedRingView`] starting at `*cursor_word`,
/// enforcing **OCaml 5.5.2 `OSEC-2026-25` & `OSEC-2026-26`** bounds and monotonic cursor advance.
///
/// # Arguments
/// * `view` - Borrowed ring slice to consume without cloning `Vec<u8>`.
/// * `cursor_word` - Mutable consumer word cursor for `view.domain_id`.
/// * `max_events` - Optional event budget (`None` uses `view.cap_words`).
/// * `out_events` - Destination vector receiving decoded events.
///
/// # Returns
/// Number of non-padding events consumed.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on malformed geometry, cursor inversion, or truncated frames.
pub fn poll_borrowed_ring_slice(
    view: &BorrowedRingView<'_>,
    cursor_word: &mut u64,
    max_events: Option<usize>,
    out_events: &mut Vec<DecodedRuntimeEvent>,
) -> OlangResult<usize> {
    validate_borrowed_ring_view(view)?;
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
    let ring_slice = view.payload.get(..ring_bytes).unwrap_or(view.payload);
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

/// Polls up to `max_events` from `view` starting at `*cursor_word`.
///
/// # Arguments
/// * `view` - Ring snapshot to consume.
/// * `cursor_word` - Mutable consumer word cursor for `view.domain_id`.
/// * `max_events` - Maximum non-padding events to decode (`None` uses `view.cap_words`).
/// * `out_events` - Output vector receiving decoded events.
///
/// # Returns
/// Count of decoded events appended (excluding `LostEvents` and `KIND_WRAP` padding records).
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on malformed ring geometry or frames (`OSEC-2026-25`, `OSEC-2026-26`).
pub fn poll_ring_slice(
    view: &RingViewSnapshot,
    cursor_word: &mut u64,
    max_events: Option<usize>,
    out_events: &mut Vec<DecodedRuntimeEvent>,
) -> OlangResult<usize> {
    poll_borrowed_ring_slice(&view.as_borrowed(), cursor_word, max_events, out_events)
}

/// Decodes and validates zero-copy [`BorrowedRingView`] slices from a `<dir>/<pid>.events` shared-memory image.
///
/// # Arguments
/// * `image` - Raw `<pid>.events` mapped file bytes.
///
/// # Returns
/// Vector of validated [`BorrowedRingView`] entries ordered by ring-directory slot.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if magic, directory bounds, or ring payload offsets are malformed (`OSEC-2026-25`).
pub fn decode_mmap_events_views(image: &[u8]) -> OlangResult<Vec<BorrowedRingView<'_>>> {
    if image.len() < EVENTS_MMAP_HEADER_BYTES {
        return Err(OlangError::RuntimeFault {
            subsystem: "runtime-events",
            reason: format!(
                "truncated <pid>.events header {} < {EVENTS_MMAP_HEADER_BYTES} (OSEC-2026-25)",
                image.len()
            ),
        });
    }
    let magic = read_le_u64_inbounds(image, 0);
    if magic != EVENTS_MMAP_FILE_MAGIC {
        return Err(OlangError::RuntimeFault {
            subsystem: "runtime-events",
            reason: format!("invalid <pid>.events magic {magic:#x} (OSEC-2026-25)"),
        });
    }
    let dir_slots = usize::try_from(read_le_u64_inbounds(image, 8)).unwrap_or(0);
    let dir_base = usize::try_from(read_le_u64_inbounds(image, 16)).unwrap_or(0);
    let dir_end = dir_slots
        .checked_mul(EVENTS_RING_DIR_ENTRY_BYTES)
        .and_then(|n| dir_base.checked_add(n))
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "runtime-events",
            reason: String::from("<pid>.events directory size overflow (OSEC-2026-25)"),
        })?;
    if dir_base < EVENTS_MMAP_HEADER_BYTES || dir_end > image.len() {
        return Err(OlangError::RuntimeFault {
            subsystem: "runtime-events",
            reason: format!(
                "<pid>.events directory {dir_base}..{dir_end} out of bounds {} (OSEC-2026-25)",
                image.len()
            ),
        });
    }
    let mut views = Vec::new();
    for slot_idx in 0..dir_slots {
        let entry_ofs =
            dir_base.saturating_add(slot_idx.saturating_mul(EVENTS_RING_DIR_ENTRY_BYTES));
        let occupied = read_le_u64_inbounds(image, entry_ofs);
        if occupied == 0 {
            continue;
        }
        let dom_id =
            usize::try_from(read_le_u64_inbounds(image, entry_ofs.saturating_add(8))).unwrap_or(0);
        let cap_words =
            usize::try_from(read_le_u64_inbounds(image, entry_ofs.saturating_add(16))).unwrap_or(0);
        let tail_word = read_le_u64_inbounds(image, entry_ofs.saturating_add(24));
        let head_word = read_le_u64_inbounds(image, entry_ofs.saturating_add(32));
        let data_ofs =
            usize::try_from(read_le_u64_inbounds(image, entry_ofs.saturating_add(40))).unwrap_or(0);
        let data_bytes = cap_words.saturating_mul(8);
        let Some(end_ofs) = data_ofs.checked_add(data_bytes) else {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: String::from("<pid>.events ring data offset overflow (OSEC-2026-25)"),
            });
        };
        let Some(payload) = image.get(data_ofs..end_ofs) else {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!(
                    "<pid>.events ring data {data_ofs}..{end_ofs} exceeds file len {} (OSEC-2026-25)",
                    image.len()
                ),
            });
        };
        let view = BorrowedRingView {
            domain_id: dom_id,
            cap_words,
            tail_word,
            head_word,
            payload,
        };
        validate_borrowed_ring_view(&view)?;
        views.push(view);
    }
    Ok(views)
}

/// Active producer `<dir>/<pid>.events` shared-memory mapping state owned by [`RuntimeEventsHub`].
#[derive(Debug)]
struct ProducerMmapState {
    /// Active environment/path/preserve configuration.
    config: RuntimeEventsEnvConfig,
    /// Reserved directory slot count in the mapped `<pid>.events` file.
    dir_slots: usize,
    /// Currently mapped region handle (`None` before `start`).
    region: Option<(MmapRegionId, usize, PathBuf)>,
    /// Set `true` when in-memory ring writes have not yet been flushed to `region`.
    dirty: bool,
}

/// Read-only external `<dir>/<pid>.events` attachment owned by an external [`CursorId`].
#[derive(Clone, Debug)]
struct ExternalCursorAttachment {
    /// Attached read-only [`MmapRegionId`].
    region_id: MmapRegionId,
    /// Mapped byte length at attach time.
    byte_len: usize,
    /// Resolved `<dir>/<pid>.events` path.
    path: PathBuf,
}

/// Opaque cursor handle ID managed by [`RuntimeEventsHub`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CursorId(pub u64);

/// Multi-domain `Runtime_events` coordinator managing per-domain rings, `<pid>.events` mmap backing, and cursors.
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
    /// External `<dir>/<pid>.events` read-only cursor attachments.
    external_cursors: BTreeMap<CursorId, ExternalCursorAttachment>,
    /// Optional shared-memory `<pid>.events` backend (`Posix` / `Win32` / `InMemory`).
    mmap_backend: Option<EventsMmapBackend>,
    /// Optional producer `<dir>/<pid>.events` mapping configuration and region state.
    producer_mmap: Option<ProducerMmapState>,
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
            external_cursors: BTreeMap::new(),
            mmap_backend: None,
            producer_mmap: None,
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
            external_cursors: BTreeMap::new(),
            mmap_backend: None,
            producer_mmap: None,
            next_cursor_id: 1,
        })
    }

    /// Returns the current hub [`RingStatus`].
    ///
    /// # Returns
    /// Current [`RingStatus`].
    #[must_use]
    pub const fn status(&self) -> RingStatus {
        self.status
    }

    /// Configures the [`EventsMmapBackend`] and [`RuntimeEventsEnvConfig`] backing `<dir>/<pid>.events`,
    /// auto-starting immediately if `config.startup == EventsStartupPolicy::AutoStartOnInit`.
    ///
    /// # Arguments
    /// * `backend` - [`EventsMmapBackend`] (`Posix`, `Win32`, or `InMemory`).
    /// * `config` - [`RuntimeEventsEnvConfig`] specifying `<dir>/<pid>.events` and preserve policy.
    /// * `timestamp_ns` - Timestamp used if `AutoStartOnInit` starts recording immediately.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `AutoStartOnInit` fails to create and map `<dir>/<pid>.events`.
    pub fn configure_mmap(
        &mut self,
        backend: EventsMmapBackend,
        config: RuntimeEventsEnvConfig,
        timestamp_ns: u64,
    ) -> OlangResult<()> {
        let auto_start = config.startup == EventsStartupPolicy::AutoStartOnInit;
        self.mmap_backend = Some(backend);
        self.producer_mmap = Some(ProducerMmapState {
            config,
            dir_slots: INITIAL_MMAP_DIR_SLOTS,
            region: None,
            dirty: false,
        });
        if auto_start {
            self.start(timestamp_ns)?;
        }
        Ok(())
    }

    /// Ensures a default host OS [`EventsMmapBackend`] and [`RuntimeEventsEnvConfig::from_process_env`]
    /// are installed prior to `Runtime_events.start`.
    pub fn ensure_host_mmap_configured(&mut self) {
        if self.mmap_backend.is_none() {
            self.mmap_backend = Some(EventsMmapBackend::host_default());
        }
        if self.producer_mmap.is_none() {
            self.producer_mmap = Some(ProducerMmapState {
                config: RuntimeEventsEnvConfig::from_process_env(),
                dir_slots: INITIAL_MMAP_DIR_SLOTS,
                region: None,
                dirty: false,
            });
        }
    }

    /// Returns the active `<dir>/<pid>.events` path when the producer shared-memory ring is mapped.
    ///
    /// # Returns
    /// `Some(&Path)` when mapped, or `None` when stopped/unmapped.
    #[must_use]
    pub fn active_mmap_path(&self) -> Option<&Path> {
        self.producer_mmap
            .as_ref()
            .and_then(|st| st.region.as_ref().map(|(_, _, p)| p.as_path()))
    }

    /// Borrows the configured [`EventsMmapBackend`], if present.
    ///
    /// # Returns
    /// `Option<&EventsMmapBackend>`.
    #[must_use]
    pub const fn mmap_backend(&self) -> Option<&EventsMmapBackend> {
        self.mmap_backend.as_ref()
    }

    /// Flushes the current ring directory and domain ring buffers into the mapped `<dir>/<pid>.events` region.
    ///
    /// Creates the mapping on first call after `start`, or resizes it via [`SharedMmapPort::resize_mapping`](olang_ports::mmap::SharedMmapPort::resize_mapping)
    /// when new domain rings grow the image.
    ///
    /// # Errors
    /// Returns [`OlangError`] on `SharedMmapPort` map, resize, write, or flush failure.
    pub fn sync_mmap(&mut self) -> OlangResult<()> {
        let (Some(backend), Some(st)) = (&self.mmap_backend, &mut self.producer_mmap) else {
            return Ok(());
        };
        if self.rings.len() > st.dir_slots {
            st.dir_slots = self.rings.len().next_power_of_two();
        }
        let image = encode_mmap_events_image(
            &self.rings,
            self.default_cap_words,
            st.dir_slots,
            &st.config,
        );
        let region_id = if let Some((rid, cur_len, _)) = &mut st.region {
            if image.len() != *cur_len {
                backend.resize_mapping(*rid, image.len())?;
                *cur_len = image.len();
            }
            *rid
        } else {
            let path = st.config.events_file_path();
            let info =
                backend.create_and_map(&path, image.len(), MmapAccessMode::ReadWriteShared)?;
            st.region = Some((info.region_id, info.byte_len, info.path));
            info.region_id
        };
        backend.write_slice(region_id, 0, &image)?;
        backend.flush_mapping(region_id)?;
        st.dirty = false;
        Ok(())
    }

    /// Flushes dirty ring mutations to `<dir>/<pid>.events` if `dirty` is set.
    ///
    /// # Errors
    /// Returns [`OlangError`] if [`Self::sync_mmap`] fails.
    pub fn sync_mmap_if_dirty(&mut self) -> OlangResult<()> {
        let is_dirty = self.producer_mmap.as_ref().is_some_and(|st| st.dirty);
        if is_dirty {
            self.sync_mmap()?;
        }
        Ok(())
    }

    /// Marks the producer `<dir>/<pid>.events` mapping dirty after an in-memory event emission.
    const fn mark_mmap_dirty(&mut self) {
        if let Some(st) = &mut self.producer_mmap {
            st.dirty = true;
        }
    }

    /// Unmaps the active producer `<dir>/<pid>.events` region and unlinks it when `RemoveOnCleanExit` is set.
    fn release_producer_mmap_region(&mut self) {
        let maybe_release = self
            .mmap_backend
            .as_ref()
            .zip(self.producer_mmap.as_mut())
            .and_then(|(backend, st)| {
                st.dirty = false;
                st.region
                    .take()
                    .map(|(rid, _, path)| (backend, rid, path, st.config.preserve))
            });
        if let Some((backend, rid, path, preserve)) = maybe_release {
            let _ = backend.unmap(rid);
            if preserve == EventsTeardownPolicy::RemoveOnCleanExit {
                backend.remove_backing_file_if_host(&path);
            }
        }
    }

    /// Starts ring recording (`Runtime_events.start`), creating domain `0`'s ring and syncing `<dir>/<pid>.events`.
    ///
    /// # Arguments
    /// * `timestamp_ns` - Startup timestamp.
    ///
    /// # Errors
    /// Returns [`OlangError`] on ring or `<pid>.events` mmap initialization failure.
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
        self.sync_mmap()
    }

    /// Pauses all domain rings (`Runtime_events.pause`) and flushes `<dir>/<pid>.events`.
    ///
    /// # Arguments
    /// * `timestamp_ns` - Pause timestamp.
    ///
    /// # Errors
    /// Returns [`OlangError`] if lifecycle emission or mmap sync fails.
    pub fn pause(&mut self, timestamp_ns: u64) -> OlangResult<()> {
        if self.status == RingStatus::Active {
            for ring in self.rings.values_mut() {
                ring.emit_lifecycle(timestamp_ns, LifecycleKind::RingPause, None)?;
                ring.set_status(RingStatus::Paused);
            }
            self.status = RingStatus::Paused;
            self.sync_mmap()?;
        }
        Ok(())
    }

    /// Resumes paused domain rings (`Runtime_events.resume`) and flushes `<dir>/<pid>.events`.
    ///
    /// # Arguments
    /// * `timestamp_ns` - Resume timestamp.
    ///
    /// # Errors
    /// Returns [`OlangError`] if lifecycle emission or mmap sync fails.
    pub fn resume(&mut self, timestamp_ns: u64) -> OlangResult<()> {
        if self.status == RingStatus::Paused {
            self.status = RingStatus::Active;
            for ring in self.rings.values_mut() {
                ring.set_status(RingStatus::Active);
                ring.emit_lifecycle(timestamp_ns, LifecycleKind::RingResume, None)?;
            }
            self.sync_mmap()?;
        }
        Ok(())
    }

    /// Stops ring recording, emits `EV_RING_STOP`, unmaps `<dir>/<pid>.events`, and honors `OCAML_RUNTIME_EVENTS_PRESERVE`.
    ///
    /// # Arguments
    /// * `timestamp_ns` - Shutdown timestamp.
    ///
    /// # Errors
    /// Returns [`OlangError`] if flushing a preserved `<pid>.events` mapping fails.
    pub fn stop_and_cleanup(&mut self, timestamp_ns: u64) -> OlangResult<()> {
        if self.status != RingStatus::Stopped {
            for ring in self.rings.values_mut() {
                ring.set_status(RingStatus::Active);
                ring.emit_lifecycle(timestamp_ns, LifecycleKind::RingStop, None)?;
                ring.set_status(RingStatus::Stopped);
            }
            self.status = RingStatus::Stopped;
            self.mark_mmap_dirty();
        }
        let preserve = self
            .producer_mmap
            .as_ref()
            .map_or(EventsTeardownPolicy::RemoveOnCleanExit, |st| {
                st.config.preserve
            });
        if preserve == EventsTeardownPolicy::PreserveFileForPostMortem {
            self.sync_mmap_if_dirty()?;
        }
        self.release_producer_mmap_region();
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
        self.mark_mmap_dirty();
        let cur_status = self.status;
        let cap = self.default_cap_words;
        match self.rings.entry(domain_id) {
            std::collections::btree_map::Entry::Occupied(occ) => Ok(occ.into_mut()),
            std::collections::btree_map::Entry::Vacant(vac) => {
                let mut ring = DomainEventRing::new(domain_id, cap)?;
                ring.set_status(cur_status);
                Ok(vac.insert(ring))
            }
        }
    }

    /// Emits a typed [`RuntimePhase`] `Begin` or `End` event on `domain_id` when active.
    ///
    /// # Arguments
    /// * `domain_id` - Emitting domain identifier.
    /// * `timestamp_ns` - Monotonic timestamp.
    /// * `edge` - [`PhaseEdge::Begin`] or [`PhaseEdge::End`].
    /// * `phase` - [`RuntimePhase`] variant.
    ///
    /// # Errors
    /// Returns [`OlangError`] if the hub is stopped or reservation fails.
    pub fn record_runtime_phase(
        &mut self,
        domain_id: usize,
        timestamp_ns: u64,
        edge: PhaseEdge,
        phase: RuntimePhase,
    ) -> OlangResult<()> {
        self.domain_ring_mut(domain_id)?
            .emit_phase(timestamp_ns, edge, phase.to_ordinal())
    }

    /// Emits a typed [`RuntimeCounter`] sample on `domain_id` when active.
    ///
    /// # Arguments
    /// * `domain_id` - Emitting domain identifier.
    /// * `timestamp_ns` - Monotonic timestamp.
    /// * `counter` - [`RuntimeCounter`] variant.
    /// * `value` - Sampled 64-bit counter value.
    ///
    /// # Errors
    /// Returns [`OlangError`] if the hub is stopped or reservation fails.
    pub fn record_runtime_counter(
        &mut self,
        domain_id: usize,
        timestamp_ns: u64,
        counter: RuntimeCounter,
        value: u64,
    ) -> OlangResult<()> {
        self.domain_ring_mut(domain_id)?
            .emit_counter(timestamp_ns, counter.to_ordinal(), value)
    }

    /// Emits a [`LifecycleKind`] transition (such as `DomainSpawn` or `DomainTerminate`) on `domain_id`.
    ///
    /// # Arguments
    /// * `domain_id` - Emitting domain identifier.
    /// * `timestamp_ns` - Monotonic timestamp.
    /// * `kind` - [`LifecycleKind`].
    /// * `argument` - Optional positive integer payload.
    ///
    /// # Errors
    /// Returns [`OlangError`] if the hub is stopped or reservation fails.
    pub fn record_domain_lifecycle(
        &mut self,
        domain_id: usize,
        timestamp_ns: u64,
        kind: LifecycleKind,
        argument: Option<u32>,
    ) -> OlangResult<()> {
        self.domain_ring_mut(domain_id)?
            .emit_lifecycle(timestamp_ns, kind, argument)
    }

    /// Allocates an in-process consumer [`CursorId`] (`Runtime_events.create_cursor None`).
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

    /// Attaches a cross-process / external read-only consumer cursor to `<dir>/<pid>.events`
    /// (`Runtime_events.create_cursor (Some (dir, pid))`).
    ///
    /// # Arguments
    /// * `dir` - Directory containing `<pid>.events`.
    /// * `pid` - Target process identifier.
    ///
    /// # Returns
    /// Fresh [`CursorId`] backed by a read-only [`SharedMmapPort`](olang_ports::mmap::SharedMmapPort) region.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `<dir>/<pid>.events` does not exist, fails to map, or has an invalid header.
    pub fn create_external_cursor(&mut self, dir: &Path, pid: u32) -> OlangResult<CursorId> {
        self.ensure_host_mmap_configured();
        self.sync_mmap_if_dirty()?;
        let path = events_path_for_dir_and_pid(dir, pid);
        let backend = self
            .mmap_backend
            .get_or_insert_with(EventsMmapBackend::host_default);
        let info = backend.attach_existing(&path, MmapAccessMode::ReadOnly)?;
        let raw_bytes = backend.read_slice(info.region_id, 0, info.byte_len)?;
        let views = match decode_mmap_events_views(&raw_bytes) {
            Ok(v) => v,
            Err(err) => {
                let _ = backend.unmap(info.region_id);
                return Err(err);
            }
        };
        let mut init_positions = BTreeMap::new();
        for v in &views {
            init_positions.insert(v.domain_id, v.tail_word);
        }
        let id = CursorId(self.next_cursor_id);
        self.next_cursor_id = self.next_cursor_id.saturating_add(1);
        self.cursors.insert(id, init_positions);
        self.external_cursors.insert(
            id,
            ExternalCursorAttachment {
                region_id: info.region_id,
                byte_len: info.byte_len,
                path: info.path,
            },
        );
        Ok(id)
    }

    /// Frees a consumer [`CursorId`] (`Runtime_events.free_cursor`), unmapping any external `<pid>.events` view.
    ///
    /// # Arguments
    /// * `cursor` - [`CursorId`] to release.
    pub fn free_cursor(&mut self, cursor: CursorId) {
        self.cursors.remove(&cursor);
        let backend = &self.mmap_backend;
        let _ = self
            .external_cursors
            .remove(&cursor)
            .zip(backend.as_ref())
            .map(|(ext, b)| b.unmap(ext.region_id));
    }

    /// Reads the raw mapped `<pid>.events` bytes for an external cursor, re-attaching if the producer grew the file.
    ///
    /// # Arguments
    /// * `cursor` - Attached external [`CursorId`].
    ///
    /// # Returns
    /// `Ok(Some(image_bytes))` when `cursor` is an external cursor, or `Ok(None)` for in-process cursors.
    ///
    /// # Errors
    /// Returns [`OlangError`] if remapping or reading `<pid>.events` fails.
    fn read_external_cursor_image(&mut self, cursor: CursorId) -> OlangResult<Option<Vec<u8>>> {
        if self.external_cursors.contains_key(&cursor) {
            self.sync_mmap_if_dirty()?;
        }
        let Some(ext) = self.external_cursors.get_mut(&cursor) else {
            return Ok(None);
        };
        let backend = self
            .mmap_backend
            .get_or_insert_with(EventsMmapBackend::host_default);
        let fresh = backend.attach_existing(&ext.path, MmapAccessMode::ReadOnly)?;
        let _ = backend.unmap(ext.region_id);
        ext.region_id = fresh.region_id;
        ext.byte_len = fresh.byte_len;
        backend.read_slice(ext.region_id, 0, ext.byte_len).map(Some)
    }

    /// Snapshots all domain rings visible to `cursor` along with `cursor`'s read position per domain.
    ///
    /// # Arguments
    /// * `cursor` - Live [`CursorId`] (in-process or external `(dir, pid)`).
    ///
    /// # Returns
    /// Vector of `(cursor_word, RingViewSnapshot)` pairs ordered by `domain_id`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `cursor` is closed or an external `<pid>.events` image is invalid.
    pub fn snapshot_for_cursor(
        &mut self,
        cursor: CursorId,
    ) -> OlangResult<Vec<(u64, RingViewSnapshot)>> {
        if !self.cursors.contains_key(&cursor) {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!("Runtime_events cursor {} is closed or invalid", cursor.0),
            });
        }
        if let Some(image) = self.read_external_cursor_image(cursor)? {
            let views = decode_mmap_events_views(&image)?;
            let pos_map = self.cursors.get(&cursor);
            let mut out = Vec::with_capacity(views.len());
            for v in views {
                let cur_pos = pos_map
                    .and_then(|m| m.get(&v.domain_id).copied())
                    .unwrap_or(v.tail_word);
                out.push((
                    cur_pos,
                    RingViewSnapshot {
                        domain_id: v.domain_id,
                        cap_words: v.cap_words,
                        tail_word: v.tail_word,
                        head_word: v.head_word,
                        payload: v.payload.to_vec(),
                    },
                ));
            }
            return Ok(out);
        }
        let pos_map = self.cursors.get(&cursor);
        let mut out = Vec::with_capacity(self.rings.len());
        for (&dom_id, ring) in &self.rings {
            let snap = ring.snapshot();
            let cur_pos = pos_map
                .and_then(|m| m.get(&dom_id).copied())
                .unwrap_or(snap.tail_word);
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

    /// Polls all domain rings through `cursor` up to `max_events` per domain (`Runtime_events.read_poll`),
    /// borrowing in-process `&[u8]` ring slices directly without cloning `8 MiB` `Vec<u8>` snapshots!
    ///
    /// # Arguments
    /// * `cursor` - Live [`CursorId`] (in-process or external `(dir, pid)`).
    /// * `max_events` - Optional per-domain event budget.
    /// * `out_events` - Output vector receiving decoded events.
    ///
    /// # Returns
    /// Total count of non-padding events consumed across all domains.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `cursor` is closed or any ring fails `OSEC-2026-25`/`26`.
    pub fn read_poll(
        &mut self,
        cursor: CursorId,
        max_events: Option<usize>,
        out_events: &mut Vec<DecodedRuntimeEvent>,
    ) -> OlangResult<usize> {
        if let Some(image) = self.read_external_cursor_image(cursor)? {
            let views = decode_mmap_events_views(&image)?;
            let mut total = 0_usize;
            for view in views {
                let mut cur_word = self
                    .cursors
                    .get(&cursor)
                    .and_then(|m| m.get(&view.domain_id).copied())
                    .unwrap_or(view.tail_word);
                let n = poll_borrowed_ring_slice(&view, &mut cur_word, max_events, out_events)?;
                self.advance_cursor(cursor, view.domain_id, cur_word)?;
                total = total.saturating_add(n);
            }
            return Ok(total);
        }

        let Some(pos_map) = self.cursors.get_mut(&cursor) else {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!("Runtime_events cursor {} is closed or invalid", cursor.0),
            });
        };
        let mut total = 0_usize;
        for (&dom_id, ring) in &self.rings {
            let view = ring.borrowed_view();
            let mut cur_word = pos_map.get(&dom_id).copied().unwrap_or(view.tail_word);
            let n = poll_borrowed_ring_slice(&view, &mut cur_word, max_events, out_events)?;
            pos_map.insert(dom_id, cur_word);
            total = total.saturating_add(n);
        }
        Ok(total)
    }
}

impl Drop for RuntimeEventsHub {
    fn drop(&mut self) {
        if let Some(backend) = &self.mmap_backend {
            for (_, ext) in core::mem::take(&mut self.external_cursors) {
                let _ = backend.unmap(ext.region_id);
            }
        }
        self.release_producer_mmap_region();
    }
}
