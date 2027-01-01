// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! All-OS stack unwinding, backtrace-site registration, DWARF `.debug_line`, and `Printexc` symbolization.

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

use olang_error::OlangResult;
use olang_types::ocaml_abi::{BlockTag, OcamlInt63, Wosize};

use crate::frametable::{
    StackMapArch, detect_needed_stackmap_slide, query_host_image_slide_for_addr,
};
use crate::ports::HostDwarfReadPort;
use crate::value::RuntimeValue;

use super::{
    or_raise_invalid_arg, with_gc_roots_and_frametables, with_global_inner, with_thread_domain,
    write_block_words_unchecked,
};

/// DWARF v4/v5 `.debug_line` decoder, `Printexc` slot formatting, and hardware frame-pointer walker.
mod dwarf_and_stack;
/// Clean-room Microsoft MSF v7.00 PDB `CodeView` C13 (`DEBUG_S_LINES`) line decoder.
mod pdb_codeview;
pub(in crate::ffi) use dwarf_and_stack::current_frame_pointer;
pub use dwarf_and_stack::{
    append_os_thread_stack_bounds, format_backtrace_slot_line, format_raw_backtrace_lines,
    ingest_dwarf_debug_lines_from_port, parse_dwarf_debug_line_entries,
    push_validated_stack_bounds, walk_fp_chain_within_ranges,
};
pub use pdb_codeview::{PE64_DEFAULT_IMAGE_BASE, parse_pdb_debug_line_entries};

/// Default maximum frame depth captured automatically on `raise` when backtraces are enabled.
const DEFAULT_EXN_BACKTRACE_DEPTH: usize = 64;

/// 8-byte ASCII magic `"OLANGBTS"` (`0x5354_4247_4E41_4C4F`) identifying `@__olang_backtrace_sites`.
pub const BACKTRACE_SITES_MAGIC: u64 = 0x5354_4247_4E41_4C4F;

/// Binary format version (`1`) of `@__olang_backtrace_sites`.
pub const BACKTRACE_SITES_VERSION: u32 = 1;

/// Maximum inferred byte span (`64 KiB`) assigned when a function site record carries `pc_span == 0`.
const MAX_INFERRED_FN_SPAN_BYTES: u64 = 65_536;

/// Symbolic source-span metadata registered for a compiled PC or PC range (`Printexc.backtrace_slot`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BacktraceDebugEntry {
    /// Whether this PC site corresponds to an explicit `raise` (`true`) or call (`false`).
    pub is_raise: bool,
    /// Whether this entry represents an inlined frame (`true`) or physical frame (`false`).
    pub is_inline: bool,
    /// Source file path (`filename`).
    pub filename: String,
    /// 1-based source line number (`line_number`).
    pub line: i64,
    /// Starting column / character offset (`start_char`).
    pub start_char: i64,
    /// Ending column / character offset (`end_char`).
    pub end_char: i64,
    /// Enclosing function or module definition name (`defname`).
    pub defname: String,
}

/// Classification flags for an [`EncodedBacktraceSite`] without raw boolean parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BacktraceSiteKind {
    /// Physical call site (`is_raise = false`, `is_inline = false`).
    PhysicalCall,
    /// Explicit `raise` site (`is_raise = true`, `is_inline = false`).
    PhysicalRaise,
    /// Inlined call frame (`is_raise = false`, `is_inline = true`).
    InlinedCall,
    /// Inlined `raise` frame (`is_raise = true`, `is_inline = true`).
    InlinedRaise,
}

impl BacktraceSiteKind {
    /// Encodes `self` into the low 2 flag bits of `flags_and_depth`.
    ///
    /// # Returns
    /// Packed 2-bit flag value (`bit 0 = is_raise`, `bit 1 = is_inline`).
    #[must_use]
    pub const fn to_flag_bits(self) -> u32 {
        match self {
            Self::PhysicalCall => 0,
            Self::PhysicalRaise => 1,
            Self::InlinedCall => 2,
            Self::InlinedRaise => 3,
        }
    }

    /// Decodes `(is_raise, is_inline)` from `flags_and_depth`.
    ///
    /// # Arguments
    /// * `bits` - Raw `flags_and_depth` word.
    ///
    /// # Returns
    /// Pair `(is_raise, is_inline)`.
    #[must_use]
    pub const fn decode_pair(bits: u32) -> (bool, bool) {
        ((bits & 1) != 0, (bits & 2) != 0)
    }
}

/// High-level descriptor serialized into `@__olang_backtrace_sites` by codegen or unit tests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedBacktraceSite {
    /// Function or call-site start virtual address (`unslid` or dynamically relocated).
    pub pc_start: u64,
    /// Byte length of the covered PC range (`0` infers `[pc_start, next_fn_pc_start)`).
    pub pc_span: u32,
    /// Inline frame ordinal (`0` for physical/innermost site, `1..` for outer inlined callers).
    pub inline_depth: u16,
    /// Call vs raise and physical vs inline classification.
    pub kind: BacktraceSiteKind,
    /// Source `.ml` filename.
    pub filename: String,
    /// Enclosing OCaml definition or mangled symbol name.
    pub defname: String,
    /// 1-based source line number.
    pub line: i32,
    /// Starting character column.
    pub start_col: i32,
    /// Ending character column.
    pub end_col: i32,
}

/// Half-open PC interval `[pc_start, pc_end)` entry stored in [`debug_range_table`].
#[derive(Clone, Debug)]
struct PcRangeEntry {
    /// Exclusive upper PC bound (`pc_end > pc_start`).
    pc_end: u64,
    /// Resolved [`BacktraceDebugEntry`] payload.
    entry: BacktraceDebugEntry,
}

/// Global exact `(pc_word, inline_depth) -> BacktraceDebugEntry` symbolization table.
///
/// # Returns
/// Reference to the process-wide exact backtrace debug slot mutex map.
fn debug_slot_table() -> &'static Mutex<BTreeMap<(u64, i64), BacktraceDebugEntry>> {
    static TABLE: OnceLock<Mutex<BTreeMap<(u64, i64), BacktraceDebugEntry>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Global range `(inline_depth, pc_start) -> PcRangeEntry` symbolization table for function/DWARF intervals.
///
/// # Returns
/// Reference to the process-wide PC-range backtrace mutex map.
fn debug_range_table() -> &'static Mutex<BTreeMap<(i64, u64), PcRangeEntry>> {
    static RANGES: OnceLock<Mutex<BTreeMap<(i64, u64), PcRangeEntry>>> = OnceLock::new();
    RANGES.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Shared [`HostDwarfReadPort`] instance tracking the running executable and `Dynlink` plugins.
///
/// # Returns
/// Reference to the global [`HostDwarfReadPort`].
#[must_use]
pub fn global_host_dwarf_port() -> &'static HostDwarfReadPort {
    static PORT: OnceLock<HostDwarfReadPort> = OnceLock::new();
    PORT.get_or_init(HostDwarfReadPort::new)
}

/// Registers symbolic location metadata for exact `(pc_word, inline_depth)` used by `Printexc`.
///
/// # Arguments
/// * `pc_word` - Untagged return-PC word (matching `raw_backtrace_entry` untagged integer value).
/// * `inline_depth` - Inline frame index (`0` for physical leaf site).
/// * `entry` - [`BacktraceDebugEntry`] location record.
pub fn register_backtrace_debug_entry(pc_word: u64, inline_depth: i64, entry: BacktraceDebugEntry) {
    debug_slot_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert((pc_word, inline_depth), entry);
}

/// Registers symbolic location metadata across the half-open PC interval `[pc_start, pc_end)`.
///
/// # Arguments
/// * `pc_start` - Inclusive lower PC bound (63-bit masked).
/// * `pc_end` - Exclusive upper PC bound (`> pc_start`).
/// * `inline_depth` - Inline frame index (`0` for physical/innermost site).
/// * `entry` - [`BacktraceDebugEntry`] location record.
pub fn register_backtrace_debug_range(
    pc_start: u64,
    pc_end: u64,
    inline_depth: i64,
    entry: BacktraceDebugEntry,
) {
    let lo = pc_start & 0x3FFF_FFFF_FFFF_FFFF;
    let hi = pc_end & 0x3FFF_FFFF_FFFF_FFFF;
    if lo == 0 || hi <= lo {
        return;
    }
    debug_range_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert((inline_depth, lo), PcRangeEntry { pc_end: hi, entry });
}

/// Queries [`debug_range_table`] for `probe_pc` at `inline_depth`.
///
/// # Arguments
/// * `probe_pc` - Candidate instruction PC (`return_pc - 1` or `return_pc`).
/// * `inline_depth` - Inline frame depth.
///
/// # Returns
/// `Some(BacktraceDebugEntry)` when `probe_pc` falls inside `[pc_start, pc_end)`.
fn lookup_range_entry(probe_pc: u64, inline_depth: i64) -> Option<BacktraceDebugEntry> {
    let guard = debug_range_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (_, found) = guard
        .range((inline_depth, 0)..=(inline_depth, probe_pc))
        .next_back()?;
    let res = (probe_pc < found.pc_end).then(|| found.entry.clone());
    drop(guard);
    res
}

/// Lazily ingests `.debug_line` rows from [`global_host_dwarf_port`] once on the first unresolved PC query.
fn ensure_host_dwarf_debug_lines_loaded() {
    static LOADED: OnceLock<()> = OnceLock::new();
    let () = *LOADED.get_or_init(|| {
        let _ = ingest_dwarf_debug_lines_from_port(global_host_dwarf_port());
    });
}

/// Resolves `(pc_word, inline_depth)` against exact entries, `@__olang_backtrace_sites` ranges,
/// and lazily loaded DWARF `.debug_line` tables.
///
/// # Arguments
/// * `pc_word` - Untagged 63-bit return-PC word.
/// * `inline_depth` - Inline frame index (`0..`).
///
/// # Returns
/// `Some(BacktraceDebugEntry)` when debug metadata exists for `(pc_word, inline_depth)`, else `None`.
#[must_use]
pub fn resolve_backtrace_debug_entry(
    pc_word: u64,
    inline_depth: i64,
) -> Option<BacktraceDebugEntry> {
    install_backtrace_sites_hook();
    let exact_opt = debug_slot_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(pc_word, inline_depth))
        .cloned();
    if let Some(exact) = exact_opt {
        return (exact.line > 0).then_some(exact);
    }
    let call_pc = pc_word.saturating_sub(1);
    ensure_host_dwarf_debug_lines_loaded();
    lookup_range_entry(call_pc, inline_depth)
        .or_else(|| lookup_range_entry(pc_word, inline_depth))
        .filter(|entry| entry.line > 0)
}

/// Demangles an internal `@<Unit>__<fn>` symbol into idiomatic OCaml `"Unit.fn"` notation for `Printexc`.
///
/// # Arguments
/// * `raw_name` - Raw function symbol or already-demangled OCaml definition name.
///
/// # Returns
/// Human-readable OCaml definition name (`"Stdlib__List__map"` -> `"Stdlib.List.map"`).
#[must_use]
pub fn demangle_ocaml_defname(raw_name: &str) -> String {
    let stripped = raw_name.strip_prefix('_').unwrap_or(raw_name);
    if !stripped.contains("__") {
        return raw_name.to_owned();
    }
    if let Some(unit) = stripped.strip_suffix("__init")
        && !unit.is_empty()
    {
        return unit.replace("__", ".");
    }
    stripped.replace("__", ".")
}

/// Serializes `sites` into a self-delimited `@__olang_backtrace_sites` (`OLANGBTS` v1) byte vector.
///
/// # Arguments
/// * `sites` - Slice of [`EncodedBacktraceSite`] records.
///
/// # Returns
/// 8-byte-aligned binary `@__olang_backtrace_sites` table bytes.
#[must_use]
pub fn encode_backtrace_sites_bytes(sites: &[EncodedBacktraceSite]) -> Vec<u8> {
    let count_u64 = u64::try_from(sites.len()).unwrap_or(0);
    let ver_and_count = u64::from(BACKTRACE_SITES_VERSION) | (count_u64 << 32);
    let mut pool = Vec::new();
    let mut spans = Vec::with_capacity(sites.len());
    for site in sites {
        let f_off = u32::try_from(pool.len()).unwrap_or(0);
        let f_bytes = site.filename.as_bytes();
        pool.extend_from_slice(f_bytes);
        let f_len = u32::try_from(f_bytes.len()).unwrap_or(0);
        let d_off = u32::try_from(pool.len()).unwrap_or(0);
        let d_bytes = site.defname.as_bytes();
        pool.extend_from_slice(d_bytes);
        let d_len = u32::try_from(d_bytes.len()).unwrap_or(0);
        spans.push((f_off, f_len, d_off, d_len));
    }
    let pool_len_u32 = u32::try_from(pool.len()).unwrap_or(0);
    let mut out = Vec::with_capacity(
        16_usize
            .saturating_add(sites.len().saturating_mul(48))
            .saturating_add(pool.len()),
    );
    out.extend_from_slice(&BACKTRACE_SITES_MAGIC.to_le_bytes());
    out.extend_from_slice(&ver_and_count.to_le_bytes());
    for (site, &(f_off, f_len, d_off, d_len)) in sites.iter().zip(spans.iter()) {
        let flags_and_depth = site.kind.to_flag_bits() | (u32::from(site.inline_depth) << 16);
        out.extend_from_slice(&site.pc_start.to_le_bytes());
        out.extend_from_slice(&site.pc_span.to_le_bytes());
        out.extend_from_slice(&flags_and_depth.to_le_bytes());
        out.extend_from_slice(&f_off.to_le_bytes());
        out.extend_from_slice(&f_len.to_le_bytes());
        out.extend_from_slice(&d_off.to_le_bytes());
        out.extend_from_slice(&d_len.to_le_bytes());
        out.extend_from_slice(&site.line.to_le_bytes());
        out.extend_from_slice(&site.start_col.to_le_bytes());
        out.extend_from_slice(&site.end_col.to_le_bytes());
        out.extend_from_slice(&pool_len_u32.to_le_bytes());
    }
    out.extend_from_slice(&pool);
    out
}

/// Measures the exact self-delimited byte length of an `@__olang_backtrace_sites` header at `table_ptr`.
///
/// # Arguments
/// * `table_ptr` - Non-null pointer to an `OLANGBTS` v1 header.
///
/// # Returns
/// `Some((total_bytes, first_pc))` when valid and `record_count >= 1`, or `None` on invalid/empty header.
///
/// # Safety
/// Caller must ensure `table_ptr` points to a readable static `OLANGBTS` table when magic matches.
/// Reads a little-endian `u32` from `buf` at `off` (defaulting to `0` when already bounds-checked).
///
/// # Arguments
/// * `buf` - Source byte slice.
/// * `off` - Byte offset.
///
/// # Returns
/// Decoded little-endian `u32`.
fn le_u32_unchecked_or_zero(buf: &[u8], off: usize) -> u32 {
    buf.get(off..off.saturating_add(4))
        .and_then(<[u8]>::first_chunk::<4>)
        .copied()
        .map_or(0, u32::from_le_bytes)
}

/// Reads a little-endian `u64` from `buf` at `off` (defaulting to `0` when already bounds-checked).
///
/// # Arguments
/// * `buf` - Source byte slice.
/// * `off` - Byte offset.
///
/// # Returns
/// Decoded little-endian `u64`.
fn le_u64_unchecked_or_zero(buf: &[u8], off: usize) -> u64 {
    buf.get(off..off.saturating_add(8))
        .and_then(<[u8]>::first_chunk::<8>)
        .copied()
        .map_or(0, u64::from_le_bytes)
}

/// Byte-order encoding of an in-memory `@__olang_backtrace_sites` (`OLANGBTS` v1) table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BtsTableEndian {
    /// Little-endian words (`magic == b"OLANGBTS"`).
    Little,
    /// Big-endian words (`magic == b"STBGNALO"`, emitted on big-endian `s390x`).
    Big,
}

impl BtsTableEndian {
    /// Detects [`BtsTableEndian`] from the leading 8-byte magic header word of `buf`.
    ///
    /// # Arguments
    /// * `buf` - Slice of at least 8 bytes.
    ///
    /// # Returns
    /// `Some(BtsTableEndian)` when bytes `0..8` match [`BACKTRACE_SITES_MAGIC`] in either byte order.
    fn from_header(buf: &[u8]) -> Option<Self> {
        let raw = le_u64_unchecked_or_zero(buf, 0);
        if raw == BACKTRACE_SITES_MAGIC {
            Some(Self::Little)
        } else if raw == BACKTRACE_SITES_MAGIC.swap_bytes() {
            Some(Self::Big)
        } else {
            None
        }
    }

    /// Reads a `u32` from `buf` at `off` in `self`'s byte order.
    ///
    /// # Arguments
    /// * `buf` - Source byte slice.
    /// * `off` - Byte offset.
    ///
    /// # Returns
    /// Decoded `u32`.
    fn read_u32(self, buf: &[u8], off: usize) -> u32 {
        let v = le_u32_unchecked_or_zero(buf, off);
        match self {
            Self::Little => v,
            Self::Big => v.swap_bytes(),
        }
    }

    /// Reads a `u64` from `buf` at `off` in `self`'s byte order.
    ///
    /// # Arguments
    /// * `buf` - Source byte slice.
    /// * `off` - Byte offset.
    ///
    /// # Returns
    /// Decoded `u64`.
    fn read_u64(self, buf: &[u8], off: usize) -> u64 {
        let v = le_u64_unchecked_or_zero(buf, off);
        match self {
            Self::Little => v,
            Self::Big => v.swap_bytes(),
        }
    }
}

/// Computes `(total_byte_len, first_unslid_pc)` from an in-memory `@__olang_backtrace_sites` header.
///
/// # Arguments
/// * `table_ptr` - Non-null pointer to at least 16 header bytes (and 64 bytes when `count >= 1`).
///
/// # Returns
/// `Some((total_byte_len, first_pc))` when the `OLANGBTS` v1 header is valid and non-empty, else `None`.
///
/// # Safety
/// Caller must ensure `table_ptr` points to a mapped `@__olang_backtrace_sites` global or buffer with at least 16 readable bytes.
unsafe fn measure_backtrace_sites_table(table_ptr: *const u8) -> Option<(usize, u64)> {
    // SAFETY: Caller guarantees at least 16 header bytes are readable at non-null `table_ptr`.
    let hdr = unsafe { core::slice::from_raw_parts(table_ptr, 16) };
    let endian = BtsTableEndian::from_header(hdr)?;
    let info = endian.read_u64(hdr, 8);
    let ver = u32::try_from(info & 0xFFFF_FFFF).unwrap_or(0);
    let count = usize::try_from(info >> 32).unwrap_or(0);
    if ver != BACKTRACE_SITES_VERSION || count == 0 {
        return None;
    }
    // SAFETY: Valid `OLANGBTS` v1 table with `count >= 1` has at least `16 + 48` readable bytes.
    let first_rec = unsafe { core::slice::from_raw_parts(table_ptr.add(16), 48) };
    let first_pc = endian.read_u64(first_rec, 0);
    let pool_len = usize::try_from(endian.read_u32(first_rec, 44)).unwrap_or(0);
    let total = 16_usize
        .saturating_add(count.saturating_mul(48))
        .saturating_add(pool_len);
    Some((total, first_pc))
}

/// Decodes and registers all entries from an `@__olang_backtrace_sites` (`OLANGBTS` v1) byte slice
/// with an explicit PIE ASLR `vm_slide`.
///
/// # Arguments
/// * `bytes` - Raw `@__olang_backtrace_sites` byte slice.
/// * `vm_slide` - Signed ASLR virtual-memory slide added to each site's `pc_start`.
///
/// # Returns
/// Number of backtrace site entries registered (`0` on malformed or empty input).
#[must_use]
pub fn register_backtrace_sites_bytes_with_slide(bytes: &[u8], vm_slide: i64) -> usize {
    if bytes.len() < 16 {
        return 0;
    }
    let Some(endian) = BtsTableEndian::from_header(bytes) else {
        return 0;
    };
    let info = endian.read_u64(bytes, 8);
    let ver = u32::try_from(info & 0xFFFF_FFFF).unwrap_or(0);
    let count = usize::try_from(info >> 32).unwrap_or(0);
    if ver != BACKTRACE_SITES_VERSION || count == 0 {
        return 0;
    }
    let recs_end = 16_usize.saturating_add(count.saturating_mul(48));
    let (Some(recs_bytes), Some(pool)) = (bytes.get(16..recs_end), bytes.get(recs_end..)) else {
        return 0;
    };
    let mut parsed = Vec::with_capacity(count);
    for rec in recs_bytes.as_chunks::<48>().0 {
        if let Some(item) = decode_single_backtrace_site_rec(rec, pool, vm_slide, endian) {
            parsed.push(item);
        }
    }
    let mut sorted_starts: Vec<u64> = parsed.iter().map(|&(pc, _, _, _)| pc).collect();
    sorted_starts.sort_unstable();
    sorted_starts.dedup();
    for (slid_pc, span, depth, entry) in parsed {
        let masked_pc = slid_pc & 0x3FFF_FFFF_FFFF_FFFF;
        register_backtrace_debug_entry(masked_pc, depth, entry.clone());
        let end_pc = if span > 0 {
            slid_pc.saturating_add(u64::from(span))
        } else {
            let next_idx = sorted_starts.partition_point(|&p| p <= slid_pc);
            sorted_starts.get(next_idx).copied().map_or_else(
                || slid_pc.saturating_add(MAX_INFERRED_FN_SPAN_BYTES),
                |nxt| nxt.min(slid_pc.saturating_add(MAX_INFERRED_FN_SPAN_BYTES)),
            )
        };
        register_backtrace_debug_range(slid_pc, end_pc, depth, entry);
    }
    count
}

/// Decodes one 48-byte `OLANGBTS` record against `pool` and `vm_slide`.
///
/// # Arguments
/// * `rec` - 48-byte site record slice.
/// * `pool` - Trailing UTF-8 string pool slice.
/// * `vm_slide` - Signed ASLR VM slide.
/// * `endian` - Detected [`BtsTableEndian`] of the enclosing `OLANGBTS` table.
///
/// # Returns
/// `Some((slid_pc, pc_span, inline_depth, BacktraceDebugEntry))` when valid and non-zero, else `None`.
fn decode_single_backtrace_site_rec(
    rec: &[u8; 48],
    pool: &[u8],
    vm_slide: i64,
    endian: BtsTableEndian,
) -> Option<(u64, u32, i64, BacktraceDebugEntry)> {
    let raw_pc = endian.read_u64(rec, 0);
    let slid_pc = raw_pc.checked_add_signed(vm_slide)?;
    if slid_pc == 0 {
        return None;
    }
    let span = endian.read_u32(rec, 8);
    let flags_depth = endian.read_u32(rec, 12);
    let f_off = usize::try_from(endian.read_u32(rec, 16)).unwrap_or(0);
    let f_len = usize::try_from(endian.read_u32(rec, 20)).unwrap_or(0);
    let d_off = usize::try_from(endian.read_u32(rec, 24)).unwrap_or(0);
    let d_len = usize::try_from(endian.read_u32(rec, 28)).unwrap_or(0);
    let line = i64::from(endian.read_u32(rec, 32).cast_signed());
    let scol = i64::from(endian.read_u32(rec, 36).cast_signed());
    let ecol = i64::from(endian.read_u32(rec, 40).cast_signed());
    let fname_bytes = pool.get(f_off..f_off.saturating_add(f_len))?;
    let dname_bytes = pool.get(d_off..d_off.saturating_add(d_len))?;
    let (is_raise, is_inline) = BacktraceSiteKind::decode_pair(flags_depth);
    let depth = i64::from(flags_depth >> 16);
    let raw_def = String::from_utf8_lossy(dname_bytes);
    Some((
        slid_pc,
        span,
        depth,
        BacktraceDebugEntry {
            is_raise,
            is_inline,
            filename: String::from_utf8_lossy(fname_bytes).into_owned(),
            line,
            start_char: scol,
            end_char: ecol,
            defname: demangle_ocaml_defname(&raw_def),
        },
    ))
}

/// Registers a static `@__olang_backtrace_sites` table with an explicit ASLR `vm_slide`.
///
/// # Arguments
/// * `table_ptr` - Pointer to an `OLANGBTS` v1 table (`NULL` is ignored).
/// * `vm_slide` - Signed ASLR virtual-memory slide in bytes.
///
/// # Safety
/// Caller must pass `NULL` or a pointer to a valid static `OLANGBTS` v1 table.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_register_backtrace_sites_with_slide(
    table_ptr: *const u8,
    vm_slide: i64,
) {
    if table_ptr.is_null() {
        return;
    }
    // SAFETY: Caller guarantees non-null `table_ptr` references a static `OLANGBTS` header.
    let Some((byte_len, _)) = (unsafe { measure_backtrace_sites_table(table_ptr) }) else {
        return;
    };
    // SAFETY: `measure_backtrace_sites_table` verified the self-delimited table length.
    let bytes = unsafe { core::slice::from_raw_parts(table_ptr, byte_len) };
    let _ = register_backtrace_sites_bytes_with_slide(bytes, vm_slide);
}

/// Maximum number of static `@__olang_backtrace_sites` pointers buffered prior to runtime initialization.
const BOOTSTRAP_BACKTRACE_TABLE_CAP: usize = 512;

/// Lock-free bootstrap array capturing `@olang_rt_register_backtrace_sites` pointers without `std` locks.
static BOOTSTRAP_BACKTRACE_TABLES: [std::sync::atomic::AtomicUsize; BOOTSTRAP_BACKTRACE_TABLE_CAP] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; BOOTSTRAP_BACKTRACE_TABLE_CAP];

/// Monotonic count of entries written into [`BOOTSTRAP_BACKTRACE_TABLES`].
static BOOTSTRAP_BACKTRACE_TABLE_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Function-pointer signature stored in [`HOOK_REGISTER_BACKTRACE_SITES`].
type RegisterBacktraceSitesHookFn = unsafe fn(*const u8);

/// Lock-free registration hook activated once `GlobalFfiRuntime` or backtrace symbolization runs.
static HOOK_REGISTER_BACKTRACE_SITES: std::sync::atomic::AtomicPtr<()> =
    std::sync::atomic::AtomicPtr::new(core::ptr::null_mut());

/// Parses and registers a non-null static `@__olang_backtrace_sites` table with ASLR slide detection.
///
/// # Arguments
/// * `table_ptr` - Non-null pointer to a static `OLANGBTS` v1 table.
///
/// # Safety
/// Caller must ensure `table_ptr` points to a valid static `OLANGBTS` v1 header.
unsafe fn register_backtrace_sites_active(table_ptr: *const u8) {
    // SAFETY: Caller guarantees non-null `table_ptr` references a static `OLANGBTS` header.
    let Some((byte_len, first_pc)) = (unsafe { measure_backtrace_sites_table(table_ptr) }) else {
        return;
    };
    let (cand_slide, text_bounds) = query_host_image_slide_for_addr(table_ptr.addr());
    let slide = detect_needed_stackmap_slide(first_pc, cand_slide, text_bounds);
    // SAFETY: `measure_backtrace_sites_table` verified `[table_ptr .. table_ptr + byte_len)`.
    let bytes = unsafe { core::slice::from_raw_parts(table_ptr, byte_len) };
    let _ = register_backtrace_sites_bytes_with_slide(bytes, slide);
}

/// Activates [`HOOK_REGISTER_BACKTRACE_SITES`] and drains any buffered [`BOOTSTRAP_BACKTRACE_TABLES`].
pub(crate) fn install_backtrace_sites_hook() {
    let hook_fn: RegisterBacktraceSitesHookFn = register_backtrace_sites_active;
    // SAFETY: `RegisterBacktraceSitesHookFn` and `*mut ()` share identical pointer width and alignment.
    let hook_ptr: *mut () = unsafe { core::ptr::from_ref(&hook_fn).cast::<*mut ()>().read() };
    HOOK_REGISTER_BACKTRACE_SITES.store(hook_ptr, std::sync::atomic::Ordering::Release);
    let capped = BOOTSTRAP_BACKTRACE_TABLE_COUNT
        .load(std::sync::atomic::Ordering::Acquire)
        .min(BOOTSTRAP_BACKTRACE_TABLE_CAP);
    for slot in BOOTSTRAP_BACKTRACE_TABLES.iter().take(capped) {
        let addr = slot.swap(0, std::sync::atomic::Ordering::AcqRel);
        if addr != 0 {
            // SAFETY: `addr` was passed to `olang_rt_register_backtrace_sites` from a static `OLANGBTS` table.
            unsafe {
                register_backtrace_sites_active(core::ptr::with_exposed_provenance(addr));
            }
        }
    }
}

/// Registers a static `@__olang_backtrace_sites` table (`@olang_rt_register_backtrace_sites`),
/// deferring ASLR slide probing and `BTreeMap` allocation until the runtime or symbolizer is active.
///
/// # Arguments
/// * `table_ptr` - Pointer to an `OLANGBTS` v1 table (`NULL` is ignored).
///
/// # Safety
/// Caller must pass `NULL` or a pointer to a valid static `OLANGBTS` v1 table.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_register_backtrace_sites(table_ptr: *const u8) {
    if table_ptr.is_null() {
        return;
    }
    let hook_ptr = core::hint::black_box(&HOOK_REGISTER_BACKTRACE_SITES)
        .load(std::sync::atomic::Ordering::Acquire);
    if !hook_ptr.is_null() {
        // SAFETY: Non-null `hook_ptr` was stored exclusively from `register_backtrace_sites_active`.
        let hook: RegisterBacktraceSitesHookFn = unsafe {
            core::ptr::from_ref(&hook_ptr)
                .cast::<RegisterBacktraceSitesHookFn>()
                .read()
        };
        // SAFETY: Forwarding caller-guaranteed static `OLANGBTS` `table_ptr`.
        unsafe { hook(table_ptr) };
        return;
    }
    let idx = BOOTSTRAP_BACKTRACE_TABLE_COUNT.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    if let Some(slot) = BOOTSTRAP_BACKTRACE_TABLES.get(idx) {
        slot.store(table_ptr.addr(), std::sync::atomic::Ordering::Release);
    }
}

/// Walks `valid_ranges` using OS/DWARF unwind tables (`.eh_frame` / `__unwind_info` / `.pdata`),
/// `FrametableRegistry` SP-frame-size stepping (`-fomit-frame-pointer`), and `start_fp` chain fallback.
///
/// # Arguments
/// * `start_fp` - Initial frame pointer (`0` when omitted).
/// * `valid_ranges` - Validated `(low_sp, stack_top)` stack segments in inner-to-outer order.
/// * `max_frames` - Maximum number of return PCs to collect.
///
/// # Returns
/// Collected 63-bit-safe return-PC words.
#[must_use]
pub fn walk_callstack_pcs_within_ranges(
    start_fp: usize,
    valid_ranges: &[(usize, usize)],
    max_frames: usize,
) -> Vec<u64> {
    if max_frames == 0 {
        return Vec::new();
    }
    let mut unwound = Vec::new();
    let arch = StackMapArch::current_host();
    for &(lo, hi) in valid_ranges {
        if unwound.len() >= max_frames || lo >= hi {
            continue;
        }
        let rem = max_frames.saturating_sub(unwound.len());
        // SAFETY: Caller supplies validated mapped thread/fiber stack intervals `[lo, hi)`.
        let seg_pcs = unsafe { crate::gc_minor::unwind_host_stack_pcs(lo, hi, rem) };
        if !seg_pcs.is_empty() {
            unwound.extend(seg_pcs);
            continue;
        }
        let ft_pcs = with_gc_roots_and_frametables(|_, ft| {
            // SAFETY: `[lo, hi)` is a validated readable stack range.
            unsafe { ft.walk_return_pcs_by_sp_frame_size(lo, hi, arch, rem) }
        });
        unwound.extend(ft_pcs);
    }
    let fp_pcs = walk_fp_chain_within_ranges(start_fp, valid_ranges, max_frames);
    if unwound.len() >= fp_pcs.len() {
        unwound
    } else {
        fp_pcs
    }
}

/// Ensures `pcs` contains at least one PC entry when unwinding stops early.
///
/// # Arguments
/// * `pcs` - Mutable captured PC vector.
/// * `fallback_fn_addr` - Raw code address used as a non-zero 63-bit fallback PC if `pcs` is empty.
pub fn ensure_nonempty_callstack_pcs(pcs: &mut Vec<u64>, fallback_fn_addr: usize) {
    if pcs.is_empty() {
        let fallback_pc = u64::try_from(fallback_fn_addr).unwrap_or(1) & 0x3FFF_FFFF_FFFF_FFFF;
        pcs.push(fallback_pc.max(1));
    }
}

/// Appends the calling OS thread's stack bounds onto `ranges` only when the trailing root-fiber
/// interval has not yet recorded an explicit `stack_top` (`last_lo >= last_hi`).
///
/// # Arguments
/// * `ranges` - Active fiber-to-root `(low_addr, high_addr)` stack interval list.
pub fn maybe_append_fallback_os_stack_bounds(ranges: &mut Vec<(usize, usize)>) {
    let &(last_lo, last_hi) = ranges.last().unwrap_or(&(0, 0));
    if last_lo >= last_hi {
        append_os_thread_stack_bounds(ranges);
    }
}

/// Captures up to `max_frames` real return-PC words from the calling thread's active fiber and OS stacks.
///
/// # Arguments
/// * `max_frames` - Maximum frame count (`0` returns an empty vector).
///
/// # Returns
/// Captured return-PC words.
#[inline(never)]
#[must_use]
pub(crate) fn capture_current_callstack_pcs(max_frames: usize) -> Vec<u64> {
    if max_frames == 0 {
        return Vec::new();
    }
    let fp = current_frame_pointer();
    let sp_anchor: usize = 0;
    let sp_approx = (&raw const sp_anchor).addr();
    let mut ranges =
        with_thread_domain(|tctx| tctx.hw_fibers.active_stack_bounds_for_backtrace(sp_approx));
    maybe_append_fallback_os_stack_bounds(&mut ranges);
    let mut pcs = walk_callstack_pcs_within_ranges(fp, &ranges, max_frames);
    let self_fn: fn(usize) -> Vec<u64> = capture_current_callstack_pcs;
    // SAFETY: Thin function pointer `fn(usize) -> Vec<u64>` has `usize` representation.
    let fn_addr = unsafe { core::ptr::from_ref(&self_fn).cast::<usize>().read() };
    ensure_nonempty_callstack_pcs(&mut pcs, fn_addr);
    pcs
}

/// Allocates an OCaml `raw_backtrace` (`int array`, tag `0`) from `pcs` in `MajorHeap`.
///
/// # Arguments
/// * `pcs` - Slice of untagged 63-bit return-PC words.
///
/// # Returns
/// Allocated `RuntimeValue` array (or canonical `Atom(0)` when `pcs` is empty).
#[must_use]
pub(crate) fn alloc_raw_backtrace_array(pcs: &[u64]) -> RuntimeValue {
    let empty_atom = RuntimeValue::atom(BlockTag::Structured(0));
    if pcs.is_empty() {
        return empty_atom;
    }
    let tagged: Vec<u64> = pcs
        .iter()
        .map(|&pc| RuntimeValue::from_i64_wrapping(pc.cast_signed()).raw())
        .collect();
    let len_u64 = u64::try_from(pcs.len()).unwrap_or(0);
    let alloc_res = with_global_inner(|inner| -> OlangResult<RuntimeValue> {
        let wo = Wosize::new(len_u64)?;
        let arr = inner.major_heap.alloc_shr(
            wo,
            BlockTag::Structured(0),
            RuntimeValue::UNIT.raw(),
            None,
        )?;
        // SAFETY: `arr` was allocated with `pcs.len()` words.
        unsafe { write_block_words_unchecked(arr, &tagged) };
        Ok(arr)
    });
    alloc_res.unwrap_or(empty_atom)
}

/// Captures up to `max_frames` return PCs and boxes them as an OCaml `int array` [`RuntimeValue`].
///
/// # Arguments
/// * `max_frames` - Maximum frame count to capture.
///
/// # Returns
/// OCaml `raw_backtrace` array [`RuntimeValue`].
#[must_use]
pub(crate) fn capture_current_callstack_value(max_frames: usize) -> RuntimeValue {
    let pcs = capture_current_callstack_pcs(max_frames);
    alloc_raw_backtrace_array(&pcs)
}

/// Records the active callstack into the calling domain's `last_raw_backtrace` when `backtrace_enabled` is set.
#[inline(never)]
pub(crate) fn maybe_record_backtrace_on_raise() {
    if !with_thread_domain(|tctx| tctx.backtrace_enabled) {
        return;
    }
    let fp = current_frame_pointer();
    let sp_anchor: usize = 0;
    let caller_sp = (&raw const sp_anchor).addr();
    super::fiber_engine::run_on_domain_c_stack(|| {
        let mut ranges =
            with_thread_domain(|tctx| tctx.hw_fibers.active_stack_bounds_for_backtrace(caller_sp));
        maybe_append_fallback_os_stack_bounds(&mut ranges);
        let mut pcs = walk_callstack_pcs_within_ranges(fp, &ranges, DEFAULT_EXN_BACKTRACE_DEPTH);
        let self_fn: fn() = maybe_record_backtrace_on_raise;
        // SAFETY: Thin function pointer `fn()` has `usize` representation.
        let fn_addr = unsafe { core::ptr::from_ref(&self_fn).cast::<usize>().read() };
        ensure_nonempty_callstack_pcs(&mut pcs, fn_addr);
        with_thread_domain(|tctx| {
            tctx.last_raw_backtrace = pcs;
        });
    });
}

/// Handles `caml_record_backtrace : bool -> unit`.
///
/// # Arguments
/// * `params` - `[enable_bool]`.
///
/// # Returns
/// `Val_unit` bits.
pub(crate) fn handle_caml_record_backtrace(params: &[i64]) -> i64 {
    let enable = params
        .first()
        .is_none_or(|&raw| RuntimeValue::from_raw(raw.cast_unsigned()) != RuntimeValue::FALSE);
    with_thread_domain(|tctx| {
        tctx.backtrace_enabled = enable;
        if !enable {
            tctx.last_raw_backtrace.clear();
        }
    });
    RuntimeValue::UNIT.raw().cast_signed()
}

/// Handles `caml_backtrace_status : unit -> bool`.
///
/// # Returns
/// `Val_bool(tctx.backtrace_enabled)` bits.
#[must_use]
pub(crate) fn handle_caml_backtrace_status() -> i64 {
    let enabled = with_thread_domain(|tctx| tctx.backtrace_enabled);
    RuntimeValue::from_bool(enabled).raw().cast_signed()
}

/// Handles `caml_get_exception_raw_backtrace : unit -> raw_backtrace`.
///
/// # Returns
/// OCaml `int array` containing the calling domain's most recently captured exception PCs.
#[must_use]
pub(crate) fn handle_caml_get_exception_raw_backtrace() -> i64 {
    let pcs = with_thread_domain(|tctx| tctx.last_raw_backtrace.clone());
    alloc_raw_backtrace_array(&pcs).raw().cast_signed()
}

/// Handles `caml_get_current_callstack : int -> raw_backtrace`.
///
/// # Arguments
/// * `params` - `[max_frames_int]` (defaults to `16` when omitted in 0-arg smoke calls).
///
/// # Returns
/// OCaml `int array` containing captured return PCs.
#[must_use]
pub(crate) fn handle_caml_get_current_callstack(params: &[i64]) -> i64 {
    let max_frames = params.first().map_or(16_usize, |&raw| {
        let n = RuntimeValue::from_raw(raw.cast_unsigned())
            .to_int63()
            .map_or(0, OcamlInt63::raw);
        usize::try_from(n.max(0)).unwrap_or(0).min(4096)
    });
    capture_current_callstack_value(max_frames)
        .raw()
        .cast_signed()
}

/// Handles `%raise_with_backtrace : exn -> raw_backtrace -> 'a`.
///
/// # Arguments
/// * `exn_rv` - Exception bucket [`RuntimeValue`] to raise.
/// * `bt_rv` - OCaml `raw_backtrace` (`int array`) to install before raising.
pub(crate) fn handle_raise_with_backtrace(exn_rv: RuntimeValue, bt_rv: RuntimeValue) -> ! {
    let mut pcs = Vec::new();
    if bt_rv.is_block() {
        // SAFETY: `bt_rv` is a non-immediate OCaml `raw_backtrace` array block.
        let len = unsafe { bt_rv.read_header() }.map_or(0, |hdr| {
            usize::try_from(hdr.wosize_words).unwrap_or(0).min(4096)
        });
        for i in 0..len {
            // SAFETY: `i < hdr.wosize_words`.
            if let Some(i63) = unsafe { bt_rv.read_field(i) }
                .ok()
                .and_then(|fv| fv.to_int63().ok())
            {
                pcs.push(i63.raw().cast_unsigned());
            }
        }
    }
    with_thread_domain(|tctx| {
        tctx.last_raw_backtrace = pcs;
    });
    super::raise_caml_value_preserving_backtrace(exn_rv)
}

/// Handles `caml_resolve_raw_backtrace_slot : int -> int -> (...) option` (`stdlib/printexc.ml`).
///
/// # Arguments
/// * `params` - `[pc_word_int, inline_depth_int]`.
///
/// # Returns
/// `None` (`Val_int(0)`) or `Some (is_raise, is_inline, filename, line, start_char, end_char, defname)`.
#[must_use]
pub(crate) fn handle_caml_resolve_raw_backtrace_slot(params: &[i64]) -> i64 {
    let (Some(&pc_raw), Some(&depth_raw)) = (params.first(), params.get(1)) else {
        return RuntimeValue::from_i64_wrapping(0).raw().cast_signed();
    };
    let Ok(pc_i63) = RuntimeValue::from_raw(pc_raw.cast_unsigned()).to_int63() else {
        return RuntimeValue::from_i64_wrapping(0).raw().cast_signed();
    };
    let Ok(depth_i63) = RuntimeValue::from_raw(depth_raw.cast_unsigned()).to_int63() else {
        return RuntimeValue::from_i64_wrapping(0).raw().cast_signed();
    };
    let Some(entry) = resolve_backtrace_debug_entry(pc_i63.raw().cast_unsigned(), depth_i63.raw())
    else {
        return RuntimeValue::from_i64_wrapping(0).raw().cast_signed();
    };
    let built = with_global_inner(|inner| -> OlangResult<RuntimeValue> {
        let fname = inner.major_heap.alloc_string(entry.filename.as_bytes())?;
        let dname = inner.major_heap.alloc_string(entry.defname.as_bytes())?;
        let wo7 = Wosize::new(7)?;
        let tup = inner.major_heap.alloc_shr(
            wo7,
            BlockTag::Structured(0),
            RuntimeValue::UNIT.raw(),
            None,
        )?;
        let words = [
            RuntimeValue::from_bool(entry.is_raise).raw(),
            RuntimeValue::from_bool(entry.is_inline).raw(),
            fname.raw(),
            RuntimeValue::from_i64_wrapping(entry.line).raw(),
            RuntimeValue::from_i64_wrapping(entry.start_char).raw(),
            RuntimeValue::from_i64_wrapping(entry.end_char).raw(),
            dname.raw(),
        ];
        // SAFETY: `tup` was allocated with 7 fields.
        unsafe { write_block_words_unchecked(tup, &words) };
        let wo1 = Wosize::new(1)?;
        let tag0 = BlockTag::Structured(0);
        let some = inner.major_heap.alloc_shr(wo1, tag0, tup.raw(), None)?;
        Ok(some)
    });
    or_raise_invalid_arg(built).raw().cast_signed()
}
