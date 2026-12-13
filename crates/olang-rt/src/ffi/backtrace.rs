// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Native frame-pointer callstack walker and `Printexc` backtrace resolution.

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

use olang_error::OlangResult;
use olang_types::ocaml_abi::{BlockTag, OcamlInt63, Wosize};

use crate::value::RuntimeValue;

use super::{
    or_raise_invalid_arg, with_global_inner, with_thread_domain, write_block_words_unchecked,
};

/// Default maximum frame depth captured automatically on `raise` when backtraces are enabled.
const DEFAULT_EXN_BACKTRACE_DEPTH: usize = 64;

/// Symbolic source-span metadata registered for a compiled PC range (`Printexc.backtrace_slot`).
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

/// Global `(pc_word, inline_depth) -> BacktraceDebugEntry` symbolization table.
///
/// # Returns
/// Reference to the process-wide backtrace debug slot mutex map.
fn debug_slot_table() -> &'static Mutex<BTreeMap<(u64, i64), BacktraceDebugEntry>> {
    static TABLE: OnceLock<Mutex<BTreeMap<(u64, i64), BacktraceDebugEntry>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Registers symbolic location metadata for `(pc_word, inline_depth)` used by `Printexc`.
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

/// Reads the current hardware frame pointer (`x29` on `aarch64`, `rbp` on `x86_64`).
///
/// # Returns
/// Active frame-pointer address (`0` on architectures without native inline FP assembly).
#[inline(never)]
#[must_use]
pub(crate) fn current_frame_pointer() -> usize {
    #[cfg(target_arch = "aarch64")]
    {
        let fp: usize;
        // SAFETY: Reading `x29` has no side effects and does not clobber any register or memory.
        unsafe {
            core::arch::asm!("mov {0}, x29", out(reg) fp, options(nomem, nostack, preserves_flags));
        }
        fp
    }
    #[cfg(target_arch = "x86_64")]
    {
        let fp: usize;
        // SAFETY: Reading `rbp` has no side effects and does not clobber any register or memory.
        unsafe {
            core::arch::asm!("mov {0}, rbp", out(reg) fp, options(nomem, nostack, preserves_flags));
        }
        fp
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let anchor: usize = 0;
        (&raw const anchor).addr()
    }
}

/// Appends the calling OS thread's stack bounds `(low_addr, high_addr)` onto `ranges` when supported.
///
/// # Arguments
/// * `ranges` - Destination `(low_addr, high_addr)` interval buffer.
pub(crate) fn append_os_thread_stack_bounds(ranges: &mut Vec<(usize, usize)>) {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: `pthread_self`, `pthread_get_stackaddr_np`, and `pthread_get_stacksize_np`
        // are thread-safe Darwin `libSystem` queries on the calling thread.
        unsafe {
            let self_thr = libc::pthread_self();
            let top = libc::pthread_get_stackaddr_np(self_thr).addr();
            let sz = libc::pthread_get_stacksize_np(self_thr);
            ranges.push((top.saturating_sub(sz), top));
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = ranges;
    }
}

/// Walks a linked frame-pointer chain `[prev_fp, return_pc]` starting at `start_fp` within
/// validated mapped stack intervals `valid_ranges`, collecting up to `max_frames` return PCs.
///
/// # Arguments
/// * `start_fp` - Initial frame pointer (`x29` / `rbp`).
/// * `valid_ranges` - Sorted or unsorted `(low_addr, high_addr)` mapped stack intervals.
/// * `max_frames` - Maximum number of return-address entries to record.
///
/// # Returns
/// Vector of non-zero 63-bit-safe return-PC words.
#[must_use]
pub fn walk_fp_chain_within_ranges(
    start_fp: usize,
    valid_ranges: &[(usize, usize)],
    max_frames: usize,
) -> Vec<u64> {
    if max_frames == 0 || start_fp == 0 {
        return Vec::new();
    }
    let mut pcs = Vec::with_capacity(max_frames.min(64));
    let mut cur_fp = start_fp;
    while pcs.len() < max_frames {
        if (cur_fp & 0x7) != 0 {
            break;
        }
        let Some(end_frame) = cur_fp.checked_add(16) else {
            break;
        };
        let matching_hi = valid_ranges
            .iter()
            .find(|&&(lo, hi)| cur_fp >= lo && end_frame <= hi)
            .map(|&(_, hi)| hi);
        let Some(seg_hi) = matching_hi else {
            break;
        };
        let fp_ptr = core::ptr::with_exposed_provenance::<usize>(cur_fp);
        // SAFETY: `[cur_fp, cur_fp + 16)` is 8-byte aligned and verified within mapped stack `[lo, seg_hi]`.
        let (next_fp, raw_ret_pc) = unsafe { (fp_ptr.read(), fp_ptr.add(1).read()) };
        let clean_pc = u64::try_from(raw_ret_pc).unwrap_or(0) & 0x3FFF_FFFF_FFFF_FFFF;
        if clean_pc != 0 {
            pcs.push(clean_pc);
        }
        if next_fp <= cur_fp || next_fp >= seg_hi {
            break;
        }
        cur_fp = next_fp;
    }
    pcs
}

/// Ensures `pcs` contains at least one PC entry when frame-pointer walking stops early (e.g., `-fomit-frame-pointer`).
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
    let mut ranges =
        with_thread_domain(|tctx| tctx.hw_fibers.active_stack_bounds_for_backtrace(fp));
    append_os_thread_stack_bounds(&mut ranges);
    let mut pcs = walk_fp_chain_within_ranges(fp, &ranges, max_frames);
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
    with_global_inner(|inner| -> OlangResult<RuntimeValue> {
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
    })
    .unwrap_or(empty_atom)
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
    let enabled = with_thread_domain(|tctx| tctx.backtrace_enabled);
    if !enabled {
        return;
    }
    let pcs = capture_current_callstack_pcs(DEFAULT_EXN_BACKTRACE_DEPTH);
    with_thread_domain(|tctx| {
        tctx.last_raw_backtrace = pcs;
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
    let entry_opt = debug_slot_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(pc_i63.raw().cast_unsigned(), depth_i63.raw()))
        .cloned();
    let Some(entry) = entry_opt else {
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
