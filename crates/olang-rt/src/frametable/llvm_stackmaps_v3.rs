// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room `.llvm_stackmaps` v3 binary section parser and statepoint relocation decoder.

use super::{
    CONSTANT_ENTRY_BYTES, FUNCTION_ENTRY_BYTES, GcRelocationPair, LIVE_OUT_ENTRY_BYTES,
    LLVM_STACKMAP_VERSION_V3, LOCATION_ENTRY_BYTES, RECORD_PREFIX_BYTES, STACKMAP_HEADER_BYTES,
    StackMapArch, StackMapLocation, StackSlotBase,
};
use olang_error::{OlangError, OlangResult};

/// Decoded LLVM `StackMap` v3 call-site record (`StkMapRecord` joined with its owning `StkSizeRecord`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallSiteRecord {
    /// Statepoint/patchpoint identifier (`STATEPOINT_PATCHPOINT_ID` for `gc.statepoint`).
    pub patchpoint_id: u64,
    /// Entry address of the enclosing compiled machine function.
    pub function_addr: u64,
    /// Exact return PC (`function_addr + instruction_offset`) pushed/saved at the call site.
    pub return_pc: u64,
    /// Static stack frame byte size of the enclosing function (`u64::MAX` if dynamically sized).
    pub frame_size_bytes: u64,
    /// Calling convention ID encoded in `Locations[0]` (`0` for non-statepoint records).
    pub calling_conv: u32,
    /// Statepoint flags encoded in `Locations[1]` (`0` for default statepoints).
    pub flags: u32,
    /// Decoded `(base, derived)` GC pointer relocation pairs live across this call site.
    pub relocations: Vec<GcRelocationPair>,
    /// Callee-saved DWARF register numbers reported in the record's `LiveOuts` list.
    pub callee_saved_live_outs: Vec<u16>,
}

/// Validated output of [`StackMapSectionParser::parse_section_bytes`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedStackMapSection {
    /// Number of `StkSizeRecord` function entries decoded from the section.
    pub function_count: usize,
    /// Decoded [`CallSiteRecord`]s across all functions in the section.
    pub call_sites: Vec<CallSiteRecord>,
}

/// Bounds-checked binary cursor over a byte slice (`0` panics, `0` unchecked slices, `0` `as` casts).
struct ByteCursor<'a> {
    /// Backing `StackMap` section slice.
    buf: &'a [u8],
    /// Current read byte offset inside `buf`.
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    /// Wraps `buf` at offset `0`.
    ///
    /// # Arguments
    /// * `buf` - Raw section byte slice.
    ///
    /// # Returns
    /// Fresh [`ByteCursor`].
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    /// Reads exactly `N` bytes from `buf` and advances `pos` by `N`.
    ///
    /// # Arguments
    /// * `context` - Field description for diagnostic error messages.
    ///
    /// # Returns
    /// Fixed `[u8; N]` byte array.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if fewer than `N` bytes remain.
    fn read_array<const N: usize>(&mut self, context: &'static str) -> OlangResult<[u8; N]> {
        let mut arr = [0_u8; N];
        for slot in &mut arr {
            let byte = *self
                .buf
                .get(self.pos)
                .ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "llvm-stackmap",
                    reason: format!(
                        "truncated LLVM StackMap v3 buffer at offset {} while reading {context} (len={})",
                        self.pos,
                        self.buf.len()
                    ),
                })?;
            self.pos = self.pos.saturating_add(1);
            *slot = byte;
        }
        Ok(arr)
    }

    /// Reads one `u8` byte.
    ///
    /// # Arguments
    /// * `context` - Field name for diagnostics.
    ///
    /// # Returns
    /// Decoded `u8`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on EOF.
    fn read_u8(&mut self, context: &'static str) -> OlangResult<u8> {
        let [byte] = self.read_array::<1>(context)?;
        Ok(byte)
    }

    /// Reads a little-endian `u16`.
    ///
    /// # Arguments
    /// * `context` - Field name for diagnostics.
    ///
    /// # Returns
    /// Decoded `u16`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on EOF.
    fn read_u16_le(&mut self, context: &'static str) -> OlangResult<u16> {
        Ok(u16::from_le_bytes(self.read_array::<2>(context)?))
    }

    /// Reads a little-endian `i16`.
    ///
    /// # Arguments
    /// * `context` - Field name for diagnostics.
    ///
    /// # Returns
    /// Decoded `i16`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on EOF.
    fn read_i16_le(&mut self, context: &'static str) -> OlangResult<i16> {
        Ok(i16::from_le_bytes(self.read_array::<2>(context)?))
    }

    /// Reads a little-endian `u32`.
    ///
    /// # Arguments
    /// * `context` - Field name for diagnostics.
    ///
    /// # Returns
    /// Decoded `u32`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on EOF.
    fn read_u32_le(&mut self, context: &'static str) -> OlangResult<u32> {
        Ok(u32::from_le_bytes(self.read_array::<4>(context)?))
    }

    /// Reads a little-endian `i32`.
    ///
    /// # Arguments
    /// * `context` - Field name for diagnostics.
    ///
    /// # Returns
    /// Decoded `i32`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on EOF.
    fn read_i32_le(&mut self, context: &'static str) -> OlangResult<i32> {
        Ok(i32::from_le_bytes(self.read_array::<4>(context)?))
    }

    /// Reads a little-endian `u64`.
    ///
    /// # Arguments
    /// * `context` - Field name for diagnostics.
    ///
    /// # Returns
    /// Decoded `u64`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on EOF.
    fn read_u64_le(&mut self, context: &'static str) -> OlangResult<u64> {
        Ok(u64::from_le_bytes(self.read_array::<8>(context)?))
    }

    /// Advances `pos` to the next 8-byte boundary within `buf`.
    ///
    /// # Arguments
    /// * `context` - Alignment step description for diagnostics.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if the aligned offset exceeds `buf.len()`.
    fn align8(&mut self, context: &'static str) -> OlangResult<()> {
        let aligned = self.pos.saturating_add(7) & !7_usize;
        if aligned > self.buf.len() {
            return Err(OlangError::RuntimeFault {
                subsystem: "llvm-stackmap",
                reason: format!(
                    "truncated 8-byte alignment padding at offset {} for {context} (len={})",
                    self.pos,
                    self.buf.len()
                ),
            });
        }
        self.pos = aligned;
        Ok(())
    }
}

/// Clean-room, bounds-checked LLVM `StackMap` v3 binary parser (`docs/StackMaps.rst`).
#[derive(Clone, Copy, Debug)]
pub struct StackMapSectionParser;

impl StackMapSectionParser {
    /// Computes the exact self-delimited byte length of a valid in-memory LLVM `StackMap` v3 table
    /// starting at `section_ptr`.
    ///
    /// Used by the C-ABI startup hook `@olang_rt_register_llvm_stackmaps` where the assembler/linker
    /// provides `&__LLVM_StackMaps` without a companion section-end symbol.
    ///
    /// # Arguments
    /// * `section_ptr` - Non-null pointer to the start of an initialized LLVM `StackMap` v3 header.
    ///
    /// # Returns
    /// Total byte length of the single-module `StackMap` v3 table at `section_ptr`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `section_ptr` is null, version != `3`, or reserved header fields are non-zero.
    ///
    /// # Safety
    /// Caller must ensure `section_ptr` is either null or points to a complete, valid static LLVM `StackMap` v3 section.
    pub unsafe fn measure_section_byte_len(section_ptr: *const u8) -> OlangResult<usize> {
        if section_ptr.is_null() {
            return Err(OlangError::RuntimeFault {
                subsystem: "llvm-stackmap",
                reason: String::from("cannot measure null __LLVM_StackMaps pointer"),
            });
        }
        // SAFETY: Valid StackMap v3 sections begin with a 16-byte header.
        let hdr = unsafe { core::slice::from_raw_parts(section_ptr, STACKMAP_HEADER_BYTES) };
        let mut hdr_cur = ByteCursor::new(hdr);
        let (num_fns, num_consts, num_recs) = parse_header_from_cursor(&mut hdr_cur)?;
        let fn_bytes = num_fns.saturating_mul(FUNCTION_ENTRY_BYTES);
        let const_bytes = num_consts.saturating_mul(CONSTANT_ENTRY_BYTES);
        let mut cursor = STACKMAP_HEADER_BYTES
            .saturating_add(fn_bytes)
            .saturating_add(const_bytes);
        for _ in 0..num_recs {
            let nlocs_ofs = cursor.saturating_add(14);
            // SAFETY: Stepping across `num_recs` static records inside the StackMap v3 section.
            let nlocs = usize::from(u16::from_le_bytes(unsafe {
                [
                    *section_ptr.add(nlocs_ofs),
                    *section_ptr.add(nlocs_ofs.saturating_add(1)),
                ]
            }));
            let after_locs = cursor
                .saturating_add(RECORD_PREFIX_BYTES)
                .saturating_add(nlocs.saturating_mul(LOCATION_ENTRY_BYTES));
            let aligned_locs = after_locs.saturating_add(7) & !7_usize;
            let nlive_ofs = aligned_locs.saturating_add(2);
            // SAFETY: Reading `NumLiveOuts` (`u16` LE) after 8-byte aligned `Locations`.
            let nlive = usize::from(u16::from_le_bytes(unsafe {
                [
                    *section_ptr.add(nlive_ofs),
                    *section_ptr.add(nlive_ofs.saturating_add(1)),
                ]
            }));
            let after_live = aligned_locs
                .saturating_add(4)
                .saturating_add(nlive.saturating_mul(LIVE_OUT_ENTRY_BYTES));
            cursor = after_live.saturating_add(7) & !7_usize;
        }
        Ok(cursor)
    }

    /// Streams all call-site records across one or more concatenated LLVM `StackMap` v3 tables in `bytes`,
    /// reusing scratch buffers so startup registration allocates zero per-site `Vec`s.
    ///
    /// # Arguments
    /// * `bytes` - Raw `.llvm_stackmaps` / `__llvm_stackmaps` section bytes.
    /// * `arch` - Target [`StackMapArch`] used to classify `SP`, `FP`, and callee-saved registers.
    /// * `on_site` - Visitor invoked in order for each validated [`StreamedCallSite`].
    ///
    /// # Returns
    /// Total number of `StkSizeRecord` function entries encountered across `bytes`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on malformed headers, truncated records, out-of-bounds
    /// constant pool indices, unknown location tags, or mismatched per-function record counts.
    pub fn visit_section_bytes<F: FnMut(&StreamedCallSite<'_>)>(
        bytes: &[u8],
        arch: StackMapArch,
        on_site: F,
    ) -> OlangResult<usize> {
        Self::visit_section_bytes_with_slide(bytes, arch, 0, on_site)
    }

    /// Streams all call-site records across `bytes`, applying ASLR `vm_slide` to every non-zero
    /// `StkSizeRecord.function_addr` so PIE executables resolve `.llvm_stackmaps` return PCs accurately.
    ///
    /// # Arguments
    /// * `bytes` - Raw `.llvm_stackmaps` / `__llvm_stackmaps` section bytes.
    /// * `arch` - Target [`StackMapArch`] used to classify `SP`, `FP`, and callee-saved registers.
    /// * `vm_slide` - Signed ASLR virtual-memory slide offset in bytes (`0` when unslid or pre-relocated).
    /// * `on_site` - Visitor invoked in order for each validated [`StreamedCallSite`].
    ///
    /// # Returns
    /// Total number of `StkSizeRecord` function entries encountered across `bytes`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on malformed headers, truncated records, slide overflow,
    /// out-of-bounds constant pool indices, unknown location tags, or mismatched record counts.
    pub fn visit_section_bytes_with_slide<F: FnMut(&StreamedCallSite<'_>)>(
        bytes: &[u8],
        arch: StackMapArch,
        vm_slide: i64,
        mut on_site: F,
    ) -> OlangResult<usize> {
        if bytes.is_empty() {
            return Ok(0);
        }
        let mut cur = ByteCursor::new(bytes);
        let mut total_fns: usize = 0;
        let mut scratch = StreamScratch::default();
        while cur.pos < bytes.len() {
            let rem = bytes.get(cur.pos..).unwrap_or(&[]);
            if rem.first() == Some(&0) && rem.iter().all(|&b| b == 0) {
                break;
            }
            let fn_cnt = visit_single_module(&mut cur, arch, vm_slide, &mut scratch, &mut on_site)?;
            total_fns = total_fns.saturating_add(fn_cnt);
        }
        Ok(total_fns)
    }

    /// Parses one or more concatenated LLVM `StackMap` v3 tables from `bytes` on `arch`.
    ///
    /// Supports both single-object `StackMap` buffers and linker-concatenated `.llvm_stackmaps`
    /// sections containing multiple back-to-back v3 headers.
    ///
    /// # Arguments
    /// * `bytes` - Raw `.llvm_stackmaps` / `__llvm_stackmaps` section bytes.
    /// * `arch` - Target [`StackMapArch`] used to classify `SP`, `FP`, and callee-saved registers.
    ///
    /// # Returns
    /// Decoded [`ParsedStackMapSection`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on malformed headers, truncated records, out-of-bounds
    /// constant pool indices, unknown location tags, or mismatched per-function record counts.
    pub fn parse_section_bytes(
        bytes: &[u8],
        arch: StackMapArch,
    ) -> OlangResult<ParsedStackMapSection> {
        Self::parse_section_bytes_with_slide(bytes, arch, 0)
    }

    /// Parses one or more concatenated LLVM `StackMap` v3 tables from `bytes` on `arch`,
    /// applying ASLR `vm_slide` to every non-zero function base address.
    ///
    /// # Arguments
    /// * `bytes` - Raw `.llvm_stackmaps` / `__llvm_stackmaps` section bytes.
    /// * `arch` - Target [`StackMapArch`].
    /// * `vm_slide` - Signed ASLR virtual-memory slide offset in bytes.
    ///
    /// # Returns
    /// Decoded [`ParsedStackMapSection`] with slid `function_addr` and `return_pc` addresses.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on structural validation failure or `vm_slide` overflow.
    pub fn parse_section_bytes_with_slide(
        bytes: &[u8],
        arch: StackMapArch,
        vm_slide: i64,
    ) -> OlangResult<ParsedStackMapSection> {
        let mut all_sites = Vec::new();
        let total_fns = Self::visit_section_bytes_with_slide(bytes, arch, vm_slide, |site| {
            all_sites.push(CallSiteRecord {
                patchpoint_id: site.patchpoint_id,
                function_addr: site.function_addr,
                return_pc: site.return_pc,
                frame_size_bytes: site.frame_size_bytes,
                calling_conv: site.calling_conv,
                flags: site.flags,
                relocations: site.relocations.to_vec(),
                callee_saved_live_outs: site.callee_saved_live_outs.to_vec(),
            });
        })?;
        Ok(ParsedStackMapSection {
            function_count: total_fns,
            call_sites: all_sites,
        })
    }
}

/// Borrowed view of a single parsed `StkMapRecord` yielded by [`StackMapSectionParser::visit_section_bytes`].
#[derive(Clone, Copy, Debug)]
pub struct StreamedCallSite<'a> {
    /// Statepoint/patchpoint identifier.
    pub patchpoint_id: u64,
    /// Entry address of the enclosing compiled machine function.
    pub function_addr: u64,
    /// Exact return PC (`function_addr + instruction_offset`).
    pub return_pc: u64,
    /// Total stack frame size in bytes.
    pub frame_size_bytes: u64,
    /// LLVM calling convention ID.
    pub calling_conv: u32,
    /// Statepoint flags word.
    pub flags: u32,
    /// Borrowed slice of `(base, derived)` GC relocation pairs.
    pub relocations: &'a [GcRelocationPair],
    /// Borrowed slice of callee-saved DWARF register numbers live across the call site.
    pub callee_saved_live_outs: &'a [u16],
}

/// Reusable scratch buffers shared across [`visit_single_module`] to avoid per-site heap allocations.
#[derive(Default)]
struct StreamScratch {
    /// Reusable per-module `(fn_addr, stack_sz, rec_cnt)` buffer.
    functions: Vec<(u64, u64, usize)>,
    /// Reusable per-module 64-bit constant pool.
    constants: Vec<i64>,
    /// Reusable per-record decoded `Location` buffer.
    locs: Vec<StackMapLocation>,
    /// Reusable per-record callee-saved register list.
    csr_live_outs: Vec<u16>,
    /// Reusable per-record `(base, derived)` relocation pair buffer.
    relocations: Vec<GcRelocationPair>,
}

/// Reads and validates the 16-byte `StackMap` v3 header from `cur`.
///
/// # Arguments
/// * `cur` - Active [`ByteCursor`].
///
/// # Returns
/// Tuple `(num_functions, num_constants, num_records)`.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on EOF, unsupported version, or non-zero reserved bytes.
fn parse_header_from_cursor(cur: &mut ByteCursor<'_>) -> OlangResult<(usize, usize, usize)> {
    let [
        version,
        res0,
        r1a,
        r1b,
        f0,
        f1,
        f2,
        f3,
        c0,
        c1,
        c2,
        c3,
        n0,
        n1,
        n2,
        n3,
    ] = cur.read_array::<STACKMAP_HEADER_BYTES>("StackMap v3 header")?;
    if version != LLVM_STACKMAP_VERSION_V3 {
        return Err(OlangError::RuntimeFault {
            subsystem: "llvm-stackmap",
            reason: format!(
                "unsupported LLVM StackMap version {version} (expected {LLVM_STACKMAP_VERSION_V3})"
            ),
        });
    }
    let res1 = u16::from_le_bytes([r1a, r1b]);
    if res0 != 0 || res1 != 0 {
        return Err(OlangError::RuntimeFault {
            subsystem: "llvm-stackmap",
            reason: format!(
                "non-zero reserved header fields in LLVM StackMap v3 (res0={res0}, res1={res1})"
            ),
        });
    }
    let num_fns = usize::try_from(u32::from_le_bytes([f0, f1, f2, f3])).unwrap_or(0);
    let num_consts = usize::try_from(u32::from_le_bytes([c0, c1, c2, c3])).unwrap_or(0);
    let num_recs = usize::try_from(u32::from_le_bytes([n0, n1, n2, n3])).unwrap_or(0);
    Ok((num_fns, num_consts, num_recs))
}

/// Applies signed ASLR virtual-memory slide `vm_slide` to a non-zero static virtual address.
///
/// # Arguments
/// * `static_addr` - Static link-time virtual address (`0` remains `0`).
/// * `vm_slide` - Signed ASLR slide delta in bytes.
///
/// # Returns
/// `Some(runtime_addr)` on valid non-overflowing slide, or `None` on arithmetic overflow/underflow.
#[must_use]
pub const fn apply_vm_slide(static_addr: u64, vm_slide: i64) -> Option<u64> {
    if static_addr == 0 {
        Some(0)
    } else {
        static_addr.checked_add_signed(vm_slide)
    }
}

/// Streams one complete `StackMap` v3 module starting at `cur.pos` using `scratch`.
///
/// # Arguments
/// * `cur` - Active [`ByteCursor`].
/// * `arch` - Target [`StackMapArch`].
/// * `vm_slide` - Signed ASLR virtual-memory slide offset in bytes.
/// * `scratch` - Reusable [`StreamScratch`] buffers.
/// * `on_site` - Visitor receiving each [`StreamedCallSite`].
///
/// # Returns
/// Number of functions in this module.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on structural, slide, or bounds validation failure.
fn visit_single_module<F: FnMut(&StreamedCallSite<'_>)>(
    cur: &mut ByteCursor<'_>,
    arch: StackMapArch,
    vm_slide: i64,
    scratch: &mut StreamScratch,
    on_site: &mut F,
) -> OlangResult<usize> {
    let (num_fns, num_consts, num_recs) = parse_header_from_cursor(cur)?;
    scratch.functions.clear();
    scratch.functions.reserve(num_fns);
    let mut sum_fn_records: usize = 0;
    for _ in 0..num_fns {
        let raw_fn_addr = cur.read_u64_le("StkSizeRecord.function_addr")?;
        let fn_addr =
            apply_vm_slide(raw_fn_addr, vm_slide).ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "llvm-stackmap",
                reason: format!(
                    "ASLR vm_slide {vm_slide} overflowed function_addr 0x{raw_fn_addr:016x}"
                ),
            })?;
        let stack_sz = cur.read_u64_le("StkSizeRecord.stack_size")?;
        let rec_cnt_u64 = cur.read_u64_le("StkSizeRecord.record_count")?;
        if rec_cnt_u64 > u64::from(u32::MAX) {
            return Err(OlangError::RuntimeFault {
                subsystem: "llvm-stackmap",
                reason: format!("function record_count {rec_cnt_u64} exceeds u32::MAX"),
            });
        }
        let rec_cnt = usize::try_from(rec_cnt_u64).unwrap_or(0);
        sum_fn_records = sum_fn_records.saturating_add(rec_cnt);
        scratch.functions.push((fn_addr, stack_sz, rec_cnt));
    }
    if sum_fn_records != num_recs {
        return Err(OlangError::RuntimeFault {
            subsystem: "llvm-stackmap",
            reason: format!(
                "StkSizeRecord count sum ({sum_fn_records}) != header num_records ({num_recs})"
            ),
        });
    }

    scratch.constants.clear();
    scratch.constants.reserve(num_consts);
    for _ in 0..num_consts {
        scratch
            .constants
            .push(cur.read_u64_le("Constants.large_constant")?.cast_signed());
    }

    let fn_len = scratch.functions.len();
    for fn_idx in 0..fn_len {
        let &(fn_addr, stack_sz, rec_cnt) = scratch.functions.get(fn_idx).unwrap_or(&(0, 0, 0));
        for _ in 0..rec_cnt {
            visit_call_site_record(cur, arch, scratch, fn_addr, stack_sz, on_site)?;
        }
    }
    Ok(num_fns)
}

/// Parses one `StkMapRecord` into `scratch` and yields a [`StreamedCallSite`] to `on_site`.
///
/// # Arguments
/// * `cur` - Active [`ByteCursor`].
/// * `arch` - Target [`StackMapArch`].
/// * `scratch` - Reusable [`StreamScratch`] buffers.
/// * `fn_addr` - Enclosing function start address.
/// * `stack_sz` - Enclosing function frame byte size.
/// * `on_site` - Visitor receiving the decoded [`StreamedCallSite`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on malformed location entries, truncated buffers, or odd relocation pairs.
fn visit_call_site_record<F: FnMut(&StreamedCallSite<'_>)>(
    cur: &mut ByteCursor<'_>,
    arch: StackMapArch,
    scratch: &mut StreamScratch,
    fn_addr: u64,
    stack_sz: u64,
    on_site: &mut F,
) -> OlangResult<()> {
    let patchpoint_id = cur.read_u64_le("StkMapRecord.patchpoint_id")?;
    let inst_offset = cur.read_u32_le("StkMapRecord.instruction_offset")?;
    let _rec_flags = cur.read_u16_le("StkMapRecord.reserved_flags")?;
    let num_locs = usize::from(cur.read_u16_le("StkMapRecord.num_locations")?);
    let return_pc =
        fn_addr
            .checked_add(u64::from(inst_offset))
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "llvm-stackmap",
                reason: format!(
                    "return_pc overflow: fn_addr=0x{fn_addr:016x} + offset={inst_offset}"
                ),
            })?;

    scratch.locs.clear();
    scratch.locs.reserve(num_locs);
    for _ in 0..num_locs {
        scratch
            .locs
            .push(parse_single_location(cur, arch, &scratch.constants)?);
    }
    cur.align8("StkMapRecord.locations_align8")?;

    let _pad2 = cur.read_u16_le("StkMapRecord.live_outs_pad")?;
    let num_live_outs = usize::from(cur.read_u16_le("StkMapRecord.num_live_outs")?);
    scratch.csr_live_outs.clear();
    for _ in 0..num_live_outs {
        let dwarf_reg = cur.read_u16_le("LiveOut.dwarf_reg")?;
        let _reserved = cur.read_u8("LiveOut.reserved")?;
        let _size_bytes = cur.read_u8("LiveOut.size_in_bytes")?;
        if arch.is_callee_saved_reg(dwarf_reg) {
            scratch.csr_live_outs.push(dwarf_reg);
        }
    }
    cur.align8("StkMapRecord.record_end_align8")?;

    let (calling_conv, flags) =
        decode_statepoint_relocations_into(&scratch.locs, &mut scratch.relocations)?;
    let view = StreamedCallSite {
        patchpoint_id,
        function_addr: fn_addr,
        return_pc,
        frame_size_bytes: stack_sz,
        calling_conv,
        flags,
        relocations: &scratch.relocations,
        callee_saved_live_outs: &scratch.csr_live_outs,
    };
    on_site(&view);
    Ok(())
}

/// Decodes a single 12-byte `Location` entry from `cur`.
///
/// # Arguments
/// * `cur` - Active [`ByteCursor`].
/// * `arch` - Target [`StackMapArch`].
/// * `constants` - Module constant pool for `ConstIndex` (`0x05`) entries.
///
/// # Returns
/// Decoded [`StackMapLocation`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on unknown `loc_kind` or out-of-range `ConstIndex`.
fn parse_single_location(
    cur: &mut ByteCursor<'_>,
    arch: StackMapArch,
    constants: &[i64],
) -> OlangResult<StackMapLocation> {
    let loc_kind = cur.read_u8("Location.kind")?;
    let _res0 = cur.read_u8("Location.reserved0")?;
    let byte_size = cur.read_u16_le("Location.size")?;
    let dwarf_reg = cur.read_u16_le("Location.dwarf_reg")?;
    let _res1 = cur.read_i16_le("Location.reserved1")?;
    let ofs_or_imm = cur.read_i32_le("Location.offset_or_constant")?;

    match loc_kind {
        1 => Ok(StackMapLocation::Register {
            dwarf_reg,
            byte_size,
        }),
        2 => Ok(StackSlotBase::from_dwarf_reg(arch, dwarf_reg).map_or(
            StackMapLocation::OtherRegisterIndirect {
                dwarf_reg,
                byte_offset: ofs_or_imm,
                byte_size: 0,
            },
            |base| StackMapLocation::Direct {
                base,
                byte_offset: ofs_or_imm,
            },
        )),
        3 => Ok(StackSlotBase::from_dwarf_reg(arch, dwarf_reg).map_or(
            StackMapLocation::OtherRegisterIndirect {
                dwarf_reg,
                byte_offset: ofs_or_imm,
                byte_size,
            },
            |base| StackMapLocation::Indirect {
                base,
                byte_offset: ofs_or_imm,
                byte_size,
            },
        )),
        4 => Ok(StackMapLocation::Constant(i64::from(ofs_or_imm))),
        5 => {
            let idx = usize::try_from(ofs_or_imm).map_err(|_| OlangError::RuntimeFault {
                subsystem: "llvm-stackmap",
                reason: format!("negative ConstIndex {ofs_or_imm}"),
            })?;
            let &val = constants.get(idx).ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "llvm-stackmap",
                reason: format!(
                    "ConstIndex {idx} out of bounds (num_constants={})",
                    constants.len()
                ),
            })?;
            Ok(StackMapLocation::Constant(val))
        }
        other => Err(OlangError::RuntimeFault {
            subsystem: "llvm-stackmap",
            reason: format!("unknown LLVM StackMap v3 Location kind 0x{other:02x}"),
        }),
    }
}

/// Extracts `(calling_conv, flags)` and appends GC relocation pairs into `out_pairs` from `locs`.
///
/// In LLVM `gc.statepoint` records, `locs[0..3]` encode `(Constant(cc), Constant(flags), Constant(num_deopt))`,
/// followed by `num_deopt` deoptimization values, followed by `(base_ptr, derived_ptr)` GC pairs.
/// Non-statepoint records treat standalone `Indirect` stack locations as self-rooted `(loc, loc)` pairs.
///
/// # Arguments
/// * `locs` - Decoded [`StackMapLocation`] slice of a single `StkMapRecord`.
/// * `out_pairs` - Reusable output buffer cleared and populated with [`GcRelocationPair`] entries.
///
/// # Returns
/// Tuple `(calling_conv, flags)`.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `num_deopt` exceeds `locs.len()` or the trailing GC pointer list has odd length.
fn decode_statepoint_relocations_into(
    locs: &[StackMapLocation],
    out_pairs: &mut Vec<GcRelocationPair>,
) -> OlangResult<(u32, u32)> {
    out_pairs.clear();
    if let [
        StackMapLocation::Constant(cc_raw),
        StackMapLocation::Constant(flags_raw),
        StackMapLocation::Constant(deopt_raw),
        rest @ ..,
    ] = locs
    {
        let cc = u32::try_from(*cc_raw).unwrap_or(0);
        let flags = u32::try_from(*flags_raw).unwrap_or(0);
        let num_deopt = usize::try_from(*deopt_raw).map_err(|_| OlangError::RuntimeFault {
            subsystem: "llvm-stackmap",
            reason: format!("negative statepoint deopt count {deopt_raw}"),
        })?;
        let gc_slice = rest
            .get(num_deopt..)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "llvm-stackmap",
                reason: format!(
                    "statepoint deopt count {num_deopt} exceeds remaining locations ({})",
                    rest.len()
                ),
            })?;
        if (gc_slice.len() & 1) != 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "llvm-stackmap",
                reason: format!(
                    "statepoint trailing GC location count ({}) must be even",
                    gc_slice.len()
                ),
            });
        }
        out_pairs.reserve(gc_slice.len() >> 1);
        for &[base, derived] in gc_slice.as_chunks::<2>().0 {
            out_pairs.push(GcRelocationPair { base, derived });
        }
        return Ok((cc, flags));
    }

    for &loc in locs {
        if matches!(loc, StackMapLocation::Indirect { .. }) {
            out_pairs.push(GcRelocationPair {
                base: loc,
                derived: loc,
            });
        }
    }
    Ok((0, 0))
}

/// Peeks the first `StkSizeRecord.function_addr` from a raw LLVM `StackMap` v3 byte slice if present.
///
/// # Arguments
/// * `bytes` - Raw `.llvm_stackmaps` / `__llvm_stackmaps` byte slice.
///
/// # Returns
/// `Some(raw_fn_addr)` when `bytes` begins with a v3 header having `num_functions >= 1`, else `None`.
#[must_use]
pub fn peek_first_stackmap_function_addr(bytes: &[u8]) -> Option<u64> {
    let &[
        ver,
        _,
        _,
        _,
        f0,
        f1,
        f2,
        f3,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        a0,
        a1,
        a2,
        a3,
        a4,
        a5,
        a6,
        a7,
    ] = bytes.first_chunk::<24>()?;
    if ver != LLVM_STACKMAP_VERSION_V3 || u32::from_le_bytes([f0, f1, f2, f3]) == 0 {
        return None;
    }
    Some(u64::from_le_bytes([a0, a1, a2, a3, a4, a5, a6, a7]))
}
