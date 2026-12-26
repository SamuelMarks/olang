// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room Microsoft MSF v7.00 PDB `CodeView` C13 (`DEBUG_S_LINES` / `DEBUG_S_FILECHKSMS`) line decoder.
//!
//! Resolves per-instruction `[pc_start, pc_end)` `.ml` source intervals from `lld-link` and MSVC `link.exe`
//! `.pdb` files on Windows (`x86_64-pc-windows-msvc` / `aarch64-pc-windows-msvc`) with ASLR `vm_slide` relocation.

use std::collections::BTreeMap;

use crate::ports::MSF7_PDB_MAGIC;

use super::BacktraceDebugEntry;

/// Default preferred `OptionalHeader.ImageBase` (`0x1_4000_0000`) of 64-bit Windows PE32+ executables.
pub const PE64_DEFAULT_IMAGE_BASE: u64 = 0x0001_4000_0000;

/// Signature (`0xEFFE_EFFE`) of the PDB `/names` string-table stream.
const PDB_NAMES_STREAM_SIG: u32 = 0xEFFE_EFFE;

/// `CodeView` C13 `DEBUG_S_LINES` subsection kind (`0xF2`).
const CV_DEBUG_S_LINES: u32 = 0x0000_00F2;

/// `CodeView` C13 `DEBUG_S_FILECHKSMS` subsection kind (`0xF4`).
const CV_DEBUG_S_FILECHKSMS: u32 = 0x0000_00F4;

/// `CodeView` `LF_LINES` flag bit indicating `ColumnNumberEntry` records follow `LineNumberEntry` records.
const CV_LINES_HAVE_COLUMNS: u16 = 0x0001;

/// `CodeView` compiler-synthesized step-through line sentinels (`0x00FE_EFEE` and `0x00F0_0F00`).
const CV_STEP_THROUGH_LINE_A: u32 = 0x00FE_EFEE;

/// Secondary `CodeView` compiler-synthesized step-through line sentinel (`0x00F0_0F00`).
const CV_STEP_THROUGH_LINE_B: u32 = 0x00F0_0F00;

/// Reads a little-endian `u16` from `buf` at `off` (defaulting to `0` when out of bounds).
///
/// # Arguments
/// * `buf` - Source byte slice.
/// * `off` - Byte offset.
///
/// # Returns
/// Decoded `u16`.
fn pdb_u16(buf: &[u8], off: usize) -> u16 {
    buf.get(off..off.saturating_add(2))
        .and_then(<[u8]>::first_chunk::<2>)
        .copied()
        .map_or(0, u16::from_le_bytes)
}

/// Reads a little-endian `u32` from `buf` at `off` (defaulting to `0` when out of bounds).
///
/// # Arguments
/// * `buf` - Source byte slice.
/// * `off` - Byte offset.
///
/// # Returns
/// Decoded `u32`.
fn pdb_u32(buf: &[u8], off: usize) -> u32 {
    buf.get(off..off.saturating_add(4))
        .and_then(<[u8]>::first_chunk::<4>)
        .copied()
        .map_or(0, u32::from_le_bytes)
}

/// Advances past a NUL-terminated byte sequence starting at `off` without requiring UTF-8 validity.
///
/// # Arguments
/// * `buf` - Source byte slice.
/// * `off` - Starting byte offset.
///
/// # Returns
/// `Some(next_off_after_nul)` when a NUL terminator exists at or after `off`, else `None`.
fn skip_nul_bytes(buf: &[u8], off: usize) -> Option<usize> {
    buf.get(off..)
        .unwrap_or_default()
        .iter()
        .position(|&b| b == 0)
        .map(|nul| off.saturating_add(nul).saturating_add(1))
}

/// Reads a NUL-terminated UTF-8 string slice from `buf` starting at `off`.
///
/// # Arguments
/// * `buf` - String-table byte slice.
/// * `off` - Starting byte offset.
///
/// # Returns
/// `Some((str_val, next_off_after_nul))` when a NUL terminator exists at or after `off`, else `None`.
fn read_nul_utf8(buf: &[u8], off: usize) -> Option<(&str, usize)> {
    let tail = buf.get(off..)?;
    let nul = tail.iter().position(|&b| b == 0)?;
    let s = core::str::from_utf8(tail.get(..nul)?).ok()?;
    Some((s, off.saturating_add(nul).saturating_add(1)))
}

/// Rounds `val` up to the next 4-byte boundary.
///
/// # Arguments
/// * `val` - Unaligned byte offset.
///
/// # Returns
/// 4-byte-aligned offset.
const fn align4(val: usize) -> usize {
    val.saturating_add(3) & !3_usize
}

/// Reassembles a contiguous MSF stream of `byte_len` bytes from 4-byte block-index array `idx_bytes`.
///
/// # Arguments
/// * `pdb` - Full MSF v7.00 file bytes.
/// * `blk_sz` - MSF block size in bytes (`512..=65536`, power of two).
/// * `idx_bytes` - Slice of `ceil(byte_len / blk_sz)` little-endian `u32` block indices.
/// * `byte_len` - Exact logical stream length in bytes.
///
/// # Returns
/// `Some(Vec<u8>)` of length `byte_len`, or `None` if any block index lies outside `pdb`.
fn assemble_msf_stream(
    pdb: &[u8],
    blk_sz: usize,
    idx_bytes: &[u8],
    byte_len: usize,
) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(byte_len);
    for chunk in idx_bytes.as_chunks::<4>().0 {
        let blk_idx = usize::try_from(u32::from_le_bytes(*chunk)).unwrap_or(usize::MAX);
        let start = blk_idx.saturating_mul(blk_sz);
        let blk_slice = pdb.get(start..start.saturating_add(blk_sz))?;
        let rem = byte_len.saturating_sub(out.len());
        let take = rem.min(blk_sz);
        out.extend(blk_slice.iter().copied().take(take));
    }
    Some(out)
}

/// Unpacks all numbered streams from an MSF v7.00 `.pdb` container.
///
/// # Arguments
/// * `pdb` - Raw `.pdb` file bytes.
///
/// # Returns
/// `Some(streams)` indexed by MSF stream number, or `None` on invalid MSF header/directory.
fn read_msf7_streams(pdb: &[u8]) -> Option<Vec<Vec<u8>>> {
    if !pdb.starts_with(MSF7_PDB_MAGIC) || pdb.len() < 56 {
        return None;
    }
    let blk_sz = usize::try_from(pdb_u32(pdb, 32)).unwrap_or(0);
    let num_blks = usize::try_from(pdb_u32(pdb, 40)).unwrap_or(0);
    let dir_bytes = usize::try_from(pdb_u32(pdb, 44)).unwrap_or(0);
    let blk_map_idx = usize::try_from(pdb_u32(pdb, 52)).unwrap_or(usize::MAX);
    if blk_sz < 512
        || !blk_sz.is_power_of_two()
        || dir_bytes < 4
        || pdb.len() < num_blks.saturating_mul(blk_sz)
    {
        return None;
    }
    let num_dir_blks = dir_bytes.div_ceil(blk_sz);
    let map_off = blk_map_idx.saturating_mul(blk_sz);
    let map_slice = pdb.get(map_off..map_off.saturating_add(num_dir_blks.saturating_mul(4)))?;
    let dir_buf = assemble_msf_stream(pdb, blk_sz, map_slice, dir_bytes)?;

    let num_streams = usize::try_from(pdb_u32(&dir_buf, 0)).unwrap_or(0);
    let sizes_end = 4_usize.saturating_add(num_streams.saturating_mul(4));
    let sizes_slice = dir_buf.get(4..sizes_end)?;
    let mut pos = sizes_end;
    let mut streams = Vec::with_capacity(num_streams);
    for sz_chunk in sizes_slice.as_chunks::<4>().0 {
        let raw_sz = u32::from_le_bytes(*sz_chunk);
        if raw_sz == 0 || raw_sz == u32::MAX {
            streams.push(Vec::new());
        } else {
            let sz = usize::try_from(raw_sz).unwrap_or(0);
            let nb = sz.div_ceil(blk_sz);
            let end_pos = pos.saturating_add(nb.saturating_mul(4));
            let idx_slice = dir_buf.get(pos..end_pos)?;
            pos = end_pos;
            streams.push(assemble_msf_stream(pdb, blk_sz, idx_slice, sz)?);
        }
    }
    Some(streams)
}

/// Locates the `/names` global string-table slice via Stream 1's named-stream hash map.
///
/// # Arguments
/// * `streams` - Unpacked MSF streams.
///
/// # Returns
/// `Some(names_buffer)` holding NUL-terminated source file paths, or `None` if `/names` is absent.
fn extract_pdb_names_strtab(streams: &[Vec<u8>]) -> Option<&[u8]> {
    let s1 = streams.get(1)?;
    if s1.len() < 32 {
        return None;
    }
    let cb_names = usize::try_from(pdb_u32(s1, 28)).unwrap_or(usize::MAX);
    let names_end = 32_usize.saturating_add(cb_names);
    let s1_names = s1.get(32..names_end)?;

    let pres_words =
        usize::try_from(pdb_u32(s1, names_end.saturating_add(8))).unwrap_or(usize::MAX);
    let pres_start = names_end.saturating_add(12);
    let pres_end = pres_start.saturating_add(pres_words.saturating_mul(4));
    let pres_bytes = s1.get(pres_start..pres_end)?;

    let del_words = usize::try_from(pdb_u32(s1, pres_end)).unwrap_or(usize::MAX);
    let mut pair_cursor = pres_end
        .saturating_add(4)
        .saturating_add(del_words.saturating_mul(4));

    let mut names_stream_idx = None;
    for word_chunk in pres_bytes.as_chunks::<4>().0 {
        let mut word = u32::from_le_bytes(*word_chunk);
        while word != 0 {
            word &= word.wrapping_sub(1);
            let pair_bytes = s1.get(pair_cursor..pair_cursor.saturating_add(8))?;
            let key_str_off = usize::try_from(pdb_u32(pair_bytes, 0)).unwrap_or(usize::MAX);
            let stream_num = usize::try_from(pdb_u32(pair_bytes, 4)).unwrap_or(usize::MAX);
            pair_cursor = pair_cursor.saturating_add(8);
            if let Some((nm, _)) = read_nul_utf8(s1_names, key_str_off)
                && nm == "/names"
            {
                names_stream_idx = Some(stream_num);
            }
        }
    }
    let ns = streams.get(names_stream_idx?)?;
    if ns.len() < 12 || pdb_u32(ns, 0) != PDB_NAMES_STREAM_SIG {
        return None;
    }
    let str_len = usize::try_from(pdb_u32(ns, 8)).unwrap_or(usize::MAX);
    ns.get(12..12_usize.saturating_add(str_len))
}

/// Decoded per-row tuple `(offset_in_contrib, line_num, col_start, col_end, file_chk_off)` inside a `DEBUG_S_LINES` block.
type RawCvLineRow = (u32, i64, i64, i64, u32);

/// Parses one `DEBUG_S_LINES` (`0xF2`) subsection payload and appends `[pc_start, pc_end)` rows to `out`.
///
/// # Arguments
/// * `sub` - `DEBUG_S_LINES` subsection payload bytes.
/// * `chks` - Per-module `DEBUG_S_FILECHKSMS` offset-to-filename map.
/// * `sec_rvas` - PE `IMAGE_SECTION_HEADER` `VirtualAddress` RVA table (`1`-indexed by `seg_con`).
/// * `vm_slide` - Signed ASLR VM slide relative to [`PE64_DEFAULT_IMAGE_BASE`].
/// * `out` - Destination `(pc_start, pc_end, BacktraceDebugEntry)` buffer.
fn decode_cv_lines_subsection(
    sub: &[u8],
    chks: &BTreeMap<u32, String>,
    sec_rvas: &[u32],
    vm_slide: i64,
    out: &mut Vec<(u64, u64, BacktraceDebugEntry)>,
) {
    if sub.len() < 12 {
        return;
    }
    let off_con = pdb_u32(sub, 0);
    let seg_con = usize::from(pdb_u16(sub, 4));
    let lflags = pdb_u16(sub, 6);
    let cb_con = pdb_u32(sub, 8);
    let Some(&sec_rva) = seg_con.checked_sub(1).and_then(|i| sec_rvas.get(i)) else {
        return;
    };
    if cb_con == 0 {
        return;
    }
    let unslid_base = PE64_DEFAULT_IMAGE_BASE
        .saturating_add(u64::from(sec_rva))
        .saturating_add(u64::from(off_con));
    let Some(slid_base) = unslid_base.checked_add_signed(vm_slide) else {
        return;
    };
    let has_cols = (lflags & CV_LINES_HAVE_COLUMNS) != 0;
    let mut rows: Vec<RawCvLineRow> = Vec::new();
    let mut bp = 12_usize;
    while let Some(frag_hdr) = sub.get(bp..bp.saturating_add(12)) {
        let f_off = pdb_u32(frag_hdr, 0);
        let nlines = usize::try_from(pdb_u32(frag_hdr, 4)).unwrap_or(0);
        let bsz = usize::try_from(pdb_u32(frag_hdr, 8)).unwrap_or(0);
        if bsz < 12 {
            break;
        }
        let Some(frag_body) = sub.get(bp.saturating_add(12)..bp.saturating_add(bsz)) else {
            break;
        };
        bp = bp.saturating_add(bsz);
        let lines_bytes_len = nlines.saturating_mul(8);
        let Some(line_entries) = frag_body.get(..lines_bytes_len) else {
            continue;
        };
        let col_entries = if has_cols {
            frag_body
                .get(lines_bytes_len..lines_bytes_len.saturating_add(nlines.saturating_mul(4)))
                .unwrap_or(&[])
        } else {
            &[]
        };
        for (idx, lchunk) in line_entries.as_chunks::<8>().0.iter().enumerate() {
            let loff = pdb_u32(lchunk, 0);
            let raw_ln = pdb_u32(lchunk, 4) & 0x00FF_FFFF;
            let norm_ln = if raw_ln == CV_STEP_THROUGH_LINE_A || raw_ln == CV_STEP_THROUGH_LINE_B {
                0_i64
            } else {
                i64::from(raw_ln)
            };
            let c_off = idx.saturating_mul(4);
            let (c_start, c_end) = if c_off.saturating_add(4) <= col_entries.len() {
                let cs = i64::from(pdb_u16(col_entries, c_off));
                let ce = i64::from(pdb_u16(col_entries, c_off.saturating_add(2)));
                (cs, if ce > cs { ce } else { cs })
            } else {
                (0, 0)
            };
            rows.push((loff, norm_ln, c_start, c_end, f_off));
        }
    }
    rows.sort_by_key(|r| r.0);
    for (idx, &(off0, line, cs, ce, f_off)) in rows.iter().enumerate() {
        let off1 = rows.get(idx.saturating_add(1)).map_or(cb_con, |r| r.0);
        let clamped_end = off1.min(cb_con);
        if clamped_end > off0
            && let Some(fname) = chks.get(&f_off)
            && !fname.is_empty()
        {
            out.push((
                slid_base.saturating_add(u64::from(off0)),
                slid_base.saturating_add(u64::from(clamped_end)),
                BacktraceDebugEntry {
                    is_raise: false,
                    is_inline: false,
                    filename: fname.clone(),
                    line,
                    start_char: cs,
                    end_char: ce,
                    defname: String::new(),
                },
            ));
        }
    }
}

/// Parses C13 `DEBUG_S_FILECHKSMS` and `DEBUG_S_LINES` subsections of a single DBI module stream.
///
/// # Arguments
/// * `c13` - Module C13 debug-subsection byte slice.
/// * `strtab` - Global `/names` string-table slice.
/// * `sec_rvas` - PE section header `VirtualAddress` RVAs.
/// * `vm_slide` - Signed ASLR VM slide.
/// * `out` - Destination `(pc_start, pc_end, BacktraceDebugEntry)` buffer.
fn parse_c13_module_lines(
    c13: &[u8],
    strtab: &[u8],
    sec_rvas: &[u32],
    vm_slide: i64,
    out: &mut Vec<(u64, u64, BacktraceDebugEntry)>,
) {
    let mut chks = BTreeMap::new();
    let mut cp = 0_usize;
    while let Some(hdr) = c13.get(cp..cp.saturating_add(8)) {
        let kind = pdb_u32(hdr, 0) & 0x7FFF_FFFF;
        let slen = usize::try_from(pdb_u32(hdr, 4)).unwrap_or(usize::MAX);
        let body_start = cp.saturating_add(8);
        let Some(sub) = c13.get(body_start..body_start.saturating_add(slen)) else {
            break;
        };
        cp = align4(body_start.saturating_add(slen));
        if kind == CV_DEBUG_S_FILECHKSMS {
            let mut fp = 0_usize;
            while let Some(entry_hdr) = sub.get(fp..fp.saturating_add(6)) {
                let str_off = usize::try_from(pdb_u32(entry_hdr, 0)).unwrap_or(usize::MAX);
                let chk_len = usize::from(entry_hdr.get(4).copied().unwrap_or(0));
                if let Some((path_str, _)) = read_nul_utf8(strtab, str_off) {
                    let fp_u32 = u32::try_from(fp).unwrap_or(u32::MAX);
                    chks.insert(fp_u32, path_str.to_owned());
                }
                fp = align4(fp.saturating_add(6).saturating_add(chk_len));
            }
        }
    }
    cp = 0_usize;
    while let Some(hdr) = c13.get(cp..cp.saturating_add(8)) {
        let kind = pdb_u32(hdr, 0) & 0x7FFF_FFFF;
        let slen = usize::try_from(pdb_u32(hdr, 4)).unwrap_or(usize::MAX);
        let body_start = cp.saturating_add(8);
        let Some(sub) = c13.get(body_start..body_start.saturating_add(slen)) else {
            break;
        };
        cp = align4(body_start.saturating_add(slen));
        if kind == CV_DEBUG_S_LINES {
            decode_cv_lines_subsection(sub, &chks, sec_rvas, vm_slide, out);
        }
    }
}

/// Decodes all `CodeView` C13 `DEBUG_S_LINES` rows from an MSF v7.00 `.pdb` byte buffer into
/// half-open `[pc_start, pc_end)` [`BacktraceDebugEntry`] intervals.
///
/// # Arguments
/// * `pdb` - Raw MSF v7.00 `.pdb` bytes.
/// * `vm_slide` - Signed ASLR VM slide relative to [`PE64_DEFAULT_IMAGE_BASE`].
///
/// # Returns
/// Vector of `(pc_start, pc_end, BacktraceDebugEntry)` intervals.
#[must_use]
pub fn parse_pdb_debug_line_entries(
    pdb: &[u8],
    vm_slide: i64,
) -> Vec<(u64, u64, BacktraceDebugEntry)> {
    let mut out = Vec::new();
    let Some(streams) = read_msf7_streams(pdb) else {
        return out;
    };
    let Some(strtab) = extract_pdb_names_strtab(&streams) else {
        return out;
    };
    let Some(dbi) = streams.get(3).filter(|s| s.len() >= 64) else {
        return out;
    };
    let mod_bytes_len = usize::try_from(pdb_u32(dbi, 24).cast_signed()).unwrap_or(0);
    let contrib_bytes_len = usize::try_from(pdb_u32(dbi, 28).cast_signed()).unwrap_or(0);
    let sec_map_len = usize::try_from(pdb_u32(dbi, 32).cast_signed()).unwrap_or(0);
    let src_info_len = usize::try_from(pdb_u32(dbi, 36).cast_signed()).unwrap_or(0);
    let type_srv_len = usize::try_from(pdb_u32(dbi, 40).cast_signed()).unwrap_or(0);
    let opt_dbg_len = usize::try_from(pdb_u32(dbi, 48).cast_signed()).unwrap_or(0);
    let edit_cont_len = usize::try_from(pdb_u32(dbi, 52).cast_signed()).unwrap_or(0);
    if opt_dbg_len < 12 {
        return out;
    }
    let opt_dbg_off = 64_usize
        .saturating_add(mod_bytes_len)
        .saturating_add(contrib_bytes_len)
        .saturating_add(sec_map_len)
        .saturating_add(src_info_len)
        .saturating_add(type_srv_len)
        .saturating_add(edit_cont_len);
    let Some(opt_hdr) = dbi.get(opt_dbg_off..opt_dbg_off.saturating_add(opt_dbg_len)) else {
        return out;
    };
    let sec_hdr_stream = usize::from(pdb_u16(opt_hdr, 10));
    let Some(sec_bytes) = streams.get(sec_hdr_stream).filter(|s| s.len() >= 40) else {
        return out;
    };
    let sec_rvas: Vec<u32> = sec_bytes
        .as_chunks::<40>()
        .0
        .iter()
        .map(|sh| pdb_u32(sh, 12))
        .collect();

    let mod_bytes = dbi
        .get(64..64_usize.saturating_add(mod_bytes_len))
        .unwrap_or(&[]);
    let mut mp = 0_usize;
    while let Some(mhdr) = mod_bytes.get(mp..mp.saturating_add(64)) {
        let mod_stream = pdb_u16(mhdr, 34);
        let sym_sz = usize::try_from(pdb_u32(mhdr, 36)).unwrap_or(0);
        let c11_sz = usize::try_from(pdb_u32(mhdr, 40)).unwrap_or(0);
        let c13_sz = usize::try_from(pdb_u32(mhdr, 44)).unwrap_or(0);
        let Some(after_mod_nm) = skip_nul_bytes(mod_bytes, mp.saturating_add(64)) else {
            break;
        };
        let Some(after_obj_nm) = skip_nul_bytes(mod_bytes, after_mod_nm) else {
            break;
        };
        mp = align4(after_obj_nm);
        if mod_stream != u16::MAX
            && c13_sz > 0
            && let Some(ms) = streams.get(usize::from(mod_stream))
        {
            let c13_start = sym_sz.saturating_add(c11_sz);
            if let Some(c13) = ms.get(c13_start..c13_start.saturating_add(c13_sz)) {
                parse_c13_module_lines(c13, strtab, &sec_rvas, vm_slide, &mut out);
            }
        }
    }
    out
}
