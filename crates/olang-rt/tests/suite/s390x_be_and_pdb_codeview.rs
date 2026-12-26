// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `s390x` big-endian ELF64 / DWARF v4 & v5 / `.eh_frame` / `OLANGBTS` and Windows MSF v7.00 PDB `CodeView` line tests.

use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_rt::{
    eh_frame::{
        DWARF_REG_FILE_LEN, DwarfUnwindRegs, EhEndian, EhFrameModule, EhModuleSegment,
        decode_eh_pointer_endian, lookup_fde_vaddr_in_hdr, unwind_one_fde_at_vaddr,
    },
    ffi::backtrace::{
        BACKTRACE_SITES_MAGIC, BACKTRACE_SITES_VERSION, PE64_DEFAULT_IMAGE_BASE,
        olang_rt_register_backtrace_sites_with_slide, parse_dwarf_debug_line_entries,
        parse_pdb_debug_line_entries, register_backtrace_sites_bytes_with_slide,
        resolve_backtrace_debug_entry,
    },
    frametable::{
        StackMapArch, compute_pe_image_slide_and_bounds, resolve_pe_loaded_image_slide,
        resolve_pe_loaded_image_slide_from_path,
    },
    ports::{
        DwarfLineSectionPayload, DwarfReadPort, HostDwarfReadPort, MSF7_PDB_MAGIC,
        extract_debug_line_sections_from_image_bytes, extract_pe_codeview_pdb_target,
        resolve_pe_companion_pdb_payload, windows_pdb_companion_path,
    },
};

/// Asserts `cond`, returning an [`OlangError::RuntimeFault`] with `msg` when false.
///
/// # Arguments
/// * `cond` - Expected invariant.
/// * `msg` - Failure reason.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] when `!cond`.
fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::RuntimeFault {
            subsystem: "s390x-pdb-test",
            reason: msg.to_owned(),
        })
    }
}

/// Copies `src` into `buf` starting at byte offset `off` without slice-indexing panics.
///
/// # Arguments
/// * `buf` - Destination mutable byte slice.
/// * `off` - Starting byte offset inside `buf`.
/// * `src` - Source bytes to copy.
fn put_bytes(buf: &mut [u8], off: usize, src: &[u8]) {
    if let Some(dst) = buf.get_mut(off..off.saturating_add(src.len())) {
        dst.copy_from_slice(src);
    }
}

/// Clones `base` and overwrites `src` at byte offset `off`.
///
/// # Arguments
/// * `base` - Template byte slice.
/// * `off` - Byte offset to overwrite.
/// * `src` - Replacement byte slice.
///
/// # Returns
/// Patched copy of `base`.
fn clone_patched(base: &[u8], off: usize, src: &[u8]) -> Vec<u8> {
    let mut out = base.to_vec();
    put_bytes(&mut out, off, src);
    out
}

/// Reads a little-endian `u32` from `buf` at `off` as `usize`.
///
/// # Arguments
/// * `buf` - Input byte slice.
/// * `off` - Byte offset of the 4-byte integer.
///
/// # Returns
/// Decoded `usize` or `0` when out of bounds.
fn read_le_u32_usize(buf: &[u8], off: usize) -> usize {
    buf.get(off..off.saturating_add(4))
        .and_then(|s| <[u8; 4]>::try_from(s).ok())
        .and_then(|b| usize::try_from(u32::from_le_bytes(b)).ok())
        .unwrap_or(0)
}

/// Builds a synthetic MSF v7.00 `.pdb` image from numbered stream byte vectors.
///
/// # Arguments
/// * `streams` - Ordered MSF streams (`0` = old dir, `1` = PDB info, `2` = TPI, `3` = DBI, `4..` = `/names`, sections, modules).
///
/// # Returns
/// Complete valid MSF v7.00 `.pdb` file buffer with `512`-byte blocks.
fn build_msf7_pdb(streams: &[Option<Vec<u8>>]) -> Vec<u8> {
    let blk_sz = 512_usize;
    let mut blocks: Vec<Vec<u8>> = vec![vec![0_u8; blk_sz]; 3];
    let mut stream_blk_lists: Vec<Vec<u32>> = Vec::with_capacity(streams.len());
    let mut stream_sizes: Vec<u32> = Vec::with_capacity(streams.len());

    for s_opt in streams {
        match s_opt {
            None => {
                stream_sizes.push(u32::MAX);
                stream_blk_lists.push(Vec::new());
            }
            Some(bytes) if bytes.is_empty() => {
                stream_sizes.push(0);
                stream_blk_lists.push(Vec::new());
            }
            Some(bytes) => {
                stream_sizes.push(u32::try_from(bytes.len()).unwrap_or(0));
                let mut blks = Vec::new();
                for chunk in bytes.chunks(blk_sz) {
                    let idx = u32::try_from(blocks.len()).unwrap_or(0);
                    let mut b = vec![0_u8; blk_sz];
                    put_bytes(&mut b, 0, chunk);
                    blocks.push(b);
                    blks.push(idx);
                }
                stream_blk_lists.push(blks);
            }
        }
    }

    let mut dir = Vec::new();
    dir.extend_from_slice(&u32::try_from(streams.len()).unwrap_or(0).to_le_bytes());
    for &sz in &stream_sizes {
        dir.extend_from_slice(&sz.to_le_bytes());
    }
    for blks in &stream_blk_lists {
        for &b_idx in blks {
            dir.extend_from_slice(&b_idx.to_le_bytes());
        }
    }

    let mut dir_blks = Vec::new();
    for chunk in dir.chunks(blk_sz) {
        let idx = u32::try_from(blocks.len()).unwrap_or(0);
        let mut b = vec![0_u8; blk_sz];
        put_bytes(&mut b, 0, chunk);
        blocks.push(b);
        dir_blks.push(idx);
    }

    let map_blk_idx = u32::try_from(blocks.len()).unwrap_or(0);
    let mut map_blk = vec![0_u8; blk_sz];
    for (i, &d_idx) in dir_blks.iter().enumerate() {
        put_bytes(&mut map_blk, i.saturating_mul(4), &d_idx.to_le_bytes());
    }
    blocks.push(map_blk);

    let num_blks = u32::try_from(blocks.len()).unwrap_or(0);
    let dir_len = u32::try_from(dir.len()).unwrap_or(0);
    if let Some(sb) = blocks.get_mut(0) {
        put_bytes(sb, 0, MSF7_PDB_MAGIC);
        put_bytes(sb, 32, &512_u32.to_le_bytes());
        put_bytes(sb, 36, &1_u32.to_le_bytes());
        put_bytes(sb, 40, &num_blks.to_le_bytes());
        put_bytes(sb, 44, &dir_len.to_le_bytes());
        put_bytes(sb, 52, &map_blk_idx.to_le_bytes());
    }

    let mut out = Vec::with_capacity(blocks.len().saturating_mul(blk_sz));
    for b in blocks {
        out.extend_from_slice(&b);
    }
    out
}

/// Builds Stream 1 (PDB Info stream) mapping `"/other"` and `"/names"` to `names_stream_idx`.
///
/// # Arguments
/// * `names_stream_idx` - Target stream number for `"/names"`.
///
/// # Returns
/// Encoded Stream 1 byte vector.
fn build_pdb_info_stream(names_stream_idx: u32) -> Vec<u8> {
    let mut s1 = vec![0_u8; 28];
    let names_buf = b"/other\0/names\0";
    s1.extend_from_slice(&u32::try_from(names_buf.len()).unwrap_or(0).to_le_bytes());
    s1.extend_from_slice(names_buf);
    s1.extend_from_slice(&2_u32.to_le_bytes());
    s1.extend_from_slice(&4_u32.to_le_bytes());
    s1.extend_from_slice(&1_u32.to_le_bytes());
    s1.extend_from_slice(&0b0101_u32.to_le_bytes());
    s1.extend_from_slice(&0_u32.to_le_bytes());
    s1.extend_from_slice(&0_u32.to_le_bytes());
    s1.extend_from_slice(&99_u32.to_le_bytes());
    s1.extend_from_slice(&7_u32.to_le_bytes());
    s1.extend_from_slice(&names_stream_idx.to_le_bytes());
    s1
}

/// Builds a `/names` global string-table stream containing `"\0bt_thrower.ml\0main.ml\0"`.
///
/// # Returns
/// `(names_stream_bytes, thrower_off, main_off, empty_off)`.
fn build_names_stream() -> (Vec<u8>, u32, u32, u32) {
    let mut ns = Vec::new();
    ns.extend_from_slice(&0xEFFE_EFFE_u32.to_le_bytes());
    ns.extend_from_slice(&1_u32.to_le_bytes());
    let strtab = b"\0bt_thrower.ml\0main.ml\0";
    ns.extend_from_slice(&u32::try_from(strtab.len()).unwrap_or(0).to_le_bytes());
    ns.extend_from_slice(strtab);
    (ns, 1, 15, 0)
}

/// Appends a single DBI `ModInfo` record onto `mod_buf`.
///
/// # Arguments
/// * `mod_buf` - Destination `ModInfo` substream buffer.
/// * `mod_stream` - Module symbol stream index (`u16::MAX` for none).
/// * `sym_sz` - `SymByteSize`.
/// * `c13_sz` - `C13ByteSize`.
fn push_dbi_mod_info(mod_buf: &mut Vec<u8>, mod_stream: u16, sym_sz: u32, c13_sz: u32) {
    let base = mod_buf.len();
    mod_buf.resize(base.saturating_add(64), 0);
    put_bytes(mod_buf, base.saturating_add(34), &mod_stream.to_le_bytes());
    put_bytes(mod_buf, base.saturating_add(36), &sym_sz.to_le_bytes());
    put_bytes(mod_buf, base.saturating_add(44), &c13_sz.to_le_bytes());
    mod_buf.extend_from_slice(&[0xFF, b'm', b'.', b'o', b'b', b'j', 0]);
    mod_buf.extend_from_slice(&[0xFE, b'a', b'.', b'l', b'i', b'b', 0]);
    while !mod_buf.len().is_multiple_of(4) {
        mod_buf.push(0);
    }
}

/// Builds a C13 subsection payload exercising columns, no-columns, `0xFEEFEE` & `0xF00F00`
/// step-through sentinels, empty filenames, bad `seg_con`, `cb_con == 0`, and malformed fragments.
///
/// # Arguments
/// * `thrower_off` - `/names` offset of `"bt_thrower.ml"`.
/// * `main_off` - `/names` offset of `"main.ml"`.
/// * `empty_off` - `/names` offset of `""`.
///
/// # Returns
/// Encoded C13 subsection byte buffer.
fn build_rich_c13_substream(thrower_off: u32, main_off: u32, empty_off: u32) -> Vec<u8> {
    let mut c13 = Vec::new();
    // 1. Non-line/non-chksms subsection (kind 0xF1):
    c13.extend_from_slice(&0xF1_u32.to_le_bytes());
    c13.extend_from_slice(&4_u32.to_le_bytes());
    c13.extend_from_slice(&[1, 2, 3, 4]);

    // 2. DEBUG_S_FILECHKSMS (0xF4): entry @0 -> thrower, @8 -> main, @16 -> empty, @24 -> OOB:
    let mut f4 = Vec::new();
    for &soff in &[thrower_off, main_off, empty_off, 9999_u32] {
        f4.extend_from_slice(&soff.to_le_bytes());
        f4.extend_from_slice(&[0_u8; 4]);
    }
    c13.extend_from_slice(&0xF4_u32.to_le_bytes());
    c13.extend_from_slice(&u32::try_from(f4.len()).unwrap_or(0).to_le_bytes());
    c13.extend_from_slice(&f4);

    // 3..5. DEBUG_S_LINES (<12 bytes, seg_con == 0, and cb_con == 0):
    c13.extend_from_slice(&0xF2_u32.to_le_bytes());
    c13.extend_from_slice(&4_u32.to_le_bytes());
    c13.extend_from_slice(&[0_u8; 4]);
    c13.extend_from_slice(&0xF2_u32.to_le_bytes());
    c13.extend_from_slice(&12_u32.to_le_bytes());
    c13.extend_from_slice(&[0_u8; 12]);
    let f2_zero_cb = clone_patched(&[0_u8; 12], 4, &1_u16.to_le_bytes());
    c13.extend_from_slice(&0xF2_u32.to_le_bytes());
    c13.extend_from_slice(&12_u32.to_le_bytes());
    c13.extend_from_slice(&f2_zero_cb);

    // 6. DEBUG_S_LINES WITH columns (`flags = 1`, `off_con = 0x20`, `cb_con = 0x30`):
    let mut f2_cols = Vec::new();
    for &w in &[
        0x20_u32,
        0x0001_0001,
        0x30,
        0,
        2,
        36,
        0,
        8,
        0x10,
        0x00FE_EFEE,
    ] {
        f2_cols.extend_from_slice(&w.to_le_bytes());
    }
    for &h in &[4_u16, 52, 10, 0] {
        f2_cols.extend_from_slice(&h.to_le_bytes());
    }
    // Fragment B (`has_cols` true without col table, `0xF00F00`, empty file) & Fragment C (`nlines` > `bsz`, `bsz < 12`):
    for &w in &[16_u32, 1, 20, 0x20, 0x00F0_0F00, 0, 10, 16, 0, 0, 0, 8] {
        f2_cols.extend_from_slice(&w.to_le_bytes());
    }
    c13.extend_from_slice(&0xF2_u32.to_le_bytes());
    c13.extend_from_slice(&u32::try_from(f2_cols.len()).unwrap_or(0).to_le_bytes());
    c13.extend_from_slice(&f2_cols);

    // 7. DEBUG_S_LINES WITHOUT columns (`flags = 0`, duplicate offset + truncated trailing fragment):
    let mut f2_nocols = Vec::new();
    for &w in &[
        0x60_u32,
        0x0000_0001,
        0x20,
        8,
        2,
        28,
        0,
        12,
        0,
        16,
        8,
        1,
        64,
    ] {
        f2_nocols.extend_from_slice(&w.to_le_bytes());
    }
    c13.extend_from_slice(&0xF2_u32.to_le_bytes());
    c13.extend_from_slice(&u32::try_from(f2_nocols.len()).unwrap_or(0).to_le_bytes());
    c13.extend_from_slice(&f2_nocols);

    // 8. Clean single-fragment DEBUG_S_LINES reaching natural `bp == sub.len()` end with unmapped `f_off = 24`:
    let mut f2_clean_unmapped = Vec::new();
    for &w in &[0x90_u32, 0x0000_0001, 0x10, 24, 1, 20, 0, 5] {
        f2_clean_unmapped.extend_from_slice(&w.to_le_bytes());
    }
    c13.extend_from_slice(&0xF2_u32.to_le_bytes());
    c13.extend_from_slice(
        &u32::try_from(f2_clean_unmapped.len())
            .unwrap_or(0)
            .to_le_bytes(),
    );
    c13.extend_from_slice(&f2_clean_unmapped);
    c13
}

/// Builds a rich multi-module MSF v7.00 `.pdb` image.
///
/// # Returns
/// Valid MSF v7.00 `.pdb` byte vector.
fn build_rich_valid_pdb() -> Vec<u8> {
    let (ns, thrower_off, main_off, empty_off) = build_names_stream();
    let sec_hdr = clone_patched(&[0_u8; 40], 12, &0x1000_u32.to_le_bytes());
    let c13 = build_rich_c13_substream(thrower_off, main_off, empty_off);

    let mut mod_stream_6 = vec![4_u8, 0, 0, 0];
    mod_stream_6.extend_from_slice(&c13);

    let mut mod_stream_7 = vec![4_u8, 0, 0, 0];
    mod_stream_7.extend_from_slice(&0xF4_u32.to_le_bytes());
    mod_stream_7.extend_from_slice(&99_u32.to_le_bytes());

    let mut mod_buf = Vec::new();
    push_dbi_mod_info(&mut mod_buf, u16::MAX, 0, 0);
    push_dbi_mod_info(&mut mod_buf, 6, 4, 0);
    push_dbi_mod_info(&mut mod_buf, 99, 4, 8);
    push_dbi_mod_info(&mut mod_buf, 6, 9999, 8);
    push_dbi_mod_info(&mut mod_buf, 6, 4, u32::try_from(c13.len()).unwrap_or(0));
    push_dbi_mod_info(&mut mod_buf, 7, 4, 8);

    let opt_dbg = clone_patched(&[0_u8; 12], 10, &5_u16.to_le_bytes());
    let mut dbi = vec![0_u8; 64];
    put_bytes(
        &mut dbi,
        24,
        &i32::try_from(mod_buf.len()).unwrap_or(0).to_le_bytes(),
    );
    put_bytes(&mut dbi, 48, &12_i32.to_le_bytes());
    dbi.extend_from_slice(&mod_buf);
    dbi.extend_from_slice(&opt_dbg);

    build_msf7_pdb(&[
        None,
        Some(build_pdb_info_stream(4)),
        Some(Vec::new()),
        Some(dbi),
        Some(ns),
        Some(sec_hdr),
        Some(mod_stream_6),
        Some(mod_stream_7),
    ])
}

/// Builds a minimal PE32 (`is_pe32 == true`) or PE32+ (`is_pe32 == false`) image embedding an `"RSDS"`
/// `CodeView` Debug Directory record pointing to `pdb_path`.
///
/// # Arguments
/// * `is_pe32` - `true` for 32-bit `0x010B` PE32, `false` for 64-bit `0x020B` PE32+.
/// * `image_base` - Preferred `OptionalHeader.ImageBase`.
/// * `pdb_path` - UTF-8 `.pdb` path embedded in the `"RSDS"` record.
///
/// # Returns
/// Synthetic PE image bytes.
fn build_pe_with_rsds(is_pe32: bool, image_base: u64, pdb_path: &[u8]) -> Vec<u8> {
    let opt_sz: usize = if is_pe32 { 224 } else { 240 };
    let mut pe = vec![0_u8; 1024];
    put_bytes(&mut pe, 0, b"MZ");
    put_bytes(&mut pe, 60, &64_u32.to_le_bytes());
    put_bytes(&mut pe, 64, b"PE\0\0");
    put_bytes(&mut pe, 70, &1_u16.to_le_bytes());
    put_bytes(
        &mut pe,
        84,
        &u16::try_from(opt_sz).unwrap_or(0).to_le_bytes(),
    );
    let opt_off = 88_usize;
    if is_pe32 {
        put_bytes(&mut pe, opt_off, &0x010B_u16.to_le_bytes());
        put_bytes(
            &mut pe,
            opt_off.saturating_add(28),
            &u32::try_from(image_base).unwrap_or(0).to_le_bytes(),
        );
        put_bytes(
            &mut pe,
            opt_off.saturating_add(56),
            &0x4000_u32.to_le_bytes(),
        );
        put_bytes(&mut pe, opt_off.saturating_add(92), &16_u32.to_le_bytes());
        put_bytes(
            &mut pe,
            opt_off.saturating_add(144),
            &0x2000_u32.to_le_bytes(),
        );
        put_bytes(&mut pe, opt_off.saturating_add(148), &56_u32.to_le_bytes());
    } else {
        put_bytes(&mut pe, opt_off, &0x020B_u16.to_le_bytes());
        put_bytes(
            &mut pe,
            opt_off.saturating_add(24),
            &image_base.to_le_bytes(),
        );
        put_bytes(
            &mut pe,
            opt_off.saturating_add(56),
            &0x4000_u32.to_le_bytes(),
        );
        put_bytes(&mut pe, opt_off.saturating_add(108), &16_u32.to_le_bytes());
        put_bytes(
            &mut pe,
            opt_off.saturating_add(160),
            &0x2000_u32.to_le_bytes(),
        );
        put_bytes(&mut pe, opt_off.saturating_add(164), &56_u32.to_le_bytes());
    }
    let sh_off = opt_off.saturating_add(opt_sz);
    put_bytes(&mut pe, sh_off, b".rdata");
    put_bytes(&mut pe, sh_off.saturating_add(8), &0x200_u32.to_le_bytes());
    put_bytes(
        &mut pe,
        sh_off.saturating_add(12),
        &0x2000_u32.to_le_bytes(),
    );
    put_bytes(&mut pe, sh_off.saturating_add(16), &0x200_u32.to_le_bytes());
    put_bytes(&mut pe, sh_off.saturating_add(20), &512_u32.to_le_bytes());

    put_bytes(&mut pe, 524, &4_u32.to_le_bytes());
    let cv_len = 24_usize.saturating_add(pdb_path.len()).saturating_add(1);
    put_bytes(&mut pe, 552, &2_u32.to_le_bytes());
    put_bytes(
        &mut pe,
        556,
        &u32::try_from(cv_len).unwrap_or(0).to_le_bytes(),
    );
    put_bytes(&mut pe, 564, &600_u32.to_le_bytes());
    put_bytes(&mut pe, 600, b"RSDS");
    put_bytes(&mut pe, 624, pdb_path);
    put_bytes(&mut pe, 624_usize.saturating_add(pdb_path.len()), &[0]);
    pe
}

/// Verifies MSF v7.00 PDB `CodeView` line extraction, malformed-PDB guards, PE32/PE32+ `RSDS` &
/// ASLR slide helpers, and [`HostDwarfReadPort`] PE-to-PDB resolution.
///
/// # Errors
/// Returns [`OlangError`] if any PDB or PE assertion fails.
#[test]
fn msf7_pdb_codeview_and_pe_rsds_slide_cover_all_branches() -> OlangResult<()> {
    let pdb = build_rich_valid_pdb();
    let entries = parse_pdb_debug_line_entries(&pdb, 0);
    ensure(
        entries.len() == 3
            && entries.first().is_some_and(|e| {
                e.0 == PE64_DEFAULT_IMAGE_BASE.saturating_add(0x1020)
                    && e.1 == PE64_DEFAULT_IMAGE_BASE.saturating_add(0x1030)
                    && e.2.filename == "bt_thrower.ml"
                    && e.2.line == 8
                    && e.2.start_char == 4
                    && e.2.end_char == 52
            })
            && entries
                .get(1)
                .is_some_and(|e| e.2.line == 0 && e.2.end_char == 10)
            && entries
                .get(2)
                .is_some_and(|e| e.2.filename == "main.ml" && e.2.line == 16),
        "valid MSF v7.00 PDB C13 DEBUG_S_LINES decoded with columns and sentinel filtering",
    )?;

    let underflow = parse_pdb_debug_line_entries(&pdb, i64::MIN);
    let via_port_payload = extract_debug_line_sections_from_image_bytes(&pdb, 0x1000)
        .map_or_else(Vec::new, |p| parse_dwarf_debug_line_entries(&p));
    ensure(
        underflow.is_empty() && via_port_payload.len() == 3,
        "PDB underflow guard and DwarfLineSectionPayload MSF7 dispatch covered",
    )?;

    verify_pdb_superblock_and_dir_guards(&pdb)?;
    verify_pdb_stream_and_dbi_guards()?;
    verify_pe_slide_and_header_guards()?;
    verify_pe_rsds_companion_on_disk(&pdb)
}

/// Exercises malformed superblock and stream-directory guards in `pdb_codeview`.
///
/// # Arguments
/// * `valid_pdb` - Baseline valid MSF v7.00 `.pdb` image.
///
/// # Errors
/// Returns [`OlangError`] if any malformed input fails to return empty entries cleanly.
fn verify_pdb_superblock_and_dir_guards(valid_pdb: &[u8]) -> OlangResult<()> {
    ensure(
        parse_pdb_debug_line_entries(b"not a pdb", 0).is_empty()
            && parse_pdb_debug_line_entries(MSF7_PDB_MAGIC.as_slice(), 0).is_empty()
            && extract_debug_line_sections_from_image_bytes(MSF7_PDB_MAGIC.as_slice(), 0).is_none(),
        "short/non-MSF7 inputs rejected",
    )?;

    let map_off = read_le_u32_usize(valid_pdb, 52).saturating_mul(512);
    let dir_off = read_le_u32_usize(valid_pdb, map_off).saturating_mul(512);
    for m in [
        clone_patched(valid_pdb, 32, &300_u32.to_le_bytes()),
        clone_patched(valid_pdb, 32, &768_u32.to_le_bytes()),
        clone_patched(valid_pdb, 44, &2_u32.to_le_bytes()),
        clone_patched(valid_pdb, 40, &9999_u32.to_le_bytes()),
        clone_patched(valid_pdb, 52, &9999_u32.to_le_bytes()),
        clone_patched(valid_pdb, map_off, &9999_u32.to_le_bytes()),
        clone_patched(valid_pdb, dir_off, &9999_u32.to_le_bytes()),
        clone_patched(
            valid_pdb,
            dir_off.saturating_add(8),
            &9_999_999_u32.to_le_bytes(),
        ),
        clone_patched(
            valid_pdb,
            dir_off.saturating_add(36),
            &9999_u32.to_le_bytes(),
        ),
    ] {
        ensure(
            parse_pdb_debug_line_entries(&m, 0).is_empty(),
            "bad superblock or directory",
        )?;
    }
    Ok(())
}

/// Exercises malformed Stream 1, `/names`, and DBI stream guards in `pdb_codeview`.
///
/// # Errors
/// Returns [`OlangError`] if any malformed stream fails to return empty entries cleanly.
fn verify_pdb_stream_and_dbi_guards() -> OlangResult<()> {
    let s1_base = build_pdb_info_stream(4);
    let mut s1_bad_kv = s1_base.clone();
    s1_bad_kv.truncate(s1_bad_kv.len().saturating_sub(4));
    let ns_base = build_names_stream().0;

    let mut bad_sechdr_dbi = clone_patched(&[0_u8; 76], 48, &12_i32.to_le_bytes());
    put_bytes(&mut bad_sechdr_dbi, 74, &99_u16.to_le_bytes());

    let mut unterm_mod_dbi = vec![0_u8; 64];
    put_bytes(&mut unterm_mod_dbi, 24, &68_i32.to_le_bytes());
    put_bytes(&mut unterm_mod_dbi, 48, &12_i32.to_le_bytes());
    unterm_mod_dbi.resize(144, b'a');
    put_bytes(&mut unterm_mod_dbi, 142, &4_u16.to_le_bytes());
    let one_nul_dbi = clone_patched(&unterm_mod_dbi, 128, &[0]);

    for p in [
        build_msf7_pdb(&[]),
        build_msf7_pdb(&[None, Some(vec![0; 10])]),
        build_msf7_pdb(&[
            None,
            Some(clone_patched(&s1_base, 28, &9999_u32.to_le_bytes())),
        ]),
        build_msf7_pdb(&[
            None,
            Some(clone_patched(&s1_base, 50, &9999_u32.to_le_bytes())),
        ]),
        build_msf7_pdb(&[None, Some(s1_bad_kv)]),
        build_msf7_pdb(&[None, Some(clone_patched(&s1_base, 39, b"x"))]),
        build_msf7_pdb(&[
            None,
            Some(clone_patched(
                &s1_base,
                s1_base.len().saturating_sub(8),
                &9999_u32.to_le_bytes(),
            )),
        ]),
        build_msf7_pdb(&[None, Some(build_pdb_info_stream(2)), Some(vec![0; 4])]),
        build_msf7_pdb(&[None, Some(build_pdb_info_stream(2)), Some(vec![0; 16])]),
        build_msf7_pdb(&[
            None,
            Some(build_pdb_info_stream(2)),
            Some(clone_patched(&ns_base, 8, &9999_u32.to_le_bytes())),
        ]),
        build_msf7_pdb(&[None, Some(build_pdb_info_stream(2)), Some(ns_base.clone())]),
        build_msf7_pdb(&[
            None,
            Some(build_pdb_info_stream(2)),
            Some(ns_base.clone()),
            Some(vec![0_u8; 64]),
        ]),
        build_msf7_pdb(&[
            None,
            Some(build_pdb_info_stream(2)),
            Some(ns_base.clone()),
            Some(clone_patched(&[0_u8; 64], 48, &24_i32.to_le_bytes())),
        ]),
        build_msf7_pdb(&[
            None,
            Some(build_pdb_info_stream(2)),
            Some(ns_base.clone()),
            Some(bad_sechdr_dbi),
        ]),
        build_msf7_pdb(&[
            None,
            Some(build_pdb_info_stream(2)),
            Some(ns_base.clone()),
            Some(unterm_mod_dbi),
            Some(vec![0_u8; 40]),
        ]),
        build_msf7_pdb(&[
            None,
            Some(build_pdb_info_stream(2)),
            Some(ns_base),
            Some(one_nul_dbi),
            Some(vec![0_u8; 40]),
        ]),
    ] {
        ensure(
            parse_pdb_debug_line_entries(&p, 0).is_empty(),
            "malformed stream",
        )?;
    }
    Ok(())
}

/// Verifies [`compute_pe_image_slide_and_bounds`], [`windows_pdb_companion_path`], and
/// [`extract_pe_codeview_pdb_target`] across PE32, PE32+, and malformed PE debug directories.
///
/// # Errors
/// Returns [`OlangError`] on any PE header assertion failure.
fn verify_pe_slide_and_header_guards() -> OlangResult<()> {
    let pe64 = build_pe_with_rsds(false, 0x0001_4000_0000, b"/nonexistent/olang.pdb");
    let pe64_aslr_mem = build_pe_with_rsds(false, 0x7FF6_8000_0000, b"olang.pdb");
    let pe32 = build_pe_with_rsds(true, 0x0040_0000, b"rel.pdb");
    ensure(
        compute_pe_image_slide_and_bounds(&pe64, 0).is_none()
            && compute_pe_image_slide_and_bounds(b"short", 0x1000).is_none()
            && compute_pe_image_slide_and_bounds(&[b'M', b'Z', 0], 0x1000).is_none()
            && compute_pe_image_slide_and_bounds(&pe64, 0x0001_4005_0000)
                == Some((0x5_0000, (0x0001_4005_0000, 0x0001_4005_4000)))
            && compute_pe_image_slide_and_bounds(&pe32, 0x0050_0000)
                == Some((0x10_0000, (0x0050_0000, 0x0050_4000)))
            && resolve_pe_loaded_image_slide(&pe64_aslr_mem, Some(&pe64), 0x7FF6_8000_0000)
                == Some((0x7FF5_4000_0000, (0x7FF6_8000_0000, 0x7FF6_8000_4000)))
            && resolve_pe_loaded_image_slide(&pe64, Some(b"bad_disk"), 0x0001_4005_0000)
                == Some((0x5_0000, (0x0001_4005_0000, 0x0001_4005_4000)))
            && resolve_pe_loaded_image_slide(&pe64, None, 0x0001_4005_0000)
                == Some((0x5_0000, (0x0001_4005_0000, 0x0001_4005_4000)))
            && resolve_pe_loaded_image_slide(b"bad_mem", None, 0x1000).is_none(),
        "compute_pe_image_slide_and_bounds and resolve_pe_loaded_image_slide ASLR branches",
    )?;
    let tmp_pe_path =
        std::env::temp_dir().join(format!("olang_pe_disk_hdr_{}.exe", std::process::id()));
    let missing_pe_path =
        std::env::temp_dir().join(format!("olang_pe_missing_hdr_{}.exe", std::process::id()));
    let _ = std::fs::remove_file(&missing_pe_path);
    std::fs::write(&tmp_pe_path, &pe64).map_err(|e| OlangError::io(&tmp_pe_path, e))?;
    let from_disk_ok = resolve_pe_loaded_image_slide_from_path(
        &pe64_aslr_mem,
        Some(&tmp_pe_path),
        0x7FF6_8000_0000,
    );
    let from_missing_fb =
        resolve_pe_loaded_image_slide_from_path(&pe64, Some(&missing_pe_path), 0x0001_4005_0000);
    let from_none_fb = resolve_pe_loaded_image_slide_from_path(&pe64, None, 0x0001_4005_0000);
    let _ = std::fs::remove_file(&tmp_pe_path);
    ensure(
        from_disk_ok == Some((0x7FF5_4000_0000, (0x7FF6_8000_0000, 0x7FF6_8000_4000)))
            && from_missing_fb == Some((0x5_0000, (0x0001_4005_0000, 0x0001_4005_4000)))
            && from_none_fb == Some((0x5_0000, (0x0001_4005_0000, 0x0001_4005_4000))),
        "resolve_pe_loaded_image_slide_from_path disk read and in-memory fallback branches",
    )?;

    let trunc_opt = pe64.get(..100).unwrap_or_default().to_vec();
    let zero_img_sz = clone_patched(&pe64, 144, &0_u32.to_le_bytes());
    ensure(
        compute_pe_image_slide_and_bounds(&zero_img_sz, 0x1000).is_none(),
        "zero SizeOfImage rejected by compute_pe_image_slide_and_bounds",
    )?;
    for invalid in [
        clone_patched(&pe64, 64, b"X"),
        trunc_opt,
        clone_patched(&pe64, 88, &0x9999_u16.to_le_bytes()),
    ] {
        ensure(
            compute_pe_image_slide_and_bounds(&invalid, 0x1000).is_none()
                && extract_pe_codeview_pdb_target(&invalid).is_none(),
            "invalid PE headers rejected",
        )?;
    }

    ensure(
        extract_pe_codeview_pdb_target(b"no").is_none()
            && extract_pe_codeview_pdb_target(b"MZshort").is_none()
            && extract_pe_codeview_pdb_target(&pe32)
                .is_some_and(|(b, p)| b == 0x0040_0000 && p == Path::new("rel.pdb"))
            && windows_pdb_companion_path(Path::new("")).is_none()
            && windows_pdb_companion_path(Path::new("/tmp/a.exe"))
                == Some(std::path::PathBuf::from("/tmp/a.pdb")),
        "extract_pe_codeview_pdb_target & windows_pdb_companion_path",
    )?;

    for bad in [
        clone_patched(&pe64, 84, &32_u16.to_le_bytes()),
        clone_patched(&pe64, 196, &2_u32.to_le_bytes()),
        clone_patched(&pe64, 248, &0_u32.to_le_bytes()),
        clone_patched(&pe64, 252, &12_u32.to_le_bytes()),
        clone_patched(&pe64, 248, &0x0500_u32.to_le_bytes()),
        clone_patched(&pe64, 248, &0x9000_u32.to_le_bytes()),
        clone_patched(&pe64, 70, &99_u16.to_le_bytes()),
        clone_patched(&pe64, 252, &9999_u32.to_le_bytes()),
        clone_patched(&pe64, 600, b"NB10"),
        clone_patched(&pe64, 556, &10_u32.to_le_bytes()),
        clone_patched(&pe64, 564, &9999_u32.to_le_bytes()),
        build_pe_with_rsds(false, 0x0001_4000_0000, b""),
        build_pe_with_rsds(false, 0x0001_4000_0000, &[0xFF, 0xFE]),
    ] {
        ensure(
            extract_pe_codeview_pdb_target(&bad).is_none(),
            "malformed PE debug directory rejected",
        )?;
    }
    Ok(())
}

/// Verifies on-disk `"RSDS"` and sibling `.pdb` resolution via [`HostDwarfReadPort`] and
/// [`resolve_pe_companion_pdb_payload`].
///
/// # Arguments
/// * `valid_pdb` - Valid MSF v7.00 `.pdb` bytes written to scratch disk.
///
/// # Errors
/// Returns [`OlangError`] on any companion resolution failure.
fn verify_pe_rsds_companion_on_disk(valid_pdb: &[u8]) -> OlangResult<()> {
    let pe64 = build_pe_with_rsds(false, 0x0001_4000_0000, b"/nonexistent/olang.pdb");
    let empty_rsds = build_pe_with_rsds(false, 0x0001_4000_0000, b"");
    let dir = std::env::temp_dir().join(format!("olang_pdb_cov_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| OlangError::RuntimeFault {
        subsystem: "pdb-test",
        reason: e.to_string(),
    })?;
    let rsds_pdb_file = dir.join("linked_rsds.pdb");
    let exe_a = dir.join("plugin_a.dll");
    let exe_b = dir.join("moved_app.exe");
    let companion_pdb = dir.join("moved_app.pdb");
    let exe_no_pdb = dir.join("no_pdb.exe");
    let corrupt_rsds_pdb = dir.join("corrupt_rsds.pdb");
    let pe_corrupt_rsds = build_pe_with_rsds(
        false,
        0x0001_4000_0000,
        corrupt_rsds_pdb.to_string_lossy().as_bytes(),
    );
    let exe_c = dir.join("bad_rsds.exe");
    let pe_rsds_hit = build_pe_with_rsds(
        false,
        0x0001_8000_0000,
        rsds_pdb_file.to_string_lossy().as_bytes(),
    );
    let pe_rel_rsds = build_pe_with_rsds(false, 0x0001_4000_0000, b"linked_rsds.pdb");
    let pe_rel_miss = build_pe_with_rsds(false, 0x0001_4000_0000, b"missing_rel_only.pdb");
    let exe_rel = dir.join("rel_pdbaltpath.exe");
    for (p, data) in [
        (&rsds_pdb_file, valid_pdb),
        (&exe_a, pe_rsds_hit.as_slice()),
        (&exe_b, pe64.as_slice()),
        (&companion_pdb, valid_pdb),
        (&exe_no_pdb, empty_rsds.as_slice()),
        (&corrupt_rsds_pdb, b"not_msf7".as_slice()),
        (&exe_c, pe_corrupt_rsds.as_slice()),
        (&exe_rel, pe_rel_rsds.as_slice()),
    ] {
        std::fs::write(p, data).map_err(|e| OlangError::RuntimeFault {
            subsystem: "pdb-test",
            reason: e.to_string(),
        })?;
    }

    let host_port = HostDwarfReadPort::new();
    host_port.register_image_path(exe_a, 0x2000);
    host_port.register_image_path(exe_b, 0x3000);
    host_port.register_image_path(exe_c, 0);
    host_port.register_image_path(exe_no_pdb, 0);
    host_port.register_image_path(exe_rel, 0x7FF5_4000_0000);
    let loaded = host_port.read_debug_line_sections();
    let empty_path_res = resolve_pe_companion_pdb_payload(Path::new(""), &empty_rsds, 0);
    let bare_rel_res =
        resolve_pe_companion_pdb_payload(Path::new("nonexistent_bare.exe"), &pe_rel_miss, 0);
    let aslr_entries = loaded
        .iter()
        .find(|p| p.vm_slide == 0x7FF5_4000_0000)
        .map_or_else(Vec::new, parse_dwarf_debug_line_entries);
    let _ = std::fs::remove_dir_all(&dir);
    ensure(
        loaded.iter().any(|p| p.vm_slide == 0x4000_2000)
            && loaded.iter().any(|p| p.vm_slide == 0x3000)
            && aslr_entries.first().is_some_and(|e| {
                e.0 == 0x7FF6_8000_1020 && e.2.filename == "bt_thrower.ml" && e.2.line == 8
            })
            && empty_path_res.is_none()
            && bare_rel_res.is_none(),
        "HostDwarfReadPort RSDS + relative %_PDB% + high-entropy ASLR slide resolution",
    )
}

/// Verifies `s390x` big-endian ELF64 `.debug_line` extraction, big-endian DWARF v4 & v5 `.debug_line`
/// decoding, big-endian `OLANGBTS` v1 registration, and big-endian `.eh_frame_hdr` + CIE/FDE unwinding.
///
/// # Errors
/// Returns [`OlangError`] if any big-endian assertion fails.
#[test]
fn s390x_big_endian_elf_dwarf_bts_and_eh_frame_cover_all_branches() -> OlangResult<()> {
    let pool = b"s390x_bt.mlS390x__entry";
    let mut bts_be = Vec::new();
    bts_be.extend_from_slice(&BACKTRACE_SITES_MAGIC.to_be_bytes());
    let info = u64::from(BACKTRACE_SITES_VERSION) | (1_u64 << 32);
    bts_be.extend_from_slice(&info.to_be_bytes());
    bts_be.extend_from_slice(&0x0770_1000_u64.to_be_bytes());
    for &w in &[32_u32, 1, 0, 11, 11, 12, 42, 4, 20] {
        bts_be.extend_from_slice(&w.to_be_bytes());
    }
    bts_be.extend_from_slice(&u32::try_from(pool.len()).unwrap_or(0).to_be_bytes());
    bts_be.extend_from_slice(pool);
    while !bts_be.len().is_multiple_of(8) {
        bts_be.push(0);
    }
    let cnt = register_backtrace_sites_bytes_with_slide(&bts_be, 0);
    // SAFETY: `bts_be` is a valid self-delimited big-endian `OLANGBTS` v1 buffer.
    unsafe {
        olang_rt_register_backtrace_sites_with_slide(bts_be.as_ptr(), 0x100);
    }
    ensure(
        cnt == 1
            && resolve_backtrace_debug_entry(0x0770_1010, 0)
                .is_some_and(|e| e.filename == "s390x_bt.ml" && e.line == 42)
            && resolve_backtrace_debug_entry(0x0770_1110, 0)
                .is_some_and(|e| e.defname == "S390x.entry" && e.line == 42),
        "big-endian OLANGBTS v1 table measured and registered",
    )?;

    verify_big_endian_elf64_and_dwarf_v4_v5()?;
    verify_big_endian_eh_pointers()?;
    verify_big_endian_eh_frame_unwind()
}

/// Builds and verifies a big-endian (`EI_DATA == 2`) ELF64 containing big-endian DWARF v4 and v5 `.debug_line` units.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_big_endian_elf64_and_dwarf_v4_v5() -> OlangResult<()> {
    let mut v4_hdr = vec![1_u8, 1, 1, (-5_i8).cast_unsigned(), 14, 13];
    v4_hdr.extend_from_slice(&[0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1]);
    v4_hdr.extend_from_slice(b"\0be_v4.ml\0\x00\x00\x00\0");
    let mut v4_prog = vec![0_u8, 5, 2];
    v4_prog.extend_from_slice(&0x0050_0000_u32.to_be_bytes());
    v4_prog.extend_from_slice(&[3, 9, 1, 9]);
    v4_prog.extend_from_slice(&16_u16.to_be_bytes());
    v4_prog.extend_from_slice(&[0, 1, 1]);
    let mut u4 = Vec::new();
    u4.extend_from_slice(&4_u16.to_be_bytes());
    u4.extend_from_slice(&u32::try_from(v4_hdr.len()).unwrap_or(0).to_be_bytes());
    u4.extend_from_slice(&v4_hdr);
    u4.extend_from_slice(&v4_prog);

    let line_str = b"src\0be_v5.ml\0";
    let mut v5_hdr = vec![1_u8, 1, 1, (-5_i8).cast_unsigned(), 14, 13];
    v5_hdr.extend_from_slice(&[0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1]);
    v5_hdr.extend_from_slice(&[1, 1, 0x1f, 1]);
    v5_hdr.extend_from_slice(&0_u32.to_be_bytes());
    v5_hdr.extend_from_slice(&[2, 1, 0x1f, 2, 0x05, 1]);
    v5_hdr.extend_from_slice(&4_u32.to_be_bytes());
    v5_hdr.extend_from_slice(&0_u16.to_be_bytes());
    let mut v5_prog = vec![0_u8, 9, 2];
    v5_prog.extend_from_slice(&0x0060_0000_u64.to_be_bytes());
    v5_prog.extend_from_slice(&[3, 19, 1, 2, 8, 0, 1, 1]);
    let mut u5 = Vec::new();
    u5.extend_from_slice(&5_u16.to_be_bytes());
    u5.extend_from_slice(&[8_u8, 0]);
    u5.extend_from_slice(&u32::try_from(v5_hdr.len()).unwrap_or(0).to_be_bytes());
    u5.extend_from_slice(&v5_hdr);
    u5.extend_from_slice(&v5_prog);

    let mut line_bytes = Vec::new();
    for u in [u4, u5] {
        line_bytes.extend_from_slice(&u32::try_from(u.len()).unwrap_or(0).to_be_bytes());
        line_bytes.extend_from_slice(&u);
    }

    let shstr = b"\0.shstrtab\0.debug_line\0.debug_line_str\0";
    let mut elf = vec![0_u8; 64];
    put_bytes(&mut elf, 0, b"\x7FELF\x02\x02");
    let shstr_off = elf.len();
    elf.extend_from_slice(shstr);
    let line_sec_off = elf.len();
    elf.extend_from_slice(&line_bytes);
    let str_sec_off = elf.len();
    elf.extend_from_slice(line_str);
    let shoff = elf.len();
    for &(nm_off, f_off, f_sz) in &[
        (1_u32, shstr_off, shstr.len()),
        (11_u32, line_sec_off, line_bytes.len()),
        (23_u32, str_sec_off, line_str.len()),
    ] {
        let mut sh = vec![0_u8; 64];
        put_bytes(&mut sh, 0, &nm_off.to_be_bytes());
        put_bytes(
            &mut sh,
            24,
            &u64::try_from(f_off).unwrap_or(0).to_be_bytes(),
        );
        put_bytes(&mut sh, 32, &u64::try_from(f_sz).unwrap_or(0).to_be_bytes());
        elf.extend_from_slice(&sh);
    }
    put_bytes(
        &mut elf,
        40,
        &u64::try_from(shoff).unwrap_or(0).to_be_bytes(),
    );
    put_bytes(&mut elf, 58, &64_u16.to_be_bytes());
    put_bytes(&mut elf, 60, &3_u16.to_be_bytes());
    put_bytes(&mut elf, 62, &0_u16.to_be_bytes());

    let extracted = extract_debug_line_sections_from_image_bytes(&elf, 0).ok_or_else(|| {
        OlangError::RuntimeFault {
            subsystem: "s390x-elf",
            reason: String::from("big-endian ELF64 extraction returned None"),
        }
    })?;
    let rows = parse_dwarf_debug_line_entries(&extracted);
    let mut bad_ei_data_elf = vec![0_u8; 64];
    put_bytes(&mut bad_ei_data_elf, 0, b"\x7FELF\x02\x00");
    let bad_ver_rows = parse_dwarf_debug_line_entries(&DwarfLineSectionPayload {
        debug_line: vec![2, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 9, 0, 0],
        debug_line_str: Vec::new(),
        vm_slide: 0,
    });
    ensure(
        rows.len() == 2
            && rows
                .first()
                .is_some_and(|r| r.0 == 0x0050_0000 && r.1 == 0x0050_0010 && r.2.line == 10)
            && rows.get(1).is_some_and(|r| {
                r.0 == 0x0060_0000 && r.2.filename == "src/be_v5.ml" && r.2.line == 20
            })
            && bad_ver_rows.is_empty()
            && extract_debug_line_sections_from_image_bytes(&bad_ei_data_elf, 0).is_none(),
        "big-endian ELF64 and DWARF v4/v5 .debug_line decoded cleanly",
    )
}

/// Verifies big-endian [`EhEndian::Big`] pointer decoding across all supported DWARF `eh_pe` encodings.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_big_endian_eh_pointers() -> OlangResult<()> {
    let mut c = 0_usize;
    ensure(
        EhEndian::from_record_len_bytes(24_u32.to_be_bytes()) == EhEndian::Big
            && EhEndian::from_record_len_bytes(24_u32.to_le_bytes()) == EhEndian::Little
            && decode_eh_pointer_endian(
                0x10,
                EhEndian::Big,
                &(-8_i64).to_be_bytes(),
                &mut { 0 },
                0x2000,
                0,
            ) == Some(0x1FF8)
            && decode_eh_pointer_endian(
                0x04,
                EhEndian::Big,
                &0x1234_u64.to_be_bytes(),
                &mut c,
                0,
                0,
            ) == Some(0x1234)
            && decode_eh_pointer_endian(
                0x02,
                EhEndian::Big,
                &0x42_u16.to_be_bytes(),
                &mut { 0 },
                0,
                0,
            ) == Some(0x42)
            && decode_eh_pointer_endian(
                0x03,
                EhEndian::Big,
                &0x99_u32.to_be_bytes(),
                &mut { 0 },
                0,
                0,
            ) == Some(0x99)
            && decode_eh_pointer_endian(
                0x1a,
                EhEndian::Big,
                &(-4_i16).to_be_bytes(),
                &mut { 0 },
                0x100,
                0,
            ) == Some(0xFC)
            && decode_eh_pointer_endian(
                0x1b,
                EhEndian::Big,
                &(-16_i32).to_be_bytes(),
                &mut { 0 },
                0x100,
                0,
            ) == Some(0xF0)
            && decode_eh_pointer_endian(
                0x1c,
                EhEndian::Big,
                &16_i64.to_be_bytes(),
                &mut { 0 },
                0x100,
                0,
            ) == Some(0x110),
        "EhEndian::Big decode_eh_pointer_endian formats",
    )
}

/// Verifies big-endian `.eh_frame_hdr` binary search and `s390x` CIE/FDE virtual unwinding.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_big_endian_eh_frame_unwind() -> OlangResult<()> {
    let mut eh_sec = Vec::new();
    let cie_body: &[u8] = &[
        1, b'z', b'P', b'R', 0, 1, 0x78, 14, 6, 0x03, 0, 0, 0, 0x55, 0x1b, 0x0c, 15, 160, 1,
    ];
    let cie_rec_len = u32::try_from(cie_body.len().saturating_add(4)).unwrap_or(0);
    eh_sec.extend_from_slice(&cie_rec_len.to_be_bytes());
    eh_sec.extend_from_slice(&0_u32.to_be_bytes());
    eh_sec.extend_from_slice(cie_body);
    while eh_sec.len() < 0x20 {
        eh_sec.push(0);
    }
    let fde_vaddr = 0x4020_usize;
    let mut fde_body = Vec::new();
    fde_body.extend_from_slice(&0x0FD8_i32.to_be_bytes());
    fde_body.extend_from_slice(&0x100_u32.to_be_bytes());
    fde_body.push(0);
    fde_body.push(0x03);
    fde_body.extend_from_slice(&4_u16.to_be_bytes());
    fde_body.push(0x04);
    fde_body.extend_from_slice(&4_u32.to_be_bytes());
    fde_body.extend_from_slice(&[0x8e, 2]);
    let fde_rec_len = u32::try_from(fde_body.len().saturating_add(4)).unwrap_or(0);
    eh_sec.extend_from_slice(&fde_rec_len.to_be_bytes());
    eh_sec.extend_from_slice(&0x24_u32.to_be_bytes());
    eh_sec.extend_from_slice(&fde_body);

    let mut hdr = vec![1_u8, 0x1b, 0x03, 0x3b];
    hdr.extend_from_slice(&0x0FFC_i32.to_be_bytes());
    hdr.extend_from_slice(&1_u32.to_be_bytes());
    hdr.extend_from_slice(&0x2000_i32.to_be_bytes());
    hdr.extend_from_slice(&0x1020_i32.to_be_bytes());

    let module = EhFrameModule {
        hdr_base_addr: 0x3000,
        hdr_bytes: &hdr,
        load_segments: vec![EhModuleSegment {
            base_addr: 0x4000,
            bytes: &eh_sec,
        }],
    };
    let found_fde = lookup_fde_vaddr_in_hdr(&module, 0x5020);
    let mut regs = DwarfUnwindRegs::from_live_seed(StackMapArch::S390x, 0x5020, 0x8000, 0x8000, 0);
    let mut csrs = [None; DWARF_REG_FILE_LEN];
    let unwound = unwind_one_fde_at_vaddr(
        &module,
        fde_vaddr,
        0x5020,
        &mut regs,
        &mut csrs,
        (0x7000, 0x9000),
        &|addr| (addr == 0x8090).then_some(0x6040),
    );
    ensure(
        found_fde == Some(fde_vaddr)
            && unwound.is_some_and(|f| f.return_pc == 0x6040 && f.call_sp == 0x80A0),
        "big-endian .eh_frame_hdr and s390x FDE virtual unwind succeeded",
    )
}
