// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! PE32+, Mach-O 64, and ELF ASLR slide and `.llvm_stackmaps` / unwind section locators.

use olang_error::{OlangError, OlangResult};

/// Constructs an [`OlangError::PeImageParse`] diagnostic at byte `offset`.
///
/// # Arguments
/// * `offset` - Zero-based byte offset within the PE/COFF image where validation failed.
/// * `reason` - Explanation of the malformed header, magic, or section range.
///
/// # Returns
/// [`OlangError::PeImageParse`] error value.
fn pe_parse_err(offset: usize, reason: String) -> OlangError {
    OlangError::PeImageParse {
        artifact: String::from("pe-image"),
        offset,
        reason,
    }
}

/// Validated `PE32+` NT and COFF file header coordinates extracted from an in-memory PE image.
struct Pe32PlusHeaders<'a> {
    /// Number of `IMAGE_SECTION_HEADER` entries (`FileHeader.NumberOfSections`).
    num_sections: usize,
    /// Byte offset of the COFF symbol table (`0` if stripped).
    symtab_offset: usize,
    /// Number of 18-byte COFF symbol records (`FileHeader.NumberOfSymbols`).
    num_symbols: usize,
    /// Byte offset of `IMAGE_OPTIONAL_HEADER64` within the image.
    opt_offset: usize,
    /// Borrowed `IMAGE_OPTIONAL_HEADER64` slice (`len == SizeOfOptionalHeader`).
    opt_bytes: &'a [u8],
    /// Byte offset of the first 40-byte `IMAGE_SECTION_HEADER`.
    section_table_offset: usize,
}

/// Validates `IMAGE_DOS_HEADER` (`MZ` magic) and returns `e_lfanew` as a non-negative byte offset.
///
/// # Arguments
/// * `image_bytes` - Raw PE32+ image byte slice.
///
/// # Returns
/// Validated `PE\0\0` header offset (`e_lfanew`).
///
/// # Errors
/// Returns [`OlangError::PeImageParse`] if `image_bytes.len() < 64`, `e_magic != 0x5A4D`, or `e_lfanew < 0`.
fn parse_dos_lfanew(image_bytes: &[u8]) -> OlangResult<usize> {
    let Some(dos_hdr) = image_bytes.first_chunk::<64>() else {
        return Err(pe_parse_err(
            0,
            format!(
                "PE DOS header shorter than 64 bytes (len={})",
                image_bytes.len()
            ),
        ));
    };
    let &[m0, m1, .., l0, l1, l2, l3] = dos_hdr;
    let dos_magic = u16::from_le_bytes([m0, m1]);
    if dos_magic != 0x5A4D {
        return Err(pe_parse_err(
            0,
            format!("invalid DOS MZ magic 0x{dos_magic:04x}"),
        ));
    }
    let raw_lfanew = i32::from_le_bytes([l0, l1, l2, l3]);
    usize::try_from(raw_lfanew)
        .map_err(|_| pe_parse_err(0x3C, format!("negative e_lfanew {raw_lfanew}")))
}

/// Parses and validates `IMAGE_DOS_HEADER`, `PE\0\0` signature, COFF `FileHeader`, and `PE32+` `OptionalHeader`.
///
/// # Arguments
/// * `image_bytes` - Raw PE32+ image prefix or full mapped image slice.
///
/// # Returns
/// Validated [`Pe32PlusHeaders`].
///
/// # Errors
/// Returns [`OlangError::PeImageParse`] if DOS/PE/PE32+ magic words or header bounds are malformed.
fn parse_pe32_plus_headers(image_bytes: &[u8]) -> OlangResult<Pe32PlusHeaders<'_>> {
    let pe_offset = parse_dos_lfanew(image_bytes)?;
    let Some(nt_fixed) = image_bytes
        .get(pe_offset..)
        .and_then(<[u8]>::first_chunk::<24>)
    else {
        return Err(pe_parse_err(
            pe_offset,
            format!(
                "truncated PE NT/COFF header at offset {pe_offset} (len={})",
                image_bytes.len()
            ),
        ));
    };
    let &[
        p0,
        p1,
        p2,
        p3,
        _,
        _,
        ns0,
        ns1,
        _,
        _,
        _,
        _,
        st0,
        st1,
        st2,
        st3,
        nc0,
        nc1,
        nc2,
        nc3,
        oh0,
        oh1,
        _,
        _,
    ] = nt_fixed;
    if [p0, p1, p2, p3] != *b"PE\0\0" {
        return Err(pe_parse_err(
            pe_offset,
            format!(
                "invalid PE signature 0x{:08x}",
                u32::from_le_bytes([p0, p1, p2, p3])
            ),
        ));
    }
    let opt_offset = pe_offset.saturating_add(24);
    let opt_size = usize::from(u16::from_le_bytes([oh0, oh1]));
    let section_table_offset = opt_offset.saturating_add(opt_size);
    let Some(opt_bytes) = image_bytes.get(opt_offset..section_table_offset) else {
        return Err(pe_parse_err(
            opt_offset,
            format!(
                "PE OptionalHeader end {section_table_offset} exceeds image len {}",
                image_bytes.len()
            ),
        ));
    };
    let Some(&[om0, om1]) = opt_bytes.first_chunk::<2>() else {
        return Err(pe_parse_err(
            opt_offset,
            format!("PE OptionalHeader too small ({opt_size} bytes)"),
        ));
    };
    let opt_magic = u16::from_le_bytes([om0, om1]);
    if opt_magic != 0x020B {
        return Err(pe_parse_err(
            opt_offset,
            format!("unsupported PE OptionalHeader magic 0x{opt_magic:04x} (expected 0x020b)"),
        ));
    }
    Ok(Pe32PlusHeaders {
        num_sections: usize::from(u16::from_le_bytes([ns0, ns1])),
        symtab_offset: usize::try_from(u32::from_le_bytes([st0, st1, st2, st3])).unwrap_or(0),
        num_symbols: usize::try_from(u32::from_le_bytes([nc0, nc1, nc2, nc3])).unwrap_or(0),
        opt_offset,
        opt_bytes,
        section_table_offset,
    })
}

/// Reads `OptionalHeader.SizeOfImage` (`+56`) from a `PE32+` header page (`__ImageBase`).
///
/// # Arguments
/// * `header_bytes` - First `4096` (or more) bytes mapped at `__ImageBase`.
///
/// # Returns
/// Total mapped byte span (`SizeOfImage`) of the `PE32+` module.
///
/// # Errors
/// Returns [`OlangError::PeImageParse`] if `header_bytes` is not a valid `PE32+` header with `SizeOfImage`.
pub fn pe_mapped_size_of_image(header_bytes: &[u8]) -> OlangResult<usize> {
    let hdr = parse_pe32_plus_headers(header_bytes)?;
    let Some(&[s0, s1, s2, s3]) = hdr.opt_bytes.get(56..).and_then(<[u8]>::first_chunk::<4>) else {
        return Err(pe_parse_err(
            hdr.opt_offset,
            format!(
                "PE32+ OptionalHeader ({} bytes) lacks SizeOfImage at +56",
                hdr.opt_bytes.len()
            ),
        ));
    };
    Ok(usize::try_from(u32::from_le_bytes([s0, s1, s2, s3])).unwrap_or(0))
}

/// Resolves a COFF `/<decimal_offset>` long section name against the image's COFF string table.
///
/// # Arguments
/// * `image_bytes` - Complete PE/COFF image byte slice.
/// * `hdr` - Parsed [`Pe32PlusHeaders`].
/// * `sec_off` - Byte offset of the `IMAGE_SECTION_HEADER` being inspected.
/// * `decimal_digits` - ASCII digits following `'/'` in `IMAGE_SECTION_HEADER.Name`.
///
/// # Returns
/// NUL-trimmed section name byte slice from the COFF string table.
///
/// # Errors
/// Returns [`OlangError::PeImageParse`] if the decimal offset or COFF string table is malformed or truncated.
fn resolve_coff_long_section_name<'a>(
    image_bytes: &'a [u8],
    hdr: &Pe32PlusHeaders<'_>,
    sec_off: usize,
    decimal_digits: &[u8],
) -> OlangResult<&'a [u8]> {
    if decimal_digits.is_empty() {
        return Err(pe_parse_err(
            sec_off,
            String::from("empty COFF string-table offset after '/'"),
        ));
    }
    let mut str_ofs: usize = 0;
    for &digit in decimal_digits {
        if !digit.is_ascii_digit() {
            return Err(pe_parse_err(
                sec_off,
                String::from("non-decimal COFF string-table section name"),
            ));
        }
        str_ofs = str_ofs
            .saturating_mul(10)
            .saturating_add(usize::from(digit.saturating_sub(b'0')));
    }
    let strtab_base = hdr
        .symtab_offset
        .saturating_add(hdr.num_symbols.saturating_mul(18));
    let Some(&[sz0, sz1, sz2, sz3]) = image_bytes
        .get(strtab_base..)
        .and_then(<[u8]>::first_chunk::<4>)
    else {
        return Err(pe_parse_err(
            strtab_base,
            String::from("truncated COFF string-table 4-byte size header"),
        ));
    };
    let strtab_size = usize::try_from(u32::from_le_bytes([sz0, sz1, sz2, sz3])).unwrap_or(0);
    let strtab_end = strtab_base.saturating_add(strtab_size);
    let Some(strtab_slice) = image_bytes.get(strtab_base..strtab_end) else {
        return Err(pe_parse_err(
            strtab_base,
            format!(
                "COFF string table end {strtab_end} exceeds image len {}",
                image_bytes.len()
            ),
        ));
    };
    if str_ofs < 4 || str_ofs >= strtab_size {
        return Err(pe_parse_err(
            strtab_base,
            format!("COFF string-table offset {str_ofs} out of range 4..{strtab_size}"),
        ));
    }
    let tail = strtab_slice.get(str_ofs..).unwrap_or(&[]);
    let Some(nul_pos) = tail.iter().position(|&b| b == 0) else {
        return Err(pe_parse_err(
            strtab_base.saturating_add(str_ofs),
            String::from("unterminated COFF string-table section name"),
        ));
    };
    Ok(tail.get(..nul_pos).unwrap_or(&[]))
}

/// Locates the `.llvm_stackmaps` (or 8-byte truncated `.llvm_st`) section inside a `PE32+` image.
///
/// Validates `IMAGE_DOS_HEADER` (`MZ`), `e_lfanew`, `PE\0\0`, COFF `FileHeader` (including COFF
/// string-table `/<decimal_offset>` long section names when `PointerToSymbolTable != 0`),
/// `PE32+` `OptionalHeader`, and `IMAGE_SECTION_HEADER` virtual bounds.
///
/// # Arguments
/// * `image_bytes` - Mapped `PE32+` executable/DLL byte slice starting at `__ImageBase`.
///
/// # Returns
/// `Ok(Some((virtual_address, virtual_size)))` when `.llvm_stackmaps` / `.llvm_st` is present,
/// or `Ok(None)` when no `StackMap` section exists in the image.
///
/// # Errors
/// Returns [`OlangError::PeImageParse`] if DOS/PE/COFF headers, string-table references, or section bounds are invalid.
pub fn find_pe_stackmap_section(image_bytes: &[u8]) -> OlangResult<Option<(usize, usize)>> {
    let hdr = parse_pe32_plus_headers(image_bytes)?;
    let sec_table_end = hdr
        .section_table_offset
        .saturating_add(hdr.num_sections.saturating_mul(40));
    let Some(sec_table) = image_bytes.get(hdr.section_table_offset..sec_table_end) else {
        return Err(pe_parse_err(
            hdr.section_table_offset,
            format!(
                "truncated IMAGE_SECTION_HEADER table at {sec_table_end} (len={})",
                image_bytes.len()
            ),
        ));
    };
    for (idx, sec_hdr) in sec_table.as_chunks::<40>().0.iter().enumerate() {
        let sec_off = hdr
            .section_table_offset
            .saturating_add(idx.saturating_mul(40));
        let &[
            n0,
            n1,
            n2,
            n3,
            n4,
            n5,
            n6,
            n7,
            vs0,
            vs1,
            vs2,
            vs3,
            va0,
            va1,
            va2,
            va3,
            ..,
        ] = sec_hdr;
        let name_arr = [n0, n1, n2, n3, n4, n5, n6, n7];
        let trimmed_len = name_arr.iter().position(|&b| b == 0).unwrap_or(8);
        let raw_name = name_arr.get(..trimmed_len).unwrap_or(&[]);
        let is_stackmap = if raw_name == b".llvm_st" {
            true
        } else if hdr.symtab_offset != 0 && raw_name.first() == Some(&b'/') {
            let resolved = resolve_coff_long_section_name(
                image_bytes,
                &hdr,
                sec_off,
                raw_name.get(1..).unwrap_or(&[]),
            )?;
            resolved == b".llvm_stackmaps" || resolved == b".llvm_st"
        } else {
            false
        };
        if is_stackmap {
            let virtual_size =
                usize::try_from(u32::from_le_bytes([vs0, vs1, vs2, vs3])).unwrap_or(0);
            let virtual_address =
                usize::try_from(u32::from_le_bytes([va0, va1, va2, va3])).unwrap_or(0);
            let end_va = virtual_address.saturating_add(virtual_size);
            if end_va > image_bytes.len() {
                return Err(pe_parse_err(
                    sec_off,
                    format!(
                        "PE stackmap section [0x{virtual_address:x}..0x{end_va:x}) exceeds image len {}",
                        image_bytes.len()
                    ),
                ));
            }
            return Ok(Some((virtual_address, virtual_size)));
        }
    }
    Ok(None)
}

/// Runtime virtual-address interval and ASLR slide of a loaded executable or shared-object image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadedImageSlide {
    /// Inclusive runtime virtual start address of the image's executable/header mapping.
    pub runtime_start: usize,
    /// Exclusive runtime virtual end address of the image's executable/header mapping.
    pub runtime_end: usize,
    /// Signed ASLR virtual-memory slide applied by the OS dynamic loader (`runtime_vma - static_vma`).
    pub vm_slide: i64,
}

/// Resolves the ASLR `vm_slide` for `section_addr` across a table of [`LoadedImageSlide`] descriptors.
///
/// # Arguments
/// * `section_addr` - Runtime address of a `.llvm_stackmaps` section or symbol (`0` selects main image `0`).
/// * `images` - Slice of loaded module intervals (index `0` is the main executable image).
///
/// # Returns
/// Matching image's `vm_slide`, falling back to `images[0]` when `section_addr == 0`, or `0` when unmatched.
#[must_use]
pub fn resolve_slide_for_section_in_images(
    section_addr: usize,
    images: &[LoadedImageSlide],
) -> i64 {
    if section_addr == 0 {
        return images.first().map_or(0, |img| img.vm_slide);
    }
    images
        .iter()
        .find(|img| section_addr >= img.runtime_start && section_addr < img.runtime_end)
        .map_or(0, |img| img.vm_slide)
}

/// Determines whether `candidate_slide` must be added to `raw_fn_addr` from `.llvm_stackmaps`.
///
/// On PIE targets where the dynamic loader has already relocated 64-bit pointers inside `.llvm_stackmaps`,
/// `raw_fn_addr` already lies inside `text_bounds` and must NOT be double-slid (`returns 0`); when
/// `.llvm_stackmaps` carries unslid static link VMAs, `raw_fn_addr + candidate_slide` lands inside
/// `text_bounds` and `candidate_slide` is returned.
///
/// # Arguments
/// * `raw_fn_addr` - Raw `StkSizeRecord.function_addr` read from `.llvm_stackmaps`.
/// * `candidate_slide` - OS-reported ASLR VM slide for the containing image.
/// * `text_bounds` - Optional `(runtime_text_start, runtime_text_end)` of the containing image.
///
/// # Returns
/// Effective `vm_slide` to apply (`0` or `candidate_slide`).
#[must_use]
pub fn detect_needed_stackmap_slide(
    raw_fn_addr: u64,
    candidate_slide: i64,
    text_bounds: Option<(u64, u64)>,
) -> i64 {
    if candidate_slide == 0 || raw_fn_addr == 0 {
        return 0;
    }
    let Some((lo, hi)) = text_bounds else {
        return candidate_slide;
    };
    if raw_fn_addr >= lo && raw_fn_addr < hi {
        return 0;
    }
    if raw_fn_addr
        .checked_add_signed(candidate_slide)
        .is_some_and(|slid| slid >= lo && slid < hi)
    {
        candidate_slide
    } else {
        0
    }
}

/// Parses the slid `[text_start, text_end)` virtual bounds of `__TEXT` (`LC_SEGMENT_64 = 0x19`)
/// and checks whether `target_u64` lies inside any non-`__PAGEZERO` mapped `LC_SEGMENT_64` segment.
///
/// # Arguments
/// * `hdr_bytes` - Mapped Mach-O header + load-command prefix slice (typically `4096` bytes).
/// * `vm_slide` - Signed ASLR VM slide reported by `dyld` for this image.
/// * `target_u64` - Runtime virtual address to test against mapped segments.
///
/// # Returns
/// `Some(((runtime_text_start, runtime_text_end), contains_target))` on a valid 64-bit Mach-O image
/// containing a non-empty `__TEXT` segment, else `None`.
fn parse_macho64_text_bounds_and_hit(
    hdr_bytes: &[u8],
    vm_slide: i64,
    target_u64: u64,
) -> Option<((u64, u64), bool)> {
    let (ncmds, cmds_end) = parse_macho64_header_counts(hdr_bytes)?;
    let mut off = 32_usize;
    let mut text_bounds: Option<(u64, u64)> = None;
    let mut hit = false;
    for _ in 0..ncmds {
        let &[c0, c1, c2, c3, z0, z1, z2, z3] = hdr_bytes
            .get(off..cmds_end)
            .and_then(<[u8]>::first_chunk::<8>)?;
        let cmd = u32::from_le_bytes([c0, c1, c2, c3]);
        let cmdsize = usize::try_from(u32::from_le_bytes([z0, z1, z2, z3])).unwrap_or(0);
        if cmdsize < 8 {
            return None;
        }
        let next_off = off.saturating_add(cmdsize);
        if cmd == 0x19
            && let Some(seg) = hdr_bytes.get(off..next_off)
            && let Some(seg_fixed) = seg.first_chunk::<40>()
            && seg_fixed.get(8..19) != Some(b"__PAGEZERO\0")
        {
            let vmaddr = seg_fixed
                .get(24..32)
                .and_then(<[u8]>::first_chunk::<8>)
                .copied()
                .map_or(0, u64::from_le_bytes);
            let vmsize = seg_fixed
                .get(32..40)
                .and_then(<[u8]>::first_chunk::<8>)
                .copied()
                .map_or(0, u64::from_le_bytes);
            let start = vmaddr.checked_add_signed(vm_slide)?;
            let end = start.checked_add(vmsize)?;
            if end > start {
                if target_u64 >= start && target_u64 < end {
                    hit = true;
                }
                if seg_fixed.get(8..15) == Some(b"__TEXT\0") {
                    text_bounds = Some((start, end));
                }
            }
        }
        off = next_off;
    }
    text_bounds.map(|tb| (tb, hit))
}

/// Parses the slid `[text_start, text_end)` virtual bounds of `__TEXT` (`LC_SEGMENT_64 = 0x19`)
/// from a 64-bit Mach-O header byte slice (`MH_MAGIC_64 = 0xFEED_FACF`).
///
/// # Arguments
/// * `hdr_bytes` - Mapped Mach-O header + load-command prefix slice (typically `4096` bytes).
/// * `vm_slide` - Signed ASLR VM slide reported by `dyld` for this image.
///
/// # Returns
/// `Some((runtime_text_start, runtime_text_end))` on a valid 64-bit Mach-O `__TEXT` segment, else `None`.
#[must_use]
pub fn parse_macho64_text_bounds(hdr_bytes: &[u8], vm_slide: i64) -> Option<(u64, u64)> {
    parse_macho64_text_bounds_and_hit(hdr_bytes, vm_slide, 0).map(|(tb, _)| tb)
}

/// Discovered slid runtime bounds of `__TEXT`, `__TEXT,__unwind_info`, and `__TEXT,__eh_frame` in a 64-bit Mach-O image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Macho64UnwindSections {
    /// Inclusive-exclusive slid runtime `(text_start, text_end)` virtual bounds of `__TEXT`.
    pub text_bounds: (u64, u64),
    /// Optional slid `(runtime_addr, byte_len)` of `__TEXT,__unwind_info`.
    pub unwind_info: Option<(usize, usize)>,
    /// Optional slid `(runtime_addr, byte_len)` of `__TEXT,__eh_frame`.
    pub eh_frame: Option<(usize, usize)>,
}

/// Parses `__TEXT` bounds and `__unwind_info` / `__eh_frame` runtime section ranges from a 64-bit Mach-O header.
///
/// # Arguments
/// * `hdr_bytes` - Mapped `mach_header_64` + load-command byte slice.
/// * `vm_slide` - Signed ASLR VM slide reported by `dyld` for this image.
///
/// # Returns
/// `Some(Macho64UnwindSections)` when `hdr_bytes` carries a valid `__TEXT` `LC_SEGMENT_64`, else `None`.
#[must_use]
pub fn parse_macho64_unwind_sections(
    hdr_bytes: &[u8],
    vm_slide: i64,
) -> Option<Macho64UnwindSections> {
    let (ncmds, cmds_end) = parse_macho64_header_counts(hdr_bytes)?;
    let mut off = 32_usize;
    for _ in 0..ncmds {
        let &[c0, c1, c2, c3, z0, z1, z2, z3] = hdr_bytes
            .get(off..cmds_end)
            .and_then(<[u8]>::first_chunk::<8>)?;
        let cmd = u32::from_le_bytes([c0, c1, c2, c3]);
        let cmdsize = usize::try_from(u32::from_le_bytes([z0, z1, z2, z3])).unwrap_or(0);
        if cmdsize < 8 {
            return None;
        }
        let next_off = off.saturating_add(cmdsize);
        if cmd == 0x19
            && let Some(seg) = hdr_bytes.get(off..next_off)
            && let Some(parsed) = decode_macho64_text_unwind_cmd(seg, vm_slide)
        {
            return Some(parsed);
        }
        off = next_off;
    }
    None
}

/// Decodes a single 64-bit Mach-O `LC_SEGMENT_64` load command if its segment name is `"__TEXT"`.
///
/// # Arguments
/// * `seg` - Raw `LC_SEGMENT_64` byte slice (`>= 72` bytes for a valid segment header).
/// * `vm_slide` - Signed ASLR VM slide.
///
/// # Returns
/// `Some(Macho64UnwindSections)` when `seg` is a valid `"__TEXT"` segment, else `None`.
fn decode_macho64_text_unwind_cmd(seg: &[u8], vm_slide: i64) -> Option<Macho64UnwindSections> {
    if seg.len() < 72 || seg.get(8..15) != Some(b"__TEXT\0") {
        return None;
    }
    let vmaddr = seg
        .get(24..32)
        .and_then(<[u8]>::first_chunk::<8>)
        .copied()
        .map_or(0, u64::from_le_bytes);
    let vmsize = seg
        .get(32..40)
        .and_then(<[u8]>::first_chunk::<8>)
        .copied()
        .map_or(0, u64::from_le_bytes);
    let nsects = seg
        .get(64..68)
        .and_then(<[u8]>::first_chunk::<4>)
        .copied()
        .map_or(0, |b| usize::try_from(u32::from_le_bytes(b)).unwrap_or(0));
    let text_start = vmaddr.checked_add_signed(vm_slide)?;
    let text_end = text_start.checked_add(vmsize)?;
    if text_end <= text_start {
        return None;
    }
    let sects_bytes = seg.get(72..72_usize.saturating_add(nsects.saturating_mul(80)))?;
    let mut unwind_info = None;
    let mut eh_frame = None;
    for shdr in sects_bytes.as_chunks::<80>().0 {
        let sname = shdr.get(..16).unwrap_or(&[]);
        let saddr_raw = shdr
            .get(32..40)
            .and_then(<[u8]>::first_chunk::<8>)
            .copied()
            .map_or(0, u64::from_le_bytes);
        let ssize_raw = shdr
            .get(40..48)
            .and_then(<[u8]>::first_chunk::<8>)
            .copied()
            .map_or(0, u64::from_le_bytes);
        if ssize_raw > 0
            && let Some(slid) = saddr_raw.checked_add_signed(vm_slide)
        {
            let addr_u = usize::try_from(slid).unwrap_or(usize::MAX);
            let size_u = usize::try_from(ssize_raw).unwrap_or(usize::MAX);
            if sname == b"__unwind_info\0\0\0" {
                unwind_info = Some((addr_u, size_u));
            } else if sname == b"__eh_frame\0\0\0\0\0\0" {
                eh_frame = Some((addr_u, size_u));
            }
        }
    }
    Some(Macho64UnwindSections {
        text_bounds: (text_start, text_end),
        unwind_info,
        eh_frame,
    })
}

/// Validates a 32-byte `mach_header_64` prefix (`MH_MAGIC_64 = 0xFEED_FACF`) and returns `(ncmds, cmds_end)`.
///
/// # Arguments
/// * `hdr_bytes` - Mapped Mach-O header + load-command prefix slice.
///
/// # Returns
/// `Some((ncmds, cmds_end))` when `hdr_bytes` starts with `MH_MAGIC_64`, else `None`.
fn parse_macho64_header_counts(hdr_bytes: &[u8]) -> Option<(usize, usize)> {
    let &[
        m0,
        m1,
        m2,
        m3,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        n0,
        n1,
        n2,
        n3,
        s0,
        s1,
        s2,
        s3,
        ..,
    ] = hdr_bytes.first_chunk::<32>()?;
    if u32::from_le_bytes([m0, m1, m2, m3]) != 0xFEED_FACF {
        return None;
    }
    let ncmds = usize::try_from(u32::from_le_bytes([n0, n1, n2, n3])).unwrap_or(0);
    let sizeofcmds = usize::try_from(u32::from_le_bytes([s0, s1, s2, s3])).unwrap_or(0);
    let cmds_end = 32_usize.saturating_add(sizeofcmds).min(hdr_bytes.len());
    Some((ncmds, cmds_end))
}

/// Queries `(vm_slide, text_bounds)` for `target_addr` across a slice of Mach-O `(header, vm_slide)` entries.
///
/// Matches `target_addr` against any non-`__PAGEZERO` `LC_SEGMENT_64` segment (`__TEXT`, `__DATA_CONST`,
/// `__LLVM_STACKMAPS`, etc.) of each image while returning that image's `(vm_slide, Some(text_bounds))`.
/// Falls back to the first valid image only when `target_addr == 0`; non-zero addresses outside all
/// loaded Mach-O images (such as heap allocations) return `(0, None)`.
///
/// # Arguments
/// * `target_addr` - Runtime address inside the target image (`0` selects the first valid image).
/// * `images` - Loaded Mach-O image entries `Option<(header_slice, vm_slide)>`.
///
/// # Returns
/// Pair `(vm_slide, Some((text_start, text_end)))` for the matching or main (`0`) image, or `(0, None)`.
#[must_use]
pub fn query_macho_image_slide_with(
    target_addr: usize,
    images: &[Option<(&[u8], i64)>],
) -> (i64, Option<(u64, u64)>) {
    let target_u64 = u64::try_from(target_addr).unwrap_or(0);
    let mut fallback: Option<(i64, (u64, u64))> = None;
    for entry in images {
        if let Some((hdr_slice, slide)) = *entry
            && let Some((text_bounds, hit)) =
                parse_macho64_text_bounds_and_hit(hdr_slice, slide, target_u64)
        {
            if fallback.is_none() {
                fallback = Some((slide, text_bounds));
            }
            if hit {
                return (slide, Some(text_bounds));
            }
        }
    }
    if target_addr == 0 {
        fallback.map_or((0, None), |(slide, bounds)| (slide, Some(bounds)))
    } else {
        (0, None)
    }
}

/// Evaluates one ELF `dl_phdr_info` module's `(p_type, p_vaddr, p_memsz)` program headers for ASLR slide lookup.
///
/// Updates `fallback` with the first valid `PT_LOAD` module bounds and returns `Some((vm_slide, (seg_lo, seg_hi)))`
/// when `target_addr` lies inside `[seg_lo .. seg_hi)`.
///
/// # Arguments
/// * `base_addr` - `dlpi_addr` load base of the ELF module.
/// * `phdr_segments` - Slice of `(p_type, p_vaddr, p_memsz)` program header triples.
/// * `pt_load_tag` - Platform `PT_LOAD` segment type constant (`1`).
/// * `target_addr` - Runtime virtual address being queried (`0` selects `fallback`).
/// * `fallback` - Mutable slot storing the primary executable module's `(slide, bounds)`.
///
/// # Returns
/// `Some((vm_slide, (seg_lo, seg_hi)))` if `target_addr` lies within this module's `PT_LOAD` span, else `None`.
#[must_use]
pub fn accumulate_elf_image_slide_step(
    base_addr: u64,
    phdr_segments: &[(u32, u64, u64)],
    pt_load_tag: u32,
    target_addr: u64,
    fallback: &mut Option<(i64, (u64, u64))>,
) -> Option<(i64, (u64, u64))> {
    let slide = base_addr.cast_signed();
    let mut seg_lo = u64::MAX;
    let mut seg_hi = 0_u64;
    for &(p_type, p_vaddr, p_memsz) in phdr_segments {
        if p_type == pt_load_tag && p_memsz > 0 {
            let lo = base_addr.wrapping_add(p_vaddr);
            let hi = lo.saturating_add(p_memsz);
            seg_lo = seg_lo.min(lo);
            seg_hi = seg_hi.max(hi);
        }
    }
    if seg_lo < seg_hi {
        if fallback.is_none() {
            *fallback = Some((slide, (seg_lo, seg_hi)));
        }
        if target_addr >= seg_lo && target_addr < seg_hi {
            return Some((slide, (seg_lo, seg_hi)));
        }
    }
    None
}

/// Computes `(vm_slide, (runtime_base, runtime_end))` from an in-memory PE32/PE32+ header page and
/// its loaded `HMODULE` `runtime_base` address.
///
/// # Arguments
/// * `pe_hdr_bytes` - Leading mapped bytes of a loaded PE32/PE32+ module (`>= 512` bytes).
/// * `runtime_base` - Runtime virtual load base (`HMODULE`) assigned by the OS loader.
///
/// # Returns
/// `Some((vm_slide, (runtime_base, runtime_end)))` when `pe_hdr_bytes` is a valid PE32/PE32+ header.
#[must_use]
pub fn compute_pe_image_slide_and_bounds(
    pe_hdr_bytes: &[u8],
    runtime_base: u64,
) -> Option<(i64, (u64, u64))> {
    if runtime_base == 0 || !pe_hdr_bytes.starts_with(b"MZ") || pe_hdr_bytes.len() < 64 {
        return None;
    }
    let lfanew = usize::try_from(
        pe_hdr_bytes
            .get(60..64)
            .and_then(<[u8]>::first_chunk::<4>)
            .copied()
            .map_or(0, u32::from_le_bytes),
    )
    .unwrap_or(usize::MAX);
    if pe_hdr_bytes.get(lfanew..lfanew.saturating_add(4)) != Some(b"PE\0\0") {
        return None;
    }
    let opt_off = lfanew.saturating_add(24);
    if pe_hdr_bytes.len() < opt_off.saturating_add(60) {
        return None;
    }
    let opt = pe_hdr_bytes.get(opt_off..).unwrap_or(&[]);
    let magic = opt
        .first_chunk::<2>()
        .copied()
        .map_or(0, u16::from_le_bytes);
    let sz = u64::from(
        opt.get(56..60)
            .and_then(<[u8]>::first_chunk::<4>)
            .copied()
            .map_or(0, u32::from_le_bytes),
    );
    let preferred_base = match magic {
        0x020B => opt
            .get(24..32)
            .and_then(<[u8]>::first_chunk::<8>)
            .copied()
            .map_or(0, u64::from_le_bytes),
        0x010B => u64::from(
            opt.get(28..32)
                .and_then(<[u8]>::first_chunk::<4>)
                .copied()
                .map_or(0, u32::from_le_bytes),
        ),
        _ => return None,
    };
    if sz == 0 {
        return None;
    }
    let slide = runtime_base.wrapping_sub(preferred_base).cast_signed();
    Some((slide, (runtime_base, runtime_base.saturating_add(sz))))
}

/// Resolves `(vm_slide, (runtime_base, runtime_end))` for a loaded PE32/PE32+ image.
///
/// Prefers the unslid link-time `OptionalHeader.ImageBase` from `disk_hdr_opt` because the Windows
/// NT `SEC_IMAGE` loader (`MiRelocateImage`) overwrites the mapped in-memory `OptionalHeader.ImageBase`
/// with `runtime_base` under ASLR (`/DYNAMICBASE` / `/HIGHENTROPYVA`).
///
/// # Arguments
/// * `mem_hdr_bytes` - Leading mapped bytes at `HMODULE` (`runtime_base`).
/// * `disk_hdr_opt` - Optional leading bytes read from the unslid on-disk `.exe`/`.dll` image.
/// * `runtime_base` - Runtime virtual load base (`HMODULE`) assigned by the OS loader.
///
/// # Returns
/// `Some((vm_slide, (runtime_base, runtime_end)))` when either header is a valid PE32/PE32+ image.
#[must_use]
pub fn resolve_pe_loaded_image_slide(
    mem_hdr_bytes: &[u8],
    disk_hdr_opt: Option<&[u8]>,
    runtime_base: u64,
) -> Option<(i64, (u64, u64))> {
    disk_hdr_opt
        .and_then(|disk_hdr| compute_pe_image_slide_and_bounds(disk_hdr, runtime_base))
        .or_else(|| compute_pe_image_slide_and_bounds(mem_hdr_bytes, runtime_base))
}

/// Resolves `(vm_slide, (runtime_base, runtime_end))` for a loaded PE32/PE32+ image, reading up to
/// `1,024` unslid header bytes from `disk_path_opt` when readable and falling back to `mem_hdr_bytes`.
///
/// # Arguments
/// * `mem_hdr_bytes` - Leading mapped bytes at `HMODULE` (`runtime_base`).
/// * `disk_path_opt` - Optional filesystem path to the unslid on-disk `.exe`/`.dll` image.
/// * `runtime_base` - Runtime virtual load base (`HMODULE`) assigned by the OS loader.
///
/// # Returns
/// `Some((vm_slide, (runtime_base, runtime_end)))` when either header is a valid PE32/PE32+ image.
#[must_use]
pub fn resolve_pe_loaded_image_slide_from_path(
    mem_hdr_bytes: &[u8],
    disk_path_opt: Option<&std::path::Path>,
    runtime_base: u64,
) -> Option<(i64, (u64, u64))> {
    let mut disk_hdr_buf = [0_u8; 1024];
    let disk_hdr_opt = disk_path_opt.and_then(|path| {
        let n = std::fs::File::open(path)
            .and_then(|mut f| std::io::Read::read(&mut f, &mut disk_hdr_buf))
            .ok()?;
        disk_hdr_buf.get(..n)
    });
    resolve_pe_loaded_image_slide(mem_hdr_bytes, disk_hdr_opt, runtime_base)
}

/// Queries the Windows loader (`GetModuleHandleExW` / `GetModuleFileNameW`) for the PE32/PE32+ ASLR
/// slide and mapped `[runtime_base, runtime_end)` bounds containing `target_addr`.
///
/// # Arguments
/// * `target_addr` - Runtime virtual address inside the module being queried (`0` selects main `.exe`).
///
/// # Returns
/// `(vm_slide, Some((seg_lo, seg_hi)))` when `target_addr` belongs to a loaded PE image (or `0`), else `(0, None)`.
#[cfg(windows)]
fn query_windows_pe_image_slide_for_addr(target_addr: usize) -> (i64, Option<(u64, u64)>) {
    unsafe extern "system" {
        fn GetModuleHandleExW(flags: u32, module_name: *const u16, phmodule: *mut usize) -> i32;
        fn GetModuleHandleW(module_name: *const u16) -> usize;
        fn GetModuleFileNameW(hmodule: usize, lpfilename: *mut u16, nsize: u32) -> u32;
    }
    use std::os::windows::ffi::OsStringExt as _;
    let hmod = if target_addr == 0 {
        // SAFETY: `GetModuleHandleW(NULL)` returns the primary `.exe` `HMODULE` load base.
        unsafe { GetModuleHandleW(core::ptr::null()) }
    } else {
        let mut resolved_hmod: usize = 0;
        let addr_ptr = core::ptr::with_exposed_provenance::<u16>(target_addr);
        // SAFETY: `GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | UNCHANGED_REFCOUNT` (`0x06`) resolves
        // the containing module base without mutating its loader reference count.
        let _ = unsafe { GetModuleHandleExW(0x0000_0006, addr_ptr, &raw mut resolved_hmod) };
        resolved_hmod
    };
    if hmod == 0 {
        return (0, None);
    }
    let hdr_ptr = core::ptr::with_exposed_provenance::<u8>(hmod);
    // SAFETY: Non-zero `HMODULE` points to the mapped 4 KiB PE header page of the loaded image.
    let hdr_page = unsafe { core::slice::from_raw_parts(hdr_ptr, 4096) };
    let runtime_base = u64::try_from(hmod).unwrap_or(0);
    let mut path_buf = vec![0_u16; 32_768];
    let cap_u32 = u32::try_from(path_buf.len()).unwrap_or(32_768);
    // SAFETY: `path_buf` provides `cap_u32` writable `u16` code units for `GetModuleFileNameW`.
    let path_len =
        usize::try_from(unsafe { GetModuleFileNameW(hmod, path_buf.as_mut_ptr(), cap_u32) })
            .unwrap_or(0);
    let os_path = std::ffi::OsString::from_wide(path_buf.get(..path_len).unwrap_or(&[]));
    let exe_path = std::path::PathBuf::from(os_path);
    resolve_pe_loaded_image_slide_from_path(hdr_page, Some(&exe_path), runtime_base)
        .map_or((0, None), |(s, b)| (s, Some(b)))
}

/// Queries the host dynamic loader for `(vm_slide, Some((seg_lo, seg_hi)))` of the loaded image
/// containing `target_addr` (falling back to the primary executable image when `target_addr == 0`).
///
/// # Arguments
/// * `target_addr` - Runtime virtual address inside the module being queried (`0` selects main executable).
///
/// # Returns
/// `(vm_slide, Some((seg_lo, seg_hi)))` on Mach-O (`dyld`), ELF (`dl_iterate_phdr`), and Windows (`PE32+`),
/// or `(0, None)` on freestanding/`WebAssembly` targets.
#[must_use]
pub fn query_host_image_slide_for_addr(target_addr: usize) -> (i64, Option<(u64, u64)>) {
    #[cfg(target_vendor = "apple")]
    {
        unsafe extern "C" {
            fn _dyld_image_count() -> u32;
            fn _dyld_get_image_header(image_index: u32) -> *const u8;
            fn _dyld_get_image_vmaddr_slide(image_index: u32) -> isize;
        }
        // SAFETY: `dyld` image count and header/slide accessors are read-only process metadata queries.
        let count = unsafe { _dyld_image_count() };
        let mut images = Vec::with_capacity(usize::try_from(count).unwrap_or(0));
        for idx in 0..count {
            // SAFETY: `idx < count` yields a mapped `mach_header_64` page or `NULL`.
            let hdr_ptr = unsafe { _dyld_get_image_header(idx) };
            let entry = (!hdr_ptr.is_null()).then(|| {
                // SAFETY: Every mapped Mach-O image header resides at the start of at least one 4 KiB page.
                let hdr_page = unsafe { core::slice::from_raw_parts(hdr_ptr, 4096) };
                // SAFETY: `idx < count` is valid for `_dyld_get_image_vmaddr_slide`.
                let vm_delta =
                    i64::try_from(unsafe { _dyld_get_image_vmaddr_slide(idx) }).unwrap_or(0);
                (hdr_page, vm_delta)
            });
            images.push(entry);
        }
        query_macho_image_slide_with(target_addr, &images)
    }
    #[cfg(all(unix, not(target_vendor = "apple")))]
    {
        #[repr(C)]
        struct ElfSlideQuery {
            /// Target virtual address being located.
            target: u64,
            /// Exact containing module `(vm_slide, (seg_lo, seg_hi))`.
            matched: Option<(i64, (u64, u64))>,
            /// Primary executable module `(vm_slide, (seg_lo, seg_hi))`.
            fallback: Option<(i64, (u64, u64))>,
        }
        /// `dl_iterate_phdr` callback forwarding each loaded ELF module's `PT_LOAD` headers to [`accumulate_elf_image_slide_step`].
        ///
        /// # Arguments
        /// * `info` - Non-null `libc::dl_phdr_info` pointer supplied by `dl_iterate_phdr`.
        /// * `_size` - Size of `*info` in bytes.
        /// * `data` - Non-null `*mut ElfSlideQuery` accumulator pointer.
        ///
        /// # Returns
        /// `1` once `q.target` matches a module, else `0` to continue scanning.
        ///
        /// # Safety
        /// `info` and `data` (`*mut ElfSlideQuery`) must be valid non-null pointers from `dl_iterate_phdr`.
        unsafe extern "C" fn visit_phdr(
            info: *mut libc::dl_phdr_info,
            _size: libc::size_t,
            data: *mut libc::c_void,
        ) -> libc::c_int {
            // SAFETY: `dl_iterate_phdr` passes valid non-null `info` and `ElfSlideQuery` pointers.
            let (inf, q) = unsafe { (&*info, &mut *data.cast::<ElfSlideQuery>()) };
            let safe_ptr = core::ptr::NonNull::new(inf.dlpi_phdr.cast_mut()).map_or(
                core::ptr::NonNull::<libc::Elf64_Phdr>::dangling()
                    .as_ptr()
                    .cast_const(),
                |nn| nn.as_ptr().cast_const(),
            );
            // SAFETY: `safe_ptr` is aligned and points to `dlpi_phnum` `Elf64_Phdr` entries.
            let phdrs =
                unsafe { core::slice::from_raw_parts(safe_ptr, usize::from(inf.dlpi_phnum)) };
            let triples: Vec<(u32, u64, u64)> = phdrs
                .iter()
                .map(|ph| (ph.p_type, ph.p_vaddr, ph.p_memsz))
                .collect();
            q.matched = accumulate_elf_image_slide_step(
                inf.dlpi_addr,
                &triples,
                libc::PT_LOAD,
                q.target,
                &mut q.fallback,
            );
            i32::from(q.matched.is_some())
        }
        let mut query = ElfSlideQuery {
            target: u64::try_from(target_addr).unwrap_or(0),
            matched: None,
            fallback: None,
        };
        // SAFETY: `visit_phdr` inspects read-only ELF program headers synchronously.
        unsafe {
            let _ =
                libc::dl_iterate_phdr(Some(visit_phdr), (&raw mut query).cast::<libc::c_void>());
        }
        let resolved = if target_addr == 0 {
            query.matched.or(query.fallback)
        } else {
            query.matched
        };
        resolved.map_or((0, None), |(s, b)| (s, Some(b)))
    }
    #[cfg(windows)]
    {
        query_windows_pe_image_slide_for_addr(target_addr)
    }
    #[cfg(not(any(unix, windows)))]
    {
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
        let _ = target_addr;
        (0, None)
    }
}
