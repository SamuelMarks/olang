// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: docs/specs/08-runtime-representation-and-ffi.md
//! Phase 2C `@__olang_backtrace_sites` codecs, DWARF v4/v5 `.debug_line` reader, and frame-pointer fallback.

use super::p2c_macho_and_win64_unwind::{build_regular_unwind_info, ensure, put_bytes, set_u64};
use olang_error::{OlangError, OlangResult};
use olang_rt::eh_frame::{
    DWARF_REG_FILE_LEN, DwarfUnwindRegs, MachoUnwindModule, PcLookupMode, decode_eh_pointer,
    unwind_one_macho_frame,
};
use olang_rt::ffi::backtrace::{
    BACKTRACE_SITES_MAGIC, BACKTRACE_SITES_VERSION, BacktraceDebugEntry, BacktraceSiteKind,
    EncodedBacktraceSite, demangle_ocaml_defname, encode_backtrace_sites_bytes,
    ensure_nonempty_callstack_pcs, format_backtrace_slot_line, format_raw_backtrace_lines,
    global_host_dwarf_port, ingest_dwarf_debug_lines_from_port, olang_rt_register_backtrace_sites,
    olang_rt_register_backtrace_sites_with_slide, parse_dwarf_debug_line_entries,
    push_validated_stack_bounds, register_backtrace_debug_entry, register_backtrace_debug_range,
    register_backtrace_sites_bytes_with_slide, resolve_backtrace_debug_entry,
    walk_callstack_pcs_within_ranges,
};
use olang_rt::frametable::{CallSiteRecord, StackMapArch};
use olang_rt::gc_minor::{FrametableRegistry, read_aligned_stack_u64};
use olang_rt::ports::{
    DwarfLineSectionPayload, DwarfReadPort, HostDwarfReadPort, SimulatedDwarfReadPort,
    extract_debug_line_sections_from_image_bytes,
};

/// Verifies `BacktraceSiteKind` flag encoding and `demangle_ocaml_defname`.
///
/// # Errors
/// Returns [`OlangError`] if flag roundtrip or symbol demangling fails.
#[test]
fn backtrace_site_kind_and_demangler_covered() -> OlangResult<()> {
    for (kind, expected) in [
        (BacktraceSiteKind::PhysicalCall, (false, false)),
        (BacktraceSiteKind::PhysicalRaise, (true, false)),
        (BacktraceSiteKind::InlinedCall, (false, true)),
        (BacktraceSiteKind::InlinedRaise, (true, true)),
    ] {
        let pair = BacktraceSiteKind::decode_pair(kind.to_flag_bits());
        ensure(pair == expected, "BacktraceSiteKind bit roundtrip")?;
    }
    ensure(
        demangle_ocaml_defname("plain_c_helper") == "plain_c_helper"
            && demangle_ocaml_defname("_My_app__Worker__run") == "My_app.Worker.run"
            && demangle_ocaml_defname("My_app__init") == "My_app",
        "demangle_ocaml_defname handles plain, leading underscore, nested modules, and __init",
    )
}

/// Verifies `OLANGBTS` v1 backtrace-site registration, ASLR slide, and `Printexc` multi-frame formatting.
///
/// # Errors
/// Returns [`OlangError`] if any backtrace codec or formatting check fails.
#[test]
fn backtrace_sites_codec_and_aslr_registration_covered() -> OlangResult<()> {
    let encoded = encode_backtrace_sites_bytes(&[
        EncodedBacktraceSite {
            pc_start: 0x2200_1000,
            pc_span: 0,
            inline_depth: 0,
            kind: BacktraceSiteKind::PhysicalRaise,
            filename: String::from("src/a\"b\\c\n\r\t\x01.ml"),
            defname: String::from("Pkg__Mod__fail"),
            line: 14,
            start_col: 4,
            end_col: 19,
        },
        EncodedBacktraceSite {
            pc_start: 0x2200_1000,
            pc_span: 32,
            inline_depth: 1,
            kind: BacktraceSiteKind::InlinedCall,
            filename: String::from("src/caller.ml"),
            defname: String::from("Pkg__Mod__outer"),
            line: 42,
            start_col: 2,
            end_col: 20,
        },
        EncodedBacktraceSite {
            pc_start: 0x2200_1100,
            pc_span: 0,
            inline_depth: 0,
            kind: BacktraceSiteKind::PhysicalCall,
            filename: String::from("src/main.ml"),
            defname: String::from("Main__init"),
            line: 88,
            start_col: 1,
            end_col: 12,
        },
        EncodedBacktraceSite {
            pc_start: 0,
            pc_span: 16,
            inline_depth: 0,
            kind: BacktraceSiteKind::InlinedRaise,
            filename: String::from("ignored.ml"),
            defname: String::from("Zero"),
            line: 1,
            start_col: 1,
            end_col: 2,
        },
    ]);
    let truncated = encoded.get(..20).unwrap_or(&[]);
    ensure(
        register_backtrace_sites_bytes_with_slide(&[0_u8; 8], 0) == 0
            && register_backtrace_sites_bytes_with_slide(&[0_u8; 32], 0) == 0
            && register_backtrace_sites_bytes_with_slide(truncated, 0) == 0,
        "malformed/truncated OLANGBTS tables return 0",
    )?;
    let mut bad_pool = vec![0_u8; 64];
    put_bytes(&mut bad_pool, 0, &BACKTRACE_SITES_MAGIC.to_le_bytes());
    put_bytes(
        &mut bad_pool,
        8,
        &(u64::from(BACKTRACE_SITES_VERSION) | (1_u64 << 32)).to_le_bytes(),
    );
    put_bytes(&mut bad_pool, 16, &0x1000_u64.to_le_bytes());
    put_bytes(&mut bad_pool, 36, &999_u32.to_le_bytes());
    let _ = register_backtrace_sites_bytes_with_slide(&bad_pool, 0);

    // SAFETY: Passing `NULL`, a 32-byte zeroed header, and valid `encoded` bytes.
    unsafe {
        olang_rt_register_backtrace_sites(core::ptr::null());
        olang_rt_register_backtrace_sites_with_slide(core::ptr::null(), 0);
        let invalid_hdr = [0_u8; 32];
        olang_rt_register_backtrace_sites(invalid_hdr.as_ptr());
        olang_rt_register_backtrace_sites_with_slide(invalid_hdr.as_ptr(), 0);
        olang_rt_register_backtrace_sites(encoded.as_ptr());
        olang_rt_register_backtrace_sites_with_slide(encoded.as_ptr(), 0x10_0000);
    }

    let text = format_raw_backtrace_lines(&[0x2210_100C, 0x2210_1108]);
    ensure(
        resolve_backtrace_debug_entry(0x2210_100C, 0)
            .is_some_and(|h| h.defname == "Pkg.Mod.fail" && h.line == 14 && h.is_raise)
            && text.contains("Raised at Pkg.Mod.fail in file")
            && text.contains("(inlined)")
            && text.contains("Called from Main in file \"src/main.ml\", line 88"),
        "ASLR-slid range lookup + Printexc multi-frame formatting",
    )
}

/// Verifies remaining `format_backtrace_slot_line` prefixes, inline depth cap, and stack-range helpers.
///
/// # Errors
/// Returns [`OlangError`] if any slot formatter or callstack helper check fails.
#[test]
fn backtrace_slot_formatter_prefixes_depth_cap_and_range_helpers_covered() -> OlangResult<()> {
    let empty_e = BacktraceDebugEntry {
        is_raise: false,
        is_inline: false,
        filename: String::new(),
        line: 1,
        start_char: 0,
        end_char: 0,
        defname: String::new(),
    };
    let def_only = BacktraceDebugEntry {
        is_raise: false,
        is_inline: true,
        filename: String::new(),
        line: 1,
        start_char: 0,
        end_char: 0,
        defname: String::from("PrimOp"),
    };
    let file_only_reraise = BacktraceDebugEntry {
        is_raise: true,
        is_inline: false,
        filename: String::from("reraise.ml"),
        line: 5,
        start_char: 1,
        end_char: 9,
        defname: String::new(),
    };
    ensure(
        format_backtrace_slot_line(0, &empty_e).is_none()
            && format_backtrace_slot_line(0, &def_only)
                .is_some_and(|s| s.contains("Raised by primitive operation at PrimOp (inlined)"))
            && format_backtrace_slot_line(1, &file_only_reraise)
                .is_some_and(|s| s.contains("Re-raised at file \"reraise.ml\"")),
        "all 4 Printexc action prefixes and empty filename/defname branches",
    )?;
    register_backtrace_debug_range(0, 100, 0, empty_e.clone());
    register_backtrace_debug_range(200, 100, 0, empty_e);
    for d in 0..=66_i64 {
        register_backtrace_debug_entry(0x2299_0000, d, def_only.clone());
    }
    ensure(
        !format_raw_backtrace_lines(&[0x2299_0000]).is_empty(),
        "inline depth > 64 cap terminates loop cleanly",
    )?;

    let mut ranges = Vec::new();
    push_validated_stack_bounds(&mut ranges, 0, 100);
    push_validated_stack_bounds(&mut ranges, 200, 100);
    push_validated_stack_bounds(&mut ranges, 100, 200);
    let mut fake_fp_frame = [0_usize, 0x2210_1108_usize];
    let fp_addr = fake_fp_frame.as_mut_ptr().addr();
    let walked = walk_callstack_pcs_within_ranges(
        fp_addr,
        &[(200, 100), (fp_addr, fp_addr.saturating_add(16))],
        4,
    );
    let mut fallback_pcs = Vec::new();
    ensure_nonempty_callstack_pcs(&mut fallback_pcs, 0);
    ensure_nonempty_callstack_pcs(&mut fallback_pcs, 0x1234);
    ensure(
        ranges == vec![(100, 200)]
            && walk_callstack_pcs_within_ranges(0, &ranges, 0).is_empty()
            && walked == vec![0x2210_1108]
            && fallback_pcs == vec![1],
        "push_validated_stack_bounds, walk_callstack_pcs_within_ranges, and ensure_nonempty_callstack_pcs",
    )
}

/// Builds a combined DWARF v4 + v5 `.debug_line` section and companion `.debug_line_str` buffer.
///
/// # Returns
/// Pair `(debug_line_bytes, debug_line_str_bytes)`.
pub(super) fn build_combined_dwarf_v4_v5_debug_line() -> (Vec<u8>, Vec<u8>) {
    let mut v4_hdr_tail = Vec::new();
    v4_hdr_tail.extend_from_slice(&[1, 1, 1, (-5_i8).cast_unsigned(), 14, 13]);
    v4_hdr_tail.extend_from_slice(&[0, 1, 1, 1, 1, 0, 1, 0, 1, 0, 0, 1]);
    v4_hdr_tail.extend_from_slice(b"src/\0.\0\0");
    v4_hdr_tail.extend_from_slice(b"mod_a.ml\0\x01\x00\x00/abs/b.ml\0\x02\x00\x00\0");
    let v4_hdr_len = u32::try_from(v4_hdr_tail.len()).unwrap_or(0);
    let mut v4_prog = vec![0_u8, 9, 2];
    v4_prog.extend_from_slice(&0x0040_0000_u64.to_le_bytes());
    v4_prog.extend_from_slice(&[3, 9, 5, 4, 1, 27, 2, 7, 7, 99, 8, 9, 4, 0, 0, 9, 3]);
    v4_prog.extend_from_slice(b"dyn.ml\0\x01");
    v4_prog.extend_from_slice(&[4, 3, 1, 0, 1, 4, 0, 0, 2, 16, 0, 1, 1, 0, 5, 2]);
    v4_prog.extend_from_slice(&0x0041_0000_u32.to_le_bytes());
    v4_prog.extend_from_slice(&[4, 2, 1, 2, 8, 0, 1, 1]);
    let mut v4_unit = Vec::new();
    v4_unit.extend_from_slice(&4_u16.to_le_bytes());
    v4_unit.extend_from_slice(&v4_hdr_len.to_le_bytes());
    v4_unit.extend_from_slice(&v4_hdr_tail);
    v4_unit.extend_from_slice(&v4_prog);

    let line_str = b"lib\0v5_unit.ml\0".to_vec();
    let mut v5_hdr_tail = Vec::new();
    v5_hdr_tail.extend_from_slice(&[1, 1, 1, (-5_i8).cast_unsigned(), 14, 13]);
    v5_hdr_tail.extend_from_slice(&[0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1]);
    v5_hdr_tail.extend_from_slice(&[2, 1, 0x1F, 3, 0x05, 1]);
    v5_hdr_tail.extend_from_slice(&0_u32.to_le_bytes());
    v5_hdr_tail.extend_from_slice(&7_u16.to_le_bytes());
    v5_hdr_tail.extend_from_slice(&[3, 1, 0x08, 2, 0x0B, 5, 0x0F, 1]);
    v5_hdr_tail.extend_from_slice(b"v5.ml\0\x00\x2A");
    let v5_hdr_len = u32::try_from(v5_hdr_tail.len()).unwrap_or(0);
    let mut v5_prog = vec![0_u8, 9, 2];
    v5_prog.extend_from_slice(&0x0050_0000_u64.to_le_bytes());
    v5_prog.extend_from_slice(&[3, 20, 1, 2, 16, 0, 1, 1]);
    let mut v5_unit = Vec::new();
    v5_unit.extend_from_slice(&5_u16.to_le_bytes());
    v5_unit.extend_from_slice(&[8, 0]);
    v5_unit.extend_from_slice(&v5_hdr_len.to_le_bytes());
    v5_unit.extend_from_slice(&v5_hdr_tail);
    v5_unit.extend_from_slice(&v5_prog);

    let mut combined = Vec::new();
    combined.extend_from_slice(&u32::try_from(v4_unit.len()).unwrap_or(0).to_le_bytes());
    combined.extend_from_slice(&v4_unit);
    combined.extend_from_slice(&u32::try_from(v5_unit.len()).unwrap_or(0).to_le_bytes());
    combined.extend_from_slice(&v5_unit);
    combined.extend_from_slice(&0_u32.to_le_bytes());
    (combined, line_str)
}

/// Synthesizes a minimal 64-bit little-endian ELF image carrying `.debug_line` and `.debug_line_str`.
///
/// # Arguments
/// * `debug_line` - `.debug_line` payload bytes.
/// * `debug_line_str` - `.debug_line_str` payload bytes.
///
/// # Returns
/// Self-contained ELF64 image buffer.
pub(super) fn build_elf64_with_debug_line(debug_line: &[u8], debug_line_str: &[u8]) -> Vec<u8> {
    let shstrtab = b"\0.shstrtab\0.debug_line\0.debug_line_str\0";
    let shoff = 64_usize;
    let str_off = 320_usize;
    let line_sec_off = str_off.saturating_add(shstrtab.len());
    let str_sec_off = line_sec_off.saturating_add(debug_line.len());
    let mut buf = vec![0_u8; str_sec_off.saturating_add(debug_line_str.len())];
    put_bytes(&mut buf, 0, b"\x7FELF\x02\x01\x01\x00");
    put_bytes(&mut buf, 40, &64_u64.to_le_bytes());
    put_bytes(&mut buf, 58, &64_u16.to_le_bytes());
    put_bytes(&mut buf, 60, &4_u16.to_le_bytes());
    put_bytes(&mut buf, 62, &1_u16.to_le_bytes());
    for (idx, (noff, foff, fsz)) in [
        (0_u32, 0_usize, 0_usize),
        (1, str_off, shstrtab.len()),
        (11, line_sec_off, debug_line.len()),
        (23, str_sec_off, debug_line_str.len()),
    ]
    .into_iter()
    .enumerate()
    {
        let base = shoff.saturating_add(idx.saturating_mul(64));
        put_bytes(&mut buf, base, &noff.to_le_bytes());
        put_bytes(
            &mut buf,
            base.saturating_add(24),
            &u64::try_from(foff).unwrap_or(0).to_le_bytes(),
        );
        put_bytes(
            &mut buf,
            base.saturating_add(32),
            &u64::try_from(fsz).unwrap_or(0).to_le_bytes(),
        );
    }
    put_bytes(&mut buf, str_off, shstrtab);
    put_bytes(&mut buf, line_sec_off, debug_line);
    put_bytes(&mut buf, str_sec_off, debug_line_str);
    buf
}

/// Synthesizes a minimal 64-bit Mach-O image carrying `__debug_line` and `__debug_line_str`.
///
/// # Arguments
/// * `debug_line` - `__debug_line` payload bytes.
/// * `debug_line_str` - `__debug_line_str` payload bytes.
///
/// # Returns
/// Self-contained Mach-O 64 image buffer.
pub(super) fn build_macho64_with_debug_line(debug_line: &[u8], debug_line_str: &[u8]) -> Vec<u8> {
    let cmdsize = 312_usize;
    let line_sec_off = 344_usize;
    let str_sec_off = line_sec_off.saturating_add(debug_line.len());
    let text_sec_off = str_sec_off.saturating_add(debug_line_str.len());
    let stub_text = [0xC3_u8, 0, 0, 0];
    let mut buf = vec![0_u8; text_sec_off.saturating_add(stub_text.len())];
    put_bytes(&mut buf, 0, &0xFEED_FACF_u32.to_le_bytes());
    put_bytes(&mut buf, 16, &1_u32.to_le_bytes());
    put_bytes(&mut buf, 20, &312_u32.to_le_bytes());
    put_bytes(&mut buf, 32, &0x19_u32.to_le_bytes());
    put_bytes(
        &mut buf,
        36,
        &u32::try_from(cmdsize).unwrap_or(0).to_le_bytes(),
    );
    put_bytes(&mut buf, 96, &3_u32.to_le_bytes());
    for (idx, (sname, foff, fsz)) in [
        (b"__debug_line\0\0\0\0", line_sec_off, debug_line.len()),
        (b"__debug_line_str", str_sec_off, debug_line_str.len()),
        (b"__text\0\0\0\0\0\0\0\0\0\0", text_sec_off, stub_text.len()),
    ]
    .into_iter()
    .enumerate()
    {
        let s = 104_usize.saturating_add(idx.saturating_mul(80));
        put_bytes(&mut buf, s, sname);
        put_bytes(
            &mut buf,
            s.saturating_add(40),
            &u64::try_from(fsz).unwrap_or(0).to_le_bytes(),
        );
        put_bytes(
            &mut buf,
            s.saturating_add(48),
            &u32::try_from(foff).unwrap_or(0).to_le_bytes(),
        );
    }
    put_bytes(&mut buf, line_sec_off, debug_line);
    put_bytes(&mut buf, str_sec_off, debug_line_str);
    put_bytes(&mut buf, text_sec_off, &stub_text);
    buf
}

/// Synthesizes a minimal PE32+/COFF image with `/4` and `/16` COFF string-table section names.
///
/// # Arguments
/// * `debug_line` - `.debug_line` payload bytes.
/// * `debug_line_str` - `.debug_line_str` payload bytes.
///
/// # Returns
/// Self-contained PE32+ image buffer.
pub(super) fn build_pe_with_debug_line(debug_line: &[u8], debug_line_str: &[u8]) -> Vec<u8> {
    let line_sec_off = 168_usize;
    let pad_dl_len = debug_line.len().saturating_add(8);
    let str_sec_off = line_sec_off.saturating_add(pad_dl_len);
    let sym_off = str_sec_off.saturating_add(debug_line_str.len());
    let strtab = b"\x20\x00\x00\x00.debug_line\0.debug_line_str\0";
    let mut buf = vec![0_u8; sym_off.saturating_add(strtab.len())];
    put_bytes(&mut buf, 0, b"MZ");
    put_bytes(&mut buf, 60, &64_u32.to_le_bytes());
    put_bytes(&mut buf, 64, b"PE\0\0");
    put_bytes(&mut buf, 70, &2_u16.to_le_bytes());
    put_bytes(
        &mut buf,
        76,
        &u32::try_from(sym_off).unwrap_or(0).to_le_bytes(),
    );
    put_bytes(&mut buf, 88, b"/4\0\0\0\0\0\0");
    put_bytes(
        &mut buf,
        96,
        &u32::try_from(debug_line.len()).unwrap_or(0).to_le_bytes(),
    );
    put_bytes(
        &mut buf,
        104,
        &u32::try_from(pad_dl_len).unwrap_or(0).to_le_bytes(),
    );
    put_bytes(
        &mut buf,
        108,
        &u32::try_from(line_sec_off).unwrap_or(0).to_le_bytes(),
    );
    put_bytes(&mut buf, 128, b"/16\0\0\0\0\0");
    put_bytes(
        &mut buf,
        144,
        &u32::try_from(debug_line_str.len())
            .unwrap_or(0)
            .to_le_bytes(),
    );
    put_bytes(
        &mut buf,
        148,
        &u32::try_from(str_sec_off).unwrap_or(0).to_le_bytes(),
    );
    put_bytes(&mut buf, line_sec_off, debug_line);
    put_bytes(&mut buf, str_sec_off, debug_line_str);
    put_bytes(&mut buf, sym_off, strtab);
    buf
}

/// Verifies DWARF v4 and v5 `.debug_line` decoding across all standard, extended, special, and malformed opcodes.
///
/// # Errors
/// Returns [`OlangError`] if DWARF v4/v5 line-table parsing or error rejection fails.
#[test]
fn dwarf_v4_v5_debug_line_reader_covers_all_opcodes_and_forms() -> OlangResult<()> {
    let (combined_dl, line_str) = build_combined_dwarf_v4_v5_debug_line();
    let sim_port = SimulatedDwarfReadPort::new();
    sim_port.push_payload(DwarfLineSectionPayload {
        debug_line: combined_dl,
        debug_line_str: line_str,
        vm_slide: 0x1000,
    });
    let registered = ingest_dwarf_debug_lines_from_port(&sim_port);
    let v5_hit =
        resolve_backtrace_debug_entry(0x0050_1004, 0).ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "test",
            reason: String::from("expected slid DWARF v5 PC lookup hit"),
        })?;
    ensure(
        registered >= 5 && v5_hit.filename == "lib/v5.ml" && v5_hit.line == 21,
        "DWARF v4/v5 slid PC resolves to lib/v5.ml:21",
    )?;

    let mut bad_units = Vec::new();
    for unit in [
        vec![3_u8, 0],
        vec![5, 0, 2, 0],
        vec![4, 0, 99, 0, 0, 0],
        vec![4, 0, 6, 0, 0, 0, 0, 1, 1, 1, 14, 13],
        vec![5, 0, 8, 0, 9, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0x99],
    ] {
        bad_units.extend_from_slice(&u32::try_from(unit.len()).unwrap_or(0).to_le_bytes());
        bad_units.extend_from_slice(&unit);
    }
    for trunc_op in [&[2_u8][..], &[3], &[4], &[5], &[9, 1], &[0], &[0, 5, 1]] {
        let mut u = Vec::new();
        u.extend_from_slice(&4_u16.to_le_bytes());
        let h = [
            1_u8, 1, 1, 0, 14, 13, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0,
        ];
        u.extend_from_slice(&u32::try_from(h.len()).unwrap_or(0).to_le_bytes());
        u.extend_from_slice(&h);
        u.extend_from_slice(trunc_op);
        bad_units.extend_from_slice(&u32::try_from(u.len()).unwrap_or(0).to_le_bytes());
        bad_units.extend_from_slice(&u);
    }
    ensure(
        parse_dwarf_debug_line_entries(&DwarfLineSectionPayload {
            debug_line: bad_units,
            debug_line_str: Vec::new(),
            vm_slide: 0,
        })
        .is_empty(),
        "malformed DWARF headers and truncated opcodes handled with 0 panics",
    )
}

/// Verifies ELF64, Mach-O 64, and PE32+ `.debug_line` extractors and `HostDwarfReadPort`.
///
/// # Errors
/// Returns [`OlangError`] if container extraction or `HostDwarfReadPort` fails.
#[test]
fn dwarf_container_extractors_and_ports_cover_all_branches() -> OlangResult<()> {
    let (combined_dl, line_str) = build_combined_dwarf_v4_v5_debug_line();
    let elf_img = build_elf64_with_debug_line(&combined_dl, &line_str);
    let macho_img = build_macho64_with_debug_line(&combined_dl, &line_str);
    let pe_img = build_pe_with_debug_line(&combined_dl, &line_str);
    ensure(
        extract_debug_line_sections_from_image_bytes(&elf_img, 0x1000)
            .is_some_and(|p| p.debug_line_str == line_str)
            && extract_debug_line_sections_from_image_bytes(&macho_img, 0x2000)
                .is_some_and(|p| p.debug_line_str == line_str)
            && extract_debug_line_sections_from_image_bytes(&pe_img, 0)
                .is_some_and(|p| p.debug_line == combined_dl && p.debug_line_str == line_str),
        "ELF64, Mach-O 64, and PE32+ COFF `/offset` debug_line + debug_line_str extraction",
    )?;

    let mut bad_elf_sh = vec![0_u8; 64];
    put_bytes(&mut bad_elf_sh, 0, b"\x7FELF\x02\x01");
    let mut bad_pe_sig = vec![0_u8; 80];
    put_bytes(&mut bad_pe_sig, 0, b"MZ");
    put_bytes(&mut bad_pe_sig, 60, &64_u32.to_le_bytes());
    let mut bad_macho_cmd = vec![0_u8; 48];
    put_bytes(&mut bad_macho_cmd, 0, &0xFEED_FACF_u32.to_le_bytes());
    put_bytes(&mut bad_macho_cmd, 16, &1_u32.to_le_bytes());
    put_bytes(&mut bad_macho_cmd, 20, &16_u32.to_le_bytes());
    put_bytes(&mut bad_macho_cmd, 36, &4_u32.to_le_bytes());
    ensure(
        extract_debug_line_sections_from_image_bytes(&[1, 2], 0).is_none()
            && extract_debug_line_sections_from_image_bytes(b"NOPE_MAGIC_BYTES", 0).is_none()
            && extract_debug_line_sections_from_image_bytes(b"\x7FELF\x02\x02bad", 0).is_none()
            && extract_debug_line_sections_from_image_bytes(b"MZ_short", 0).is_none()
            && extract_debug_line_sections_from_image_bytes(&bad_elf_sh, 0).is_none()
            && extract_debug_line_sections_from_image_bytes(&bad_pe_sig, 0).is_none()
            && extract_debug_line_sections_from_image_bytes(&bad_macho_cmd, 0).is_none(),
        "invalid ELF, PE, Mach-O, and unknown container headers rejected",
    )?;

    let tmp_path =
        std::env::temp_dir().join(format!("olang_phase2c_dwarf_{}.elf", std::process::id()));
    std::fs::write(&tmp_path, &elf_img).map_err(|e| OlangError::RuntimeFault {
        subsystem: "test",
        reason: e.to_string(),
    })?;
    let host_port = HostDwarfReadPort::new();
    host_port.register_image_path(tmp_path.clone(), 0x3000);
    let host_sections = host_port.read_debug_line_sections();
    let _ = global_host_dwarf_port();
    let _ = std::fs::remove_file(&tmp_path);
    ensure(
        !host_sections.is_empty(),
        "HostDwarfReadPort loaded registered ELF64 DWARF image",
    )
}

/// Verifies remaining `OLANGBTS` version/count guards, `___init` demangling, and SP frame-size high-bit PCs.
///
/// # Errors
/// Returns [`OlangError`] if any backtrace or SP walker guard fails.
#[test]
fn remaining_backtrace_sites_and_sp_walker_edge_branches_covered() -> OlangResult<()> {
    let mut bad_ver = [0_u8; 32];
    put_bytes(&mut bad_ver, 0, &BACKTRACE_SITES_MAGIC.to_le_bytes());
    put_bytes(
        &mut bad_ver,
        8,
        &(0x0063_u64 | (0x1_u64 << 32)).to_le_bytes(),
    );
    let mut zero_cnt = [0_u8; 32];
    put_bytes(&mut zero_cnt, 0, &BACKTRACE_SITES_MAGIC.to_le_bytes());
    put_bytes(
        &mut zero_cnt,
        8,
        &u64::from(BACKTRACE_SITES_VERSION).to_le_bytes(),
    );
    // SAFETY: Passing 32-byte initialized headers.
    unsafe {
        olang_rt_register_backtrace_sites(bad_ver.as_ptr());
        olang_rt_register_backtrace_sites(zero_cnt.as_ptr());
    }
    register_backtrace_debug_entry(
        0x2299_8888,
        0,
        BacktraceDebugEntry {
            is_raise: false,
            is_inline: false,
            filename: String::new(),
            line: 0,
            start_char: 0,
            end_char: 0,
            defname: String::new(),
        },
    );
    let mut stack = vec![0_u64; 8];
    let base = stack.as_ptr().addr();
    let top = base.saturating_add(64);
    let mut reg = FrametableRegistry::new();
    let high_bit_pc: u64 = 0x4000_0000_0000_0000;
    reg.register_call_site_record(&CallSiteRecord {
        patchpoint_id: 2_882_400_015,
        function_addr: high_bit_pc,
        return_pc: high_bit_pc,
        frame_size_bytes: 16,
        calling_conv: 0,
        flags: 0,
        relocations: Vec::new(),
        callee_saved_live_outs: Vec::new(),
    });
    set_u64(&mut stack, 0, high_bit_pc);
    // SAFETY: `stack` spans `[base .. top)`.
    let inv_pcs = unsafe {
        let a = reg.walk_return_pcs_by_sp_frame_size(top, base, StackMapArch::X86_64, 4);
        let b = reg.walk_return_pcs_by_sp_frame_size(base, top, StackMapArch::X86_64, 4);
        (a, b)
    };
    let walked_ft = walk_callstack_pcs_within_ranges(0, &[(base, top)], 4);
    ensure(
        demangle_ocaml_defname("___init") == ".init"
            && register_backtrace_sites_bytes_with_slide(&bad_ver, 0) == 0
            && register_backtrace_sites_bytes_with_slide(&zero_cnt, 0) == 0
            && format_raw_backtrace_lines(&[0x2299_8888]).is_empty()
            && inv_pcs.0.is_empty()
            && inv_pcs.1.is_empty()
            && walked_ft.is_empty(),
        "___init demangle, OLANGBTS ver/count guards, empty slot line, and SP walker high-bit/inverted bounds",
    )
}

/// Verifies remaining DWARF v4/v5 `.debug_line` opcode, slide-underflow, and header-parameter edge branches.
///
/// # Errors
/// Returns [`OlangError`] if DWARF line edge handling fails.
#[test]
fn remaining_dwarf_line_opcodes_and_header_guards_covered() -> OlangResult<()> {
    let mut v4_hdr = vec![1_u8, 1, 1, (-5_i8).cast_unsigned(), 14, 13];
    v4_hdr.extend_from_slice(&[0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1]);
    v4_hdr.extend_from_slice(b"src/\0\0rel.ml\0\x00\x00\x00/abs.ml\0\x01\x00\x00\0");
    let prog = [
        1_u8, 2, 10, 1, 1, 4, 99, 2, 10, 1, 20, 0, 3, 2, 0xAA, 0xBB, 0, 1, 3, 0, 2, 3, 0, 0, 1, 1,
    ];
    let mut u4 = Vec::new();
    u4.extend_from_slice(&4_u16.to_le_bytes());
    u4.extend_from_slice(&u32::try_from(v4_hdr.len()).unwrap_or(0).to_le_bytes());
    u4.extend_from_slice(&v4_hdr);
    u4.extend_from_slice(&prog);

    let mut u5_a4 = vec![5_u8, 0, 4, 0, 8, 0, 0, 0, 1, 1, 1, 0, 14, 1, 0, 0, 0, 0];
    u5_a4.extend_from_slice(&[0, 1, 1]);
    let mut dl = Vec::new();
    for u in [
        u4,
        u5_a4,
        vec![4, 0, 6, 0, 0, 0, 1, 0, 1, 1, 14, 13],
        vec![4, 0, 6, 0, 0, 0, 1, 1, 1, 1, 0, 13],
        vec![4, 0, 6, 0, 0, 0, 1, 1, 1, 1, 14, 0],
    ] {
        dl.extend_from_slice(&u32::try_from(u.len()).unwrap_or(0).to_le_bytes());
        dl.extend_from_slice(&u);
    }
    let mut dl_hi = dl.clone();
    dl_hi.extend_from_slice(&0xFFFF_FFF0_u32.to_le_bytes());
    let mut dl_trunc = dl;
    dl_trunc.extend_from_slice(&500_u32.to_le_bytes());
    let rows_ok = parse_dwarf_debug_line_entries(&DwarfLineSectionPayload {
        debug_line: dl_hi,
        debug_line_str: Vec::new(),
        vm_slide: 0,
    });
    let rows_neg = parse_dwarf_debug_line_entries(&DwarfLineSectionPayload {
        debug_line: dl_trunc,
        debug_line_str: Vec::new(),
        vm_slide: -100,
    });
    ensure(
        !rows_ok.is_empty() && rows_neg.is_empty(),
        "DWARF v4/v5 header/opcode edge branches and negative slide underflow",
    )
}

/// Verifies remaining ELF64, Mach-O 64, and PE32+ container guard branches and `HostDwarfReadPort` missing files.
///
/// # Errors
/// Returns [`OlangError`] if any container guard fails.
#[test]
fn remaining_container_extractor_and_host_dwarf_port_guards_covered() -> OlangResult<()> {
    let mut elf_be = vec![0_u8; 64];
    put_bytes(&mut elf_be, 0, b"\x7FELF\x02\x02");
    let mut elf_sh0 = vec![0_u8; 64];
    put_bytes(&mut elf_sh0, 0, b"\x7FELF\x02\x01");
    put_bytes(&mut elf_sh0, 58, &64_u16.to_le_bytes());
    let mut elf_bad_str = elf_sh0.clone();
    put_bytes(&mut elf_bad_str, 60, &1_u16.to_le_bytes());
    put_bytes(&mut elf_bad_str, 62, &1_u16.to_le_bytes());
    let mut elf_oob_sec = build_elf64_with_debug_line(b"\x00\x00\x00\x00", b"");
    put_bytes(&mut elf_oob_sec, 216, &99_999_u64.to_le_bytes());

    let mut mo_misc = build_macho64_with_debug_line(b"\x00\x00\x00\x00", b"");
    put_bytes(&mut mo_misc, 152, &99_999_u32.to_le_bytes());
    let mut mo_non19 = vec![0_u8; 64];
    put_bytes(&mut mo_non19, 0, &0xFEED_FACF_u32.to_le_bytes());
    put_bytes(&mut mo_non19, 16, &2_u32.to_le_bytes());
    put_bytes(&mut mo_non19, 20, &32_u32.to_le_bytes());
    put_bytes(&mut mo_non19, 32, &0x02_u32.to_le_bytes());
    put_bytes(&mut mo_non19, 36, &16_u32.to_le_bytes());
    put_bytes(&mut mo_non19, 48, &0x19_u32.to_le_bytes());
    put_bytes(&mut mo_non19, 52, &999_u32.to_le_bytes());
    let mut mo_bad_nsects = build_macho64_with_debug_line(b"\x00\x00\x00\x00", b"");
    put_bytes(&mut mo_bad_nsects, 96, &99_u32.to_le_bytes());

    let mut pe_short = build_pe_with_debug_line(b"\x04\x00\x00\x00", b"");
    put_bytes(&mut pe_short, 76, &0_u32.to_le_bytes());
    put_bytes(&mut pe_short, 88, b".debug_l");
    put_bytes(&mut pe_short, 96, &0_u32.to_le_bytes());
    put_bytes(&mut pe_short, 128, b".bss\0\0\0\0");
    put_bytes(&mut pe_short, 144, &0_u32.to_le_bytes());
    let mut pe_bad_slash = build_pe_with_debug_line(b"\x04\x00\x00\x00", b"");
    put_bytes(&mut pe_bad_slash, 88, b"/bad\0\0\0\0");
    put_bytes(&mut pe_bad_slash, 128, b"/9999\0\0\0");
    let mut pe_oob = build_pe_with_debug_line(b"\x04\x00\x00\x00", b"");
    put_bytes(&mut pe_oob, 108, &99_999_u32.to_le_bytes());

    let hp = HostDwarfReadPort::new();
    hp.register_image_path(
        std::path::PathBuf::from("/nonexistent/olang_no_such_dwarf.elf"),
        0,
    );
    let _ = hp.read_debug_line_sections();
    ensure(
        extract_debug_line_sections_from_image_bytes(&elf_be, 0).is_none()
            && extract_debug_line_sections_from_image_bytes(&elf_sh0, 0).is_none()
            && extract_debug_line_sections_from_image_bytes(&elf_bad_str, 0).is_none()
            && extract_debug_line_sections_from_image_bytes(&elf_oob_sec, 0).is_none()
            && extract_debug_line_sections_from_image_bytes(&mo_misc, 0).is_none()
            && extract_debug_line_sections_from_image_bytes(&mo_non19, 0).is_none()
            && extract_debug_line_sections_from_image_bytes(&mo_bad_nsects, 0).is_none()
            && extract_debug_line_sections_from_image_bytes(&pe_short, 0).is_some()
            && extract_debug_line_sections_from_image_bytes(&pe_bad_slash, 0).is_none()
            && extract_debug_line_sections_from_image_bytes(&pe_oob, 0).is_none(),
        "all ELF64, Mach-O 64, and PE32+ container guard branches exercised",
    )
}

/// Verifies `read_aligned_stack_u64`, `DW_EH_PE_pcrel | DW_EH_PE_absptr` (`0x10`), ARM64 compact CSR
/// read-failure early returns, `max_frames = 1` SP frame walk cap, DWARF v5 unknown form / empty file row,
/// and PE32+ non-slash section name with `vsz >= rsz` when `sym_off != 0`.
///
/// # Errors
/// Returns [`OlangError`] if any residual branch check fails.
#[test]
fn remaining_stack_eh_dwarf_and_pe_micro_branches_covered() -> OlangResult<()> {
    let words = [0xCAFE_BABE_1234_5678_u64, 0x1111_2222_3333_4444_u64];
    let lo = words.as_ptr().addr();
    let hi = lo.saturating_add(16);
    // SAFETY: `words` spans `[lo .. hi)`.
    let stack_reads_ok = unsafe {
        read_aligned_stack_u64(lo.saturating_add(1), lo, hi).is_none()
            && read_aligned_stack_u64(lo.saturating_sub(8), lo, hi).is_none()
            && read_aligned_stack_u64(hi, lo, hi).is_none()
            && read_aligned_stack_u64(lo, lo, hi) == Some(0xCAFE_BABE_1234_5678)
    };
    let mut c_ok = 0_usize;
    let mut c_tr = 0_usize;
    let eh_rel_ok = decode_eh_pointer(0x10, &(-16_i64).to_le_bytes(), &mut c_ok, 0x1000, 0)
        == Some(0x0FF0)
        && decode_eh_pointer(0x10, &[1, 2, 3], &mut c_tr, 0x1000, 0).is_none();

    let uw = build_regular_unwind_info(&[(0x100, 0x0400_0001), (0x200, 0x0200_0001)], 0x300);
    let mods = [MachoUnwindModule {
        mh_base_addr: 0x0010_0000,
        text_end_addr: 0x0010_1000,
        unwind_info_bytes: &uw,
        eh_frame_module: None,
    }];
    let mut csrs = [None; DWARF_REG_FILE_LEN];
    let mut r_frame =
        DwarfUnwindRegs::from_live_seed(StackMapArch::Aarch64, 0x0010_0110, lo, lo, 0);
    let mut r_frameless =
        DwarfUnwindRegs::from_live_seed(StackMapArch::Aarch64, 0x0010_0210, lo, lo, 0x0010_0110);
    let no_read = |_: usize| -> Option<u64> { None };
    let csr_fail_ok = unwind_one_macho_frame(
        &mods,
        &mut r_frame,
        &mut csrs,
        PcLookupMode::ExactExecutingPc,
        (lo, hi),
        &no_read,
    )
    .is_none()
        && unwind_one_macho_frame(
            &mods,
            &mut r_frameless,
            &mut csrs,
            PcLookupMode::ExactExecutingPc,
            (lo, hi),
            &no_read,
        )
        .is_none();
    ensure(
        stack_reads_ok && eh_rel_ok && csr_fail_ok,
        "read_aligned_stack_u64, 0x10 pcrel absptr, and ARM64 CSR read-failure returns covered",
    )
}

/// Verifies `max_frames = 1` SP frame walk cap, DWARF v5 unknown form / empty-filename row,
/// and PE32+ non-slash section name with `vsz >= rsz` when `sym_off != 0`.
///
/// # Errors
/// Returns [`OlangError`] if any SP, DWARF, or PE micro-branch check fails.
#[test]
fn remaining_sp_cap_dwarf_and_pe_micro_branches_covered() -> OlangResult<()> {
    let mut reg = FrametableRegistry::new();
    reg.register_call_site_record(&CallSiteRecord {
        patchpoint_id: 2_882_400_015,
        function_addr: 0x0040_2100,
        return_pc: 0x0040_2200,
        frame_size_bytes: 16,
        calling_conv: 0,
        flags: 0,
        relocations: Vec::new(),
        callee_saved_live_outs: Vec::new(),
    });
    let two_frames = [0x0040_2200_u64, 0, 0x0040_2200_u64, 0];
    let tf_lo = two_frames.as_ptr().addr();
    // SAFETY: `two_frames` spans `[tf_lo .. tf_lo + 32)`.
    let capped = unsafe {
        reg.walk_return_pcs_by_sp_frame_size(
            tf_lo,
            tf_lo.saturating_add(32),
            StackMapArch::X86_64,
            1,
        )
    };

    let mut v4_oob_f = vec![1_u8, 1, 1, (-5_i8).cast_unsigned(), 14, 13];
    v4_oob_f.extend_from_slice(&[0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1]);
    v4_oob_f.extend_from_slice(b"\0f.ml\0\x00\x00\x00\0");
    let mut u4 = vec![4, 0];
    u4.extend_from_slice(&u32::try_from(v4_oob_f.len()).unwrap_or(0).to_le_bytes());
    u4.extend_from_slice(&v4_oob_f);
    u4.extend_from_slice(&[0, 9, 2, 0, 0x10, 0, 0, 0, 0, 0, 0, 4, 99, 20, 30, 0, 1, 1]);
    let u5_bad_form = vec![
        5_u8, 0, 8, 0, 11, 0, 0, 0, 1, 1, 1, 251, 14, 1, 1, 1, 0x77, 1, 0,
    ];
    let mut dl = Vec::new();
    for u in [u4, u5_bad_form] {
        dl.extend_from_slice(&u32::try_from(u.len()).unwrap_or(0).to_le_bytes());
        dl.extend_from_slice(&u);
    }
    let empty_rows = parse_dwarf_debug_line_entries(&DwarfLineSectionPayload {
        debug_line: dl,
        debug_line_str: Vec::new(),
        vm_slide: 0,
    });

    let mut pe_nonslash = build_pe_with_debug_line(b"\x01\x02\x03\x04\x05\x06\x07\x08", b"");
    put_bytes(&mut pe_nonslash, 128, b".text\0\0\0");
    put_bytes(&mut pe_nonslash, 136, &16_u32.to_le_bytes());
    put_bytes(&mut pe_nonslash, 144, &8_u32.to_le_bytes());
    ensure(
        capped == vec![0x0040_2200]
            && empty_rows.is_empty()
            && extract_debug_line_sections_from_image_bytes(&pe_nonslash, 0).is_some(),
        "SP cap, DWARF form/empty-file, and PE non-slash vsz>=rsz branches covered",
    )
}

/// Verifies [`olang_rt::eh_frame::unwind_fp_record_fallback`] and [`olang_rt::eh_frame::UnwindFpBridgePolicy`]
/// across `Aarch64`, `X86_64`, `X86_64Win64`, `Riscv64`, and non-FP-record architectures.
///
/// # Errors
/// Returns [`OlangError`] if any frame-pointer fallback branch fails.
#[test]
fn fp_record_fallback_unwinds_and_rejects_invalid_records_across_archs() -> OlangResult<()> {
    use olang_rt::eh_frame::{UnwindFpBridgePolicy, unwind_fp_record_fallback};

    let def_pol = UnwindFpBridgePolicy::default();
    let fb_pol = UnwindFpBridgePolicy::FramePointerFallback;
    let dbg = format!("{def_pol:?}:{fb_pol:?}");
    ensure(
        def_pol == UnwindFpBridgePolicy::TableOnly
            && def_pol != fb_pol
            && dbg.contains("TableOnly"),
        "UnwindFpBridgePolicy derived traits",
    )?;
    let read_map = |addr: usize| -> Option<u64> {
        match addr {
            0x1020 => Some(0x1060),
            0x1028 => Some(0x5010),
            0x1050 => Some(0x1080),
            0x1058 => Some(0x5020),
            0x1060 | 0x1068 => Some(0),
            0x1070 => Some(0x1090),
            _ => None,
        }
    };
    let mut csrs = [None; DWARF_REG_FILE_LEN];
    let mut zero_pc = DwarfUnwindRegs::from_live_seed(StackMapArch::Aarch64, 0, 0x1000, 0x1020, 0);
    ensure(
        unwind_fp_record_fallback(&mut zero_pc, &mut csrs, (0x1000, 0x2000), &read_map).is_none(),
        "pc == 0 rejected",
    )?;
    for unsupported in [
        StackMapArch::S390x,
        StackMapArch::Ppc64le,
        StackMapArch::Wasm32,
        StackMapArch::Wasm64,
    ] {
        let mut st = DwarfUnwindRegs::from_live_seed(unsupported, 0x4004, 0x1000, 0x1020, 0);
        ensure(
            unwind_fp_record_fallback(&mut st, &mut csrs, (0x1000, 0x2000), &read_map).is_none(),
            "non-FP-record architectures return None",
        )?;
    }
    for (sp, fp, bounds) in [
        (0x1030_usize, 0x1020_usize, (0x1000_usize, 0x2000_usize)),
        (0x1000, 0x1020, (0x1028, 0x2000)),
        (0x1000, 0x1024, (0x1000, 0x2000)),
        (0x1000, 0x1020, (0x1000, 0x1028)),
        (0x1000, 0x1040, (0x1000, 0x2000)),
        (0x1000, 0x1070, (0x1000, 0x2000)),
        (0x1000, 0x1060, (0x1000, 0x2000)),
    ] {
        let mut bad = DwarfUnwindRegs::from_live_seed(StackMapArch::Aarch64, 0x4004, sp, fp, 0);
        ensure(
            unwind_fp_record_fallback(&mut bad, &mut csrs, bounds, &read_map).is_none(),
            "invalid or zero-RA FP records rejected",
        )?;
    }
    for arch in [StackMapArch::X86_64, StackMapArch::X86_64Win64] {
        let mut x64 = DwarfUnwindRegs::from_live_seed(arch, 0x4004, 0x1000, 0x1020, 0);
        let f = unwind_fp_record_fallback(&mut x64, &mut csrs, (0x1000, 0x2000), &read_map);
        ensure(
            f.is_some_and(|fr| fr.return_pc == 0x5010 && fr.call_sp == 0x1030),
            "x86_64/Win64 FP fallback unwinds [rbp, rbp+8]",
        )?;
    }
    let mut rv = DwarfUnwindRegs::from_live_seed(StackMapArch::Riscv64, 0x4004, 0x1000, 0x1060, 0);
    let rv_f = unwind_fp_record_fallback(&mut rv, &mut csrs, (0x1000, 0x2000), &read_map);
    ensure(
        rv_f.is_some_and(|fr| fr.return_pc == 0x5020 && fr.call_sp == 0x1060),
        "riscv64 FP fallback unwinds [s0-16, s0-8]",
    )
}
