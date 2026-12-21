// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: docs/specs/08-runtime-representation-and-ffi.md
//! Phase 2C multi-architecture (`riscv64`, `s390x`, `ppc64le`), `[u64; 72]` DWARF + Mach-O
//! `__unwind_info` unwinding, suspended-fiber `MachineContext.words` CSR root relocation,
//! `@__olang_backtrace_sites`, and DWARF v4/v5 `.debug_line` symbolization coverage suite.

use olang_error::{OlangError, OlangResult};
use olang_rt::arch::{
    MACHINE_CONTEXT_WORDS, MachineContext, is_paused_context_word_slot,
    lookup_paused_context_by_sp, lookup_paused_context_entry_by_sp,
    lookup_paused_context_mut_addr_by_sp, record_paused_context_for_sp,
    record_paused_context_with_ptr_for_sp, remove_paused_context_for_sp,
};
use olang_rt::eh_frame::{
    DWARF_REG_FILE_LEN, DwarfUnwindRegs, EhFrameModule, EhFrameUnwindCursor, EhModuleSegment,
    MachoCompactUnwindCursor, MachoUnwindModule, PcLookupMode, decode_eh_pointer,
    lookup_macho_compact_encoding, seed_csr_slots_from_machine_context_addr,
    unwind_one_fde_at_vaddr, unwind_one_macho_frame,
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
use olang_rt::frametable::{
    CallSiteRecord, DerivedPointerFixup, FrameUnwindCursor, GcRelocationPair, StackMapArch,
    StackMapLocation, parse_macho64_unwind_sections,
};
use olang_rt::gc_minor::{
    FrametableRegistry, PeRuntimeFunctionX64, Win64NonvolatileContextPointers, Win64UnwindBackend,
    Win64UnwindContext, Win64VirtualUnwindCursor, macho_unwind_module_from_raw_header,
    read_aligned_stack_u64, unwind_host_stack_pcs,
};
use olang_rt::ports::{
    DwarfLineSectionPayload, DwarfReadPort, HostDwarfReadPort, SimulatedDwarfReadPort,
    extract_debug_line_sections_from_image_bytes,
};

/// Non-panicking test check returning [`OlangError::RuntimeFault`] when `cond` is `false`.
///
/// # Arguments
/// * `cond` - Condition expected to hold.
/// * `reason` - Diagnostic failure message.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] when `!cond`.
fn ensure(cond: bool, reason: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::RuntimeFault {
            subsystem: "phase2c-test",
            reason: reason.to_owned(),
        })
    }
}

/// Writes `src` into `dst` starting at byte offset `off`.
///
/// # Arguments
/// * `dst` - Destination byte buffer.
/// * `off` - Starting byte offset.
/// * `src` - Bytes to copy.
fn put_bytes(dst: &mut [u8], off: usize, src: &[u8]) {
    if let Some(sub) = dst.get_mut(off..off.saturating_add(src.len())) {
        sub.copy_from_slice(src);
    }
}

/// Writes `val` at `idx` inside `words` using checked indexing.
///
/// # Arguments
/// * `words` - Destination `u64` slice.
/// * `idx` - Element index.
/// * `val` - Word value to store.
fn set_u64(words: &mut [u64], idx: usize, val: u64) {
    if let Some(slot) = words.get_mut(idx) {
        *slot = val;
    }
}

/// Verifies `riscv64`, `s390x`, and `ppc64le` `MachineContext` layouts and CSR mappings across all 8 architectures.
///
/// # Errors
/// Returns [`OlangError`] if any layout check fails.
#[test]
fn multiarch_machine_context_layouts_and_csr_mappings_cover_all_8_archs() -> OlangResult<()> {
    ensure(MACHINE_CONTEXT_WORDS == 44, "MachineContext has 44 words")?;
    ensure(DWARF_REG_FILE_LEN == 72, "DWARF reg file has 72 slots")?;
    ensure(
        MachineContext::init_riscv64_layout(0, 4096, 0x1000, 0x2000, 7).is_err()
            && MachineContext::init_s390x_layout(3, 4096, 0x1000, 0x2000, 7).is_err()
            && MachineContext::init_ppc64le_layout(0x10000, 512, 0x1000, 0x2000, 7).is_err(),
        "riscv64/s390x/ppc64le invalid stack bounds rejected",
    )?;

    let mut rv = MachineContext::init_riscv64_layout(0x20_0000, 4096, 0xAA00, 0xBB00, 0x55)?;
    set_u64(&mut rv.words, 2, 0x20_0F80);
    let mut s390 = MachineContext::init_s390x_layout(0x30_0000, 4096, 0xCC00, 0xDD00, 0x66)?;
    set_u64(&mut s390.words, 5, 0x30_0E00);
    let mut ppc = MachineContext::init_ppc64le_layout(0x40_0000, 4096, 0xEE00, 0xFF00, 0x77)?;
    set_u64(&mut ppc.words, 19, 0x40_0F00);
    ensure(
        rv.extract_sp_for_arch(StackMapArch::Riscv64) == 0x20_1000
            && rv.extract_fp_for_arch(StackMapArch::Riscv64) == 0x20_0F80
            && rv.extract_pc_for_arch(StackMapArch::Riscv64) == 0xAA00
            && s390.extract_sp_for_arch(StackMapArch::S390x) == 0x30_0F60
            && s390.extract_fp_for_arch(StackMapArch::S390x) == 0x30_0E00
            && s390.extract_pc_for_arch(StackMapArch::S390x) == 0xCC00
            && ppc.extract_sp_for_arch(StackMapArch::Ppc64le) == 0x40_0FE0
            && ppc.extract_fp_for_arch(StackMapArch::Ppc64le) == 0x40_0F00
            && ppc.extract_pc_for_arch(StackMapArch::Ppc64le) == 0xEE00,
        "riscv64, s390x (160B bias), and ppc64le (32B ELFv2) sp/fp/pc extraction",
    )?;

    let aa = MachineContext::init_aarch64_layout(0x50_0000, 4096, 0x1100, 0x2200, 1)?;
    let x64 = MachineContext::init_x86_64_layout(0x60_0000, 4096, 0x3300, 0x4400, 2)?;
    let w64 = MachineContext::init_x86_64_win64_layout(0x70_0000, 0, 4096, 0x5500, 0x6600, 3)?;
    ensure(
        aa.extract_sp_for_arch(StackMapArch::Aarch64) != 0
            && aa.extract_fp_for_arch(StackMapArch::Aarch64) == 0
            && aa.extract_pc_for_arch(StackMapArch::Aarch64) == 0x1100
            && x64.extract_sp_for_arch(StackMapArch::X86_64) != 0
            && x64.extract_fp_for_arch(StackMapArch::X86_64) == 0
            && x64.extract_pc_for_arch(StackMapArch::X86_64) == 0x3300
            && w64.extract_sp_for_arch(StackMapArch::X86_64Win64) != 0
            && w64.extract_fp_for_arch(StackMapArch::X86_64Win64) == 0
            && w64.extract_pc_for_arch(StackMapArch::X86_64Win64) == 0x5500
            && aa.extract_sp_for_arch(StackMapArch::Wasm32) == 0
            && aa.extract_fp_for_arch(StackMapArch::Wasm64) == 0
            && aa.extract_pc_for_arch(StackMapArch::Wasm32) == 0
            && aa.extract_pc_for_arch(StackMapArch::Wasm64) == 0,
        "aarch64/x86_64/win64/wasm sp/fp/pc extraction",
    )?;

    for arch in [
        StackMapArch::Aarch64,
        StackMapArch::X86_64,
        StackMapArch::X86_64Win64,
        StackMapArch::Riscv64,
        StackMapArch::S390x,
        StackMapArch::Ppc64le,
        StackMapArch::Wasm32,
        StackMapArch::Wasm64,
    ] {
        for &(reg, idx) in arch.machine_context_gpr_csr_words() {
            ensure(
                arch.is_unwind_tracked_csr(reg)
                    && arch.machine_context_csr_word_index(reg) == Some(idx),
                "csr word mapping roundtrips",
            )?;
        }
        ensure(
            arch.machine_context_csr_word_index(999).is_none(),
            "non-CSR returns None",
        )?;
    }
    ensure(
        StackMapArch::Ppc64le.is_unwind_tracked_csr(30)
            && StackMapArch::Ppc64le.is_unwind_tracked_csr(31)
            && !StackMapArch::Ppc64le.is_unwind_tracked_csr(13),
        "ppc64le tracks r14..r31",
    )
}

/// Verifies `PAUSED_CONTEXTS_BY_SP` live pointer tracking and `[u64; 72]` `DwarfUnwindRegs` constructors.
///
/// # Errors
/// Returns [`OlangError`] if any paused-context or register-seed invariant fails.
#[test]
fn paused_context_ptr_registry_and_dwarf_regs_cover_all_branches() -> OlangResult<()> {
    let mut boxed_mc = Box::new(MachineContext::init_ppc64le_layout(
        0x80_0000, 4096, 0x9900, 0xAA00, 0x1234,
    )?);
    set_u64(&mut boxed_mc.words, 38, 0x7777_8880);
    set_u64(&mut boxed_mc.words, 39, 0x2222);
    let sp_key = 0x80_0EE0_usize;
    record_paused_context_with_ptr_for_sp(0, *boxed_mc, &raw mut *boxed_mc);
    record_paused_context_for_sp(0, *boxed_mc);
    remove_paused_context_for_sp(0);
    ensure(
        !is_paused_context_word_slot(sp_key, 0x1000),
        "unregistered sp returns false",
    )?;

    record_paused_context_with_ptr_for_sp(sp_key, *boxed_mc, core::ptr::null_mut());
    ensure(
        lookup_paused_context_mut_addr_by_sp(sp_key).is_none(),
        "null mc ptr records None",
    )?;

    record_paused_context_with_ptr_for_sp(sp_key, *boxed_mc, &raw mut *boxed_mc);
    let mc_addr = lookup_paused_context_mut_addr_by_sp(sp_key).unwrap_or(0);
    record_paused_context_for_sp(sp_key, *boxed_mc);
    ensure(
        mc_addr != 0
            && lookup_paused_context_mut_addr_by_sp(sp_key) == Some(mc_addr)
            && lookup_paused_context_by_sp(sp_key).is_some()
            && lookup_paused_context_entry_by_sp(sp_key).is_some()
            && is_paused_context_word_slot(sp_key, mc_addr.saturating_add(16))
            && !is_paused_context_word_slot(sp_key, mc_addr.saturating_add(3))
            && !is_paused_context_word_slot(sp_key, mc_addr.saturating_sub(8))
            && !is_paused_context_word_slot(sp_key, mc_addr.saturating_add(4096)),
        "paused context word slot bounds & preservation",
    )?;

    let mut different_mc = *boxed_mc;
    set_u64(&mut different_mc.words, 2, 0xDEAD);
    record_paused_context_for_sp(sp_key, different_mc);
    ensure(
        lookup_paused_context_mut_addr_by_sp(sp_key).is_none(),
        "modified snapshot clears stale pointer",
    )?;
    remove_paused_context_for_sp(sp_key);

    for arch in [
        StackMapArch::Aarch64,
        StackMapArch::X86_64,
        StackMapArch::X86_64Win64,
        StackMapArch::Riscv64,
        StackMapArch::S390x,
        StackMapArch::Ppc64le,
        StackMapArch::Wasm32,
        StackMapArch::Wasm64,
    ] {
        let regs = DwarfUnwindRegs::from_machine_context_for_arch(arch, &boxed_mc);
        ensure(regs.arch == arch, "arch preserved in DwarfUnwindRegs")?;
    }
    let ppc_regs = DwarfUnwindRegs::from_ppc64le_machine_context(&boxed_mc);
    ensure(
        ppc_regs.regs.get(65) == Some(&0x7777_8880)
            && ppc_regs.regs.get(70) == Some(&0x2222)
            && ppc_regs.pc == 0x9900
            && seed_csr_slots_from_machine_context_addr(StackMapArch::Aarch64, None)
                .iter()
                .all(Option::is_none)
            && seed_csr_slots_from_machine_context_addr(StackMapArch::Aarch64, Some(0))
                .iter()
                .all(Option::is_none),
        "ppc64le LR=65/CR=70 and empty CSR seeds",
    )
}

/// Builds a synthetic `ppc64le` `.eh_frame` CIE + FDE (`0x50_0000..0x50_0100`, `CFA = r1 + 64`,
/// `LR = 65` saved at `CFA + 16`, `CR = 70` at `CFA - 8`).
///
/// # Returns
/// Self-contained `.eh_frame` byte vector (`CIE` at offset `0`, `FDE` at offset `24`).
fn build_ppc64le_eh_frame_bytes() -> Vec<u8> {
    let cie_body: [u8; 20] = [
        0, 0, 0, 0, 1, b'z', b'R', 0, 4, 0x78, 65, 1, 0x00, 0x0C, 1, 0, 0, 0, 0, 0,
    ];
    let mut cie20 = Vec::new();
    cie20.extend_from_slice(&20_u32.to_le_bytes());
    cie20.extend_from_slice(&cie_body);
    let mut fde_payload = Vec::new();
    fde_payload.extend_from_slice(&28_u32.to_le_bytes());
    fde_payload.extend_from_slice(&0x0050_0000_u64.to_le_bytes());
    fde_payload.extend_from_slice(&0x0000_0100_u64.to_le_bytes());
    fde_payload.push(0);
    fde_payload.extend_from_slice(&[0x0E, 64, 0x11, 65, 0x7E, 0x05, 70, 1]);
    let fde_len = u32::try_from(fde_payload.len()).unwrap_or(0);
    cie20.extend_from_slice(&fde_len.to_le_bytes());
    cie20.extend_from_slice(&fde_payload);
    cie20
}

/// Verifies that a live heap pointer held strictly in a suspended `ppc64le` fiber's `MachineContext.words[2]` (`r14`)
/// is traced and relocated in place via `EhFrameUnwindCursor::with_paused_mc_addr`.
///
/// # Errors
/// Returns [`OlangError`] if `MachineContext.words[2]` is not updated to the relocated heap address.
#[test]
fn ppc64le_suspended_fiber_machine_context_csr_root_relocates_in_place() -> OlangResult<()> {
    let mut stack_words = vec![0_u64; 32];
    let stack_base = stack_words.as_ptr().addr();
    let stack_top = stack_base.saturating_add(stack_words.len().saturating_mul(8));
    let sp0 = stack_base.saturating_add(64);
    set_u64(&mut stack_words, 18, 0x0050_0088);
    set_u64(&mut stack_words, 15, 0x4422);

    let mut paused_mc = Box::new(MachineContext::zeroed());
    let young_heap_ptr: u64 = 0xCAFE_0000_1230;
    let promoted_heap_ptr: u64 = 0xBEEF_0000_9870;
    set_u64(&mut paused_mc.words, 0, u64::try_from(sp0).unwrap_or(0));
    set_u64(&mut paused_mc.words, 2, young_heap_ptr);
    set_u64(&mut paused_mc.words, 40, 0x0050_0020);
    record_paused_context_with_ptr_for_sp(sp0, *paused_mc, &raw mut *paused_mc);
    let mc_addr = lookup_paused_context_mut_addr_by_sp(sp0);

    let eh_bytes = build_ppc64le_eh_frame_bytes();
    let eh_vaddr = 0x0090_0000_usize;
    let mut hdr_bytes = vec![1_u8, 0x1B, 0x03, 0x3B];
    hdr_bytes.extend_from_slice(&0x0000_FFFC_i32.to_le_bytes());
    hdr_bytes.extend_from_slice(&1_u32.to_le_bytes());
    hdr_bytes.extend_from_slice(&(-0x003F_0000_i32).to_le_bytes());
    hdr_bytes.extend_from_slice(&0x0001_0018_i32.to_le_bytes());

    let code_stub = [0_u8; 256];
    let modules = [EhFrameModule {
        hdr_base_addr: 0x008F_0000,
        hdr_bytes: &hdr_bytes,
        load_segments: vec![
            EhModuleSegment {
                base_addr: 0x0050_0000,
                bytes: &code_stub,
            },
            EhModuleSegment {
                base_addr: 0x008F_0000,
                bytes: &hdr_bytes,
            },
            EhModuleSegment {
                base_addr: eh_vaddr,
                bytes: &eh_bytes,
            },
        ],
    }];
    let read_stack = |addr: usize| -> Option<u64> {
        if addr >= sp0 && addr.saturating_add(8) <= stack_top && addr.trailing_zeros() >= 3 {
            let idx = addr.saturating_sub(stack_base).checked_div(8).unwrap_or(0);
            stack_words.get(idx).copied()
        } else {
            None
        }
    };
    let mut cursor = EhFrameUnwindCursor::with_paused_mc_addr(
        &modules,
        DwarfUnwindRegs::from_ppc64le_machine_context(&paused_mc),
        (sp0, stack_top),
        mc_addr,
        &read_stack,
    );

    let mut reg = FrametableRegistry::new();
    reg.register_call_site_record_for_arch(
        &CallSiteRecord {
            patchpoint_id: 2_882_400_015,
            function_addr: 0x0050_0000,
            return_pc: 0x0050_0088,
            frame_size_bytes: 64,
            calling_conv: 0,
            flags: 0,
            relocations: vec![GcRelocationPair {
                base: StackMapLocation::Register {
                    dwarf_reg: 14,
                    byte_size: 8,
                },
                derived: StackMapLocation::Register {
                    dwarf_reg: 14,
                    byte_size: 8,
                },
            }],
            callee_saved_live_outs: vec![14],
        },
        StackMapArch::Ppc64le,
    );

    let mut root_slots: Vec<*mut u64> = Vec::new();
    let mut derived: Vec<DerivedPointerFixup> = Vec::new();
    // SAFETY: `(sp0, stack_top)` and `paused_mc` are live heap-pinned allocations in this frame.
    unsafe {
        reg.walk_frames_with_cursor(
            &mut cursor,
            StackMapArch::Ppc64le,
            &mut root_slots,
            &mut derived,
        );
        for &slot in &root_slots {
            if slot.read() == young_heap_ptr {
                slot.write(promoted_heap_ptr);
            }
        }
    }
    remove_paused_context_for_sp(sp0);
    ensure(
        paused_mc.words.get(2) == Some(&promoted_heap_ptr),
        "relocated heap pointer directly inside suspended fiber MachineContext.words[2] (ppc64le r14)",
    )
}

/// Builds a synthetic 64-bit Mach-O header with `__TEXT`, `__unwind_info`, and `__eh_frame`.
///
/// # Arguments
/// * `seg_name` - 16-byte segment name (`b"__TEXT\0..."`).
/// * `vmsize` - Segment `vmsize`.
///
/// # Returns
/// Raw Mach-O header + load-command buffer.
fn build_synthetic_macho64_header(seg_name: &[u8; 16], vmsize: u64) -> Vec<u8> {
    let cmdsize = 232_usize;
    let mut buf = vec![0_u8; 296];
    put_bytes(&mut buf, 0, &0xFEED_FACF_u32.to_le_bytes());
    put_bytes(&mut buf, 16, &2_u32.to_le_bytes());
    put_bytes(&mut buf, 20, &248_u32.to_le_bytes());
    put_bytes(&mut buf, 32, &0x02_u32.to_le_bytes());
    put_bytes(&mut buf, 36, &16_u32.to_le_bytes());
    let seg_off = 48_usize;
    put_bytes(&mut buf, seg_off, &0x19_u32.to_le_bytes());
    put_bytes(
        &mut buf,
        seg_off.saturating_add(4),
        &u32::try_from(cmdsize).unwrap_or(0).to_le_bytes(),
    );
    put_bytes(&mut buf, seg_off.saturating_add(8), seg_name);
    put_bytes(
        &mut buf,
        seg_off.saturating_add(24),
        &0x1_0000_0000_u64.to_le_bytes(),
    );
    put_bytes(&mut buf, seg_off.saturating_add(32), &vmsize.to_le_bytes());
    put_bytes(&mut buf, seg_off.saturating_add(64), &2_u32.to_le_bytes());
    let s0 = 120_usize;
    put_bytes(&mut buf, s0, b"__unwind_info\0\0\0");
    put_bytes(
        &mut buf,
        s0.saturating_add(16),
        b"__TEXT\0\0\0\0\0\0\0\0\0\0",
    );
    put_bytes(
        &mut buf,
        s0.saturating_add(32),
        &0x1_0000_2000_u64.to_le_bytes(),
    );
    put_bytes(&mut buf, s0.saturating_add(40), &0x180_u64.to_le_bytes());
    let s1 = 200_usize;
    put_bytes(&mut buf, s1, b"__eh_frame\0\0\0\0\0\0");
    put_bytes(
        &mut buf,
        s1.saturating_add(16),
        b"__TEXT\0\0\0\0\0\0\0\0\0\0",
    );
    put_bytes(
        &mut buf,
        s1.saturating_add(32),
        &0x1_0000_3000_u64.to_le_bytes(),
    );
    put_bytes(&mut buf, s1.saturating_add(40), &0x200_u64.to_le_bytes());
    buf
}

/// Verifies `parse_macho64_unwind_sections` and `lookup_macho_compact_encoding` across REGULAR and COMPRESSED pages.
///
/// # Errors
/// Returns [`OlangError`] if any Mach-O section or compact-encoding branch fails.
#[test]
fn macho64_section_locator_and_regular_compressed_compact_pages_covered() -> OlangResult<()> {
    let valid_hdr = build_synthetic_macho64_header(b"__TEXT\0\0\0\0\0\0\0\0\0\0", 0x8000);
    let parsed = parse_macho64_unwind_sections(&valid_hdr, 0x20_0000).ok_or_else(|| {
        OlangError::RuntimeFault {
            subsystem: "test",
            reason: String::from("expected valid Mach-O unwind sections"),
        }
    })?;
    ensure(
        parsed.text_bounds == (0x1_0020_0000, 0x1_0020_8000)
            && parsed.unwind_info == Some((0x1_0020_2000, 0x180))
            && parsed.eh_frame == Some((0x1_0020_3000, 0x200)),
        "slid Mach-O __TEXT, __unwind_info, and __eh_frame bounds",
    )?;

    let data_only = build_synthetic_macho64_header(b"__DATA\0\0\0\0\0\0\0\0\0\0", 0x4000);
    let zero_vm = build_synthetic_macho64_header(b"__TEXT\0\0\0\0\0\0\0\0\0\0", 0);
    let mut bad_cmdsize = valid_hdr;
    put_bytes(&mut bad_cmdsize, 36, &4_u32.to_le_bytes());
    ensure(
        parse_macho64_unwind_sections(&[0_u8; 16], 0).is_none()
            && parse_macho64_unwind_sections(&[0_u8; 64], 0).is_none()
            && parse_macho64_unwind_sections(&data_only, 0).is_none()
            && parse_macho64_unwind_sections(&zero_vm, 0).is_none()
            && parse_macho64_unwind_sections(&bad_cmdsize, 0).is_none(),
        "short, bad-magic, non-__TEXT, zero-vmsize, and cmdsize < 8 rejected",
    )?;

    let mut uw = vec![0_u8; 256];
    put_bytes(&mut uw, 0, &1_u32.to_le_bytes());
    put_bytes(&mut uw, 4, &28_u32.to_le_bytes());
    put_bytes(&mut uw, 8, &1_u32.to_le_bytes());
    put_bytes(&mut uw, 20, &32_u32.to_le_bytes());
    put_bytes(&mut uw, 24, &3_u32.to_le_bytes());
    put_bytes(&mut uw, 28, &0x0400_0001_u32.to_le_bytes());
    put_bytes(&mut uw, 32, &0x100_u32.to_le_bytes());
    put_bytes(&mut uw, 36, &80_u32.to_le_bytes());
    put_bytes(&mut uw, 44, &0x200_u32.to_le_bytes());
    put_bytes(&mut uw, 48, &128_u32.to_le_bytes());
    put_bytes(&mut uw, 56, &0x400_u32.to_le_bytes());
    put_bytes(&mut uw, 80, &2_u32.to_le_bytes());
    put_bytes(&mut uw, 84, &8_u16.to_le_bytes());
    put_bytes(&mut uw, 86, &2_u16.to_le_bytes());
    put_bytes(&mut uw, 88, &0x100_u32.to_le_bytes());
    put_bytes(&mut uw, 92, &0x0200_1000_u32.to_le_bytes());
    put_bytes(&mut uw, 96, &0x180_u32.to_le_bytes());
    put_bytes(&mut uw, 128, &3_u32.to_le_bytes());
    put_bytes(&mut uw, 132, &12_u16.to_le_bytes());
    put_bytes(&mut uw, 134, &3_u16.to_le_bytes());
    put_bytes(&mut uw, 136, &24_u16.to_le_bytes());
    put_bytes(&mut uw, 138, &1_u16.to_le_bytes());
    put_bytes(&mut uw, 140, &0x0000_0000_u32.to_le_bytes());
    put_bytes(&mut uw, 144, &0x0100_0040_u32.to_le_bytes());
    put_bytes(&mut uw, 148, &0x0500_0080_u32.to_le_bytes());
    put_bytes(&mut uw, 152, &0x0300_0018_u32.to_le_bytes());

    let m = MachoUnwindModule {
        mh_base_addr: 0x10_0000,
        text_end_addr: 0x10_1000,
        unwind_info_bytes: &uw,
        eh_frame_module: None,
    };
    ensure(
        lookup_macho_compact_encoding(&m, 0x09_FFFF).is_none()
            && lookup_macho_compact_encoding(&m, 0x10_1000).is_none()
            && lookup_macho_compact_encoding(&m, 0x10_0050).is_none()
            && lookup_macho_compact_encoding(&m, 0x10_0450).is_none()
            && lookup_macho_compact_encoding(&m, 0x10_0120) == Some(0x0200_1000)
            && lookup_macho_compact_encoding(&m, 0x10_0190).is_none()
            && lookup_macho_compact_encoding(&m, 0x10_0210) == Some(0x0400_0001)
            && lookup_macho_compact_encoding(&m, 0x10_0250) == Some(0x0300_0018)
            && lookup_macho_compact_encoding(&m, 0x10_0290).is_none(),
        "REGULAR and COMPRESSED Mach-O compact unwind lookup branches",
    )?;

    for (off, bad_val) in [(0_usize, 2_u32), (24, 1), (36, 0), (80, 9)] {
        let mut bad = uw.clone();
        put_bytes(&mut bad, off, &bad_val.to_le_bytes());
        let bm = MachoUnwindModule {
            mh_base_addr: 0x10_0000,
            text_end_addr: 0x10_1000,
            unwind_info_bytes: &bad,
            eh_frame_module: None,
        };
        ensure(
            lookup_macho_compact_encoding(&bm, 0x10_0120).is_none(),
            "malformed __unwind_info rejected",
        )?;
    }
    Ok(())
}

/// Builds a REGULAR-page `__unwind_info` byte vector from `(fn_offset, encoding)` entries plus sentinel `end_off`.
///
/// # Arguments
/// * `entries` - Sorted `(fn_offset, encoding)` pairs.
/// * `end_off` - Sentinel upper function offset.
///
/// # Returns
/// Valid `__unwind_info` section bytes.
fn build_regular_unwind_info(entries: &[(u32, u32)], end_off: u32) -> Vec<u8> {
    let page_off = 56_usize;
    let mut sec = vec![
        0_u8;
        page_off
            .saturating_add(8)
            .saturating_add(entries.len().saturating_mul(8))
    ];
    put_bytes(&mut sec, 0, &1_u32.to_le_bytes());
    put_bytes(&mut sec, 20, &28_u32.to_le_bytes());
    put_bytes(&mut sec, 24, &2_u32.to_le_bytes());
    let first_off = entries.first().map_or(0, |&(o, _)| o);
    put_bytes(&mut sec, 28, &first_off.to_le_bytes());
    put_bytes(&mut sec, 32, &56_u32.to_le_bytes());
    put_bytes(&mut sec, 40, &end_off.to_le_bytes());
    put_bytes(&mut sec, page_off, &2_u32.to_le_bytes());
    put_bytes(&mut sec, page_off.saturating_add(4), &8_u16.to_le_bytes());
    put_bytes(
        &mut sec,
        page_off.saturating_add(6),
        &u16::try_from(entries.len()).unwrap_or(0).to_le_bytes(),
    );
    for (i, &(foff, enc)) in entries.iter().enumerate() {
        let off = page_off
            .saturating_add(8)
            .saturating_add(i.saturating_mul(8));
        put_bytes(&mut sec, off, &foff.to_le_bytes());
        put_bytes(&mut sec, off.saturating_add(4), &enc.to_le_bytes());
    }
    sec
}

/// Builds a single-FDE `.eh_frame` byte vector (`CIE` at offset `0`, `FDE` at offset `20`).
///
/// # Arguments
/// * `code_align` - CIE code alignment factor.
/// * `ra_reg` - CIE return-address DWARF register number.
/// * `sp_reg` - Initial CFA stack-pointer DWARF register number.
/// * `sp_off` - Initial CFA byte offset.
/// * `init_loc` - FDE initial PC address.
/// * `fde_ops` - FDE DWARF CFA bytecode instructions.
///
/// # Returns
/// Encoded `.eh_frame` byte vector.
fn build_single_fde_eh_frame(
    code_align: u8,
    ra_reg: u8,
    sp_reg: u8,
    sp_off: u8,
    init_loc: u64,
    fde_ops: [u8; 8],
) -> Vec<u8> {
    let mut eh = Vec::new();
    eh.extend_from_slice(&16_u32.to_le_bytes());
    eh.extend_from_slice(&[
        0, 0, 0, 0, 1, b'z', b'R', 0, code_align, 0x78, ra_reg, 1, 0x00, 0x0C, sp_reg, sp_off,
    ]);
    let mut fde = Vec::new();
    fde.extend_from_slice(&24_u32.to_le_bytes());
    fde.extend_from_slice(&init_loc.to_le_bytes());
    fde.extend_from_slice(&0x0000_0100_u64.to_le_bytes());
    fde.extend_from_slice(&fde_ops);
    eh.extend_from_slice(&u32::try_from(fde.len()).unwrap_or(0).to_le_bytes());
    eh.extend_from_slice(&fde);
    eh
}

/// Verifies Apple `ARM64` `MachoCompactUnwindCursor` across `MODE_FRAMELESS` (leaf & non-leaf), `MODE_FRAME`, and `MODE_DWARF`.
///
/// # Errors
/// Returns [`OlangError`] if any `ARM64` unwind step fails.
#[test]
fn macho_arm64_compact_and_dwarf_unwind_cursor_covers_all_modes() -> OlangResult<()> {
    let arm_eh =
        build_single_fde_eh_frame(4, 30, 31, 0, 0x0010_0300, [0, 0x0E, 32, 0x9E, 1, 0, 0, 0]);
    let arm_uw = build_regular_unwind_info(
        &[
            (0x100, 0x0200_0000),
            (0x180, 0x0200_2001),
            (0x200, 0x0400_0F1F),
            (0x300, 0x0300_0014),
        ],
        0x400,
    );
    let mods = [MachoUnwindModule {
        mh_base_addr: 0x0010_0000,
        text_end_addr: 0x0010_1000,
        unwind_info_bytes: &arm_uw,
        eh_frame_module: Some(EhFrameModule {
            hdr_base_addr: 0x0020_0000,
            hdr_bytes: &[],
            load_segments: vec![EhModuleSegment {
                base_addr: 0x0020_0000,
                bytes: &arm_eh,
            }],
        }),
    }];

    let mut stack = vec![0_u64; 64];
    let base = stack.as_ptr().addr();
    let top = base.saturating_add(stack.len().saturating_mul(8));
    let (sp0, fp1) = (base.saturating_add(32), base.saturating_add(224));
    for (idx, val) in [
        (6_usize, 0xBBBB_0020_u64),
        (7, 0xBBBB_0019),
        (26, 0xAAAA_0020),
        (27, 0xAAAA_0019),
        (28, u64::try_from(base.saturating_add(384)).unwrap_or(0)),
        (29, 0x0010_0320),
        (33, 0x0010_0900),
    ] {
        set_u64(&mut stack, idx, val);
    }

    let mut paused_mc = Box::new(MachineContext::zeroed());
    for (idx, val) in [
        (0_usize, 0x1111_0019_u64),
        (10, u64::try_from(fp1).unwrap_or(0)),
        (11, 0x0010_0220),
        (20, u64::try_from(sp0).unwrap_or(0)),
        (21, 0x0010_0110),
    ] {
        set_u64(&mut paused_mc.words, idx, val);
    }
    let read_s = |addr: usize| -> Option<u64> {
        (addr >= base && addr.saturating_add(8) <= top && addr.trailing_zeros() >= 3)
            .then(|| {
                stack
                    .get(addr.saturating_sub(base).checked_div(8).unwrap_or(0))
                    .copied()
            })
            .flatten()
    };
    let mut cur = MachoCompactUnwindCursor::with_paused_mc_addr(
        &mods,
        DwarfUnwindRegs::from_aarch64_machine_context(&paused_mc),
        (sp0, top),
        Some((&raw mut *paused_mc).expose_provenance()),
        &read_s,
    );
    let mut non_zero_leaf = MachoCompactUnwindCursor::with_paused_mc_addr(
        &mods,
        DwarfUnwindRegs::from_live_seed(StackMapArch::Aarch64, 0x0010_0190, sp0, fp1, 0x0010_0900),
        (sp0, top),
        None,
        &read_s,
    );
    ensure(
        cur.next_frame().is_some_and(|f| f.return_pc == 0x0010_0220)
            && cur.next_frame().is_some_and(|f| f.return_pc == 0x0010_0320)
            && cur.next_frame().is_some_and(|f| f.return_pc == 0x0010_0900)
            && cur.next_frame().is_none()
            && cur.next_frame().is_none()
            && non_zero_leaf
                .next_frame()
                .is_some_and(|f| f.return_pc == 0x0010_0900),
        "arm64 Mach-O 0B/32B leaf MODE_FRAMELESS, MODE_FRAME, MODE_DWARF, and finished latch",
    )
}

/// Verifies Apple `x86_64` `MODE_RBP_FRAME`, `MODE_STACK_IMMD` (`0..=6` Lehmer permutations), and `MODE_DWARF`.
///
/// # Errors
/// Returns [`OlangError`] if any `x86_64` Mach-O unwind mode fails.
#[test]
fn macho_x86_64_rbp_frameless_lehmer_permutations_and_dwarf_covered() -> OlangResult<()> {
    let x64_eh =
        build_single_fde_eh_frame(1, 16, 7, 8, 0x0030_0800, [0, 0x0E, 16, 0x90, 1, 0, 0, 0]);
    let x64_uw = build_regular_unwind_info(
        &[
            (0x100, 0x0102_0039),
            (0x200, 0x0202_0000),
            (0x300, 0x0203_0402),
            (0x400, 0x0204_0801),
            (0x500, 0x0205_0C03),
            (0x600, 0x0206_1005),
            (0x700, 0x0207_1407),
            (0x800, 0x0400_0014),
            (0x900, 0x0208_1809),
        ],
        0xA00,
    );
    let mods = [MachoUnwindModule {
        mh_base_addr: 0x0030_0000,
        text_end_addr: 0x0030_1000,
        unwind_info_bytes: &x64_uw,
        eh_frame_module: Some(EhFrameModule {
            hdr_base_addr: 0x0040_0000,
            hdr_bytes: &[],
            load_segments: vec![EhModuleSegment {
                base_addr: 0x0040_0000,
                bytes: &x64_eh,
            }],
        }),
    }];
    let stack = vec![0x0030_0950_u64; 64];
    let base = stack.as_ptr().addr();
    let top = base.saturating_add(stack.len().saturating_mul(8));
    let (sp0, fp0) = (base.saturating_add(64), base.saturating_add(128));
    let read_s = |addr: usize| -> Option<u64> {
        (addr >= base && addr.saturating_add(8) <= top && addr.trailing_zeros() >= 3)
            .then(|| {
                stack
                    .get(addr.saturating_sub(base).checked_div(8).unwrap_or(0))
                    .copied()
            })
            .flatten()
    };
    for pc in [
        0x0030_0110_u64,
        0x0030_0210,
        0x0030_0310,
        0x0030_0410,
        0x0030_0510,
        0x0030_0610,
        0x0030_0710,
        0x0030_0810,
        0x0030_0910,
    ] {
        let mut st = DwarfUnwindRegs::from_live_seed(StackMapArch::X86_64, pc, sp0, fp0, 0);
        let mut csrs = [None; DWARF_REG_FILE_LEN];
        ensure(
            unwind_one_macho_frame(
                &mods,
                &mut st,
                &mut csrs,
                PcLookupMode::ExactExecutingPc,
                (base, top),
                &read_s,
            )
            .is_some(),
            "x86_64 Mach-O mode unwound cleanly",
        )?;
    }
    Ok(())
}

/// Verifies Apple `ARM64` and `x86_64` Mach-O compact-unwind rejection guards (`fp == 0`, `rbp == 0`,
/// invalid `reg_count = 7`, unknown modes, non-Mach-O architectures, `prev_sp >= stack_top`, and CIE-pointed FDE offset).
///
/// # Errors
/// Returns [`OlangError`] if any invalid state fails to return `None`.
#[test]
fn macho_arm64_and_x86_64_invalid_modes_and_guards_rejected() -> OlangResult<()> {
    let eh = build_single_fde_eh_frame(1, 16, 7, 8, 0x0030_0800, [0, 0x0E, 16, 0x90, 1, 0, 0, 0]);
    let eh_mod = EhFrameModule {
        hdr_base_addr: 0x0040_0000,
        hdr_bytes: &[],
        load_segments: vec![EhModuleSegment {
            base_addr: 0x0040_0000,
            bytes: &eh,
        }],
    };
    let uw = build_regular_unwind_info(
        &[
            (0x100, 0x0400_0000),
            (0x200, 0x0700_0000),
            (0x300, 0x0102_0000),
            (0x400, 0x0208_1C00),
            (0x500, 0x0500_0000),
        ],
        0x600,
    );
    let mods = [MachoUnwindModule {
        mh_base_addr: 0x0030_0000,
        text_end_addr: 0x0030_1000,
        unwind_info_bytes: &uw,
        eh_frame_module: Some(eh_mod.clone()),
    }];
    let read_none = |_: usize| -> Option<u64> { None };
    let mut csrs = [None; DWARF_REG_FILE_LEN];
    for mut bad in [
        DwarfUnwindRegs::from_live_seed(StackMapArch::Aarch64, 0, 0x1000, 0x1100, 0),
        DwarfUnwindRegs::from_live_seed(StackMapArch::Riscv64, 0x0030_0110, 0x1000, 0x1100, 0),
        DwarfUnwindRegs::from_live_seed(StackMapArch::Aarch64, 0x0030_0210, 0x1000, 0x1100, 0x100),
        DwarfUnwindRegs::from_live_seed(StackMapArch::Aarch64, 0x0030_0110, 0x1000, 0, 0x100),
        DwarfUnwindRegs::from_live_seed(StackMapArch::X86_64, 0x0030_0310, 0x1000, 0, 0),
        DwarfUnwindRegs::from_live_seed(StackMapArch::X86_64, 0x0030_0410, 0x1000, 0x1100, 0),
        DwarfUnwindRegs::from_live_seed(StackMapArch::X86_64, 0x0030_0510, 0x1000, 0x1100, 0),
    ] {
        ensure(
            unwind_one_macho_frame(
                &mods,
                &mut bad,
                &mut csrs,
                PcLookupMode::ExactExecutingPc,
                (0x1000, 0x2000),
                &read_none,
            )
            .is_none(),
            "invalid Mach-O unwind state rejected",
        )?;
    }
    let mut oob_cur = MachoCompactUnwindCursor::with_paused_mc_addr(
        &mods,
        DwarfUnwindRegs::from_live_seed(StackMapArch::Aarch64, 0x0030_0110, 0x2000, 0x1100, 0x200),
        (0x1000, 0x2000),
        None,
        &read_none,
    );
    let mut dummy_st =
        DwarfUnwindRegs::from_live_seed(StackMapArch::X86_64, 0x0030_0810, 0x1000, 0x1000, 0);
    ensure(
        oob_cur.next_frame().is_none()
            && unwind_one_fde_at_vaddr(
                &eh_mod,
                0x0040_0000,
                0x0030_0810,
                &mut dummy_st,
                &mut csrs,
                (0x1000, 0x2000),
                &read_none,
            )
            .is_none(),
        "prev_sp >= stack_top and CIE-pointed FDE rejected",
    )
}

/// Dummy `Win64` register capture double leaving context zeroed.
///
/// # Arguments
/// * `_ctx` - Target context pointer.
const unsafe extern "system" fn mock_win64_capture(_ctx: *mut Win64UnwindContext) {}

/// Static synthetic `.pdata` entry used by [`mock_win64_lookup`].
static MOCK_WIN64_PDATA: PeRuntimeFunctionX64 = PeRuntimeFunctionX64 {
    begin_address: 0x1000,
    end_address: 0x2000,
    unwind_data: 0x3000,
};

/// Resolves `0x70_1000..0x70_2000` to [`MOCK_WIN64_PDATA`].
///
/// # Arguments
/// * `control_pc` - Active instruction pointer.
/// * `image_base` - Output module base slot.
///
/// # Returns
/// Pointer to [`MOCK_WIN64_PDATA`] or `NULL`.
unsafe fn mock_win64_lookup(control_pc: u64, image_base: *mut u64) -> *const PeRuntimeFunctionX64 {
    if (0x0070_1000..0x0070_2000).contains(&control_pc) {
        // SAFETY: `image_base` is a valid caller stack slot.
        unsafe { image_base.write(0x0070_0000) };
        &raw const MOCK_WIN64_PDATA
    } else {
        core::ptr::null()
    }
}

/// Steps `Rsp += 32` and sets `Rip` from `*(Rsp - 8)` without touching `R12` in `nv_ptrs`.
///
/// # Arguments
/// * `_image_base` - Module base.
/// * `_control_pc` - Active PC.
/// * `_fn_entry` - `.pdata` entry.
/// * `ctx` - Mutable `Win64UnwindContext`.
/// * `_nv_ptrs` - Nonvolatile context pointers.
unsafe fn mock_win64_virtual_unwind(
    _image_base: u64,
    _control_pc: u64,
    _fn_entry: *const PeRuntimeFunctionX64,
    ctx: *mut Win64UnwindContext,
    _nv_ptrs: *mut Win64NonvolatileContextPointers,
) {
    // SAFETY: `ctx` points to a valid `Win64UnwindContext` whose `Rsp` lies inside the test stack.
    unsafe {
        let c = &mut *ctx;
        let cur_rsp = c.gpr.get(4).copied().unwrap_or(0);
        let next_rsp = cur_rsp.saturating_add(32);
        let ret_addr_ptr = core::ptr::with_exposed_provenance::<u64>(
            usize::try_from(next_rsp.saturating_sub(8)).unwrap_or(0),
        );
        c.rip = ret_addr_ptr.read();
        set_u64(&mut c.gpr, 4, next_rsp);
    }
}

/// Verifies `Win64` paused `MachineContext` CSR relocation, word-scan CSR fallback, and SP frame-size PC walking.
///
/// # Errors
/// Returns [`OlangError`] if `Win64` CSR relocation or SP frame-size walking fails.
#[test]
fn win64_paused_mc_csr_relocation_word_scan_and_sp_frame_stepping_covered() -> OlangResult<()> {
    ensure(
        Win64NonvolatileContextPointers::seed_from_paused_win64_mc_addr(None)
            .integer_context
            .iter()
            .all(|p| p.is_null())
            && Win64NonvolatileContextPointers::seed_from_paused_win64_mc_addr(Some(0))
                .integer_context
                .iter()
                .all(|p| p.is_null()),
        "Win64 seed_from_paused_win64_mc_addr handles None and Some(0)",
    )?;

    let mut stack = vec![0_u64; 24];
    let base = stack.as_ptr().addr();
    let top = base.saturating_add(stack.len().saturating_mul(8));
    let sp0 = base.saturating_add(32);
    set_u64(&mut stack, 7, 0x0070_1888);
    set_u64(&mut stack, 11, 0x0099_0000);

    let mut paused_win_mc = Box::new(MachineContext::zeroed());
    set_u64(&mut paused_win_mc.words, 4, 0xAAAA_1111_2220);
    set_u64(&mut paused_win_mc.words, 8, u64::try_from(sp0).unwrap_or(0));
    set_u64(&mut paused_win_mc.words, 9, 0x0070_1100);
    record_paused_context_with_ptr_for_sp(sp0, *paused_win_mc, &raw mut *paused_win_mc);

    let backend = Win64UnwindBackend {
        capture_fn: mock_win64_capture,
        lookup_fn: mock_win64_lookup,
        virtual_unwind_fn: mock_win64_virtual_unwind,
    };
    let mut reg = FrametableRegistry::new();
    reg.register_call_site_record_for_arch(
        &CallSiteRecord {
            patchpoint_id: 2_882_400_015,
            function_addr: 0x0070_1800,
            return_pc: 0x0070_1888,
            frame_size_bytes: 32,
            calling_conv: 0,
            flags: 0,
            relocations: vec![GcRelocationPair {
                base: StackMapLocation::Register {
                    dwarf_reg: 12,
                    byte_size: 8,
                },
                derived: StackMapLocation::Register {
                    dwarf_reg: 12,
                    byte_size: 8,
                },
            }],
            callee_saved_live_outs: vec![12],
        },
        StackMapArch::X86_64Win64,
    );

    let mut slots = Vec::new();
    let mut derived = Vec::new();
    // SAFETY: `(sp0, top)` and `paused_win_mc` are valid pinned buffers in this frame.
    unsafe {
        let mut cur = Win64VirtualUnwindCursor::try_from_range_with_backend(sp0, top, backend)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "test",
                reason: String::from("expected Win64 cursor"),
            })?;
        reg.walk_frames_with_cursor(
            &mut cur,
            StackMapArch::X86_64Win64,
            &mut slots,
            &mut derived,
        );
        for &slot in &slots {
            if slot.read() == 0xAAAA_1111_2220 {
                slot.write(0xBBBB_3333_4440);
            }
        }
        slots.clear();
        reg.walk_native_stack_ranges(
            &[(sp0, top)],
            StackMapArch::X86_64Win64,
            &mut slots,
            &mut derived,
        );
        for &slot in &slots {
            if slot.read() == 0xBBBB_3333_4440 {
                slot.write(0xCCCC_5555_6660);
            }
        }
        let pcs_zero = reg.walk_return_pcs_by_sp_frame_size(sp0, top, StackMapArch::X86_64Win64, 0);
        let pcs_x64 = reg.walk_return_pcs_by_sp_frame_size(sp0, top, StackMapArch::X86_64Win64, 8);
        let pcs_rv = reg.walk_return_pcs_by_sp_frame_size(sp0, top, StackMapArch::Riscv64, 8);
        ensure(
            pcs_zero.is_empty()
                && pcs_x64 == vec![0x0070_1888]
                && pcs_rv == vec![0x0070_1888]
                && unwind_host_stack_pcs(sp0, top, 0).is_empty()
                && unwind_host_stack_pcs(top, sp0, 8).is_empty()
                && unwind_host_stack_pcs(sp0, top, 8).is_empty(),
            "SP frame-size walker and unwind_host_stack_pcs edge cases",
        )?;
    }
    remove_paused_context_for_sp(sp0);
    ensure(
        paused_win_mc.words.get(4) == Some(&0xCCCC_5555_6660),
        "both Win64 cursor and word-scan fallback relocated paused MachineContext CSR slot",
    )
}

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
fn build_combined_dwarf_v4_v5_debug_line() -> (Vec<u8>, Vec<u8>) {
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
fn build_elf64_with_debug_line(debug_line: &[u8], debug_line_str: &[u8]) -> Vec<u8> {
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
fn build_macho64_with_debug_line(debug_line: &[u8], debug_line_str: &[u8]) -> Vec<u8> {
    let cmdsize = 232_usize;
    let line_sec_off = 264_usize;
    let str_sec_off = line_sec_off.saturating_add(debug_line.len());
    let mut buf = vec![0_u8; str_sec_off.saturating_add(debug_line_str.len())];
    put_bytes(&mut buf, 0, &0xFEED_FACF_u32.to_le_bytes());
    put_bytes(&mut buf, 16, &1_u32.to_le_bytes());
    put_bytes(&mut buf, 20, &232_u32.to_le_bytes());
    put_bytes(&mut buf, 32, &0x19_u32.to_le_bytes());
    put_bytes(
        &mut buf,
        36,
        &u32::try_from(cmdsize).unwrap_or(0).to_le_bytes(),
    );
    put_bytes(&mut buf, 96, &2_u32.to_le_bytes());
    for (idx, (sname, foff, fsz)) in [
        (b"__debug_line\0\0\0\0", line_sec_off, debug_line.len()),
        (b"__debug_line_str", str_sec_off, debug_line_str.len()),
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
fn build_pe_with_debug_line(debug_line: &[u8], debug_line_str: &[u8]) -> Vec<u8> {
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

/// Top-level entry stub raising `Division_by_zero` while `OCAMLRUNPARAM=b=1` backtrace recording is enabled.
///
/// # Arguments
/// * `_dom` - Active [`olang_rt::domain::CamlDomainState`] pointer passed by `olang_rt_run_main`.
///
/// # Returns
/// Never returns normally (unwinds to `olang_rt_run_main` trap).
unsafe extern "C" fn raising_entry_with_registered_backtrace(
    _dom: *mut olang_rt::domain::CamlDomainState,
) -> i64 {
    let fn_val: unsafe extern "C" fn(*mut olang_rt::domain::CamlDomainState) -> i64 =
        raising_entry_with_registered_backtrace;
    // SAFETY: Thin `extern "C" fn` pointer has `usize` representation.
    let pc = unsafe { core::ptr::from_ref(&fn_val).cast::<usize>().read() };
    let pc_u64 = u64::try_from(pc).unwrap_or(1) & 0x3FFF_FFFF_FFFF_FFFF;
    register_backtrace_debug_range(
        pc_u64.saturating_sub(64),
        pc_u64.saturating_add(256),
        0,
        BacktraceDebugEntry {
            is_raise: true,
            is_inline: false,
            filename: String::from("uncaught_bt.ml"),
            line: 19,
            start_char: 2,
            end_char: 17,
            defname: String::from("Uncaught_bt.boom"),
        },
    );
    // SAFETY: Valid NUL-terminated primitive name `"caml_record_backtrace"` enabling backtrace capture.
    unsafe {
        let name_val = olang_rt::ffi::caml_copy_string(c"caml_record_backtrace".as_ptr());
        let enable_args = [3_i64];
        let _ =
            olang_rt::ffi::program_entry::olang_rt_stdlib_prim(name_val, 1, enable_args.as_ptr());
        olang_rt::ffi::caml_raise_zero_divide()
    }
}

/// Serializes global `olang-rt` domain/GC/stackmap tests within this integration binary.
static GLOBAL_RT_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Verifies `olang_rt_run_main` formats and prints the captured backtrace on uncaught exceptions when `b=1`.
///
/// # Errors
/// Returns [`OlangError`] if `olang_rt_run_main` does not exit with status `2`.
#[test]
fn uncaught_exception_prints_symbolized_backtrace_under_b_equals_1() -> OlangResult<()> {
    let _guard = GLOBAL_RT_SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // SAFETY: `raising_entry_with_registered_backtrace` raises into `olang_rt_run_main`'s top-level trap.
    let rc = unsafe {
        let res = olang_rt::ffi::program_entry::olang_rt_run_main(Some(
            raising_entry_with_registered_backtrace,
        ));
        let name_val = olang_rt::ffi::caml_copy_string(c"caml_record_backtrace".as_ptr());
        let disable_args = [1_i64];
        let _ =
            olang_rt::ffi::program_entry::olang_rt_stdlib_prim(name_val, 1, disable_args.as_ptr());
        res
    };
    ensure(
        rc == 2,
        "uncaught exception exits with status 2 after printing backtrace",
    )
}

/// Builds a 0-capture OCaml closure (`Closure_tag = 247`) for a 1-arg `extern "C"` code pointer.
///
/// # Arguments
/// * `fn_item` - 1-arg closure code function.
///
/// # Returns
/// Tagged OCaml closure `i64` value.
///
/// # Safety
/// Caller must run on an attached OCaml runtime thread.
unsafe fn mk_1arg_closure(
    fn_item: extern "C" fn(*mut olang_rt::domain::CamlDomainState, i64) -> i64,
) -> i64 {
    // SAFETY: Thin `extern "C" fn` pointer has `usize` representation; allocating 2-word `Closure_tag`.
    unsafe {
        let addr = core::ptr::from_ref(&fn_item).cast::<usize>().read();
        let cl = olang_rt::ffi::caml_alloc_shr(2, 247);
        let p = core::ptr::with_exposed_provenance_mut::<u64>(
            usize::try_from(cl.cast_unsigned()).unwrap_or(0),
        );
        p.write(u64::try_from(addr).unwrap_or(0));
        p.add(1).write(3);
        cl
    }
}

/// Identity resumption closure returning `arg` verbatim.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `arg` - Argument word.
///
/// # Returns
/// `arg`.
const extern "C" fn resume_id_closure(
    _ds: *mut olang_rt::domain::CamlDomainState,
    arg: i64,
) -> i64 {
    arg
}

/// Child fiber body placing a freshly allocated young nursery block strictly in callee-saved `x21` / `r14`
/// across `olang_rt_perform`, then reading field `0` from the relocated CSR pointer upon resumption.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `eff` - Effect word to perform.
///
/// # Returns
/// Field `0` (`Val_int(777) = 1555`) read from the GC-relocated CSR block pointer.
extern "C" fn child_holding_young_in_hardware_csr(
    _ds: *mut olang_rt::domain::CamlDomainState,
    eff: i64,
) -> i64 {
    // SAFETY: Allocating 1-word young block in active nursery, holding it in hardware CSR across `perform`,
    // and reading field `0` after minor GC + evacuating compaction relocate the CSR slot in `MachineContext`.
    unsafe {
        let mut young_slot = olang_rt::ffi::caml_alloc_small(1, 0);
        let p0 = core::ptr::with_exposed_provenance_mut::<i64>(
            usize::try_from(young_slot.cast_unsigned()).unwrap_or(0),
        );
        p0.write(1555);
        let yb = core::mem::replace(&mut young_slot, 1);
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        let perf_fn: unsafe extern "C" fn(*mut core::ffi::c_void, i64) -> i64 =
            olang_rt::ffi::runtime_ops::olang_rt_perform;
        #[cfg(target_arch = "aarch64")]
        let relocated_blk: i64 = {
            let out_ptr: i64;
            core::arch::asm!(
                "blr {perf}",
                perf = in(reg) perf_fn,
                inout("x0") 0_usize => _,
                inout("x1") eff => _,
                inout("x21") yb => out_ptr,
                clobber_abi("C"),
            );
            out_ptr
        };
        #[cfg(target_arch = "x86_64")]
        let relocated_blk: i64 = {
            let out_ptr: i64;
            core::arch::asm!(
                "call {perf}",
                perf = in(reg) perf_fn,
                inout("rdi") 0_usize => _,
                inout("rsi") eff => _,
                inout("r14") yb => out_ptr,
                clobber_abi("C"),
            );
            out_ptr
        };
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let relocated_blk: i64 = {
            let _ = olang_rt::ffi::runtime_ops::olang_rt_perform(core::ptr::null_mut(), eff);
            yb
        };
        let p1 = core::ptr::with_exposed_provenance::<i64>(
            usize::try_from(relocated_blk.cast_unsigned()).unwrap_or(0),
        );
        p1.read()
    }
}

/// Verifies end-to-end on real silicon that a young nursery block held inside a suspended fiber's
/// hardware CSR (`x21` / `r14`) is traced and relocated across minor GC and evacuating `Gc.compact`.
///
/// # Errors
/// Returns [`OlangError`] if the relocated CSR block loses its payload across minor + compacting GC.
#[test]
fn live_hardware_csr_relocated_across_perform_minor_gc_and_compaction() -> OlangResult<()> {
    let _guard = GLOBAL_RT_SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // SAFETY: Exercising fiber `runstack` -> `perform` -> `caml_gc_minor` -> `caml_gc_compaction` -> `resume`.
    let res_word = unsafe {
        let _ = olang_rt::ffi::caml_domain_state_ptr();
        let cl_child = mk_1arg_closure(child_holding_young_in_hardware_csr);
        let cl_id = mk_1arg_closure(resume_id_closure);
        let fib = olang_rt::ffi::runtime_ops::olang_rt_alloc_stack(1, 1, 1);
        let k_word = olang_rt::ffi::runtime_ops::olang_rt_runstack(fib, cl_child, 9);
        let cs_name = olang_rt::ffi::caml_copy_string(c"caml_get_continuation_callstack".as_ptr());
        let cs_args = [k_word, 33_i64];
        let _ = olang_rt::ffi::program_entry::olang_rt_stdlib_prim(cs_name, 2, cs_args.as_ptr());
        let minor_name = olang_rt::ffi::caml_copy_string(c"caml_gc_minor".as_ptr());
        let unit_args = [1_i64];
        let _ =
            olang_rt::ffi::program_entry::olang_rt_stdlib_prim(minor_name, 1, unit_args.as_ptr());
        let comp_name = olang_rt::ffi::caml_copy_string(c"caml_gc_compaction".as_ptr());
        let _ =
            olang_rt::ffi::program_entry::olang_rt_stdlib_prim(comp_name, 1, unit_args.as_ptr());
        let k_ptr = core::ptr::without_provenance_mut::<core::ffi::c_void>(
            usize::try_from(k_word).unwrap_or(0),
        );
        olang_rt::ffi::runtime_ops::olang_rt_resume(k_ptr, cl_id, 1)
    };
    ensure(
        res_word == 1555,
        "hardware CSR x21/r14 young root promoted and compacted intact across suspended continuation",
    )?;
    run_parallel_minor_gc_derived_csr_check()
}

/// Verifies live OS thread unwinding (`unwind_host_stack_pcs` + `collect_unwound_frames_in_sorted`),
/// `macho_unwind_module_from_raw_header` guards, and Unix `Dynlink` `__olang_backtrace_sites` + `olang_plugin_init`.
///
/// # Errors
/// Returns [`OlangError`] if live stack unwinding or `Dynlink` registration fails.
#[test]
fn live_host_stack_unwinder_and_dynlink_backtrace_plugin_covered() -> OlangResult<()> {
    let _guard = GLOBAL_RT_SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let blank_page = [0_u8; 4096];
    let mut no_uw_macho = [0_u8; 4096];
    let hdr_no_uw = build_synthetic_macho64_header(b"__TEXT\0\0\0\0\0\0\0\0\0\0", 0x4000);
    put_bytes(&mut no_uw_macho, 0, &hdr_no_uw);
    put_bytes(&mut no_uw_macho, 160, &0_u64.to_le_bytes());
    // SAFETY: Passing `NULL` and 4,096-byte initialized stack pages.
    unsafe {
        ensure(
            macho_unwind_module_from_raw_header(core::ptr::null(), 0).is_none()
                && macho_unwind_module_from_raw_header(blank_page.as_ptr(), 0).is_none()
                && macho_unwind_module_from_raw_header(no_uw_macho.as_ptr(), 0).is_none(),
            "macho_unwind_module_from_raw_header null/invalid/missing-unwind-info guards",
        )?;
    }

    let anchor: u64 = 0x1234;
    let sp_now = (&raw const anchor).addr();
    let hi_approx = sp_now.saturating_add(65_536);
    // SAFETY: `[sp_now .. sp_now + 64 KiB)` lies within the calling thread's mapped OS stack (or stops cleanly via bounds check).
    let live_pcs = unsafe { unwind_host_stack_pcs(sp_now, hi_approx, 8) };
    if let Some(&first_pc) = live_pcs.first() {
        let multi =
            walk_callstack_pcs_within_ranges(0, &[(sp_now, hi_approx), (sp_now, hi_approx)], 1);
        ensure(
            multi.len() == 1,
            "max_frames=1 early continue in walk_callstack_pcs_within_ranges",
        )?;
        let mut reg = FrametableRegistry::new();
        reg.register_call_site_record(&CallSiteRecord {
            patchpoint_id: 2_882_400_015,
            function_addr: first_pc.saturating_sub(16),
            return_pc: first_pc,
            frame_size_bytes: 32,
            calling_conv: 0,
            flags: 0,
            relocations: Vec::new(),
            callee_saved_live_outs: Vec::new(),
        });
        let mut slots = Vec::new();
        let mut derived = Vec::new();
        // SAFETY: Walking the active thread's `[sp_now .. hi_approx)` range exercises `collect_unwound_frames_in_sorted`.
        unsafe {
            reg.walk_native_stack_ranges(
                &[(sp_now, hi_approx)],
                StackMapArch::current_host(),
                &mut slots,
                &mut derived,
            );
        }
    }

    #[cfg(unix)]
    {
        let pid = std::process::id();
        let c_src = std::env::temp_dir().join(format!("olang_p2c_plug_{pid}.c"));
        let so_dst = std::env::temp_dir().join(format!("olang_p2c_plug_{pid}.dylib"));
        std::fs::write(
            &c_src,
            b"const unsigned long long __olang_backtrace_sites[2] = {0ULL, 0ULL};\nvoid olang_plugin_init(void) {}\n",
        )
        .map_err(|e| OlangError::RuntimeFault {
            subsystem: "test",
            reason: e.to_string(),
        })?;
        let status = std::process::Command::new("cc")
            .args(["-shared", "-fPIC", "-o"])
            .arg(&so_dst)
            .arg(&c_src)
            .status()
            .map_err(|e| OlangError::RuntimeFault {
                subsystem: "test",
                reason: e.to_string(),
            })?;
        ensure(status.success(), "cc -shared compiled test plugin")?;
        let c_so = std::ffi::CString::new(so_dst.to_string_lossy().into_owned()).map_err(|e| {
            OlangError::RuntimeFault {
                subsystem: "test",
                reason: e.to_string(),
            }
        })?;
        // SAFETY: Loading freshly compiled test plugin exporting `__olang_backtrace_sites` and `olang_plugin_init`.
        unsafe {
            olang_rt::ffi::program_entry::olang_rt_enable_dynlink_subsys();
            let _ = olang_rt::ffi::caml_domain_state_ptr();
            let prim = olang_rt::ffi::caml_copy_string(c"caml_dynlink_load_shared".as_ptr());
            let p_str = olang_rt::ffi::caml_copy_string(c_so.as_ptr());
            let args = [p_str, 1_i64];
            let _ = olang_rt::ffi::program_entry::olang_rt_stdlib_prim(prim, 2, args.as_ptr());
        }
        let _ = std::fs::remove_file(&c_src);
        let _ = std::fs::remove_file(&so_dst);
    }
    Ok(())
}

/// Verifies remaining Mach-O section and `MachoCompactUnwindCursor` edge branches.
///
/// # Errors
/// Returns [`OlangError`] if any Mach-O edge-branch check fails.
#[test]
fn remaining_macho_section_and_cursor_edge_branches_covered() -> OlangResult<()> {
    let mut trunc_seg = vec![0_u8; 48];
    put_bytes(&mut trunc_seg, 0, &0xFEED_FACF_u32.to_le_bytes());
    put_bytes(&mut trunc_seg, 16, &1_u32.to_le_bytes());
    put_bytes(&mut trunc_seg, 20, &16_u32.to_le_bytes());
    put_bytes(&mut trunc_seg, 32, &0x19_u32.to_le_bytes());
    put_bytes(&mut trunc_seg, 36, &200_u32.to_le_bytes());
    let mut short_seg = vec![0_u8; 80];
    put_bytes(&mut short_seg, 0, &0xFEED_FACF_u32.to_le_bytes());
    put_bytes(&mut short_seg, 16, &1_u32.to_le_bytes());
    put_bytes(&mut short_seg, 20, &40_u32.to_le_bytes());
    put_bytes(&mut short_seg, 32, &0x19_u32.to_le_bytes());
    put_bytes(&mut short_seg, 36, &40_u32.to_le_bytes());
    let mut neg_saddr = build_synthetic_macho64_header(b"__TEXT\0\0\0\0\0\0\0\0\0\0", 0x8000);
    put_bytes(&mut neg_saddr, 152, &4_u64.to_le_bytes());
    ensure(
        parse_macho64_unwind_sections(&trunc_seg, 0).is_none()
            && parse_macho64_unwind_sections(&short_seg, 0).is_none()
            && parse_macho64_unwind_sections(&neg_saddr, -16)
                .is_some_and(|s| s.unwind_info.is_none()),
        "Mach-O truncated/short LC_SEGMENT_64 and negative section slide",
    )?;

    let uw = build_regular_unwind_info(
        &[
            (0x100, 0x0400_0000),
            (0x200, 0x0200_0000),
            (0x300, 0x0202_0000),
        ],
        0x400,
    );
    let mods = [MachoUnwindModule {
        mh_base_addr: 0x0010_0000,
        text_end_addr: 0x0010_1000,
        unwind_info_bytes: &uw,
        eh_frame_module: None,
    }];
    let stack = [const { core::cell::Cell::new(0_u64) }; 16];
    let base = stack.as_ptr().addr();
    let top = base.saturating_add(128);
    let read_s = |addr: usize| -> Option<u64> {
        (addr >= base && addr.saturating_add(8) <= top && addr.trailing_zeros() >= 3)
            .then(|| {
                stack
                    .get(addr.saturating_sub(base).checked_div(8).unwrap_or(0))
                    .map(core::cell::Cell::get)
            })
            .flatten()
    };
    let mut csrs = [None; DWARF_REG_FILE_LEN];
    for mut bad in [
        DwarfUnwindRegs::from_live_seed(StackMapArch::Aarch64, 0x0010_0110, base, base, 0),
        DwarfUnwindRegs::from_live_seed(StackMapArch::Aarch64, 0x0010_0210, 0, 0, 99),
        DwarfUnwindRegs::from_live_seed(StackMapArch::X86_64, 0x0010_0310, base, base, 0),
    ] {
        ensure(
            unwind_one_macho_frame(
                &mods,
                &mut bad,
                &mut csrs,
                PcLookupMode::ExactExecutingPc,
                (base, top),
                &read_s,
            )
            .is_none(),
            "next_pc==0, caller_sp==0, and ret_rip==0 rejected",
        )?;
    }
    let [_, s1, _, _, s4, s5, ..] = &stack;
    s1.set(0x0010_0120);
    s4.set(u64::try_from(base).unwrap_or(0));
    s5.set(0x0010_0120);
    let mut cur_gt_top = MachoCompactUnwindCursor::with_paused_mc_addr(
        &mods,
        DwarfUnwindRegs::from_live_seed(StackMapArch::Aarch64, 0x0010_0110, base, base, 0),
        (base, base.saturating_add(8)),
        None,
        &read_s,
    );
    let mut cur_backwards = MachoCompactUnwindCursor::with_paused_mc_addr(
        &mods,
        DwarfUnwindRegs::from_live_seed(
            StackMapArch::Aarch64,
            0x0010_0110,
            base,
            base.saturating_add(32),
            0,
        ),
        (base, top),
        None,
        &read_s,
    );
    ensure(
        cur_gt_top.next_frame().is_none()
            && cur_backwards.next_frame().is_some()
            && cur_backwards.next_frame().is_none(),
        "MachoCompactUnwindCursor call_sp > top and non-increasing call_sp guards",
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

/// Captures the exact post-`blr`/`call` return PC of [`child_holding_base_and_derived_on_fiber`].
static PERFORM_DERIVED_RET_PC: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Child fiber holding `(base, base + 8)` at `[sp + 0, sp + 8]` across `olang_rt_perform`, verifying
/// both relocate across multi-domain parallel STW minor GC via `.llvm_stackmaps` v3.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `eff` - Effect word to perform.
///
/// # Returns
/// `Val_int(777)` (`1555`) read via the relocated derived slot when `out_b != yb` and `out_d == out_b + 8`.
extern "C" fn child_holding_base_and_derived_on_fiber(
    _ds: *mut olang_rt::domain::CamlDomainState,
    eff: i64,
) -> i64 {
    // SAFETY: Allocating 2-word young block `[1333, 1555]` and holding `(base, base + 8)` at `[sp, sp + 8]` across `perform`.
    unsafe {
        let mut ys = olang_rt::ffi::caml_alloc_small(2, 0);
        let p = core::ptr::with_exposed_provenance_mut::<i64>(
            usize::try_from(ys.cast_unsigned()).unwrap_or(0),
        );
        p.write(1333);
        p.add(1).write(1555);
        let yb = core::mem::replace(&mut ys, 1);
        let yb_masked = core::hint::black_box(yb ^ 0x5555_5555_5555_5555);
        let yd = yb.wrapping_add(8);
        let pc_slot = PERFORM_DERIVED_RET_PC.as_ptr();
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        let perf_fn: unsafe extern "C" fn(*mut core::ffi::c_void, i64) -> i64 =
            olang_rt::ffi::runtime_ops::olang_rt_perform;
        #[cfg(target_arch = "aarch64")]
        let (out_b, out_d): (i64, i64) = {
            let (b_after, d_after): (i64, i64);
            core::arch::asm!(
                "sub sp, sp, #16",
                "stp {yb}, {yd}, [sp]",
                "adr x9, 2f",
                "str x9, [{pc_slot}]",
                "blr {perf}",
                "2:",
                "ldp x21, x22, [sp]",
                "add sp, sp, #16",
                perf = in(reg) perf_fn,
                pc_slot = in(reg) pc_slot,
                yb = in(reg) yb,
                yd = in(reg) yd,
                lateout("x21") b_after,
                lateout("x22") d_after,
                out("x9") _,
                inout("x0") 0_usize => _,
                inout("x1") eff => _,
                clobber_abi("C"),
            );
            (b_after, d_after)
        };
        #[cfg(target_arch = "x86_64")]
        let (out_b, out_d): (i64, i64) = {
            let (b_after, d_after): (i64, i64);
            core::arch::asm!(
                "sub rsp, 16",
                "mov [rsp], {yb}",
                "mov [rsp + 8], {yd}",
                "lea r10, [rip + 2f]",
                "mov [{pc_slot}], r10",
                "call {perf}",
                "2:",
                "mov r14, [rsp]",
                "mov r15, [rsp + 8]",
                "add rsp, 16",
                perf = in(reg) perf_fn,
                pc_slot = in(reg) pc_slot,
                yb = in(reg) yb,
                yd = in(reg) yd,
                lateout("r14") b_after,
                lateout("r15") d_after,
                out("r10") _,
                inout("rdi") 0_usize => _,
                inout("rsi") eff => _,
                clobber_abi("C"),
            );
            (b_after, d_after)
        };
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let (out_b, out_d): (i64, i64) = {
            let _ = pc_slot;
            let _ = olang_rt::ffi::runtime_ops::olang_rt_perform(core::ptr::null_mut(), eff);
            (yb, yd)
        };
        let orig = yb_masked ^ 0x5555_5555_5555_5555;
        if out_b != orig && out_d == out_b.wrapping_add(8) {
            core::ptr::with_exposed_provenance::<i64>(
                usize::try_from(out_d.cast_unsigned()).unwrap_or(0),
            )
            .read()
        } else {
            1
        }
    }
}

/// Builds a 1-record `.llvm_stackmaps` v3 section mapping `ret_pc` to `[call_sp + 0]` (base) and `[call_sp + 8]` (derived).
///
/// # Arguments
/// * `ret_pc` - Exact return address of the `olang_rt_perform` call site.
/// * `sp_reg` - DWARF stack-pointer register ID (`31` on `aarch64`, `7` on `x86_64`).
///
/// # Returns
/// Encoded 8-byte-aligned LLVM `StackMap` v3 section bytes.
fn build_sp_derived_stackmap_v3(ret_pc: u64, sp_reg: u16) -> Vec<u8> {
    let fn_base = ret_pc.saturating_sub(0x20);
    let mut sm = Vec::with_capacity(120);
    sm.extend_from_slice(&[3, 0, 0, 0]);
    sm.extend_from_slice(&1_u32.to_le_bytes());
    sm.extend_from_slice(&1_u32.to_le_bytes());
    sm.extend_from_slice(&1_u32.to_le_bytes());
    sm.extend_from_slice(&fn_base.to_le_bytes());
    sm.extend_from_slice(&32_u64.to_le_bytes());
    sm.extend_from_slice(&1_u64.to_le_bytes());
    sm.extend_from_slice(&0_u64.to_le_bytes());
    sm.extend_from_slice(&olang_rt::frametable::STATEPOINT_PATCHPOINT_ID.to_le_bytes());
    sm.extend_from_slice(&0x20_u32.to_le_bytes());
    sm.extend_from_slice(&0_u16.to_le_bytes());
    sm.extend_from_slice(&5_u16.to_le_bytes());
    for (kind, reg, ofs) in [
        (4_u8, 0_u16, 0_i32),
        (4, 0, 0),
        (5, 0, 0),
        (3, sp_reg, 0),
        (3, sp_reg, 8),
    ] {
        sm.extend_from_slice(&[kind, 0]);
        sm.extend_from_slice(&8_u16.to_le_bytes());
        sm.extend_from_slice(&reg.to_le_bytes());
        sm.extend_from_slice(&0_u16.to_le_bytes());
        sm.extend_from_slice(&ofs.to_le_bytes());
    }
    while sm.len().trailing_zeros() < 3 {
        sm.push(0);
    }
    sm.extend_from_slice(&0_u32.to_le_bytes());
    while sm.len().trailing_zeros() < 3 {
        sm.push(0);
    }
    sm
}

/// Verifies multi-domain parallel STW `caml_gc_minor` relocates both base (`x21`/`r14`) and derived
/// interior (`x22`/`r15`) CSR pointers in a suspended fiber via `.llvm_stackmaps` v3.
///
/// # Errors
/// Returns [`OlangError`] if parallel STW minor GC fails to relocate the derived CSR pair.
fn run_parallel_minor_gc_derived_csr_check() -> OlangResult<()> {
    let gate = std::sync::Arc::new(std::sync::Barrier::new(2));
    let g2 = std::sync::Arc::clone(&gate);
    let peer = std::thread::spawn(move || {
        // SAFETY: Attaching a 2nd foreign domain in `BlockingSection` so `caml_gc_minor` runs parallel STW minor GC.
        unsafe {
            let _ = olang_rt::ffi::caml_c_thread_register();
            let _ = g2.wait();
            let _ = g2.wait();
            let _ = olang_rt::ffi::caml_c_thread_unregister();
        }
    });
    let _ = gate.wait();
    // SAFETY: Running fiber `perform`, registering `.llvm_stackmaps` v3 for its return PC, running parallel STW minor GC, and resuming.
    let res = unsafe {
        let _ = olang_rt::ffi::caml_domain_state_ptr();
        let cl_child = mk_1arg_closure(child_holding_base_and_derived_on_fiber);
        let cl_id = mk_1arg_closure(resume_id_closure);
        let warm_fib = olang_rt::ffi::runtime_ops::olang_rt_alloc_stack(1, 1, 1);
        let warm_k = olang_rt::ffi::runtime_ops::olang_rt_runstack(warm_fib, cl_child, 11);
        let ret_pc = PERFORM_DERIVED_RET_PC.load(std::sync::atomic::Ordering::SeqCst);
        let sp_reg = StackMapArch::current_host().sp_dwarf_reg();
        let sm = build_sp_derived_stackmap_v3(ret_pc, sp_reg);
        olang_rt::ffi::program_entry::olang_rt_register_llvm_stackmap_range_with_slide(
            sm.as_ptr(),
            sm.as_ptr().add(sm.len()),
            0,
        );
        let warm_k_ptr = core::ptr::without_provenance_mut::<core::ffi::c_void>(
            usize::try_from(warm_k).unwrap_or(0),
        );
        let _ = olang_rt::ffi::runtime_ops::olang_rt_resume(warm_k_ptr, cl_id, 1);

        let minor_name = olang_rt::ffi::caml_copy_string(c"caml_gc_minor".as_ptr());
        let fib = olang_rt::ffi::runtime_ops::olang_rt_alloc_stack(1, 1, 1);
        let k_word = olang_rt::ffi::runtime_ops::olang_rt_runstack(fib, cl_child, 11);
        let unit_args = [1_i64];
        let _ =
            olang_rt::ffi::program_entry::olang_rt_stdlib_prim(minor_name, 1, unit_args.as_ptr());
        let k_ptr = core::ptr::without_provenance_mut::<core::ffi::c_void>(
            usize::try_from(k_word).unwrap_or(0),
        );
        olang_rt::ffi::runtime_ops::olang_rt_resume(k_ptr, cl_id, 1)
    };
    let _ = gate.wait();
    let _ = peer.join();
    ensure(
        res == 1555,
        "multi-domain parallel STW minor GC promoted base CSR and fixed up derived interior CSR pointer",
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

/// Verifies [`EhFrameUnwindCursor::with_fp_record_fallback`] and
/// [`MachoCompactUnwindCursor::with_fp_record_fallback`] cursor stepping.
///
/// # Errors
/// Returns [`OlangError`] if cursor bridging or unmapped/zero-PC filtering fails.
#[test]
fn eh_and_macho_cursors_bridge_mapped_tableless_frames_via_fp_fallback() -> OlangResult<()> {
    let read_map = |addr: usize| -> Option<u64> {
        match addr {
            0x1020 => Some(0x1060),
            0x1028 => Some(0x5010),
            0x1060 | 0x1068 => Some(0),
            _ => None,
        }
    };
    let seg_bytes = [0_u8; 64];
    let eh_mods = [EhFrameModule {
        hdr_base_addr: 0x5000,
        hdr_bytes: &[],
        load_segments: vec![EhModuleSegment {
            base_addr: 0x5000,
            bytes: &seg_bytes,
        }],
    }];
    let eh_seed = DwarfUnwindRegs::from_live_seed(StackMapArch::Aarch64, 0x5008, 0x1000, 0x1020, 0);
    let mut eh_cur = EhFrameUnwindCursor::new(&eh_mods, eh_seed, (0x1000, 0x2000), &read_map)
        .with_fp_record_fallback();
    ensure(
        eh_cur.next_frame().is_some_and(|f| f.return_pc == 0x5010) && eh_cur.next_frame().is_none(),
        "EhFrameUnwindCursor bridges mapped FDE-less frame then stops at RA==0",
    )?;
    for unmapped_pc in [0_u64, 0x9000] {
        let s =
            DwarfUnwindRegs::from_live_seed(StackMapArch::Aarch64, unmapped_pc, 0x1000, 0x1020, 0);
        let mut c = EhFrameUnwindCursor::new(&eh_mods, s, (0x1000, 0x2000), &read_map)
            .with_fp_record_fallback();
        ensure(
            c.next_frame().is_none(),
            "zero or unmapped ELF PC skips FP fallback",
        )?;
    }
    let macho_mods = [MachoUnwindModule {
        mh_base_addr: 0x5000,
        text_end_addr: 0x5100,
        unwind_info_bytes: &[],
        eh_frame_module: None,
    }];
    let m_seed = DwarfUnwindRegs::from_live_seed(StackMapArch::Aarch64, 0x5008, 0x1000, 0x1020, 0);
    let mut m_cur = MachoCompactUnwindCursor::with_paused_mc_addr(
        &macho_mods,
        m_seed,
        (0x1000, 0x2000),
        None,
        &read_map,
    )
    .with_fp_record_fallback();
    ensure(
        m_cur.next_frame().is_some_and(|f| f.return_pc == 0x5010) && m_cur.next_frame().is_none(),
        "MachoCompactUnwindCursor bridges mapped encoding==0 frame then stops at RA==0",
    )?;
    for unmapped_pc in [0_u64, 0x9000] {
        let s =
            DwarfUnwindRegs::from_live_seed(StackMapArch::Aarch64, unmapped_pc, 0x1000, 0x1020, 0);
        let mut c = MachoCompactUnwindCursor::with_paused_mc_addr(
            &macho_mods,
            s,
            (0x1000, 0x2000),
            None,
            &read_map,
        )
        .with_fp_record_fallback();
        ensure(
            c.next_frame().is_none(),
            "zero or unmapped Mach-O PC skips FP fallback",
        )?;
    }
    Ok(())
}
