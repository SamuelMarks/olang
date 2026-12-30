// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: docs/specs/08-runtime-representation-and-ffi.md
//! Phase 2C multi-architecture `MachineContext` layouts, Mach-O `__unwind_info`, and Win64 virtual unwinding.

use olang_error::{OlangError, OlangResult};
use olang_rt::arch::{
    MACHINE_CONTEXT_WORDS, MachineContext, evict_paused_context_for_pinned_mc,
    is_paused_context_word_slot, lookup_paused_context_by_sp, lookup_paused_context_entry_by_sp,
    lookup_paused_context_mut_addr_by_sp, record_optional_paused_context_for_sp,
    record_paused_context_for_sp, record_paused_context_with_ptr_for_sp,
    remove_paused_context_for_sp, remove_paused_contexts_in_range,
};
use olang_rt::eh_frame::{
    DWARF_REG_FILE_LEN, DwarfUnwindRegs, EhFrameModule, EhModuleSegment, MachoCompactUnwindCursor,
    MachoUnwindModule, PcLookupMode, lookup_macho_compact_encoding,
    seed_csr_slots_from_machine_context_addr, unwind_one_fde_at_vaddr, unwind_one_macho_frame,
};
use olang_rt::frametable::{
    CallSiteRecord, FrameUnwindCursor, GcRelocationPair, StackMapArch, StackMapLocation,
    parse_macho64_unwind_sections,
};
use olang_rt::gc_minor::{
    FrametableRegistry, PeRuntimeFunctionX64, Win64NonvolatileContextPointers, Win64UnwindBackend,
    Win64UnwindContext, Win64VirtualUnwindCursor, unwind_host_stack_pcs,
};

///
/// # Arguments
/// * `cond` - Condition expected to hold.
/// * `reason` - Diagnostic failure message.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] when `!cond`.
pub(super) fn ensure(cond: bool, reason: &str) -> OlangResult<()> {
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
pub(super) fn put_bytes(dst: &mut [u8], off: usize, src: &[u8]) {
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
pub(super) fn set_u64(words: &mut [u64], idx: usize, val: u64) {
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

    // Verify `record_paused_context_with_ptr_for_sp` deduplication across SP changes,
    // `evict_paused_context_for_pinned_mc` eviction by heap address, `record_optional_paused_context_for_sp`,
    // and `remove_paused_contexts_in_range` below/inside/above bounds:
    let mut other_mc = Box::new(*boxed_mc);
    let sp_low = 0x80_0100_usize;
    let sp_mid = 0x80_0500_usize;
    let sp_high = 0x80_0900_usize;
    record_paused_context_with_ptr_for_sp(sp_low, *other_mc, &raw mut *other_mc);
    record_paused_context_with_ptr_for_sp(sp_mid, *boxed_mc, &raw mut *boxed_mc);
    record_paused_context_with_ptr_for_sp(sp_high, *boxed_mc, &raw mut *boxed_mc);
    ensure(
        lookup_paused_context_by_sp(sp_low).is_some()
            && lookup_paused_context_by_sp(sp_mid).is_none()
            && lookup_paused_context_by_sp(sp_high).is_some(),
        "re-recording same pinned mc at new sp evicts prior sp while retaining other mc",
    )?;
    evict_paused_context_for_pinned_mc(&boxed_mc);
    ensure(
        lookup_paused_context_by_sp(sp_high).is_none()
            && lookup_paused_context_by_sp(sp_low).is_some(),
        "evict_paused_context_for_pinned_mc removes target mc by heap address",
    )?;
    let opt_none = record_optional_paused_context_for_sp(sp_mid, None);
    let opt_some = record_optional_paused_context_for_sp(sp_mid, Some(*boxed_mc));
    record_paused_context_for_sp(sp_high, *boxed_mc);
    remove_paused_contexts_in_range(0x80_0400, 0x80_0600);
    ensure(
        opt_none == 0
            && opt_some == sp_mid
            && lookup_paused_context_by_sp(sp_low).is_some()
            && lookup_paused_context_by_sp(sp_mid).is_none()
            && lookup_paused_context_by_sp(sp_high).is_some(),
        "record_optional_paused_context_for_sp and remove_paused_contexts_in_range",
    )?;
    evict_paused_context_for_pinned_mc(&other_mc);
    remove_paused_context_for_sp(sp_high);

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

/// Builds a synthetic 64-bit Mach-O header with `LC_SYMTAB` and `LC_SEGMENT_64` containing
/// `__unwind_info` and `__eh_frame` section headers.
///
/// # Arguments
/// * `seg_name` - 16-byte Mach-O segment name (e.g. `b"__TEXT\0..."`).
/// * `vmsize` - Segment virtual memory span.
///
/// # Returns
/// Raw Mach-O header + load-command buffer.
pub(super) fn build_synthetic_macho64_header(seg_name: &[u8; 16], vmsize: u64) -> Vec<u8> {
    let cmdsize = 312_usize;
    let mut buf = vec![0_u8; 376];
    put_bytes(&mut buf, 0, &0xFEED_FACF_u32.to_le_bytes());
    put_bytes(&mut buf, 16, &2_u32.to_le_bytes());
    put_bytes(&mut buf, 20, &328_u32.to_le_bytes());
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
    put_bytes(&mut buf, seg_off.saturating_add(64), &3_u32.to_le_bytes());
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
    let s2 = 280_usize;
    put_bytes(&mut buf, s2, b"__text\0\0\0\0\0\0\0\0\0\0");
    put_bytes(
        &mut buf,
        s2.saturating_add(16),
        b"__TEXT\0\0\0\0\0\0\0\0\0\0",
    );
    put_bytes(
        &mut buf,
        s2.saturating_add(32),
        &0x1_0000_1000_u64.to_le_bytes(),
    );
    put_bytes(&mut buf, s2.saturating_add(40), &0x400_u64.to_le_bytes());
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
pub(super) fn build_regular_unwind_info(entries: &[(u32, u32)], end_off: u32) -> Vec<u8> {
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
pub(super) fn build_single_fde_eh_frame(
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
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
pub(super) const unsafe extern "system" fn mock_win64_capture(_ctx: *mut Win64UnwindContext) {}

/// Static synthetic `.pdata` entry used by [`mock_win64_lookup`].
pub(super) static MOCK_WIN64_PDATA: PeRuntimeFunctionX64 = PeRuntimeFunctionX64 {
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
///
/// # Safety
/// `image_base` must point to a valid writable `u64` slot whenever `control_pc` is in range.
pub(super) unsafe fn mock_win64_lookup(
    control_pc: u64,
    image_base: *mut u64,
) -> *const PeRuntimeFunctionX64 {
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
///
/// # Safety
/// `ctx` must point to a valid `Win64UnwindContext` whose simulated `Rsp` lies within the test buffer.
pub(super) unsafe fn mock_win64_virtual_unwind(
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
