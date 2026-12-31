// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! ELF `.eh_frame`, Mach-O `__unwind_info`, native stack-range walking, and `CAMLparam` C local roots.

#[cfg(all(windows, target_arch = "x86_64"))]
use super::Win64VirtualUnwindCursor;
#[cfg(all(windows, target_arch = "aarch64"))]
use super::WinArm64VirtualUnwindCursor;
#[cfg(all(windows, target_arch = "aarch64"))]
use super::win64_pe_unwind::win_arm64_ntdll;
#[cfg(all(windows, target_arch = "x86_64"))]
use super::win64_pe_unwind::win64_ntdll;
use super::{FrameSlotContext, FrametableRegistry};
use crate::domain::CamlRootsBlock;
#[cfg(unix)]
use crate::frametable::UnwoundFrame;
use crate::frametable::{
    CompactCallSiteEntry, DerivedPointerFixup, FrameUnwindCursor, SavedCsrSlot, StackMapArch,
    resolve_frame_slot_ptr,
};
use olang_error::{OlangError, OlangResult};
#[cfg(not(any(unix, windows)))]
use std::sync::atomic::Ordering;

/// Constructs an [`crate::eh_frame::EhFrameModule`] from raw ELF program-header tuples `(p_type, p_flags, p_vaddr, p_memsz)`.
///
/// # Arguments
/// * `base_addr` - `dlpi_addr` load base of the ELF module.
/// * `phdr_segments` - Slice of `(p_type, p_flags, p_vaddr, p_memsz)` program header tuples.
/// * `tags` - Triple `(pt_load, pt_gnu_eh_frame, pf_r)` of ELF program header constants.
///
/// # Returns
/// `Some(EhFrameModule)` when both a `>= 12`-byte `PT_GNU_EH_FRAME` header and at least one readable `PT_LOAD` segment exist, else `None`.
///
/// # Safety
/// Caller must ensure every non-zero `[base_addr + p_vaddr .. +p_memsz)` interval for matching `PT_LOAD`
/// (`PF_R`) and `PT_GNU_EH_FRAME` entries spans mapped readable memory outliving the returned module.
#[must_use]
pub unsafe fn elf_eh_frame_module_from_raw_phdrs(
    base_addr: usize,
    phdr_segments: &[(u32, u32, usize, usize)],
    tags: (u32, u32, u32),
) -> Option<crate::eh_frame::EhFrameModule<'static>> {
    let (pt_load, pt_gnu_eh_frame, pf_r) = tags;
    let mut load_segments = Vec::new();
    let mut eh_hdr: Option<(usize, &'static [u8])> = None;
    for &(p_type, p_flags, p_vaddr, memsz) in phdr_segments {
        let vaddr = base_addr.wrapping_add(p_vaddr);
        if p_type == pt_load && (p_flags & pf_r) != 0 && vaddr != 0 && memsz > 0 {
            let ptr = core::ptr::with_exposed_provenance::<u8>(vaddr);
            // SAFETY: Caller guarantees readable `PT_LOAD` segment `[vaddr .. vaddr + memsz)` is mapped.
            let bytes = unsafe { core::slice::from_raw_parts(ptr, memsz) };
            load_segments.push(crate::eh_frame::EhModuleSegment {
                base_addr: vaddr,
                bytes,
            });
        } else if p_type == pt_gnu_eh_frame && vaddr != 0 && memsz >= 12 {
            let ptr = core::ptr::with_exposed_provenance::<u8>(vaddr);
            // SAFETY: Caller guarantees `PT_GNU_EH_FRAME` header `[vaddr .. vaddr + memsz)` is mapped.
            let bytes = unsafe { core::slice::from_raw_parts(ptr, memsz) };
            eh_hdr = Some((vaddr, bytes));
        }
    }
    let (hdr_base_addr, hdr_bytes) = eh_hdr?;
    (!load_segments.is_empty()).then_some(crate::eh_frame::EhFrameModule {
        hdr_base_addr,
        hdr_bytes,
        load_segments,
    })
}

/// Multi-architecture ELF `.eh_frame_hdr` + `.eh_frame` virtual stack unwinder (`aarch64`, `x86_64`,
/// `riscv64`, `s390x`, `powerpc64le`) backed by `dl_iterate_phdr`.
#[cfg(all(unix, not(target_vendor = "apple")))]
mod elf_unwind {
    use crate::eh_frame::{DwarfUnwindRegs, EhFrameModule, EhFrameUnwindCursor};
    use crate::frametable::{FrameUnwindCursor, StackMapArch, UnwoundFrame};

    /// `dl_iterate_phdr` visitor appending each loaded ELF module's `PT_GNU_EH_FRAME` and `PT_LOAD` slices.
    ///
    /// # Arguments
    /// * `info` - Pointer to `libc::dl_phdr_info` for the visited ELF object.
    /// * `_size` - Byte size of `*info`.
    /// * `data` - Type-erased `*mut Vec<EhFrameModule<'static>>` accumulator.
    ///
    /// # Returns
    /// `0` to continue iterating across all loaded ELF objects.
    ///
    /// # Safety
    /// `info` and `data` (`*mut Vec<EhFrameModule<'static>>`) must be valid non-null pointers from `dl_iterate_phdr`.
    unsafe extern "C" fn collect_phdr_module(
        info: *mut libc::dl_phdr_info,
        _size: libc::size_t,
        data: *mut libc::c_void,
    ) -> libc::c_int {
        // SAFETY: `dl_iterate_phdr` supplies valid non-null `dl_phdr_info` and accumulator pointers.
        let (inf, out_vec) = unsafe { (&*info, &mut *data.cast::<Vec<EhFrameModule<'static>>>()) };
        let base_addr = usize::try_from(inf.dlpi_addr).unwrap_or(0);
        let safe_ptr = core::ptr::NonNull::new(inf.dlpi_phdr.cast_mut()).map_or(
            core::ptr::NonNull::<libc::Elf64_Phdr>::dangling()
                .as_ptr()
                .cast_const(),
            |nn| nn.as_ptr().cast_const(),
        );
        // SAFETY: `safe_ptr` is aligned and points to `dlpi_phnum` contiguous `Elf64_Phdr` entries.
        let phdrs = unsafe { core::slice::from_raw_parts(safe_ptr, usize::from(inf.dlpi_phnum)) };
        let segs: Vec<(u32, u32, usize, usize)> = phdrs
            .iter()
            .map(|ph| {
                (
                    ph.p_type,
                    ph.p_flags,
                    usize::try_from(ph.p_vaddr).unwrap_or(0),
                    usize::try_from(ph.p_memsz).unwrap_or(0),
                )
            })
            .collect();
        // SAFETY: Loaded ELF segments visited by `dl_iterate_phdr` remain mapped during synchronous unwinding.
        let mod_opt = unsafe {
            super::elf_eh_frame_module_from_raw_phdrs(
                base_addr,
                &segs,
                (libc::PT_LOAD, libc::PT_GNU_EH_FRAME, libc::PF_R),
            )
        };
        out_vec.extend(mod_opt);
        0
    }

    /// Captures `(cur_pc, stack_ptr, frame_ptr, link_reg)` directly inside the caller's stack frame
    /// without pushing a child helper activation (preserving `SP`/`PC` validity at `opt-level = 0`).
    macro_rules! capture_live_elf_regs_in_frame {
        () => {{
            #[cfg(target_arch = "aarch64")]
            {
                let (cur_pc, stack_ptr, frame_ptr, link_reg): (u64, usize, usize, u64);
                // SAFETY: Side-effect-free read of `pc`, `sp`, `x29`, and `x30`.
                unsafe {
                    core::arch::asm!(
                        "adr {pc}, .",
                        "mov {sp}, sp",
                        "mov {fp}, x29",
                        "mov {lr}, x30",
                        pc = out(reg) cur_pc,
                        sp = out(reg) stack_ptr,
                        fp = out(reg) frame_ptr,
                        lr = out(reg) link_reg,
                        options(nomem, nostack, preserves_flags),
                    );
                }
                (cur_pc, stack_ptr, frame_ptr, link_reg)
            }
            #[cfg(target_arch = "x86_64")]
            {
                let (cur_pc, stack_ptr, frame_ptr): (u64, usize, usize);
                // SAFETY: Side-effect-free read of `rip`, `rsp`, and `rbp`.
                unsafe {
                    core::arch::asm!(
                        "lea {pc}, [rip + 0]",
                        "mov {sp}, rsp",
                        "mov {fp}, rbp",
                        pc = out(reg) cur_pc,
                        sp = out(reg) stack_ptr,
                        fp = out(reg) frame_ptr,
                        options(nomem, nostack, preserves_flags),
                    );
                }
                (cur_pc, stack_ptr, frame_ptr, 0_u64)
            }
            #[cfg(target_arch = "riscv64")]
            {
                let (cur_pc, stack_ptr, frame_ptr, link_reg): (u64, usize, usize, u64);
                // SAFETY: Side-effect-free read of `pc`, `sp`, `s0`, and `ra`.
                unsafe {
                    core::arch::asm!(
                        "auipc {pc}, 0",
                        "mv {sp}, sp",
                        "mv {fp}, s0",
                        "mv {lr}, ra",
                        pc = out(reg) cur_pc,
                        sp = out(reg) stack_ptr,
                        fp = out(reg) frame_ptr,
                        lr = out(reg) link_reg,
                        options(nomem, nostack, preserves_flags),
                    );
                }
                (cur_pc, stack_ptr, frame_ptr, link_reg)
            }
            #[cfg(target_arch = "s390x")]
            {
                let (cur_pc, stack_ptr, frame_ptr, link_reg): (u64, usize, usize, u64);
                // SAFETY: Side-effect-free read of `pc`, `%r15`, `%r11`, and `%r14`.
                unsafe {
                    core::arch::asm!(
                        "larl {pc}, .",
                        "lgr {sp}, %r15",
                        "lgr {fp}, %r11",
                        "lgr {lr}, %r14",
                        pc = out(reg) cur_pc,
                        sp = out(reg) stack_ptr,
                        fp = out(reg) frame_ptr,
                        lr = out(reg) link_reg,
                        options(nomem, nostack, preserves_flags),
                    );
                }
                (cur_pc, stack_ptr, frame_ptr, link_reg)
            }
            #[cfg(target_arch = "powerpc64")]
            {
                let (cur_pc, stack_ptr, frame_ptr, link_reg): (u64, usize, usize, u64);
                // SAFETY: Side-effect-free read of `pc` (saving/restoring `lr`), `r1`, `r31`, and `lr`.
                unsafe {
                    core::arch::asm!(
                        "mflr {lr}",
                        "bcl 20, 31, 1f",
                        "1:",
                        "mflr {pc}",
                        "mtlr {lr}",
                        "mr {sp}, 1",
                        "mr {fp}, 31",
                        pc = out(reg) cur_pc,
                        sp = out(reg) stack_ptr,
                        fp = out(reg) frame_ptr,
                        lr = out(reg) link_reg,
                        options(nomem, nostack),
                    );
                }
                (cur_pc, stack_ptr, frame_ptr, link_reg)
            }
        }};
    }

    /// Virtually unwinds an active or paused ELF stack range `[low_sp .. stack_top)` across all 5 architectures.
    ///
    /// # Arguments
    /// * `low_sp` - Lower stack address bound.
    /// * `stack_top` - Upper stack address bound.
    ///
    /// # Returns
    /// `Some(Vec<UnwoundFrame>)` for real active or paused fiber stacks, or `None` for synthetic buffers.
    ///
    /// # Safety
    /// Caller must ensure `[low_sp .. stack_top)` belongs to a pinned readable stack.
    pub(super) unsafe fn try_unwind_range(
        low_sp: usize,
        stack_top: usize,
    ) -> Option<Vec<UnwoundFrame>> {
        let mut modules: Vec<EhFrameModule<'static>> = Vec::new();
        // SAFETY: `collect_phdr_module` only appends borrowed slices into `modules` during the call.
        unsafe {
            let _ = libc::dl_iterate_phdr(
                Some(collect_phdr_module),
                (&raw mut modules).cast::<libc::c_void>(),
            );
        }
        let host_arch = StackMapArch::current_host();
        let (seed, read_low, mc_addr_opt) = if let Some((mc, mc_addr)) =
            crate::arch::lookup_paused_context_entry_by_sp(low_sp)
        {
            (
                DwarfUnwindRegs::from_machine_context_for_arch(host_arch, &mc),
                low_sp,
                mc_addr,
            )
        } else {
            let (cur_pc, stack_ptr, frame_ptr, link_reg) = capture_live_elf_regs_in_frame!();
            let live_seed =
                DwarfUnwindRegs::from_live_seed(host_arch, cur_pc, stack_ptr, frame_ptr, link_reg);
            let is_active_thread_stack = stack_ptr <= low_sp
                && low_sp < stack_top
                && stack_top.saturating_sub(stack_ptr) <= 128 * 1024 * 1024
                && low_sp.saturating_sub(stack_ptr) <= 64 * 1024;
            if !is_active_thread_stack {
                return None;
            }
            (live_seed, stack_ptr, None)
        };

        // SAFETY: `[read_low .. stack_top)` is a pinned readable stack range.
        let read_stack_u64 =
            |addr: usize| unsafe { super::read_aligned_stack_u64(addr, read_low, stack_top) };
        let mut cursor = EhFrameUnwindCursor::with_paused_mc_addr(
            &modules,
            seed,
            (read_low, stack_top),
            mc_addr_opt,
            &read_stack_u64,
        )
        .with_fp_record_fallback();
        let mut frames = Vec::new();
        while let Some(frame) = cursor.next_frame() {
            if frame.call_sp > low_sp {
                frames.push(frame);
            }
        }
        (!frames.is_empty()).then_some(frames)
    }
}

/// Reads an 8-byte-aligned `u64` word at `addr` when `[addr .. addr + 8)` lies within `[read_low .. stack_top)`.
///
/// # Arguments
/// * `addr` - Candidate stack virtual address.
/// * `read_low` - Inclusive lower stack address bound.
/// * `stack_top` - Exclusive upper stack address bound.
///
/// # Returns
/// `Some(word)` when `addr` is 8-byte aligned and in bounds, else `None`.
///
/// # Safety
/// Caller must guarantee `[read_low .. stack_top)` spans a pinned readable stack allocation.
#[must_use]
pub const unsafe fn read_aligned_stack_u64(
    addr: usize,
    read_low: usize,
    stack_top: usize,
) -> Option<u64> {
    if addr.trailing_zeros() >= 3 && addr >= read_low && addr.saturating_add(8) <= stack_top {
        // SAFETY: `addr .. addr + 8` is 8-byte aligned inside pinned `[read_low .. stack_top)`.
        Some(unsafe { core::ptr::with_exposed_provenance::<u64>(addr).read() })
    } else {
        None
    }
}

/// Constructs a [`crate::eh_frame::MachoUnwindModule`] from a mapped 64-bit Mach-O `mach_header_64` pointer and ASLR `slide`.
///
/// # Arguments
/// * `hdr_ptr` - Pointer to at least `4,096` readable header bytes (`NULL` returns `None`).
/// * `slide` - Signed ASLR virtual-memory slide of the image.
///
/// # Returns
/// `Some(MachoUnwindModule)` if `hdr_ptr` exposes a valid `__TEXT,__unwind_info` section, else `None`.
///
/// # Safety
/// Caller must pass `NULL` or a pointer to at least `4,096` readable bytes (whose slid `__TEXT` sections are mapped when `__unwind_info` is present).
#[must_use]
pub unsafe fn macho_unwind_module_from_raw_header(
    hdr_ptr: *const u8,
    slide: i64,
) -> Option<crate::eh_frame::MachoUnwindModule<'static>> {
    if hdr_ptr.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees non-null `hdr_ptr` spans at least `4,096` readable header bytes.
    let hdr_page = unsafe { core::slice::from_raw_parts(hdr_ptr, 4096) };
    let sec = crate::frametable::parse_macho64_unwind_sections(hdr_page, slide)?;
    let (uw_addr, uw_len) = sec.unwind_info?;
    let mh_base_addr = usize::try_from(sec.text_bounds.0).unwrap_or(usize::MAX);
    let text_end_addr = usize::try_from(sec.text_bounds.1).unwrap_or(usize::MAX);
    // SAFETY: `__TEXT,__unwind_info` lies inside mapped read-only `__TEXT` segment.
    let unwind_info_bytes = unsafe {
        core::slice::from_raw_parts(core::ptr::with_exposed_provenance::<u8>(uw_addr), uw_len)
    };
    let eh_frame_module = sec.eh_frame.map(|(eh_addr, eh_len)| {
        // SAFETY: `__TEXT,__eh_frame` lies inside mapped read-only `__TEXT` segment.
        let eh_bytes = unsafe {
            core::slice::from_raw_parts(core::ptr::with_exposed_provenance::<u8>(eh_addr), eh_len)
        };
        crate::eh_frame::EhFrameModule {
            hdr_base_addr: eh_addr,
            hdr_bytes: &[],
            load_segments: vec![crate::eh_frame::EhModuleSegment {
                base_addr: eh_addr,
                bytes: eh_bytes,
            }],
        }
    });
    Some(crate::eh_frame::MachoUnwindModule {
        mh_base_addr,
        text_end_addr,
        unwind_info_bytes,
        eh_frame_module,
    })
}

/// Apple Darwin 64-bit Mach-O `__TEXT,__unwind_info` (+ `__TEXT,__eh_frame`) virtual stack unwinder.
#[cfg(target_vendor = "apple")]
mod macho_unwind {
    use crate::eh_frame::{DwarfUnwindRegs, MachoCompactUnwindCursor, MachoUnwindModule};
    use crate::frametable::{FrameUnwindCursor, StackMapArch, UnwoundFrame};

    /// Collects all loaded `dyld` Mach-O images exposing `__TEXT,__unwind_info` in the current process.
    ///
    /// # Returns
    /// Vector of [`MachoUnwindModule`] descriptors.
    #[must_use]
    pub(super) fn collect_loaded_macho_unwind_modules() -> Vec<MachoUnwindModule<'static>> {
        unsafe extern "C" {
            fn _dyld_image_count() -> u32;
            fn _dyld_get_image_header(image_index: u32) -> *const u8;
            fn _dyld_get_image_vmaddr_slide(image_index: u32) -> isize;
        }
        // SAFETY: `dyld` image accessors are read-only process metadata queries.
        let count = unsafe { _dyld_image_count() };
        let mut modules = Vec::new();
        for idx in 0..count {
            // SAFETY: `idx < count` yields a mapped `4 KiB` Mach-O header page (or `NULL`) and VM slide.
            let m_opt = unsafe {
                let hdr_ptr = _dyld_get_image_header(idx);
                let slide = i64::try_from(_dyld_get_image_vmaddr_slide(idx)).unwrap_or(0);
                super::macho_unwind_module_from_raw_header(hdr_ptr, slide)
            };
            modules.extend(m_opt);
        }
        modules
    }

    /// Virtually unwinds an active or paused Apple Darwin stack range `[low_sp .. stack_top)`.
    ///
    /// # Arguments
    /// * `low_sp` - Lower stack address bound.
    /// * `stack_top` - Upper stack address bound.
    ///
    /// # Returns
    /// `Some(Vec<UnwoundFrame>)` for real active or paused fiber stacks, or `None` for synthetic buffers.
    ///
    /// # Safety
    /// Caller must ensure `[low_sp .. stack_top)` belongs to a pinned readable stack.
    pub(super) unsafe fn try_unwind_range(
        low_sp: usize,
        stack_top: usize,
    ) -> Option<Vec<UnwoundFrame>> {
        let modules = collect_loaded_macho_unwind_modules();
        let host_arch = StackMapArch::current_host();
        let (seed, read_low, mc_addr_opt) =
            if let Some((mc, mc_addr)) = crate::arch::lookup_paused_context_entry_by_sp(low_sp) {
                (
                    DwarfUnwindRegs::from_machine_context_for_arch(host_arch, &mc),
                    low_sp,
                    mc_addr,
                )
            } else {
                #[cfg(target_arch = "aarch64")]
                let (live_seed, stack_ptr) = {
                    let (cur_pc, sp_v, fp_v, lr_v): (u64, usize, usize, u64);
                    // SAFETY: Side-effect-free read of `pc`, `sp`, `x29`, and `x30`.
                    unsafe {
                        core::arch::asm!(
                            "adr {pc}, .",
                            "mov {sp}, sp",
                            "mov {fp}, x29",
                            "mov {lr}, x30",
                            pc = out(reg) cur_pc,
                            sp = out(reg) sp_v,
                            fp = out(reg) fp_v,
                            lr = out(reg) lr_v,
                            options(nomem, nostack, preserves_flags),
                        );
                    }
                    (
                        DwarfUnwindRegs::from_live_seed(host_arch, cur_pc, sp_v, fp_v, lr_v),
                        sp_v,
                    )
                };
                #[cfg(target_arch = "x86_64")]
                let (live_seed, stack_ptr) = {
                    let (cur_pc, sp_v, fp_v): (u64, usize, usize);
                    // SAFETY: Side-effect-free read of `rip`, `rsp`, and `rbp`.
                    unsafe {
                        core::arch::asm!(
                            "lea {pc}, [rip + 0]",
                            "mov {sp}, rsp",
                            "mov {fp}, rbp",
                            pc = out(reg) cur_pc,
                            sp = out(reg) sp_v,
                            fp = out(reg) fp_v,
                            options(nomem, nostack, preserves_flags),
                        );
                    }
                    (
                        DwarfUnwindRegs::from_live_seed(host_arch, cur_pc, sp_v, fp_v, 0),
                        sp_v,
                    )
                };
                let is_active_thread_stack = stack_ptr <= low_sp
                    && low_sp < stack_top
                    && stack_top.saturating_sub(stack_ptr) <= 128 * 1024 * 1024
                    && low_sp.saturating_sub(stack_ptr) <= 64 * 1024;
                if !is_active_thread_stack {
                    return None;
                }
                (live_seed, stack_ptr, None)
            };

        // SAFETY: `[read_low .. stack_top)` is a pinned readable stack range.
        let read_stack_u64 =
            |addr: usize| unsafe { super::read_aligned_stack_u64(addr, read_low, stack_top) };
        let mut cursor = MachoCompactUnwindCursor::with_paused_mc_addr(
            &modules,
            seed,
            (read_low, stack_top),
            mc_addr_opt,
            &read_stack_u64,
        )
        .with_fp_record_fallback();
        let mut frames = Vec::new();
        while let Some(frame) = cursor.next_frame() {
            if frame.call_sp > low_sp {
                frames.push(frame);
            }
        }
        (!frames.is_empty()).then_some(frames)
    }
}

/// Unwinds up to `max_frames` return-PC words from `[low_sp .. stack_top)` using the host OS unwind
/// tables (Mach-O `__unwind_info`+`__eh_frame`, ELF `.eh_frame`, or Windows `.pdata`).
///
/// # Arguments
/// * `low_sp` - Lower stack address bound.
/// * `stack_top` - Upper stack address bound.
/// * `max_frames` - Maximum number of 63-bit-safe return PCs to collect.
///
/// # Returns
/// Vector of unwound return PCs (`empty` if `max_frames == 0` or `[low_sp .. stack_top)` has no host unwind entries).
///
/// # Safety
/// Caller must ensure `[low_sp .. stack_top)` belongs to a readable live or paused thread/fiber stack.
#[must_use]
pub unsafe fn unwind_host_stack_pcs(
    low_sp: usize,
    stack_top: usize,
    max_frames: usize,
) -> Vec<u64> {
    if max_frames == 0 || low_sp >= stack_top {
        return Vec::new();
    }
    #[cfg(any(unix, windows))]
    let mut pcs = Vec::new();
    #[cfg(not(any(unix, windows)))]
    let pcs = {
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
        Vec::new()
    };
    #[cfg(target_vendor = "apple")]
    // SAFETY: Caller guarantees `[low_sp .. stack_top)` is a readable stack range.
    if let Some(frames) = unsafe { macho_unwind::try_unwind_range(low_sp, stack_top) } {
        pcs.extend(
            frames
                .into_iter()
                .take(max_frames)
                .map(|f| (f.return_pc & 0x3FFF_FFFF_FFFF_FFFF).max(1)),
        );
    }
    #[cfg(all(unix, not(target_vendor = "apple")))]
    // SAFETY: Caller guarantees `[low_sp .. stack_top)` is a readable stack range.
    if let Some(frames) = unsafe { elf_unwind::try_unwind_range(low_sp, stack_top) } {
        pcs.extend(
            frames
                .into_iter()
                .take(max_frames)
                .map(|f| (f.return_pc & 0x3FFF_FFFF_FFFF_FFFF).max(1)),
        );
    }
    #[cfg(all(windows, target_arch = "x86_64"))]
    // SAFETY: Caller guarantees `[low_sp .. stack_top)` is a readable stack range; live capture is gated to `NT_TIB`.
    if let Some(mut cur) = unsafe {
        let (sb, sl, _) = crate::arch::read_current_win32_teb_stack_bounds();
        let teb = (
            usize::try_from(sb).unwrap_or(usize::MAX),
            usize::try_from(sl).unwrap_or(0),
        );
        Win64VirtualUnwindCursor::try_from_range_with_teb_and_backend(
            low_sp,
            stack_top,
            Some(teb),
            win64_ntdll::host_backend(),
        )
    } {
        pcs.extend(
            core::iter::from_fn(|| cur.next_frame())
                .take(max_frames)
                .map(|f| (f.return_pc & 0x3FFF_FFFF_FFFF_FFFF).max(1)),
        );
    }
    #[cfg(all(windows, target_arch = "aarch64"))]
    // SAFETY: Caller guarantees `[low_sp .. stack_top)` is a readable stack range; live capture is gated to `NT_TIB`.
    if let Some(mut cur) = unsafe {
        let (sb, sl, _) = crate::arch::read_current_win32_teb_stack_bounds();
        let teb = (
            usize::try_from(sb).unwrap_or(usize::MAX),
            usize::try_from(sl).unwrap_or(0),
        );
        WinArm64VirtualUnwindCursor::try_from_range_with_teb_and_backend(
            low_sp,
            stack_top,
            Some(teb),
            win_arm64_ntdll::host_backend(),
        )
    } {
        pcs.extend(
            core::iter::from_fn(|| cur.next_frame())
                .take(max_frames)
                .map(|f| (f.return_pc & 0x3FFF_FFFF_FFFF_FFFF).max(1)),
        );
    }
    pcs
}

impl FrametableRegistry {
    /// Resolves `SP`/`FP`-relative stack root slots, derived interior pointer pairs, and spilled CSR
    /// slots for a single matched [`CompactCallSiteEntry`].
    ///
    /// # Arguments
    /// * `entry` - Matched [`CompactCallSiteEntry`] descriptor.
    /// * `arch` - Target [`StackMapArch`] decoding `entry.csr_mask`.
    /// * `ctx` - Activation coordinates `(call_sp, base_fp, stack_bounds, saved_csrs)`.
    /// * `out_slots` - Destination mutable base-pointer stack slot accumulator.
    /// * `out_derived` - Destination derived interior pointer fixup accumulator.
    ///
    /// # Safety
    /// Caller must ensure `ctx.stack_bounds` spans a pinned readable/writable native or fiber stack.
    pub(super) unsafe fn collect_entry_slots_for_frame(
        &self,
        entry: CompactCallSiteEntry,
        arch: StackMapArch,
        ctx: &FrameSlotContext<'_>,
        out_slots: &mut Vec<*mut u64>,
        out_derived: &mut Vec<DerivedPointerFixup>,
    ) {
        for loc in self.site_locations(entry) {
            if let Some(slot_ptr) = resolve_frame_slot_ptr(
                loc.base,
                loc.byte_offset,
                ctx.call_sp,
                ctx.base_fp,
                ctx.stack_bounds,
            ) {
                out_slots.push(slot_ptr);
            }
        }
        for rel in self.site_derived_pairs(entry) {
            if let (Some(b_ptr), Some(d_ptr)) = (
                resolve_frame_slot_ptr(
                    rel.base_reg,
                    rel.base_offset,
                    ctx.call_sp,
                    ctx.base_fp,
                    ctx.stack_bounds,
                ),
                resolve_frame_slot_ptr(
                    rel.derived_reg,
                    rel.derived_offset,
                    ctx.call_sp,
                    ctx.base_fp,
                    ctx.stack_bounds,
                ),
            ) {
                // SAFETY: Both `b_ptr` and `d_ptr` were bounds-checked within `ctx.stack_bounds`.
                let (init_b, init_d) = unsafe { (b_ptr.read(), d_ptr.read()) };
                out_derived.push(DerivedPointerFixup {
                    base_slot: b_ptr,
                    derived_slot: d_ptr,
                    initial_base: init_b,
                    initial_derived: init_d,
                });
            }
        }
        if entry.csr_mask != 0 {
            let (low, high) = ctx.stack_bounds;
            for &SavedCsrSlot {
                dwarf_reg,
                slot_addr,
            } in ctx.saved_csrs
            {
                let in_stack = slot_addr >= low && slot_addr.saturating_add(8) <= high;
                if (arch.encode_csr_mask(&[dwarf_reg]) & entry.csr_mask) != 0
                    && slot_addr.trailing_zeros() >= 3
                    && (in_stack || crate::arch::is_paused_context_word_slot(low, slot_addr))
                {
                    out_slots.push(core::ptr::with_exposed_provenance_mut::<u64>(slot_addr));
                }
            }
        }
    }

    /// Collects root slots and derived fixups for every matching activation yielded by `cursor`.
    ///
    /// # Arguments
    /// * `sites` - Sorted [`CompactCallSiteEntry`] slice.
    /// * `cursor` - Active [`FrameUnwindCursor`] stepping outward across call frames.
    /// * `arch` - Target [`StackMapArch`].
    /// * `out_slots` - Output vector receiving mutable root slot addresses.
    /// * `out_derived` - Output vector receiving derived interior pointer fixups.
    ///
    /// # Safety
    /// Caller must ensure every `stack_bounds` yielded by `cursor` belongs to a pinned readable/writable stack.
    unsafe fn collect_frames_from_cursor_in_sorted(
        &self,
        sites: &[CompactCallSiteEntry],
        cursor: &mut dyn FrameUnwindCursor,
        arch: StackMapArch,
        out_slots: &mut Vec<*mut u64>,
        out_derived: &mut Vec<DerivedPointerFixup>,
    ) {
        while let Some(frame) = cursor.next_frame() {
            if let Some(entry) = Self::find_site_in_sorted(sites, frame.return_pc) {
                let ctx = FrameSlotContext {
                    call_sp: frame.call_sp,
                    base_fp: frame.frame_fp,
                    stack_bounds: frame.stack_bounds,
                    saved_csrs: &frame.saved_csr_slots,
                };
                // SAFETY: Caller upholds pinned stack readability/writability for `frame.stack_bounds`.
                unsafe {
                    self.collect_entry_slots_for_frame(entry, arch, &ctx, out_slots, out_derived);
                }
            }
        }
    }

    /// Walks an activation chain yielded by any [`FrameUnwindCursor`] (such as Windows `.pdata`
    /// `RtlVirtualUnwind` or [`crate::frametable::SimulatedUnwindCursor`]), collecting stack root
    /// slots, derived interior fixups, and spilled callee-saved register slots.
    ///
    /// # Arguments
    /// * `cursor` - Active [`FrameUnwindCursor`] stepping outward across call frames.
    /// * `arch` - Target [`StackMapArch`].
    /// * `out_slots` - Output vector receiving mutable root slot addresses.
    /// * `out_derived` - Output vector receiving derived interior pointer fixups.
    ///
    /// # Safety
    /// Caller must ensure every `stack_bounds` yielded by `cursor` belongs to a pinned readable/writable stack.
    pub unsafe fn walk_frames_with_cursor<C: FrameUnwindCursor>(
        &self,
        cursor: &mut C,
        arch: StackMapArch,
        out_slots: &mut Vec<*mut u64>,
        out_derived: &mut Vec<DerivedPointerFixup>,
    ) {
        self.with_sorted_sites(|sites, _| {
            // SAFETY: Caller upholds pinned stack readability/writability for `cursor` frames.
            unsafe {
                self.collect_frames_from_cursor_in_sorted(
                    sites,
                    cursor,
                    arch,
                    out_slots,
                    out_derived,
                );
            }
        });
    }

    /// Collects stack and CSR root slots across a pre-unwound `frames` vector against pre-sorted `sites`.
    ///
    /// # Arguments
    /// * `sites` - Return-PC-sorted [`CompactCallSiteEntry`] slice.
    /// * `frames` - Virtually unwound [`UnwoundFrame`] records.
    /// * `arch` - Target [`StackMapArch`] governing DWARF register numbers.
    /// * `out_slots` - Output vector receiving writable `*mut u64` root slot addresses.
    /// * `out_derived` - Output vector receiving derived interior pointer fixup descriptors.
    ///
    /// # Safety
    /// Caller must ensure every `frame.stack_bounds` spans a pinned readable/writable stack.
    #[cfg(unix)]
    unsafe fn collect_unwound_frames_in_sorted(
        &self,
        sites: &[CompactCallSiteEntry],
        frames: &[UnwoundFrame],
        arch: StackMapArch,
        out_slots: &mut Vec<*mut u64>,
        out_derived: &mut Vec<DerivedPointerFixup>,
    ) {
        for frame in frames {
            if let Some(entry) = Self::find_site_in_sorted(sites, frame.return_pc) {
                let ctx = FrameSlotContext {
                    call_sp: frame.call_sp,
                    base_fp: frame.frame_fp,
                    stack_bounds: frame.stack_bounds,
                    saved_csrs: &frame.saved_csr_slots,
                };
                // SAFETY: `frame.stack_bounds` spans the pinned `[read_low .. stack_top)` stack.
                unsafe {
                    self.collect_entry_slots_for_frame(entry, arch, &ctx, out_slots, out_derived);
                }
            }
        }
    }

    /// Walks native thread and fiber stack `(low_sp, stack_top)` ranges using binary search over
    /// the lazily sorted [`CompactCallSiteEntry`] index, collecting `*mut u64` root slots and [`DerivedPointerFixup`]s.
    ///
    /// # Arguments
    /// * `ranges` - `(low_sp, stack_top)` stack address intervals to walk.
    /// * `arch` - Target [`StackMapArch`] (`Aarch64`, `X86_64`, or `X86_64Win64` frame stepping).
    /// * `out_slots` - Output vector receiving mutable base-pointer stack slot addresses.
    /// * `out_derived` - Output vector receiving derived interior pointer fixup descriptors.
    ///
    /// # Safety
    /// Caller must ensure every `(low_sp, stack_top)` range belongs to a pinned, readable/writable
    /// mutator or suspended continuation stack.
    pub unsafe fn walk_native_stack_ranges(
        &self,
        ranges: &[(usize, usize)],
        arch: StackMapArch,
        out_slots: &mut Vec<*mut u64>,
        out_derived: &mut Vec<DerivedPointerFixup>,
    ) {
        self.with_sorted_sites(|sites, _| {
            #[cfg(windows)]
            let win_teb = {
                let (sb, sl, _) = crate::arch::read_current_win32_teb_stack_bounds();
                Some((
                    usize::try_from(sb).unwrap_or(usize::MAX),
                    usize::try_from(sl).unwrap_or(0),
                ))
            };
            for &(low_sp, stack_top) in ranges {
                #[cfg(all(windows, target_arch = "x86_64"))]
                {
                    // SAFETY: `[low_sp .. stack_top)` is a pinned native/fiber stack on Win64; live capture is gated to `win_teb`.
                    if let Some(mut win_cur) = unsafe {
                        Win64VirtualUnwindCursor::try_from_range_with_teb_and_backend(
                            low_sp,
                            stack_top,
                            win_teb,
                            win64_ntdll::host_backend(),
                        )
                    } {
                        // SAFETY: `win_cur` yields frames within pinned `[low_sp .. stack_top)`.
                        unsafe {
                            self.collect_frames_from_cursor_in_sorted(
                                sites,
                                &mut win_cur,
                                arch,
                                out_slots,
                                out_derived,
                            );
                        }
                        continue;
                    }
                }
                #[cfg(all(windows, target_arch = "aarch64"))]
                {
                    // SAFETY: `[low_sp .. stack_top)` is a pinned native/fiber stack on Windows ARM64; live capture is gated to `win_teb`.
                    if let Some(mut win_cur) = unsafe {
                        WinArm64VirtualUnwindCursor::try_from_range_with_teb_and_backend(
                            low_sp,
                            stack_top,
                            win_teb,
                            win_arm64_ntdll::host_backend(),
                        )
                    } {
                        // SAFETY: `win_cur` yields frames within pinned `[low_sp .. stack_top)`.
                        unsafe {
                            self.collect_frames_from_cursor_in_sorted(
                                sites,
                                &mut win_cur,
                                arch,
                                out_slots,
                                out_derived,
                            );
                        }
                        continue;
                    }
                }
                #[cfg(all(unix, not(target_vendor = "apple")))]
                {
                    // SAFETY: `[low_sp .. stack_top)` is a pinned native or continuation stack on ELF Unix.
                    if let Some(elf_frames) =
                        unsafe { elf_unwind::try_unwind_range(low_sp, stack_top) }
                    {
                        // SAFETY: `elf_frames` belong to pinned `[low_sp .. stack_top)`.
                        unsafe {
                            self.collect_unwound_frames_in_sorted(
                                sites,
                                &elf_frames,
                                arch,
                                out_slots,
                                out_derived,
                            );
                        }
                        continue;
                    }
                }
                #[cfg(target_vendor = "apple")]
                {
                    // SAFETY: `[low_sp .. stack_top)` is a pinned native or continuation stack on Apple Darwin.
                    if let Some(macho_frames) =
                        unsafe { macho_unwind::try_unwind_range(low_sp, stack_top) }
                    {
                        // SAFETY: `macho_frames` belong to pinned `[low_sp .. stack_top)`.
                        unsafe {
                            self.collect_unwound_frames_in_sorted(
                                sites,
                                &macho_frames,
                                arch,
                                out_slots,
                                out_derived,
                            );
                        }
                        continue;
                    }
                }
                // SAFETY: `(low_sp, stack_top)` is a pinned mutator or continuation stack.
                unsafe {
                    self.walk_single_range_word_scan(
                        sites,
                        (low_sp, stack_top),
                        arch,
                        out_slots,
                        out_derived,
                    );
                }
            }
        });
    }
}

/// Walks the `CAMLparam*` / `CAMLlocal*` (`CamlRootsBlock`) C FFI shadow stack on `domain_state`.
///
/// # Arguments
/// * `head` - Head pointer `domain_state.local_roots`.
/// * `out_slots` - Destination vector receiving every registered `*mut u64` C local root slot.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `ntables` exceeds `5`, `nitems < 0`, or an active table pointer is null.
///
/// # Safety
/// Caller must ensure the `CamlRootsBlock` linked list starting at `head` consists of valid live C stack frames.
pub unsafe fn collect_c_local_roots(
    head: *mut CamlRootsBlock,
    out_slots: &mut Vec<*mut u64>,
) -> OlangResult<()> {
    let mut cur = head;
    while !cur.is_null() {
        // SAFETY: Caller guarantees `cur` points to a valid `CamlRootsBlock` frame on the C stack.
        let frame = unsafe { cur.read() };
        if !(0..=5).contains(&frame.ntables) || frame.nitems < 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "gc-roots",
                reason: format!(
                    "corrupted caml__roots_block: ntables={} nitems={}",
                    frame.ntables, frame.nitems
                ),
            });
        }
        let ntables = usize::try_from(frame.ntables).unwrap_or(0);
        let nitems = usize::try_from(frame.nitems).unwrap_or(0);
        let mut t_idx = 0_usize;
        while t_idx < ntables {
            let tbl_ptr = frame
                .tables
                .get(t_idx)
                .copied()
                .unwrap_or_default()
                .as_mut_ptr();
            if nitems > 0 && tbl_ptr.is_null() {
                return Err(OlangError::RuntimeFault {
                    subsystem: "gc-roots",
                    reason: format!("null table pointer at index {t_idx} in caml__roots_block"),
                });
            }
            let mut item_idx = 0_usize;
            while item_idx < nitems {
                // SAFETY: `item_idx < nitems` on validated `tbl_ptr`.
                let slot_ptr = unsafe { tbl_ptr.add(item_idx) };
                out_slots.push(slot_ptr);
                item_idx = item_idx.saturating_add(1);
            }
            t_idx = t_idx.saturating_add(1);
        }
        cur = frame.next.as_mut_ptr();
    }
    Ok(())
}
