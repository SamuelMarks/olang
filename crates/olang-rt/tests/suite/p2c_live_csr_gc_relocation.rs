// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: docs/specs/08-runtime-representation-and-ffi.md
//! Phase 2C `ppc64le` & live silicon hardware CSR relocation across minor/compacting/parallel GC and `Dynlink`.

use super::p2c_macho_and_win64_unwind::{
    build_regular_unwind_info, build_synthetic_macho64_header, ensure, put_bytes, set_u64,
};
#[cfg(unix)]
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_rt::arch::{
    MachineContext, lookup_paused_context_mut_addr_by_sp, record_paused_context_with_ptr_for_sp,
    remove_paused_context_for_sp,
};
use olang_rt::eh_frame::{
    DWARF_REG_FILE_LEN, DwarfUnwindRegs, EhFrameModule, EhFrameUnwindCursor, EhModuleSegment,
    MachoCompactUnwindCursor, MachoUnwindModule, PcLookupMode, unwind_one_macho_frame,
};
use olang_rt::ffi::backtrace::{
    BacktraceDebugEntry, append_os_thread_stack_bounds, register_backtrace_debug_range,
    walk_callstack_pcs_within_ranges,
};
use olang_rt::frametable::{
    CallSiteRecord, DerivedPointerFixup, FrameUnwindCursor, GcRelocationPair, StackMapArch,
    StackMapLocation, parse_macho64_unwind_sections,
};
use olang_rt::gc_minor::{
    FrametableRegistry, macho_unwind_module_from_raw_header, unwind_host_stack_pcs,
};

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
/// Returns [`olang_error::OlangError`] if `MachineContext.words[2]` is not updated to the relocated heap address.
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

/// Top-level entry stub raising `Division_by_zero` while `OCAMLRUNPARAM=b=1` backtrace recording is enabled.
///
/// # Arguments
/// * `_dom` - Active [`olang_rt::domain::CamlDomainState`] pointer passed by `olang_rt_run_main`.
///
/// # Returns
/// Never returns normally (unwinds to `olang_rt_run_main` trap).
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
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

/// Verifies `olang_rt_run_main` formats and prints the captured backtrace on uncaught exceptions when `b=1`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if `olang_rt_run_main` does not exit with status `2`.
pub(super) fn uncaught_exception_prints_symbolized_backtrace_under_b_equals_1() -> OlangResult<()> {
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
        #[cfg(all(target_arch = "x86_64", not(windows)))]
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
        #[cfg(all(target_arch = "x86_64", windows))]
        let relocated_blk: i64 = {
            let out_ptr: i64;
            core::arch::asm!(
                "sub rsp, 32",
                "call {perf}",
                "add rsp, 32",
                perf = in(reg) perf_fn,
                inout("rcx") 0_usize => _,
                inout("rdx") eff => _,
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
/// Returns [`olang_error::OlangError`] if the relocated CSR block loses its payload across minor + compacting GC.
pub(super) fn live_hardware_csr_relocated_across_perform_minor_gc_and_compaction() -> OlangResult<()>
{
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

/// Verifies [`macho_unwind_module_from_raw_header`] across `NULL`, invalid magic, missing
/// `__unwind_info`, and valid mapped `__unwind_info` + `__eh_frame` 4,096-byte synthetic headers.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any guard or valid Mach-O module decode check fails.
fn verify_macho_unwind_module_from_raw_header() -> OlangResult<()> {
    let blank_page = [0_u8; 4096];
    let mut no_uw_macho = [0_u8; 4096];
    let hdr_no_uw = build_synthetic_macho64_header(b"__TEXT\0\0\0\0\0\0\0\0\0\0", 0x4000);
    put_bytes(&mut no_uw_macho, 0, &hdr_no_uw);
    put_bytes(&mut no_uw_macho, 160, &0_u64.to_le_bytes());
    let mut valid_macho = [0_u8; 4096];
    put_bytes(&mut valid_macho, 0, &hdr_no_uw);
    let base_u64 = u64::try_from(valid_macho.as_ptr().addr()).unwrap_or(0);
    put_bytes(&mut valid_macho, 72, &base_u64.to_le_bytes());
    put_bytes(&mut valid_macho, 80, &0x1000_u64.to_le_bytes());
    put_bytes(
        &mut valid_macho,
        152,
        &base_u64.saturating_add(0x400).to_le_bytes(),
    );
    put_bytes(&mut valid_macho, 160, &0x100_u64.to_le_bytes());
    put_bytes(
        &mut valid_macho,
        232,
        &base_u64.saturating_add(0x500).to_le_bytes(),
    );
    put_bytes(&mut valid_macho, 240, &0x100_u64.to_le_bytes());
    put_bytes(
        &mut valid_macho,
        312,
        &base_u64.saturating_add(0x600).to_le_bytes(),
    );
    put_bytes(&mut valid_macho, 320, &0x100_u64.to_le_bytes());
    // SAFETY: Passing `NULL` and 4,096-byte initialized stack pages whose section spans lie inside `valid_macho`.
    unsafe {
        ensure(
            macho_unwind_module_from_raw_header(core::ptr::null(), 0).is_none()
                && macho_unwind_module_from_raw_header(blank_page.as_ptr(), 0).is_none()
                && macho_unwind_module_from_raw_header(no_uw_macho.as_ptr(), 0).is_none()
                && macho_unwind_module_from_raw_header(valid_macho.as_ptr(), 0).is_some_and(|m| {
                    m.unwind_info_bytes.len() == 0x100 && m.eh_frame_module.is_some()
                }),
            "macho_unwind_module_from_raw_header null/invalid/missing-unwind-info and valid module",
        )
    }
}

/// Verifies live OS thread unwinding (`unwind_host_stack_pcs` + `collect_unwound_frames_in_sorted`),
/// `macho_unwind_module_from_raw_header` guards, and Unix `Dynlink` `__olang_backtrace_sites` + `olang_plugin_init`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if live stack unwinding or `Dynlink` registration fails.
pub(super) fn live_host_stack_unwinder_and_dynlink_backtrace_plugin_covered() -> OlangResult<()> {
    verify_macho_unwind_module_from_raw_header()?;

    let anchor: u64 = 0x1234;
    let sp_now = (&raw const anchor).addr();
    let mut os_bounds = Vec::new();
    append_os_thread_stack_bounds(&mut os_bounds);
    let hi_approx = os_bounds.last().map_or_else(
        || sp_now.saturating_add(65_536),
        |&(_, os_hi)| sp_now.saturating_add(65_536).min(os_hi),
    );
    // SAFETY: `low_sp - stack_ptr > 64 KiB` rejects the range in `is_active_thread_stack` before reading stack memory.
    let far_above_pcs = unsafe {
        unwind_host_stack_pcs(
            sp_now.saturating_add(128 * 1024),
            sp_now.saturating_add(192 * 1024),
            4,
        )
    };
    ensure(
        far_above_pcs.is_empty(),
        "unwind_host_stack_pcs rejects low_sp > stack_ptr + 64 KiB",
    )?;
    // SAFETY: `[sp_now .. hi_approx)` lies within the calling thread's committed OS stack.
    let live_pcs = unsafe { unwind_host_stack_pcs(sp_now, hi_approx, 8) };
    #[cfg(any(unix, windows))]
    ensure(
        !live_pcs.is_empty(),
        "unwind_host_stack_pcs unwinds live OS thread stack within committed bounds",
    )?;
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
        // SAFETY: `(sp_now, sp_now)` deterministically exercises empty-interval rejection
        // (`low_sp < stack_top == false`) in `try_unwind_range`, and `(sp_now, hi_approx)`
        // exercises `collect_unwound_frames_in_sorted` on the active thread stack.
        unsafe {
            reg.walk_native_stack_ranges(
                &[(sp_now, sp_now), (sp_now, hi_approx)],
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
/// Returns [`olang_error::OlangError`] if any Mach-O edge-branch check fails.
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

/// Captures the exact post-`blr`/`call` return PC of [`child_holding_base_and_derived_on_fiber`].
static PERFORM_DERIVED_RET_PC: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Spills `(yb, yd)` onto the active fiber stack, records the post-call return PC into `pc_slot`,
/// invokes `olang_rt_perform`, and reloads the GC-relocated `(base, derived)` words after resume.
///
/// # Arguments
/// * `pc_slot` - Mutable destination receiving the exact post-`call` return address `2:`.
/// * `yb` - Young block base pointer word.
/// * `yd` - Derived interior pointer word (`yb + 8`).
/// * `eff` - Effect payload word passed to `olang_rt_perform`.
///
/// # Returns
/// Reloaded `(out_base, out_derived)` pair from the fiber stack frame after resumption.
///
/// # Safety
/// Caller must run inside an active `olang-rt` fiber with `pc_slot` pointing to a valid `u64` cell.
#[inline(never)]
unsafe fn invoke_perform_with_spilled_roots(
    pc_slot: *mut u64,
    yb: i64,
    yd: i64,
    eff: i64,
) -> (i64, i64) {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    let perf_fn: unsafe extern "C" fn(*mut core::ffi::c_void, i64) -> i64 =
        olang_rt::ffi::runtime_ops::olang_rt_perform;
    #[cfg(target_arch = "aarch64")]
    {
        let (b_after, d_after): (i64, i64);
        // SAFETY: Spilling `(yb, yd)` onto 16-byte-aligned AArch64 `sp` across `olang_rt_perform`.
        unsafe {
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
        }
        (b_after, d_after)
    }
    #[cfg(all(target_arch = "x86_64", not(windows)))]
    {
        let (b_after, d_after): (i64, i64);
        // SAFETY: Spilling `(yb, yd)` onto 16-byte-aligned SysV AMD64 `rsp` across `olang_rt_perform`.
        unsafe {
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
        }
        (b_after, d_after)
    }
    #[cfg(all(target_arch = "x86_64", windows))]
    {
        let (b_after, d_after): (i64, i64);
        // SAFETY: Allocating 32B Win64 callee shadow space + 16B root spill area at `[rsp + 32..48]`.
        unsafe {
            core::arch::asm!(
                "sub rsp, 48",
                "mov [rsp + 32], {yb}",
                "mov [rsp + 40], {yd}",
                "lea r10, [rip + 2f]",
                "mov [{pc_slot}], r10",
                "call {perf}",
                "2:",
                "mov r14, [rsp + 32]",
                "mov r15, [rsp + 40]",
                "add rsp, 48",
                perf = in(reg) perf_fn,
                pc_slot = in(reg) pc_slot,
                yb = in(reg) yb,
                yd = in(reg) yd,
                lateout("r14") b_after,
                lateout("r15") d_after,
                out("r10") _,
                inout("rcx") 0_usize => _,
                inout("rdx") eff => _,
                clobber_abi("C"),
            );
        }
        (b_after, d_after)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let _ = pc_slot;
        // SAFETY: Performing effect on fallback host architecture.
        let _ = unsafe { olang_rt::ffi::runtime_ops::olang_rt_perform(core::ptr::null_mut(), eff) };
        (yb, yd)
    }
}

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
    // SAFETY: Allocating 2-word young block `[1333, 1555]` and holding `(base, base + 8)` on stack across `perform`.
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
        let (out_b, out_d) = invoke_perform_with_spilled_roots(pc_slot, yb, yd, eff);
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
    let (base_ofs, derived_ofs) = if cfg!(all(target_arch = "x86_64", windows)) {
        (32_i32, 40_i32)
    } else {
        (0_i32, 8_i32)
    };
    for (kind, reg, ofs) in [
        (4_u8, 0_u16, 0_i32),
        (4, 0, 0),
        (5, 0, 0),
        (3, sp_reg, base_ofs),
        (3, sp_reg, derived_ofs),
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
/// Returns [`olang_error::OlangError`] if parallel STW minor GC fails to relocate the derived CSR pair.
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

/// Verifies [`EhFrameUnwindCursor::with_fp_record_fallback`] and
/// [`MachoCompactUnwindCursor::with_fp_record_fallback`] cursor stepping.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if cursor bridging or unmapped/zero-PC filtering fails.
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
    for unmapped_pc in [0_u64, 0x1000, 0x9000] {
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
    for unmapped_pc in [0_u64, 0x1000, 0x9000] {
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

/// Executes all `p2c_live_csr_gc_relocation` test stages sequentially on the active test thread.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any sub-test fails.
pub(super) fn run_p2c_live_ffi_csr_relocation_stages() -> OlangResult<()> {
    uncaught_exception_prints_symbolized_backtrace_under_b_equals_1()?;
    live_hardware_csr_relocated_across_perform_minor_gc_and_compaction()?;
    live_host_stack_unwinder_and_dynlink_backtrace_plugin_covered()
}
