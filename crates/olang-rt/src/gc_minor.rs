// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Per-domain generational minor bump arena and Cheney promotion collector.
//!
//! Includes the `caml_modify` remembered set, `@olang_frametable_*` stack-root walker,
//! and `CAMLparam`/`CAMLlocal` C FFI shadow-stack root scanner.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};

use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, Wosize};

use crate::domain::{AbiPtr64, CamlDomainState, CamlRootsBlock, STW_INTERRUPT_LIMIT};
use crate::frametable::{
    CallSiteRecord, CompactCallSiteEntry, CompactLocKind, CompactStackMapLoc, DerivedPointerFixup,
    DerivedSlotRelocation, FrameUnwindCursor, GcRelocationPair, IndexSortState, SavedCsrSlot,
    ShadowStackRootMode, StackMapArch, StackMapLocation, StackMapSectionParser, StackSlotBase,
    UnwoundFrame, apply_post_promotion_fixups, resolve_frame_slot_ptr,
};
use crate::gc_major::{MajorGcPhase, MajorHeap};
use crate::ports::OsMemoryPort;
use crate::value::{DecodedHeader, RuntimeValue};

/// Maximum payload word count (`wosize`) eligible for minor-heap bump allocation (`256` words).
pub const MAX_YOUNG_WOSIZE: u64 = 256;

/// C-ABI frametable descriptor entry emitted per safepoint call site in `@olang_frametable_<unit>`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RawFrametableEntry {
    /// Return program-counter address immediately following the safepoint call instruction.
    pub return_pc: u64,
    /// Total stack frame size in bytes (`0` for leaf/terminal sentinel frames).
    pub frame_size_bytes: u32,
    /// Number of signed 32-bit byte offsets in `live_offsets_ptr`.
    pub num_live_roots: u32,
    /// Pointer to `num_live_roots` signed byte offsets relative to the frame base pointer.
    pub live_offsets_ptr: *const i32,
}

/// C-ABI per-compilation-unit frametable header registered via `@olang_rt_register_frametable`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RawFrametable {
    /// Number of [`RawFrametableEntry`] records in `entries_ptr`.
    pub num_entries: usize,
    /// Pointer to contiguous [`RawFrametableEntry`] array.
    pub entries_ptr: *const RawFrametableEntry,
}

/// Validated safe Rust representation of a single safepoint's stack frame layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrametableDescriptor {
    /// Return address key (`PC`).
    pub return_pc: u64,
    /// Stack frame size in bytes.
    pub frame_size_bytes: u32,
    /// Signed byte offsets from the frame base address holding live `RuntimeValue` words.
    pub live_root_byte_offsets: Vec<i32>,
}

/// Extended LLVM `StackMap` v3 metadata associated with a [`FrametableDescriptor`] `return_pc`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StackMapSiteExtras {
    /// Signed byte offsets relative to the frame pointer (`FP` / `x29` / `%rbp`).
    pub fp_root_byte_offsets: Vec<i32>,
    /// Derived interior pointer relocation pairs (`derived != base`).
    pub derived_relocations: Vec<DerivedSlotRelocation>,
    /// Callee-saved DWARF register numbers live across the statepoint.
    pub callee_saved_regs: Vec<u16>,
}

/// Interior flat call-site vector and [`IndexSortState`] guarded by a lightweight `RwLock`.
#[derive(Debug)]
struct CompactSiteIndex {
    /// Flat contiguous `24`-byte call-site descriptors.
    sites: Vec<CompactCallSiteEntry>,
    /// Lazy sort and deduplication state of `sites`.
    sort_state: IndexSortState,
    /// Target [`StackMapArch`] used to encode/decode 16-bit CSR bitmasks.
    arch: StackMapArch,
}

/// Per-frame coordinates passed into [`FrametableRegistry::collect_entry_slots_for_frame`].
struct FrameSlotContext<'a> {
    /// Active call-site stack pointer (`SP` / `RSP`).
    call_sp: usize,
    /// Active call-site frame pointer (`x29` / `RBP`).
    base_fp: usize,
    /// Enclosing `(low_sp, stack_top)` stack segment bounds.
    stack_bounds: (usize, usize),
    /// Spilled callee-saved register slots recovered from inner frames.
    saved_csrs: &'a [SavedCsrSlot],
}

/// `PE32+` `.pdata` function table entry on `x86_64` (`12` bytes: `[BeginAddress, EndAddress, UnwindData]`).
#[repr(C)]
pub struct PeRuntimeFunctionX64 {
    /// Function start RVA.
    pub begin_address: u32,
    /// Function end RVA.
    pub end_address: u32,
    /// `.xdata` `UNWIND_INFO` RVA.
    pub unwind_data: u32,
}

/// `KNONVOLATILE_CONTEXT_POINTERS` on `Win64` tracking stack spill addresses of `Xmm0..15` and `Rax..R15`.
#[repr(C)]
pub struct Win64NonvolatileContextPointers {
    /// Saved `Xmm0..Xmm15` 128-bit spill pointers.
    pub floating_context: [*mut [u64; 2]; 16],
    /// Saved `Rax..R15` 64-bit spill pointers (`Rbx=3, Rbp=5, Rsi=6, Rdi=7, R12..R15=12..15`).
    pub integer_context: [*mut u64; 16],
}

impl Win64NonvolatileContextPointers {
    /// Seeds `integer_context` non-volatile register pointers from a paused `Win64` fiber's live
    /// [`crate::arch::MachineContext`] base address (`mc_mut_addr`) so unspilled CSR roots in
    /// `MachineContext.words` are relocated in place across minor GC and `Gc.compact`.
    ///
    /// # Arguments
    /// * `mc_mut_addr` - Optional live mutable `MachineContext` base address.
    ///
    /// # Returns
    /// Initialized [`Win64NonvolatileContextPointers`].
    #[must_use]
    pub fn seed_from_paused_win64_mc_addr(mc_mut_addr: Option<usize>) -> Self {
        let mut integer_context = [core::ptr::null_mut(); 16];
        if let Some(base) = mc_mut_addr
            && base != 0
        {
            for (win_idx, word_idx) in [
                (3_usize, 0_usize),
                (5, 1),
                (7, 2),
                (6, 3),
                (12, 4),
                (13, 5),
                (14, 6),
                (15, 7),
            ] {
                let ptr = core::ptr::with_exposed_provenance_mut::<u64>(
                    base.saturating_add(word_idx.saturating_mul(8)),
                );
                let _ = integer_context.get_mut(win_idx).map(|slot| *slot = ptr);
            }
        }
        Self {
            floating_context: [core::ptr::null_mut(); 16],
            integer_context,
        }
    }
}

/// `Win64` `CONTEXT` register snapshot (`1232` bytes, 16-byte aligned) mutated by `RtlVirtualUnwind`.
#[repr(C, align(16))]
pub struct Win64UnwindContext {
    /// Parameter home space `P1Home..P6Home`.
    pub homes: [u64; 6],
    /// `ContextFlags` and `MxCsr`.
    pub flags_and_mxcsr: [u32; 2],
    /// Segment selectors and `EFlags`.
    pub segs_and_eflags: [u32; 4],
    /// Hardware debug registers `Dr0..Dr7`.
    pub debug_regs: [u64; 6],
    /// Integer registers `Rax=0, Rcx=1, Rdx=2, Rbx=3, Rsp=4, Rbp=5, Rsi=6, Rdi=7, R8..R15=8..15`.
    pub gpr: [u64; 16],
    /// Instruction pointer `Rip`.
    pub rip: u64,
    /// `XMM_SAVE_AREA32`, vector registers, and debug control tail (`976` bytes).
    pub tail: [u64; 122],
}

impl Win64UnwindContext {
    /// Creates an all-zero [`Win64UnwindContext`].
    ///
    /// # Returns
    /// Zero-initialized [`Win64UnwindContext`].
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            homes: [0; 6],
            flags_and_mxcsr: [0; 2],
            segs_and_eflags: [0; 4],
            debug_regs: [0; 6],
            gpr: [0; 16],
            rip: 0,
            tail: [0; 122],
        }
    }

    /// Seeds a [`Win64UnwindContext`] from a paused `Win64` fiber [`crate::arch::MachineContext`].
    ///
    /// # Arguments
    /// * `mc` - Paused `Win64` [`crate::arch::MachineContext`] (`words[0..10]` = `rbx, rbp, rdi, rsi, r12..r15, rsp, rip`).
    ///
    /// # Returns
    /// Populated [`Win64UnwindContext`].
    #[must_use]
    pub const fn from_win64_machine_context(mc: &crate::arch::MachineContext) -> Self {
        let [
            reg_bx,
            frame_base,
            dest_idx,
            src_idx,
            r12_val,
            r13_val,
            r14_val,
            r15_val,
            stack_ptr,
            instr_ptr,
            ..,
        ] = mc.words;
        Self {
            homes: [0; 6],
            flags_and_mxcsr: [0; 2],
            segs_and_eflags: [0; 4],
            debug_regs: [0; 6],
            gpr: [
                0, 0, 0, reg_bx, stack_ptr, frame_base, src_idx, dest_idx, 0, 0, 0, 0, r12_val,
                r13_val, r14_val, r15_val,
            ],
            rip: instr_ptr,
            tail: [0; 122],
        }
    }
}

/// Pluggable register-capture, `.pdata` lookup, and single-frame virtual-unwind function table for [`Win64VirtualUnwindCursor`].
pub struct Win64UnwindBackend {
    /// Captures the calling thread's live `Win64` register context directly in the caller's frame (`ntdll!RtlCaptureContext`).
    pub capture_fn: unsafe extern "system" fn(ctx: *mut Win64UnwindContext),
    /// Resolves `control_pc` to its `.pdata` [`PeRuntimeFunctionX64`] entry (or `NULL` if unregistered).
    pub lookup_fn: unsafe fn(control_pc: u64, image_base: *mut u64) -> *const PeRuntimeFunctionX64,
    /// Virtually unwinds one `Win64` activation frame, updating `ctx` and `nv_ptrs`.
    pub virtual_unwind_fn: unsafe fn(
        image_base: u64,
        control_pc: u64,
        fn_entry: *const PeRuntimeFunctionX64,
        ctx: *mut Win64UnwindContext,
        nv_ptrs: *mut Win64NonvolatileContextPointers,
    ),
}

/// Portable `Win64` `.pdata` / `.xdata` virtual stack-unwinding cursor implementing [`FrameUnwindCursor`].
pub struct Win64VirtualUnwindCursor {
    /// Active register snapshot advanced across virtual-unwind steps.
    ctx: Win64UnwindContext,
    /// Cumulative saved CSR spill addresses from inner frames.
    nv_ptrs: Win64NonvolatileContextPointers,
    /// Pinned `(low_sp, stack_top)` bounds of the scanned thread or fiber stack.
    stack_bounds: (usize, usize),
    /// `.pdata` lookup and virtual-unwind dispatch table (`ntdll` on Windows, deterministic double in tests).
    backend: Win64UnwindBackend,
    /// Whether the initial frame anchored at the first `.pdata` return PC has been emitted.
    emitted_initial: bool,
    /// Whether unwinding has reached a leaf/unregistered PC or exited `stack_bounds`.
    finished: bool,
}

impl Win64VirtualUnwindCursor {
    /// Anchors an exact `.pdata`-backed `Win64` unwind cursor from either a paused fiber
    /// [`crate::arch::MachineContext`] at `low_sp` or `backend.capture_fn` on the live mutator stack.
    ///
    /// Steps `backend.virtual_unwind_fn` from the captured/paused context until `low_sp < rsp <= stack_top`,
    /// preserving all non-volatile frame and general-purpose registers (`Rbp`, `Rbx`, `Rdi`, `Rsi`, `R12..R15`).
    /// Returns `None` for synthetic unit-test stack arrays or out-of-range stacks.
    ///
    /// # Arguments
    /// * `low_sp` - Lower stack address bound.
    /// * `stack_top` - Upper stack address bound.
    /// * `backend` - [`Win64UnwindBackend`] capture, `.pdata` lookup, and unwind provider.
    ///
    /// # Returns
    /// `Some(Win64VirtualUnwindCursor)` positioned at the first frame inside `(low_sp .. stack_top]`, else `None`.
    ///
    /// # Safety
    /// Caller must ensure `[low_sp .. stack_top)` is a readable pinned stack range.
    #[must_use]
    pub unsafe fn try_from_range_with_backend(
        low_sp: usize,
        stack_top: usize,
        backend: Win64UnwindBackend,
    ) -> Option<Self> {
        let (mut ctx, read_low, mc_addr_opt) =
            if let Some((mc, mc_addr)) = crate::arch::lookup_paused_context_entry_by_sp(low_sp) {
                (
                    Win64UnwindContext::from_win64_machine_context(&mc),
                    low_sp,
                    mc_addr,
                )
            } else {
                let mut captured = Win64UnwindContext::zeroed();
                // SAFETY: `capture_fn` snapshots the calling thread's live Win64 register context.
                unsafe { (backend.capture_fn)(&raw mut captured) };
                let [_, _, _, _, rsp_val, ..] = captured.gpr;
                let cap_sp = usize::try_from(rsp_val).unwrap_or(0);
                if cap_sp > low_sp
                    || low_sp >= stack_top
                    || stack_top.saturating_sub(cap_sp) > 128 * 1024 * 1024
                {
                    return None;
                }
                (captured, cap_sp, None)
            };

        let mut nv_ptrs =
            Win64NonvolatileContextPointers::seed_from_paused_win64_mc_addr(mc_addr_opt);
        loop {
            let [_, _, _, _, cur_rsp_u64, ..] = ctx.gpr;
            let cur_pc = ctx.rip;
            let cur_sp = usize::try_from(cur_rsp_u64).unwrap_or(0);
            if cur_pc == 0 || cur_sp >= stack_top {
                return None;
            }
            let mut image_base: u64 = 0;
            // SAFETY: `lookup_fn` performs a read-only `.pdata` table query for `cur_pc`.
            let fn_entry = unsafe { (backend.lookup_fn)(cur_pc, &raw mut image_base) };
            if fn_entry.is_null() {
                return None;
            }
            // SAFETY: Virtually unwinding one Win64 activation frame inside `[read_low .. stack_top]`.
            unsafe {
                (backend.virtual_unwind_fn)(
                    image_base,
                    cur_pc,
                    fn_entry,
                    &raw mut ctx,
                    &raw mut nv_ptrs,
                );
            }
            let [_, _, _, _, next_rsp_u64, ..] = ctx.gpr;
            let next_sp = usize::try_from(next_rsp_u64).unwrap_or(0);
            if ctx.rip == 0 || next_sp <= cur_sp || next_sp > stack_top {
                return None;
            }
            if next_sp > low_sp {
                return Some(Self {
                    ctx,
                    nv_ptrs,
                    stack_bounds: (read_low, stack_top),
                    backend,
                    emitted_initial: false,
                    finished: false,
                });
            }
        }
    }

    /// Constructs a seeded [`Win64VirtualUnwindCursor`] starting at `(pc, sp)`.
    ///
    /// # Arguments
    /// * `pc` - Initial return PC (`ControlPc`).
    /// * `sp` - Initial stack pointer (`Rsp`) at `pc`.
    /// * `stack_bounds` - Enclosing `(low_sp, stack_top)` bounds.
    /// * `backend` - [`Win64UnwindBackend`] `.pdata` lookup and unwind provider.
    ///
    /// # Returns
    /// Seeded [`Win64VirtualUnwindCursor`].
    #[must_use]
    pub const fn seeded_with_backend(
        pc: u64,
        sp: u64,
        stack_bounds: (usize, usize),
        backend: Win64UnwindBackend,
    ) -> Self {
        let mut ctx = Win64UnwindContext::zeroed();
        let [_, _, _, _, rsp_slot, ..] = &mut ctx.gpr;
        *rsp_slot = sp;
        ctx.rip = pc;
        Self {
            ctx,
            nv_ptrs: Win64NonvolatileContextPointers {
                floating_context: [core::ptr::null_mut(); 16],
                integer_context: [core::ptr::null_mut(); 16],
            },
            stack_bounds,
            backend,
            emitted_initial: false,
            finished: false,
        }
    }

    /// Snapshots the current `(return_pc, call_sp, frame_fp)` and non-null `Win64` CSR spill slots.
    ///
    /// # Returns
    /// Current [`UnwoundFrame`].
    fn snapshot_current(&self) -> UnwoundFrame {
        let [_, _, _, _, stack_reg, frame_reg, ..] = self.ctx.gpr;
        let [
            _,
            _,
            _,
            slot_bx,
            _,
            slot_frame,
            slot_src,
            slot_dst,
            _,
            _,
            _,
            _,
            slot_r12,
            slot_r13,
            slot_r14,
            slot_r15,
        ] = self.nv_ptrs.integer_context;
        let mut csrs = Vec::new();
        for (ptr, dwarf_reg) in [
            (slot_bx, 3_u16),
            (slot_frame, 6),
            (slot_src, 4),
            (slot_dst, 5),
            (slot_r12, 12),
            (slot_r13, 13),
            (slot_r14, 14),
            (slot_r15, 15),
        ] {
            if !ptr.is_null() {
                csrs.push(SavedCsrSlot {
                    dwarf_reg,
                    slot_addr: ptr.expose_provenance(),
                });
            }
        }
        UnwoundFrame {
            return_pc: self.ctx.rip,
            call_sp: usize::try_from(stack_reg).unwrap_or(0),
            frame_fp: usize::try_from(frame_reg).unwrap_or(0),
            stack_bounds: self.stack_bounds,
            saved_csr_slots: csrs,
        }
    }

    /// Reads the current `(rip, rsp)` pair from `self.ctx`.
    ///
    /// # Returns
    /// `(control_pc, current_sp)`.
    fn current_pc_and_sp(&self) -> (u64, usize) {
        let [_, _, _, _, rsp_v, ..] = self.ctx.gpr;
        (self.ctx.rip, usize::try_from(rsp_v).unwrap_or(0))
    }
}

impl FrameUnwindCursor for Win64VirtualUnwindCursor {
    fn next_frame(&mut self) -> Option<UnwoundFrame> {
        if self.finished {
            return None;
        }
        if !self.emitted_initial {
            self.emitted_initial = true;
            return Some(self.snapshot_current());
        }
        let (control_pc, prev_sp) = self.current_pc_and_sp();
        if control_pc == 0 || prev_sp >= self.stack_bounds.1 {
            self.finished = true;
            return None;
        }
        let mut image_base: u64 = 0;
        // SAFETY: Querying `.pdata` entry for `control_pc`.
        let fn_entry = unsafe { (self.backend.lookup_fn)(control_pc, &raw mut image_base) };
        if fn_entry.is_null() {
            self.finished = true;
            return None;
        }
        // SAFETY: Virtually unwinding one frame inside pinned `self.stack_bounds`.
        unsafe {
            (self.backend.virtual_unwind_fn)(
                image_base,
                control_pc,
                fn_entry,
                &raw mut self.ctx,
                &raw mut self.nv_ptrs,
            );
        }
        let (next_pc, next_sp) = self.current_pc_and_sp();
        if next_pc == 0 || next_sp <= prev_sp || next_sp > self.stack_bounds.1 {
            self.finished = true;
            return None;
        }
        Some(self.snapshot_current())
    }
}

/// Thin `ntdll` FFI adapter supplying [`Win64UnwindBackend`] on `x86_64-pc-windows-msvc`.
#[cfg(all(windows, target_arch = "x86_64"))]
mod win64_ntdll {
    use core::ffi::c_void;

    use super::{
        PeRuntimeFunctionX64, Win64NonvolatileContextPointers, Win64UnwindBackend,
        Win64UnwindContext,
    };

    unsafe extern "system" {
        /// Snapshots the calling thread's live `Win64` register context (`Rip`, `Rsp`, `Rbp`, CSRs).
        fn RtlCaptureContext(context_record: *mut Win64UnwindContext);

        /// Looks up the `.pdata` [`PeRuntimeFunctionX64`] covering `control_pc`.
        fn RtlLookupFunctionEntry(
            control_pc: u64,
            image_base: *mut u64,
            history_table: *mut c_void,
        ) -> *const PeRuntimeFunctionX64;

        /// Virtually unwinds one `Win64` `.pdata`/`.xdata` activation frame.
        fn RtlVirtualUnwind(
            handler_type: u32,
            image_base: u64,
            control_pc: u64,
            function_entry: *const PeRuntimeFunctionX64,
            context_record: *mut Win64UnwindContext,
            handler_data: *mut *mut c_void,
            establisher_frame: *mut u64,
            context_pointers: *mut Win64NonvolatileContextPointers,
        ) -> *mut c_void;
    }

    /// Queries `ntdll!RtlLookupFunctionEntry` without a history table.
    ///
    /// # Arguments
    /// * `control_pc` - Candidate code address.
    /// * `image_base` - Output slot receiving the module image base.
    ///
    /// # Returns
    /// Pointer to [`PeRuntimeFunctionX64`], or `NULL` if unregistered.
    unsafe fn host_lookup_fn(control_pc: u64, image_base: *mut u64) -> *const PeRuntimeFunctionX64 {
        // SAFETY: Read-only `.pdata` table query in `ntdll`.
        unsafe { RtlLookupFunctionEntry(control_pc, image_base, core::ptr::null_mut()) }
    }

    /// Invokes `ntdll!RtlVirtualUnwind` with `UNW_FLAG_NHANDLER` (`0`).
    ///
    /// # Arguments
    /// * `image_base` - Module image base returned by [`host_lookup_fn`].
    /// * `control_pc` - Active instruction address.
    /// * `fn_entry` - Non-null [`PeRuntimeFunctionX64`] descriptor.
    /// * `ctx` - Mutable [`Win64UnwindContext`] updated to the caller frame.
    /// * `nv_ptrs` - Mutable [`Win64NonvolatileContextPointers`] updated with CSR spill addresses.
    unsafe fn host_virtual_unwind(
        image_base: u64,
        control_pc: u64,
        fn_entry: *const PeRuntimeFunctionX64,
        ctx: *mut Win64UnwindContext,
        nv_ptrs: *mut Win64NonvolatileContextPointers,
    ) {
        let mut handler_data: *mut c_void = core::ptr::null_mut();
        let mut establisher_frame: u64 = 0;
        // SAFETY: Caller supplies valid `fn_entry`, `ctx`, and `nv_ptrs` within a pinned stack.
        let _ = unsafe {
            RtlVirtualUnwind(
                0,
                image_base,
                control_pc,
                fn_entry,
                ctx,
                &raw mut handler_data,
                &raw mut establisher_frame,
                nv_ptrs,
            )
        };
    }

    /// Returns the production `ntdll` [`Win64UnwindBackend`] binding `RtlCaptureContext` directly
    /// without an intermediate wrapper frame (preserving `Rsp`/`Rip` validity under `llvm-cov` debug builds).
    ///
    /// # Returns
    /// Host `ntdll` [`Win64UnwindBackend`].
    pub(super) fn host_backend() -> Win64UnwindBackend {
        Win64UnwindBackend {
            capture_fn: RtlCaptureContext,
            lookup_fn: host_lookup_fn,
            virtual_unwind_fn: host_virtual_unwind,
        }
    }
}

/// Windows `ARM64` `.pdata` / `.xdata` virtual unwinder backed by `RtlCaptureContext`,
/// `RtlLookupFunctionEntry`, and `RtlVirtualUnwind`.
#[cfg(all(windows, target_arch = "aarch64"))]
mod win_arm64_unwind {
    use core::ffi::c_void;

    use crate::frametable::{FrameUnwindCursor, SavedCsrSlot, UnwoundFrame};

    /// `UNW_FLAG_NHANDLER` (`0x0`) flag requesting pure virtual register unwinding without exception handlers.
    const UNW_FLAG_NHANDLER: u32 = 0;

    /// `PE32+` `.pdata` function table entry on Windows `ARM64` (`8` bytes).
    #[repr(C)]
    struct RuntimeFunction {
        /// Function start RVA.
        begin_address: u32,
        /// Packed or `.xdata` unwind word.
        unwind_data: u32,
    }

    /// `KNONVOLATILE_CONTEXT_POINTERS` on Windows `ARM64` tracking stack spill addresses of `X19..X30` and `D8..D15`.
    #[repr(C)]
    struct KnonvolatileContextPointers {
        /// Saved `X19..X28, Fp (X29), Lr (X30)` 64-bit spill pointers.
        integer_context: [*mut u64; 12],
        /// Saved `D8..D15` 64-bit spill pointers.
        floating_context: [*mut u64; 8],
    }

    /// Windows `ARM64` `ARM64_NT_CONTEXT` register snapshot (`912` bytes, 16-byte aligned).
    #[repr(C, align(16))]
    struct ArchUnwindContext {
        /// `ContextFlags` and `Cpsr`.
        flags_and_cpsr: [u32; 2],
        /// General-purpose registers `X0..X28`.
        x: [u64; 29],
        /// Frame pointer `Fp` (`X29`).
        fp: u64,
        /// Link register `Lr` (`X30`).
        lr: u64,
        /// Stack pointer `Sp`.
        sp: u64,
        /// Program counter `Pc`.
        pc: u64,
        /// NEON `V0..V31`, `Fpcr`/`Fpsr`, and debug register tail (`640` bytes).
        tail: [u64; 80],
    }

    unsafe extern "system" {
        /// Captures the executing thread's architectural register context on Windows `ARM64`.
        fn RtlCaptureContext(context_record: *mut ArchUnwindContext);

        /// Looks up the `.pdata` [`RuntimeFunction`] covering `control_pc`.
        fn RtlLookupFunctionEntry(
            control_pc: u64,
            image_base: *mut u64,
            history_table: *mut c_void,
        ) -> *const RuntimeFunction;

        /// Virtually unwinds one `.pdata`/`.xdata` activation frame, updating `context_record` and `context_pointers`.
        fn RtlVirtualUnwind(
            handler_type: u32,
            image_base: u64,
            control_pc: u64,
            function_entry: *const RuntimeFunction,
            context_record: *mut ArchUnwindContext,
            handler_data: *mut *mut c_void,
            establisher_frame: *mut u64,
            context_pointers: *mut KnonvolatileContextPointers,
        ) -> *mut c_void;
    }

    /// Live Windows `ARM64` `.pdata` stack-unwinding cursor implementing [`FrameUnwindCursor`].
    pub(super) struct WinArm64VirtualUnwindCursor {
        /// Active register snapshot advanced across `RtlVirtualUnwind` steps.
        ctx: ArchUnwindContext,
        /// Cumulative saved CSR spill addresses from inner frames.
        nv_ptrs: KnonvolatileContextPointers,
        /// Pinned `(low_sp, stack_top)` bounds of the scanned thread or fiber stack.
        stack_bounds: (usize, usize),
        /// Whether the initial frame anchored at the first `.pdata` return PC has been emitted.
        emitted_initial: bool,
        /// Whether unwinding has reached a leaf/unregistered PC or exited `stack_bounds`.
        finished: bool,
    }

    impl WinArm64VirtualUnwindCursor {
        /// Anchors an exact `.pdata` unwind cursor on Windows `ARM64` from either a paused fiber
        /// [`crate::arch::MachineContext`] or `RtlCaptureContext` on the live mutator stack.
        ///
        /// # Arguments
        /// * `low_sp` - Lower stack address bound.
        /// * `stack_top` - Upper stack address bound.
        ///
        /// # Returns
        /// `Some(WinArm64VirtualUnwindCursor)` positioned at the first frame with `low_sp < sp <= stack_top`,
        /// or `None` for synthetic unit-test stack arrays.
        ///
        /// # Safety
        /// Caller must ensure `[low_sp .. stack_top)` is a readable pinned stack range.
        pub(super) unsafe fn try_from_range(low_sp: usize, stack_top: usize) -> Option<Self> {
            let (mut ctx, read_low, mc_addr_opt) = if let Some((mc, mc_addr)) =
                crate::arch::lookup_paused_context_entry_by_sp(low_sp)
            {
                let mut x = [0_u64; 29];
                for idx in 0..10_usize {
                    let val = mc.words.get(idx).copied().unwrap_or(0);
                    if let Some(dst) = x.get_mut(idx.saturating_add(19)) {
                        *dst = val;
                    }
                }
                let seeded_ctx = ArchUnwindContext {
                    flags_and_cpsr: [0; 2],
                    x,
                    fp: mc.words.get(10).copied().unwrap_or(0),
                    lr: mc.words.get(11).copied().unwrap_or(0),
                    sp: mc.words.get(20).copied().unwrap_or(0),
                    pc: mc.words.get(21).copied().unwrap_or(0),
                    tail: [0; 80],
                };
                (seeded_ctx, low_sp, mc_addr)
            } else {
                let mut captured = ArchUnwindContext {
                    flags_and_cpsr: [0; 2],
                    x: [0; 29],
                    fp: 0,
                    lr: 0,
                    sp: 0,
                    pc: 0,
                    tail: [0; 80],
                };
                // SAFETY: `RtlCaptureContext` snapshots the calling thread's live ARM64 registers.
                unsafe { RtlCaptureContext(&raw mut captured) };
                let cap_sp = usize::try_from(captured.sp).unwrap_or(0);
                if cap_sp > low_sp
                    || low_sp >= stack_top
                    || stack_top.saturating_sub(cap_sp) > 128 * 1024 * 1024
                {
                    return None;
                }
                (captured, cap_sp, None)
            };

            let mut integer_context = [core::ptr::null_mut(); 12];
            if let Some(base) = mc_addr_opt
                && base != 0
            {
                for (idx, dst) in integer_context.iter_mut().take(11).enumerate() {
                    *dst = core::ptr::with_exposed_provenance_mut::<u64>(
                        base.saturating_add(idx.saturating_mul(8)),
                    );
                }
            }
            let mut nv_ptrs = KnonvolatileContextPointers {
                integer_context,
                floating_context: [core::ptr::null_mut(); 8],
            };
            loop {
                let cur_pc = ctx.pc;
                let cur_sp = usize::try_from(ctx.sp).unwrap_or(0);
                if cur_pc == 0 || cur_sp >= stack_top {
                    return None;
                }
                let mut image_base: u64 = 0;
                // SAFETY: Read-only `.pdata` table query for `cur_pc`.
                let fn_entry = unsafe {
                    RtlLookupFunctionEntry(cur_pc, &raw mut image_base, core::ptr::null_mut())
                };
                if fn_entry.is_null() {
                    return None;
                }
                let mut handler_data: *mut c_void = core::ptr::null_mut();
                let mut establisher_frame: u64 = 0;
                // SAFETY: Virtually unwinding one ARM64 activation frame inside `[read_low .. stack_top]`.
                let _ = unsafe {
                    RtlVirtualUnwind(
                        UNW_FLAG_NHANDLER,
                        image_base,
                        cur_pc,
                        fn_entry,
                        &raw mut ctx,
                        &raw mut handler_data,
                        &raw mut establisher_frame,
                        &raw mut nv_ptrs,
                    )
                };
                let next_sp = usize::try_from(ctx.sp).unwrap_or(0);
                if ctx.pc == 0 || next_sp <= cur_sp || next_sp > stack_top {
                    return None;
                }
                if next_sp > low_sp {
                    return Some(Self {
                        ctx,
                        nv_ptrs,
                        stack_bounds: (read_low, stack_top),
                        emitted_initial: false,
                        finished: false,
                    });
                }
            }
        }

        /// Snapshots the current `(return_pc, call_sp, frame_fp)` and CSR spill slots on Windows `ARM64`.
        ///
        /// # Returns
        /// Current [`UnwoundFrame`].
        fn snapshot_current(&self) -> UnwoundFrame {
            let mut csrs = Vec::new();
            for (idx, &ptr) in self.nv_ptrs.integer_context.iter().take(11).enumerate() {
                if !ptr.is_null() {
                    let dwarf_reg = 19_u16.saturating_add(u16::try_from(idx).unwrap_or(0));
                    csrs.push(SavedCsrSlot {
                        dwarf_reg,
                        slot_addr: ptr.expose_provenance(),
                    });
                }
            }
            UnwoundFrame {
                return_pc: self.ctx.pc,
                call_sp: usize::try_from(self.ctx.sp).unwrap_or(0),
                frame_fp: usize::try_from(self.ctx.fp).unwrap_or(0),
                stack_bounds: self.stack_bounds,
                saved_csr_slots: csrs,
            }
        }
    }

    impl FrameUnwindCursor for WinArm64VirtualUnwindCursor {
        fn next_frame(&mut self) -> Option<UnwoundFrame> {
            if self.finished {
                return None;
            }
            if !self.emitted_initial {
                self.emitted_initial = true;
                return Some(self.snapshot_current());
            }
            let control_pc = self.ctx.pc;
            let prev_sp = usize::try_from(self.ctx.sp).unwrap_or(0);
            if control_pc == 0 || prev_sp >= self.stack_bounds.1 {
                self.finished = true;
                return None;
            }
            let mut image_base: u64 = 0;
            // SAFETY: Querying `.pdata` entry for `control_pc`.
            let fn_entry = unsafe {
                RtlLookupFunctionEntry(control_pc, &raw mut image_base, core::ptr::null_mut())
            };
            if fn_entry.is_null() {
                self.finished = true;
                return None;
            }
            let mut handler_data: *mut c_void = core::ptr::null_mut();
            let mut establisher_frame: u64 = 0;
            // SAFETY: Virtually unwinding one frame inside pinned `self.stack_bounds`.
            let _ = unsafe {
                RtlVirtualUnwind(
                    UNW_FLAG_NHANDLER,
                    image_base,
                    control_pc,
                    fn_entry,
                    &raw mut self.ctx,
                    &raw mut handler_data,
                    &raw mut establisher_frame,
                    &raw mut self.nv_ptrs,
                )
            };
            let next_pc = self.ctx.pc;
            let next_sp = usize::try_from(self.ctx.sp).unwrap_or(0);
            if next_pc == 0
                || next_sp < prev_sp
                || (next_sp == prev_sp && next_pc == control_pc)
                || next_sp < self.stack_bounds.0
                || next_sp > self.stack_bounds.1
            {
                self.finished = true;
                return None;
            }
            Some(self.snapshot_current())
        }
    }
}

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

    /// Reads `(pc, sp, fp, lr)` from the calling ELF frame without clobbering registers or stack.
    ///
    /// # Returns
    /// Tuple `(cur_pc, stack_ptr, frame_ptr, link_reg)`.
    #[inline]
    fn read_live_elf_regs() -> (u64, usize, usize, u64) {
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
            (cur_pc, stack_ptr, frame_ptr, 0)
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
    }

    /// Captures a live `(DwarfUnwindRegs, stack_ptr)` seed on the executing ELF CPU architecture.
    ///
    /// # Returns
    /// `(seed, stack_ptr)` for the calling frame.
    #[inline]
    fn capture_live_elf_seed() -> (DwarfUnwindRegs, usize) {
        let arch = StackMapArch::current_host();
        let (cur_pc, stack_ptr, frame_ptr, link_reg) = read_live_elf_regs();
        (
            DwarfUnwindRegs::from_live_seed(arch, cur_pc, stack_ptr, frame_ptr, link_reg),
            stack_ptr,
        )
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
        let (seed, read_low, mc_addr_opt) =
            if let Some((mc, mc_addr)) = crate::arch::lookup_paused_context_entry_by_sp(low_sp) {
                (
                    DwarfUnwindRegs::from_machine_context_for_arch(host_arch, &mc),
                    low_sp,
                    mc_addr,
                )
            } else {
                let (live_seed, stack_ptr) = capture_live_elf_seed();
                let is_active_thread_stack = low_sp < stack_top
                    && stack_ptr < stack_top
                    && stack_top.saturating_sub(stack_ptr) <= 128 * 1024 * 1024
                    && (stack_ptr >= low_sp || low_sp.saturating_sub(stack_ptr) <= 64 * 1024);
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
            if let Some(m) = m_opt {
                modules.push(m);
            }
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
                let is_active_thread_stack = low_sp < stack_top
                    && stack_ptr < stack_top
                    && stack_top.saturating_sub(stack_ptr) <= 128 * 1024 * 1024
                    && (stack_ptr >= low_sp || low_sp.saturating_sub(stack_ptr) <= 64 * 1024);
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
    // SAFETY: Caller guarantees `[low_sp .. stack_top)` is a readable stack range.
    if let Some(mut cur) = unsafe {
        Win64VirtualUnwindCursor::try_from_range_with_backend(
            low_sp,
            stack_top,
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
    // SAFETY: Caller guarantees `[low_sp .. stack_top)` is a readable stack range.
    if let Some(mut cur) =
        unsafe { win_arm64_unwind::WinArm64VirtualUnwindCursor::try_from_range(low_sp, stack_top) }
    {
        pcs.extend(
            core::iter::from_fn(|| cur.next_frame())
                .take(max_frames)
                .map(|f| (f.return_pc & 0x3FFF_FFFF_FFFF_FFFF).max(1)),
        );
    }
    pcs
}

/// Compact flat registry indexing all `@olang_frametable_*` and `.llvm_stackmaps` descriptors by `return_pc`.
#[derive(Debug)]
pub struct FrametableRegistry {
    /// Flat contiguous `24`-byte call-site descriptors lazily sorted before binary search.
    entries: RwLock<CompactSiteIndex>,
    /// Flat contiguous `8`-byte stack-root location descriptors shared across all call sites.
    locs: Vec<CompactStackMapLoc>,
    /// Flat contiguous derived interior pointer relocation descriptors.
    derived_pairs: Vec<DerivedSlotRelocation>,
    /// Deduplicated in-memory section addresses registered via `@olang_rt_register_llvm_stackmaps`.
    registered_stackmap_sections: BTreeSet<usize>,
    /// Lock-free indicator active when all mutator roots are registered via exact `CamlRootsBlock` frames.
    exact_shadow_stack_active: AtomicBool,
}

impl Default for FrametableRegistry {
    fn default() -> Self {
        Self::with_arch(StackMapArch::current_host())
    }
}

impl FrametableRegistry {
    /// Creates an empty [`FrametableRegistry`].
    ///
    /// # Returns
    /// Fresh [`FrametableRegistry`] in [`IndexSortState::Sorted`] state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty [`FrametableRegistry`] configured for `arch` callee-saved register bitmasks.
    ///
    /// # Arguments
    /// * `arch` - Target [`StackMapArch`] used when encoding [`CallSiteRecord::callee_saved_live_outs`].
    ///
    /// # Returns
    /// Fresh [`FrametableRegistry`] in [`IndexSortState::Sorted`] state for `arch`.
    #[must_use]
    pub const fn with_arch(arch: StackMapArch) -> Self {
        Self {
            entries: RwLock::new(CompactSiteIndex {
                sites: Vec::new(),
                sort_state: IndexSortState::Sorted,
                arch,
            }),
            locs: Vec::new(),
            derived_pairs: Vec::new(),
            registered_stackmap_sections: BTreeSet::new(),
            exact_shadow_stack_active: AtomicBool::new(
                ShadowStackRootMode::target_default().is_exact(),
            ),
        }
    }

    /// Returns `true` when [`ShadowStackRootMode::ExactShadowStackActive`] is enabled on this registry.
    ///
    /// # Returns
    /// `true` when minor/major GC may skip conservative native stack and nursery word scans.
    #[must_use]
    pub fn is_exact_shadow_stack_mode(&self) -> bool {
        self.exact_shadow_stack_active.load(Ordering::Acquire)
    }

    /// Returns the active [`ShadowStackRootMode`] configured on this registry.
    ///
    /// # Returns
    /// [`ShadowStackRootMode::ExactShadowStackActive`] or [`ShadowStackRootMode::ConservativeFallback`].
    #[must_use]
    pub fn shadow_stack_root_mode(&self) -> ShadowStackRootMode {
        if self.is_exact_shadow_stack_mode() {
            ShadowStackRootMode::ExactShadowStackActive
        } else {
            ShadowStackRootMode::ConservativeFallback
        }
    }

    /// Updates the [`ShadowStackRootMode`] of this registry atomically (`Release` store).
    ///
    /// # Arguments
    /// * `mode` - Desired [`ShadowStackRootMode`].
    pub fn set_shadow_stack_root_mode(&self, mode: ShadowStackRootMode) {
        self.exact_shadow_stack_active
            .store(mode.is_exact(), Ordering::Release);
    }

    /// Enables [`ShadowStackRootMode::ExactShadowStackActive`] on this registry (`@olang_rt_enable_exact_shadow_stack_gc`).
    pub fn enable_exact_shadow_stack_mode(&self) {
        self.set_shadow_stack_root_mode(ShadowStackRootMode::ExactShadowStackActive);
    }

    /// Returns the current [`IndexSortState`] without triggering lazy sorting.
    ///
    /// # Returns
    /// [`IndexSortState::Sorted`] or [`IndexSortState::Unsorted`].
    #[must_use]
    pub fn sort_state(&self) -> IndexSortState {
        self.entries
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .sort_state
    }

    /// Returns the contiguous [`CompactStackMapLoc`] slice belonging to `entry`.
    ///
    /// # Arguments
    /// * `entry` - [`CompactCallSiteEntry`] retrieved from this registry.
    ///
    /// # Returns
    /// Borrowed slice of [`CompactStackMapLoc`] records.
    #[must_use]
    pub fn site_locations(&self, entry: CompactCallSiteEntry) -> &[CompactStackMapLoc] {
        let start = usize::try_from(entry.loc_start).unwrap_or(0);
        let end = start.saturating_add(usize::from(entry.loc_count));
        self.locs.get(start..end).unwrap_or(&[])
    }

    /// Returns the contiguous [`DerivedSlotRelocation`] slice belonging to `entry`.
    ///
    /// # Arguments
    /// * `entry` - [`CompactCallSiteEntry`] retrieved from this registry.
    ///
    /// # Returns
    /// Borrowed slice of [`DerivedSlotRelocation`] records.
    #[must_use]
    pub fn site_derived_pairs(&self, entry: CompactCallSiteEntry) -> &[DerivedSlotRelocation] {
        let start = usize::from(entry.derived_pairs_start);
        let end = start.saturating_add(usize::from(entry.derived_pairs_count));
        self.derived_pairs.get(start..end).unwrap_or(&[])
    }

    /// Ensures the flat call-site index is sorted and deduplicated by `return_pc`.
    fn ensure_sites_sorted(&self) {
        let already_sorted = self
            .entries
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .sort_state
            == IndexSortState::Sorted;
        if !already_sorted {
            let mut wguard = self
                .entries
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // Reverse before stable sort + dedup so the most recently appended entry wins on duplicate `return_pc`.
            wguard.sites.reverse();
            wguard.sites.sort_by_key(|e| e.return_pc);
            wguard.sites.dedup_by_key(|e| e.return_pc);
            wguard.sort_state = IndexSortState::Sorted;
        }
    }

    /// Executes `f` against the sorted, deduplicated [`CompactCallSiteEntry`] slice, sorting once lazily if [`IndexSortState::Unsorted`].
    ///
    /// # Arguments
    /// * `f` - Closure inspecting `(&[CompactCallSiteEntry], StackMapArch)`.
    ///
    /// # Returns
    /// Result of `f`.
    fn with_sorted_sites<R, F: FnOnce(&[CompactCallSiteEntry], StackMapArch) -> R>(
        &self,
        f: F,
    ) -> R {
        self.ensure_sites_sorted();
        let rguard = self
            .entries
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f(&rguard.sites, rguard.arch)
    }

    /// Binary-searches `sites` for `return_pc` in $O(\log N)$ time.
    ///
    /// # Arguments
    /// * `sites` - Sorted, deduplicated [`CompactCallSiteEntry`] slice.
    /// * `return_pc` - Candidate return address.
    ///
    /// # Returns
    /// `Some(CompactCallSiteEntry)` on hit, or `None`.
    #[inline]
    fn find_site_in_sorted(
        sites: &[CompactCallSiteEntry],
        return_pc: u64,
    ) -> Option<CompactCallSiteEntry> {
        sites
            .binary_search_by_key(&return_pc, |e| e.return_pc)
            .ok()
            .and_then(|idx| sites.get(idx).copied())
    }

    /// Appends a [`FrametableDescriptor`] after applying signed ASLR `vm_slide` to `desc.return_pc`.
    ///
    /// # Arguments
    /// * `desc` - Safepoint descriptor to register.
    /// * `vm_slide` - Signed ASLR virtual-memory slide offset in bytes.
    pub fn register_frametable_with_slide(
        &mut self,
        mut desc: FrametableDescriptor,
        vm_slide: i64,
    ) {
        desc.return_pc =
            crate::frametable::apply_vm_slide(desc.return_pc, vm_slide).unwrap_or(desc.return_pc);
        self.register_descriptor(desc);
    }

    /// Appends a [`FrametableDescriptor`] in $O(1)$ amortized time, marking [`IndexSortState::Unsorted`].
    ///
    /// # Arguments
    /// * `desc` - Safepoint descriptor to register.
    pub fn register_descriptor(&mut self, desc: FrametableDescriptor) {
        let idx = self
            .entries
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sp_reg = idx.arch.sp_dwarf_reg();
        let loc_start = u32::try_from(self.locs.len()).unwrap_or(u32::MAX);
        for byte_ofs in desc.live_root_byte_offsets {
            self.locs.push(CompactStackMapLoc {
                kind: CompactLocKind::SpIndirect,
                base: StackSlotBase::StackPointer,
                dwarf_reg: sp_reg,
                byte_offset: byte_ofs,
            });
        }
        let added = self
            .locs
            .len()
            .saturating_sub(usize::try_from(loc_start).unwrap_or(0));
        let loc_count = u16::try_from(added).unwrap_or(u16::MAX);
        let derived_start = u16::try_from(self.derived_pairs.len()).unwrap_or(u16::MAX);
        idx.sites.push(CompactCallSiteEntry {
            return_pc: desc.return_pc,
            frame_size_bytes: desc.frame_size_bytes,
            loc_start,
            loc_count,
            csr_mask: 0,
            derived_pairs_start: derived_start,
            derived_pairs_count: 0,
        });
        idx.sort_state = IndexSortState::Unsorted;
    }

    /// Returns `true` if at least one LLVM `StackMap` v3 section has been registered.
    ///
    /// # Returns
    /// `true` when `.llvm_stackmaps` / `__llvm_stackmaps` descriptors are active.
    #[must_use]
    pub fn has_llvm_stackmaps(&self) -> bool {
        !self.registered_stackmap_sections.is_empty()
    }

    /// Looks up the compact 24-byte [`CompactCallSiteEntry`] for `return_pc` (sorting lazily if needed).
    ///
    /// # Arguments
    /// * `return_pc` - Return PC recorded at a call/safepoint frame.
    ///
    /// # Returns
    /// `Some(CompactCallSiteEntry)` if registered.
    #[must_use]
    pub fn lookup_entry(&self, return_pc: u64) -> Option<CompactCallSiteEntry> {
        self.with_sorted_sites(|sites, _| Self::find_site_in_sorted(sites, return_pc))
    }

    /// Reconstructs optional [`StackMapSiteExtras`] for `return_pc` from the flat buffers.
    ///
    /// # Arguments
    /// * `return_pc` - Return PC recorded at a call/safepoint frame.
    ///
    /// # Returns
    /// `Some(StackMapSiteExtras)` if `return_pc` is registered.
    #[must_use]
    pub fn lookup_extras(&self, return_pc: u64) -> Option<StackMapSiteExtras> {
        let (entry, arch) = self.with_sorted_sites(|sites, arch| {
            Self::find_site_in_sorted(sites, return_pc).map(|e| (e, arch))
        })?;
        let fp_root_byte_offsets: Vec<i32> = self
            .site_locations(entry)
            .iter()
            .filter(|loc| loc.base == StackSlotBase::FramePointer)
            .map(|loc| loc.byte_offset)
            .collect();
        let derived_relocations = self.site_derived_pairs(entry).to_vec();
        let callee_saved_regs = arch.decode_csr_mask(entry.csr_mask);
        Some(StackMapSiteExtras {
            fp_root_byte_offsets,
            derived_relocations,
            callee_saved_regs,
        })
    }

    /// Appends one call site's flat locations, derived pairs, and [`CompactCallSiteEntry`] in $O(1)$ amortized time.
    ///
    /// # Arguments
    /// * `return_pc` - Exact return PC (`function_addr + instruction_offset`).
    /// * `frame_size_bytes` - Enclosing function stack frame size in bytes.
    /// * `relocations` - `(base, derived)` GC relocation pairs for this call site.
    /// * `csr_live_outs` - Callee-saved DWARF register numbers live across this statepoint.
    /// * `arch` - Target [`StackMapArch`].
    fn append_compact_call_site(
        &mut self,
        return_pc: u64,
        frame_size_bytes: u64,
        relocations: &[GcRelocationPair],
        csr_live_outs: &[u16],
        arch: StackMapArch,
    ) {
        let loc_start_usize = self.locs.len();
        let derived_start_usize = self.derived_pairs.len();

        for pair in relocations {
            if let StackMapLocation::Indirect {
                base: b_reg,
                byte_offset: b_ofs,
                byte_size,
            } = pair.base
            {
                let lane_count = (usize::from(byte_size) / 8).max(1);
                for lane in 0..lane_count {
                    let lane_ofs =
                        b_ofs.saturating_add(i32::try_from(lane.saturating_mul(8)).unwrap_or(0));
                    let already_present = self
                        .locs
                        .get(loc_start_usize..)
                        .unwrap_or(&[])
                        .iter()
                        .any(|loc| loc.base == b_reg && loc.byte_offset == lane_ofs);
                    if !already_present {
                        self.locs.push(CompactStackMapLoc {
                            kind: CompactLocKind::from_base(b_reg),
                            base: b_reg,
                            dwarf_reg: b_reg.dwarf_reg_on(arch),
                            byte_offset: lane_ofs,
                        });
                    }
                }
                if let StackMapLocation::Indirect {
                    base: d_reg,
                    byte_offset: d_ofs,
                    ..
                } = pair.derived
                    && (d_reg != b_reg || d_ofs != b_ofs)
                {
                    self.derived_pairs.push(DerivedSlotRelocation {
                        base_reg: b_reg,
                        base_offset: b_ofs,
                        derived_reg: d_reg,
                        derived_offset: d_ofs,
                    });
                }
            }
        }

        let loc_start = u32::try_from(loc_start_usize).unwrap_or(u32::MAX);
        let loc_count =
            u16::try_from(self.locs.len().saturating_sub(loc_start_usize)).unwrap_or(u16::MAX);
        let derived_pairs_start = u16::try_from(derived_start_usize).unwrap_or(u16::MAX);
        let derived_pairs_count =
            u16::try_from(self.derived_pairs.len().saturating_sub(derived_start_usize))
                .unwrap_or(u16::MAX);
        let frame_sz = u32::try_from(frame_size_bytes).unwrap_or(u32::MAX);
        let csr_mask = arch.encode_csr_mask(csr_live_outs);

        let idx = self
            .entries
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        idx.arch = arch;
        idx.sites.push(CompactCallSiteEntry {
            return_pc,
            frame_size_bytes: frame_sz,
            loc_start,
            loc_count,
            csr_mask,
            derived_pairs_start,
            derived_pairs_count,
        });
        idx.sort_state = IndexSortState::Unsorted;
    }

    /// Registers a single decoded [`CallSiteRecord`] from [`StackMapSectionParser`].
    ///
    /// # Arguments
    /// * `rec` - Decoded LLVM `StackMap` v3 [`CallSiteRecord`].
    pub fn register_call_site_record(&mut self, rec: &CallSiteRecord) {
        let arch = self
            .entries
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .arch;
        self.register_call_site_record_for_arch(rec, arch);
    }

    /// Registers a single decoded [`CallSiteRecord`] using `arch`'s callee-saved register ABI.
    ///
    /// # Arguments
    /// * `rec` - Decoded LLVM `StackMap` v3 [`CallSiteRecord`].
    /// * `arch` - Target [`StackMapArch`] governing `rec.callee_saved_live_outs`.
    pub fn register_call_site_record_for_arch(&mut self, rec: &CallSiteRecord, arch: StackMapArch) {
        self.append_compact_call_site(
            rec.return_pc,
            rec.frame_size_bytes,
            &rec.relocations,
            &rec.callee_saved_live_outs,
            arch,
        );
    }

    /// Streams and appends an LLVM `StackMap` v3 byte slice in $O(1)$ amortized time per call site
    /// (`section_id` deduplicates repeated C-init calls).
    ///
    /// # Arguments
    /// * `section_id` - Unique address of the static section (`0` disables address deduplication in unit tests).
    /// * `bytes` - Raw `.llvm_stackmaps` / `__llvm_stackmaps` byte slice.
    /// * `arch` - Target [`StackMapArch`].
    ///
    /// # Returns
    /// Number of call-site entries newly appended (`0` if `section_id` was already registered).
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `bytes` fails `StackMap` v3 validation.
    pub fn register_llvm_stackmap_bytes(
        &mut self,
        section_id: usize,
        bytes: &[u8],
        arch: StackMapArch,
    ) -> OlangResult<usize> {
        self.register_llvm_stackmap_bytes_with_slide(section_id, bytes, arch, 0)
    }

    /// Streams and appends an LLVM `StackMap` v3 byte slice while applying ASLR `vm_slide` to all
    /// function and return PCs, and registers each function entry in the `Marshal.Closures` code table.
    ///
    /// # Arguments
    /// * `section_id` - Unique address of the static section (`0` disables address deduplication in unit tests).
    /// * `bytes` - Raw `.llvm_stackmaps` / `__llvm_stackmaps` byte slice.
    /// * `arch` - Target [`StackMapArch`].
    /// * `vm_slide` - Signed ASLR virtual-memory slide offset in bytes.
    ///
    /// # Returns
    /// Number of call-site entries newly appended (`0` if `section_id` was already registered).
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `bytes` fails `StackMap` v3 validation or `vm_slide` overflows.
    pub fn register_llvm_stackmap_bytes_with_slide(
        &mut self,
        section_id: usize,
        bytes: &[u8],
        arch: StackMapArch,
        vm_slide: i64,
    ) -> OlangResult<usize> {
        if section_id != 0 && self.registered_stackmap_sections.contains(&section_id) {
            return Ok(0);
        }
        let (orig_sites_len, orig_state, orig_arch) = {
            let idx = self
                .entries
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (idx.sites.len(), idx.sort_state, idx.arch)
        };
        let orig_locs_len = self.locs.len();
        let orig_derived_len = self.derived_pairs.len();
        let mut added_sites = 0_usize;

        let parse_res =
            StackMapSectionParser::visit_section_bytes_with_slide(bytes, arch, vm_slide, |site| {
                crate::marshal::register_code_pointer(site.function_addr);
                self.append_compact_call_site(
                    site.return_pc,
                    site.frame_size_bytes,
                    site.relocations,
                    site.callee_saved_live_outs,
                    arch,
                );
                added_sites = added_sites.saturating_add(1);
            });
        if let Err(err) = parse_res {
            self.locs.truncate(orig_locs_len);
            self.derived_pairs.truncate(orig_derived_len);
            let idx = self
                .entries
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            idx.sites.truncate(orig_sites_len);
            idx.sort_state = orig_state;
            idx.arch = orig_arch;
            return Err(err);
        }

        if added_sites > 0 {
            let key = if section_id != 0 {
                section_id
            } else {
                usize::MAX
            };
            let _ = self.registered_stackmap_sections.insert(key);
        }
        Ok(added_sites)
    }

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
    unsafe fn collect_entry_slots_for_frame(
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
            for &(low_sp, stack_top) in ranges {
                #[cfg(all(windows, target_arch = "x86_64"))]
                {
                    // SAFETY: `[low_sp .. stack_top)` is a pinned native/fiber stack on Win64.
                    if let Some(mut win_cur) = unsafe {
                        Win64VirtualUnwindCursor::try_from_range_with_backend(
                            low_sp,
                            stack_top,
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
                    // SAFETY: `[low_sp .. stack_top)` is a pinned native/fiber stack on Windows ARM64.
                    if let Some(mut win_cur) = unsafe {
                        win_arm64_unwind::WinArm64VirtualUnwindCursor::try_from_range(
                            low_sp, stack_top,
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

    /// Scans a single `[low_sp .. stack_top)` stack interval via linear 8-byte word stepping and
    /// Darwin `x29` foreign-frame bridging.
    ///
    /// # Arguments
    /// * `sites` - Sorted [`CompactCallSiteEntry`] slice.
    /// * `bounds` - `(low_sp, stack_top)` stack interval.
    /// * `arch` - Target [`StackMapArch`].
    /// * `out_slots` - Output vector receiving mutable base-pointer stack slot addresses.
    /// * `out_derived` - Output vector receiving derived interior pointer fixups.
    ///
    /// # Safety
    /// Caller must ensure `bounds` belongs to a pinned readable/writable stack.
    unsafe fn walk_single_range_word_scan(
        &self,
        sites: &[CompactCallSiteEntry],
        bounds: (usize, usize),
        arch: StackMapArch,
        out_slots: &mut Vec<*mut u64>,
        out_derived: &mut Vec<DerivedPointerFixup>,
    ) {
        let (low_sp, stack_top) = bounds;
        let mut paused_mc_csrs = Vec::new();
        if let Some(mc_addr) = crate::arch::lookup_paused_context_mut_addr_by_sp(low_sp) {
            for &(dwarf_reg, word_idx) in arch.machine_context_gpr_csr_words() {
                paused_mc_csrs.push(SavedCsrSlot {
                    dwarf_reg,
                    slot_addr: mc_addr.saturating_add(word_idx.saturating_mul(8)),
                });
            }
        }
        let mut cursor = low_sp.saturating_add(7) & !7_usize;
        while cursor.saturating_add(8) <= stack_top {
            let pc_ptr = core::ptr::with_exposed_provenance::<u64>(cursor);
            // SAFETY: `cursor .. cursor + 8` lies within pinned stack `[low_sp .. stack_top)`.
            let candidate_pc = unsafe { pc_ptr.read() };
            if let Some(entry) = Self::find_site_in_sorted(sites, candidate_pc) {
                let call_sp = cursor.saturating_add(8);
                let fsize = usize::try_from(entry.frame_size_bytes).unwrap_or(0);
                let base_fp = match arch {
                    StackMapArch::Aarch64 | StackMapArch::Riscv64 => {
                        call_sp.saturating_add(fsize.saturating_sub(16))
                    }
                    StackMapArch::X86_64
                    | StackMapArch::X86_64Win64
                    | StackMapArch::S390x
                    | StackMapArch::Ppc64le
                    | StackMapArch::Wasm32
                    | StackMapArch::Wasm64 => call_sp.saturating_add(fsize.saturating_sub(8)),
                };
                let ctx = FrameSlotContext {
                    call_sp,
                    base_fp,
                    stack_bounds: (low_sp, stack_top),
                    saved_csrs: &paused_mc_csrs,
                };
                // SAFETY: `(low_sp, stack_top)` is a pinned mutator or continuation stack.
                unsafe {
                    self.collect_entry_slots_for_frame(entry, arch, &ctx, out_slots, out_derived);
                }
                let next_pc_slot = match arch {
                    StackMapArch::Aarch64 | StackMapArch::Riscv64 => {
                        call_sp.saturating_add(fsize.saturating_sub(8))
                    }
                    StackMapArch::X86_64
                    | StackMapArch::X86_64Win64
                    | StackMapArch::S390x
                    | StackMapArch::Ppc64le
                    | StackMapArch::Wasm32
                    | StackMapArch::Wasm64 => call_sp.saturating_add(fsize),
                };
                let stepped = next_pc_slot.max(cursor.saturating_add(8));
                let fp_slot = stepped.saturating_sub(8);
                let bridged = if arch == StackMapArch::Aarch64
                    && stepped.saturating_add(8) <= stack_top
                {
                    // SAFETY: `fp_slot >= low_sp` and `stepped + 8 <= stack_top` inside pinned stack.
                    let next_pc =
                        unsafe { core::ptr::with_exposed_provenance::<u64>(stepped).read() };
                    if Self::find_site_in_sorted(sites, next_pc).is_some() {
                        None
                    } else {
                        // SAFETY: `fp_slot .. fp_slot + 8` holds caller's saved `x29` from `stp x29, x30`.
                        let caller_fp_raw =
                            unsafe { core::ptr::with_exposed_provenance::<u64>(fp_slot).read() };
                        let caller_fp = usize::try_from(caller_fp_raw).unwrap_or(0);
                        // SAFETY: `(stepped .. stack_top)` lies inside pinned `(low_sp .. stack_top)`.
                        unsafe {
                            Self::bridge_foreign_fp_chain_sorted(
                                sites, caller_fp, stepped, stack_top,
                            )
                        }
                    }
                } else {
                    None
                };
                cursor = bridged.unwrap_or(stepped);
            } else {
                cursor = cursor.saturating_add(8);
            }
        }
    }

    /// Walks a C/Rust frame-pointer (`x29`/`rbp`) chain against a pre-locked sorted `sites` slice.
    ///
    /// # Arguments
    /// * `sites` - Sorted [`CompactCallSiteEntry`] slice.
    /// * `initial_fp` - Starting 8-byte-aligned frame pointer address (`x29` / `rbp`).
    /// * `min_addr` - Strict lower bound below which `initial_fp` is rejected.
    /// * `stack_top` - Upper stack bound (`fp + 16 <= stack_top`).
    ///
    /// # Returns
    /// `Some(lr_slot_addr)` of the first enclosing OCaml stackmap frame, or `None`.
    ///
    /// # Safety
    /// Caller must ensure `[min_addr .. stack_top)` is a readable pinned stack segment.
    unsafe fn bridge_foreign_fp_chain_sorted(
        sites: &[CompactCallSiteEntry],
        initial_fp: usize,
        min_addr: usize,
        stack_top: usize,
    ) -> Option<usize> {
        let mut fp = initial_fp;
        while fp.trailing_zeros() >= 3 && fp > min_addr && fp.saturating_add(16) <= stack_top {
            let lr_slot = fp.saturating_add(8);
            // SAFETY: `fp > min_addr` and `fp + 16 <= stack_top`.
            let lr_val = unsafe { core::ptr::with_exposed_provenance::<u64>(lr_slot).read() };
            if Self::find_site_in_sorted(sites, lr_val).is_some() {
                return Some(lr_slot);
            }
            // SAFETY: `fp .. fp + 8` lies within `(min_addr .. stack_top)`.
            let next_fp_raw = unsafe { core::ptr::with_exposed_provenance::<u64>(fp).read() };
            let next_fp = usize::try_from(next_fp_raw).unwrap_or(0);
            if next_fp <= fp {
                break;
            }
            fp = next_fp;
        }
        None
    }

    /// Walks a C/Rust frame-pointer (`x29`/`rbp`) chain `[prev_fp, saved_lr]` inside
    /// `(min_addr .. stack_top]`, returning the `saved_lr` slot address (`fp + 8`) of the first
    /// enclosing frame whose return PC is registered in `self`.
    ///
    /// # Arguments
    /// * `initial_fp` - Starting 8-byte-aligned frame pointer address (`x29` / `rbp`).
    /// * `min_addr` - Strict lower bound below which `initial_fp` is rejected.
    /// * `stack_top` - Upper stack bound (`fp + 16 <= stack_top`).
    ///
    /// # Returns
    /// `Some(lr_slot_addr)` of the first enclosing OCaml stackmap frame, or `None`.
    ///
    /// # Safety
    /// Caller must ensure `[min_addr .. stack_top)` is a readable pinned stack segment.
    #[must_use]
    pub unsafe fn bridge_foreign_fp_chain(
        &self,
        initial_fp: usize,
        min_addr: usize,
        stack_top: usize,
    ) -> Option<usize> {
        self.with_sorted_sites(|sites, _| {
            // SAFETY: Caller upholds `[min_addr .. stack_top)` stack readability invariant.
            unsafe { Self::bridge_foreign_fp_chain_sorted(sites, initial_fp, min_addr, stack_top) }
        })
    }

    /// Walks `[low_sp .. stack_top)` by registered `StackMap` / frametable `frame_size_bytes` steps,
    /// collecting up to `max_frames` 63-bit-safe return PCs without requiring frame pointers (`-fomit-frame-pointer`).
    ///
    /// # Arguments
    /// * `low_sp` - Lower stack address bound.
    /// * `stack_top` - Upper stack address bound.
    /// * `arch` - Target [`StackMapArch`] governing return-address frame offsets.
    /// * `max_frames` - Maximum number of return PCs to collect.
    ///
    /// # Returns
    /// Vector of matched return-PC words in inner-to-outer call order.
    ///
    /// # Safety
    /// Caller must ensure `[low_sp .. stack_top)` is a readable pinned stack range.
    #[must_use]
    pub unsafe fn walk_return_pcs_by_sp_frame_size(
        &self,
        low_sp: usize,
        stack_top: usize,
        arch: StackMapArch,
        max_frames: usize,
    ) -> Vec<u64> {
        if max_frames == 0 || low_sp >= stack_top {
            return Vec::new();
        }
        self.with_sorted_sites(|sites, _| {
            let mut pcs = Vec::new();
            let mut cursor = low_sp.saturating_add(7) & !7_usize;
            while pcs.len() < max_frames && cursor.saturating_add(8) <= stack_top {
                // SAFETY: `cursor .. cursor + 8` lies within pinned `[low_sp .. stack_top)`.
                let candidate_pc =
                    unsafe { core::ptr::with_exposed_provenance::<u64>(cursor).read() };
                if let Some(entry) = Self::find_site_in_sorted(sites, candidate_pc) {
                    let clean_pc = candidate_pc & 0x3FFF_FFFF_FFFF_FFFF;
                    if clean_pc != 0 {
                        pcs.push(clean_pc);
                    }
                    let call_sp = cursor.saturating_add(8);
                    let fsize = usize::try_from(entry.frame_size_bytes).unwrap_or(0);
                    let next_pc_slot = match arch {
                        StackMapArch::Aarch64 | StackMapArch::Riscv64 => {
                            call_sp.saturating_add(fsize.saturating_sub(8))
                        }
                        StackMapArch::X86_64
                        | StackMapArch::X86_64Win64
                        | StackMapArch::S390x
                        | StackMapArch::Ppc64le
                        | StackMapArch::Wasm32
                        | StackMapArch::Wasm64 => call_sp.saturating_add(fsize),
                    };
                    cursor = next_pc_slot.max(cursor.saturating_add(8));
                } else {
                    cursor = cursor.saturating_add(8);
                }
            }
            pcs
        })
    }

    /// Advances `ranges[0].0` (`low_sp` on the active mutator stack) past inner Rust/C runtime
    /// frames directly to the first enclosing OCaml stackmap `saved_lr` slot when reachable via `initial_fp`.
    ///
    /// # Arguments
    /// * `initial_fp` - Current hardware frame pointer (`x29` / `rbp`).
    /// * `ranges` - Mutable `(low_sp, stack_top)` scan intervals (`ranges[0]` is the active stack).
    ///
    /// # Safety
    /// Caller must ensure `ranges[0]`, if present, spans a readable pinned stack segment.
    pub unsafe fn narrow_active_range_via_fp(
        &self,
        initial_fp: usize,
        ranges: &mut [(usize, usize)],
    ) {
        if let Some((low_sp, top)) = ranges.first_mut() {
            // SAFETY: `(*low_sp .. *top)` is a readable pinned stack segment per caller contract.
            if let Some(first_lr) =
                unsafe { self.bridge_foreign_fp_chain(initial_fp, *low_sp, *top) }
            {
                *low_sp = first_lr;
            }
        }
    }

    /// Parses and registers all entries from a C-ABI [`RawFrametable`] (`@olang_frametable_<unit>`).
    ///
    /// # Arguments
    /// * `table_ptr` - Non-null pointer to a [`RawFrametable`].
    ///
    /// # Returns
    /// Number of safepoint entries registered from `table_ptr`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `table_ptr` is null or an entry with `num_live_roots > 0` has a null `live_offsets_ptr`.
    ///
    /// # Safety
    /// Caller must ensure `table_ptr`, `entries_ptr`, and each entry's `live_offsets_ptr` point to valid initialized static memory.
    pub unsafe fn register_raw_frametable(
        &mut self,
        table_ptr: *const RawFrametable,
    ) -> OlangResult<usize> {
        if table_ptr.is_null() {
            return Err(OlangError::RuntimeFault {
                subsystem: "frametable",
                reason: String::from("cannot register null RawFrametable pointer"),
            });
        }
        // SAFETY: Caller guarantees `table_ptr` is dereferenceable.
        let raw_tbl = unsafe { table_ptr.read() };
        if raw_tbl.num_entries > 0 && raw_tbl.entries_ptr.is_null() {
            return Err(OlangError::RuntimeFault {
                subsystem: "frametable",
                reason: String::from(
                    "RawFrametable has non-zero num_entries with null entries_ptr",
                ),
            });
        }
        let mut idx = 0_usize;
        while idx < raw_tbl.num_entries {
            // SAFETY: `idx < raw_tbl.num_entries` on valid `entries_ptr`.
            let entry = unsafe { raw_tbl.entries_ptr.add(idx).read() };
            let root_count = usize::try_from(entry.num_live_roots).unwrap_or(0);
            if root_count > 0 && entry.live_offsets_ptr.is_null() {
                return Err(OlangError::RuntimeFault {
                    subsystem: "frametable",
                    reason: format!(
                        "frametable PC 0x{:016x} has {} roots with null live_offsets_ptr",
                        entry.return_pc, root_count
                    ),
                });
            }
            let mut offsets = Vec::with_capacity(root_count);
            let mut k = 0_usize;
            while k < root_count {
                // SAFETY: `k < root_count` on non-null `live_offsets_ptr`.
                let ofs = unsafe { entry.live_offsets_ptr.add(k).read() };
                offsets.push(ofs);
                k = k.saturating_add(1);
            }
            self.register_descriptor(FrametableDescriptor {
                return_pc: entry.return_pc,
                frame_size_bytes: entry.frame_size_bytes,
                live_root_byte_offsets: offsets,
            });
            idx = idx.saturating_add(1);
        }
        Ok(raw_tbl.num_entries)
    }

    /// Reconstructs the [`FrametableDescriptor`] (`SP`-relative offsets) for `return_pc`.
    ///
    /// # Arguments
    /// * `return_pc` - Return PC recorded at a call/safepoint frame.
    ///
    /// # Returns
    /// `Some(FrametableDescriptor)` if registered.
    #[must_use]
    pub fn lookup(&self, return_pc: u64) -> Option<FrametableDescriptor> {
        let entry = self.lookup_entry(return_pc)?;
        let live_root_byte_offsets = self
            .site_locations(entry)
            .iter()
            .filter(|loc| loc.base == StackSlotBase::StackPointer)
            .map(|loc| loc.byte_offset)
            .collect();
        Some(FrametableDescriptor {
            return_pc: entry.return_pc,
            frame_size_bytes: entry.frame_size_bytes,
            live_root_byte_offsets,
        })
    }

    /// Returns the total number of unique registered safepoint PCs (lazily deduplicating if needed).
    ///
    /// # Returns
    /// Unique descriptor count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.with_sorted_sites(|sites, _| sites.len())
    }

    /// Returns `true` if no descriptors have been registered.
    ///
    /// # Returns
    /// `true` when empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Single stack frame activation record walked on an active, parent, or suspended continuation fiber.
#[derive(Clone, Copy, Debug)]
pub struct StackFrameActivation {
    /// Return PC identifying the [`FrametableDescriptor`] for this frame.
    pub return_pc: u64,
    /// Word-aligned base pointer (`FP`/`SP`) from which `live_root_byte_offsets` are resolved.
    pub frame_base: *mut u8,
}

/// Classification of a scanned fiber stack (`Active`, `ParentHandler`, or `SuspendedContinuation`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FiberRootRole {
    /// Currently executing fiber on the domain (`current_stack`).
    Active,
    /// Enclosing parent effect-handler fiber chained above the active fiber.
    ParentHandler,
    /// Reachable unconsumed suspended continuation fiber (`Cont_tag = 245`).
    SuspendedContinuation,
}

/// View of a fiber stack's activations and handler closure roots scanned during minor/major GC.
#[derive(Clone, Debug)]
pub struct FiberStackRoots {
    /// Role of this fiber stack (`Active`, `ParentHandler`, or `SuspendedContinuation`).
    pub role: FiberRootRole,
    /// Walked call-frame activations on this fiber stack.
    pub frames: Vec<StackFrameActivation>,
    /// Mutable pointers to handler closure slots (`retc`, `exnc`, `effc`) stored on the fiber header.
    pub handler_closure_slots: Vec<*mut u64>,
}

impl FiberStackRoots {
    /// Resolves all `*mut u64` live GC root slots across `self.frames` (via `registry`) and `handler_closure_slots`.
    ///
    /// # Arguments
    /// * `registry` - [`FrametableRegistry`] resolving `return_pc` -> live stack slot offsets.
    /// * `out_slots` - Output vector receiving validated 8-byte-aligned `*mut u64` root pointers.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if a frame has a null `frame_base`, unknown `return_pc`,
    /// or misaligned root slot offset.
    ///
    /// # Safety
    /// Caller must ensure every `frame_base` and `handler_closure_slots` pointer belongs to a live pinned fiber stack.
    pub unsafe fn collect_root_slots(
        &self,
        registry: &FrametableRegistry,
        out_slots: &mut Vec<*mut u64>,
    ) -> OlangResult<()> {
        for &slot in &self.handler_closure_slots {
            if slot.is_null() || (slot.addr() & 7) != 0 {
                return Err(OlangError::RuntimeFault {
                    subsystem: "gc-roots",
                    reason: String::from("fiber handler closure root slot is null or misaligned"),
                });
            }
            out_slots.push(slot);
        }
        for frame in &self.frames {
            if frame.frame_base.is_null() {
                return Err(OlangError::RuntimeFault {
                    subsystem: "gc-roots",
                    reason: format!(
                        "null frame_base for return_pc 0x{:016x} on {:?} fiber",
                        frame.return_pc, self.role
                    ),
                });
            }
            let entry =
                registry
                    .lookup_entry(frame.return_pc)
                    .ok_or_else(|| OlangError::RuntimeFault {
                        subsystem: "gc-roots",
                        reason: format!(
                            "unregistered frametable return_pc 0x{:016x} on {:?} fiber",
                            frame.return_pc, self.role
                        ),
                    })?;
            for loc in registry.site_locations(entry) {
                if loc.base == StackSlotBase::StackPointer {
                    let byte_ofs = loc.byte_offset;
                    let ofs_isize = isize::try_from(byte_ofs).unwrap_or(0);
                    // SAFETY: Caller guarantees `frame_base + ofs_isize` points to a stack slot inside the fiber stack.
                    let byte_ptr = unsafe { frame.frame_base.offset(ofs_isize) };
                    let addr = byte_ptr.expose_provenance();
                    if (addr & 7) != 0 {
                        return Err(OlangError::RuntimeFault {
                            subsystem: "gc-roots",
                            reason: format!(
                                "misaligned frametable slot offset {byte_ofs} at 0x{addr:016x}"
                            ),
                        });
                    }
                    out_slots.push(std::ptr::with_exposed_provenance_mut::<u64>(addr));
                }
            }
        }
        Ok(())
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

/// Global C FFI root set (`caml_register_global_root` & `caml_register_generational_global_root`).
#[derive(Debug, Default)]
pub struct GlobalRootSet {
    /// Registered `*mut u64` global root addresses scanned on every minor & major GC.
    roots: BTreeSet<usize>,
    /// All registered generational global root addresses scanned on major GC and compaction.
    generational_roots: BTreeSet<usize>,
    /// Subset of `generational_roots` dirtied with potentially young values since the last minor GC.
    dirty_generational_roots: Mutex<BTreeSet<usize>>,
}

impl GlobalRootSet {
    /// Creates an empty [`GlobalRootSet`].
    ///
    /// # Returns
    /// Fresh [`GlobalRootSet`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a non-null 8-byte-aligned global root `slot_ptr` (`caml_register_global_root`).
    ///
    /// # Arguments
    /// * `slot_ptr` - Address of a C global or heap `value` variable.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `slot_ptr` is null or misaligned.
    pub fn register_global(&mut self, slot_ptr: *mut u64) -> OlangResult<()> {
        let addr = slot_ptr.expose_provenance();
        if addr == 0 || (addr & 7) != 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "gc-roots",
                reason: format!("invalid global root address 0x{addr:016x}"),
            });
        }
        self.roots.insert(addr);
        Ok(())
    }

    /// Removes `slot_ptr` from the global root set (`caml_remove_global_root`).
    ///
    /// # Arguments
    /// * `slot_ptr` - Previously registered address.
    pub fn remove_global(&mut self, slot_ptr: *mut u64) {
        self.roots.remove(&slot_ptr.expose_provenance());
    }

    /// Registers a generational global root `slot_ptr` and marks it initially dirty for the next minor GC.
    ///
    /// # Arguments
    /// * `slot_ptr` - Address of a generational C global `value` variable.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `slot_ptr` is null or misaligned.
    pub fn register_generational(&mut self, slot_ptr: *mut u64) -> OlangResult<()> {
        self.register_generational_clean(slot_ptr)?;
        self.mark_generational_dirty(slot_ptr);
        Ok(())
    }

    /// Registers a generational global root `slot_ptr` whose current value is already known to be
    /// an immediate or major-heap block (so minor GC skips it until dirtied via `caml_modify_generational_global_root`).
    ///
    /// # Arguments
    /// * `slot_ptr` - Address of a generational C global `value` variable.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `slot_ptr` is null or misaligned.
    pub fn register_generational_clean(&mut self, slot_ptr: *mut u64) -> OlangResult<()> {
        let addr = slot_ptr.expose_provenance();
        if addr == 0 || (addr & 7) != 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "gc-roots",
                reason: format!("invalid generational global root address 0x{addr:016x}"),
            });
        }
        self.generational_roots.insert(addr);
        Ok(())
    }

    /// Marks a registered generational global root `slot_ptr` dirty so the next minor GC scans and promotes it.
    ///
    /// # Arguments
    /// * `slot_ptr` - Registered generational global root address updated with a potentially young block.
    pub fn mark_generational_dirty(&self, slot_ptr: *mut u64) {
        let addr = slot_ptr.expose_provenance();
        if self.generational_roots.contains(&addr) {
            self.dirty_generational_roots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(addr);
        }
    }

    /// Returns the number of generational global roots currently marked dirty for minor GC scanning.
    ///
    /// # Returns
    /// Count of dirty generational global root slots.
    #[must_use]
    pub fn dirty_generational_count(&self) -> usize {
        self.dirty_generational_roots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Clears the dirty generational global root set after a minor GC promotes all young values.
    pub fn clear_dirty_generational(&self) {
        self.dirty_generational_roots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    /// Removes `slot_ptr` from the generational global root set (and dirty set, if present).
    ///
    /// # Arguments
    /// * `slot_ptr` - Previously registered address.
    pub fn remove_generational(&mut self, slot_ptr: *mut u64) {
        let addr = slot_ptr.expose_provenance();
        self.generational_roots.remove(&addr);
        self.dirty_generational_roots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&addr);
    }

    /// Appends all non-generational global roots plus **only dirtied** generational global roots into `out_slots`
    /// for $O(|\text{roots}| + |\text{dirty}|)$ minor GC root scanning.
    ///
    /// # Arguments
    /// * `out_slots` - Destination root pointer vector.
    pub fn collect_minor_slots(&self, out_slots: &mut Vec<*mut u64>) {
        for &addr in &self.roots {
            out_slots.push(std::ptr::with_exposed_provenance_mut::<u64>(addr));
        }
        let dirty = self
            .dirty_generational_roots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &addr in dirty.iter() {
            out_slots.push(std::ptr::with_exposed_provenance_mut::<u64>(addr));
        }
    }

    /// Appends all registered global and generational root `*mut u64` pointers into `out_slots`
    /// (used by Major GC and evacuating `Gc.compact`).
    ///
    /// # Arguments
    /// * `out_slots` - Destination root pointer vector.
    pub fn collect_slots(&self, out_slots: &mut Vec<*mut u64>) {
        for &addr in &self.roots {
            out_slots.push(std::ptr::with_exposed_provenance_mut::<u64>(addr));
        }
        for &addr in &self.generational_roots {
            out_slots.push(std::ptr::with_exposed_provenance_mut::<u64>(addr));
        }
    }
}

/// Default preallocated slot capacity for a domain's [`DomainRefTable`] (`1,024` `*mut u64` entries).
pub const DEFAULT_REF_TABLE_CAPACITY: usize = 1024;

/// Cache-friendly, flat preallocated per-domain reference table recording major-to-young and
/// atomic-to-young `*mut u64` field addresses in $O(1)$ time with zero per-insert heap allocations.
#[derive(Debug)]
pub struct DomainRefTable {
    /// Contiguous preallocated buffer of mutated major/atomic `*mut u64` field slots.
    slots: Vec<*mut u64>,
}

// SAFETY: `DomainRefTable` slot pointers are mutated exclusively by the owning domain or drained during STW minor GC.
unsafe impl Send for DomainRefTable {}
// SAFETY: Shared references to `DomainRefTable` do not mutate underlying slot pointers.
unsafe impl Sync for DomainRefTable {}

impl Default for DomainRefTable {
    fn default() -> Self {
        Self::new()
    }
}

impl DomainRefTable {
    /// Creates an empty [`DomainRefTable`] preallocated with [`DEFAULT_REF_TABLE_CAPACITY`] slots.
    ///
    /// # Returns
    /// Preallocated [`DomainRefTable`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_REF_TABLE_CAPACITY)
    }

    /// Creates an empty [`DomainRefTable`] preallocated with `capacity` `*mut u64` slots.
    ///
    /// # Arguments
    /// * `capacity` - Initial contiguous slot capacity.
    ///
    /// # Returns
    /// Preallocated [`DomainRefTable`].
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: Vec::with_capacity(capacity),
        }
    }

    /// Appends `field_ptr` to the domain's reference table in $O(1)$ amortized time.
    ///
    /// # Arguments
    /// * `field_ptr` - Address of a mutated major-heap or atomic field holding a minor-heap pointer.
    #[inline]
    pub fn insert(&mut self, field_ptr: *mut u64) {
        self.slots.push(field_ptr);
    }

    /// Returns the number of recorded major-to-young / atomic-to-young field slots.
    ///
    /// # Returns
    /// Recorded slot count.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.slots.len()
    }

    /// Returns the currently allocated contiguous slot capacity of this [`DomainRefTable`].
    ///
    /// # Returns
    /// Preallocated capacity in `*mut u64` slots.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.slots.capacity()
    }

    /// Returns `true` if no major-to-young or atomic-to-young pointers are currently recorded.
    ///
    /// # Returns
    /// `true` when empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Clears all recorded entries after minor GC promotion while retaining preallocated buffer capacity.
    pub fn clear(&mut self) {
        self.slots.clear();
    }

    /// Appends all recorded `*mut u64` major/atomic field slots into `out_slots`.
    ///
    /// # Arguments
    /// * `out_slots` - Destination root pointer vector.
    pub fn collect_slots(&self, out_slots: &mut Vec<*mut u64>) {
        out_slots.extend_from_slice(&self.slots);
    }
}

/// Backward-compatible alias mapping [`RememberedSet`] to the flat preallocated [`DomainRefTable`].
pub type RememberedSet = DomainRefTable;

/// Snapshot of a single domain's live minor bump-allocation interval `[floor_addr, end_addr)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct YoungNurseryBounds {
    /// Lowest live first-field word address (`young_ptr + 8`).
    pub floor_addr: usize,
    /// One-past-highest word address (`young_end`).
    pub end_addr: usize,
}

impl YoungNurseryBounds {
    /// Captures the live allocated young block range `[young_ptr + 8, young_end)` of `domain_state`.
    ///
    /// # Arguments
    /// * `domain_state` - Inspected [`CamlDomainState`].
    ///
    /// # Returns
    /// Corresponding [`YoungNurseryBounds`].
    #[must_use]
    pub fn from_domain_state(domain_state: &CamlDomainState) -> Self {
        Self {
            floor_addr: domain_state.young_ptr.addr().saturating_add(8),
            end_addr: domain_state.young_end.addr(),
        }
    }

    /// Tests whether `val` is a heap block pointer strictly inside `[self.floor_addr, self.end_addr)`.
    ///
    /// # Arguments
    /// * `val` - Candidate [`RuntimeValue`].
    ///
    /// # Returns
    /// `true` iff `val.is_block()` and its address lies in `[floor_addr, end_addr)`.
    #[must_use]
    #[inline]
    pub fn contains_value(self, val: RuntimeValue) -> bool {
        if !val.is_block() {
            return false;
        }
        let addr = usize::try_from(val.raw()).unwrap_or(0);
        self.floor_addr <= addr && addr < self.end_addr
    }
}

/// Tests whether `val` lies inside any active domain nursery in `nurseries`.
///
/// # Arguments
/// * `nurseries` - Slice of active domain [`YoungNurseryBounds`].
/// * `val` - Candidate [`RuntimeValue`].
///
/// # Returns
/// `true` if `val` is a young block in at least one nursery in `nurseries`.
#[must_use]
#[inline]
pub fn is_young_in_nurseries(nurseries: &[YoungNurseryBounds], val: RuntimeValue) -> bool {
    if !val.is_block() {
        return false;
    }
    let addr = usize::try_from(val.raw()).unwrap_or(0);
    nurseries
        .iter()
        .any(|b| b.floor_addr <= addr && addr < b.end_addr)
}

/// Tests whether `val` points into `domain_state`'s live allocated minor bump region `[young_ptr + 8, young_end)`.
///
/// # Arguments
/// * `domain_state` - Owning [`CamlDomainState`].
/// * `val` - Candidate [`RuntimeValue`].
///
/// # Returns
/// `true` if `val` is a block pointer strictly inside `[young_ptr + 8, young_end)`.
#[must_use]
pub fn is_young_block(domain_state: &CamlDomainState, val: RuntimeValue) -> bool {
    if !val.is_block() {
        return false;
    }
    let addr = usize::try_from(val.raw()).unwrap_or(0);
    let floor = domain_state.young_ptr.addr().saturating_add(8);
    let end = domain_state.young_end.addr();
    (floor..end).contains(&addr)
}

/// Executes the generational + incremental major GC write barrier (`caml_modify`) storing `new_val` into `*field_ptr`.
///
/// 1. If `major_heap.phase() == MajorGcPhase::Marking`, shades both the overwritten `*field_ptr`
///    value (Yuasa deletion barrier) and `new_val` (Dijkstra insertion barrier).
/// 2. Writes `new_val` into `*field_ptr`.
/// 3. If `field_ptr` lies outside the minor arena and `new_val` is a young block inside
///    `[young_start, young_end)`, records `field_ptr` in `remset`!
///
/// # Arguments
/// * `domain_state` - Executing [`CamlDomainState`].
/// * `remset` - Domain's [`RememberedSet`].
/// * `major_heap` - Shared [`MajorHeap`].
/// * `field_ptr` - Non-null 8-byte-aligned address of the mutated heap block field.
/// * `new_val` - Replacement [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `field_ptr` is null/misaligned or shading encounters a corrupted header.
///
/// # Safety
/// Caller must ensure `field_ptr` is a valid writable heap field holding an initialized [`RuntimeValue`].
pub unsafe fn caml_modify_barrier<M: OsMemoryPort>(
    domain_state: &CamlDomainState,
    remset: &mut RememberedSet,
    major_heap: &mut MajorHeap<M>,
    field_ptr: *mut u64,
    new_val: RuntimeValue,
) -> OlangResult<()> {
    let f_addr = field_ptr.addr();
    if f_addr == 0 || (f_addr & 7) != 0 {
        return Err(OlangError::RuntimeFault {
            subsystem: "write-barrier",
            reason: format!("caml_modify called on invalid field pointer 0x{f_addr:016x}"),
        });
    }
    if major_heap.phase() == MajorGcPhase::Marking {
        // SAFETY: Caller guarantees `field_ptr` holds a valid `RuntimeValue`.
        let old_val = RuntimeValue::from_raw(unsafe { field_ptr.read() });
        // SAFETY: Both `old_val` and `new_val` are valid runtime values.
        unsafe {
            major_heap.shade_value(old_val)?;
            major_heap.shade_value(new_val)?;
        }
    }
    // SAFETY: Caller guarantees `field_ptr` is writable.
    unsafe { field_ptr.write(new_val.raw()) };

    let start = domain_state.young_start.addr();
    let end = domain_state.young_end.addr();
    let field_in_young = (start..end).contains(&f_addr);
    if !field_in_young && is_young_block(domain_state, new_val) {
        remset.insert(field_ptr);
    }
    Ok(())
}

/// Cumulative minor GC allocation and promotion counters for a domain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MinorGcStats {
    /// Cumulative payload words bump-allocated in the minor arena.
    pub minor_allocated_words: u64,
    /// Cumulative payload words promoted from minor to major heap.
    pub promoted_words: u64,
    /// Number of completed minor GC collections on this domain.
    pub minor_collections: u64,
    /// Arena words (`wosize + 1`) already accounted via [`try_alloc_young`] in the active nursery cycle.
    pub accounted_arena_words: u64,
}

impl MinorGcStats {
    /// Returns cumulative minor-allocated words including any inline compiler bump allocations
    /// currently occupying `[young_ptr, young_end)` that bypassed [`try_alloc_young`].
    ///
    /// # Arguments
    /// * `domain_state` - Owning [`CamlDomainState`] whose nursery pointers are inspected.
    ///
    /// # Returns
    /// Cumulative minor-allocated words on this domain.
    #[must_use]
    pub fn effective_minor_words(&self, domain_state: &CamlDomainState) -> u64 {
        let used_arena_words = u64::try_from(
            domain_state
                .young_end
                .addr()
                .saturating_sub(domain_state.young_ptr.addr())
                / 8,
        )
        .unwrap_or(0);
        let inline_extra = used_arena_words.saturating_sub(self.accounted_arena_words);
        self.minor_allocated_words.saturating_add(inline_extra)
    }
}

/// Fast-path per-domain minor bump allocator (`oml.alloc_small` / `caml_alloc_small`).
///
/// Returns `Ok(None)` when `wosize > MAX_YOUNG_WOSIZE`, when an STW interrupt is pending
/// (`young_limit == u64::MAX`), or when insufficient room remains in `[young_start, young_ptr)`,
/// signaling the caller to invoke the slow-path GC / `alloc_shr` fallback.
///
/// # Arguments
/// * `domain_state` - Mutable [`CamlDomainState`] of the allocating mutator.
/// * `wosize` - Requested payload word size.
/// * `tag` - Block [`BlockTag`].
/// * `fill_word` - Initial 64-bit word written to payload fields.
/// * `stats` - Per-domain [`MinorGcStats`] counters.
///
/// # Returns
/// `Ok(Some(RuntimeValue))` on fast-path minor bump success, or `Ok(None)` when slow-path GC/major allocation is needed.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] only if `domain_state` pointers are misaligned.
///
/// # Safety
/// Caller must ensure `domain_state`'s `[young_start, young_end)` arena is mapped and exclusively owned by this domain.
pub unsafe fn try_alloc_young(
    domain_state: &mut CamlDomainState,
    wosize: Wosize,
    tag: BlockTag,
    fill_word: u64,
    stats: &mut MinorGcStats,
) -> OlangResult<Option<RuntimeValue>> {
    if wosize.words() == 0 {
        return Ok(Some(RuntimeValue::atom(tag)));
    }
    if wosize.words() > MAX_YOUNG_WOSIZE {
        return Ok(None);
    }
    let limit = domain_state.young_limit.load(Ordering::Acquire);
    if limit == STW_INTERRUPT_LIMIT {
        return Ok(None);
    }
    let total_words = usize::try_from(wosize.words().saturating_add(1)).unwrap_or(usize::MAX);
    let total_bytes = total_words.saturating_mul(8);
    let cur_addr = domain_state.young_ptr.addr();
    let Some(new_addr) = cur_addr.checked_sub(total_bytes) else {
        return Ok(None);
    };
    if u64::try_from(new_addr).unwrap_or(0) < limit {
        return Ok(None);
    }

    // SAFETY: `new_addr >= young_limit >= young_start` and `cur_addr <= young_end`, so `young_ptr.sub(total_words)`
    // lies strictly within the domain's mapped minor arena.
    let hdr_ptr = unsafe { domain_state.young_ptr.as_mut_ptr().sub(total_words) };
    domain_state.young_ptr = AbiPtr64::from_mut_ptr(hdr_ptr);
    let hdr = GcHeaderWord::encode(wosize, GcColor::Zero, tag);
    // SAFETY: `hdr_ptr` has `total_words` writable words inside the minor arena.
    let val = unsafe { RuntimeValue::init_block_at(hdr_ptr, hdr, fill_word)? };
    stats.minor_allocated_words = stats.minor_allocated_words.saturating_add(wosize.words());
    stats.accounted_arena_words = stats
        .accounted_arena_words
        .saturating_add(u64::try_from(total_words).unwrap_or(0));
    Ok(Some(val))
}

/// Hexagonal destination sink receiving promoted blocks during generational minor GC Cheney evacuation.
///
/// Implemented directly by [`MajorHeap`] for single-domain / simulated tests and by a lock-free
/// per-domain [`crate::gc_slab::DomainMajorSlabCache`] adapter in `olang_rt::ffi` so multi-domain
/// Cheney promotions allocate slot memory with **zero global mutex contention** (`08_multicore_domains_atomics`).
pub trait MinorPromotionSink {
    /// Allocates an uninitialized promoted major-heap block with `wosize` payload words and `tag`.
    ///
    /// # Arguments
    /// * `cache` - Promoting domain's thread-local [`crate::gc_slab::DomainMajorSlabCache`].
    /// * `wosize` - Non-zero payload word count.
    /// * `tag` - OCaml [`BlockTag`].
    ///
    /// # Returns
    /// Newly allocated major-heap [`RuntimeValue`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on major-heap OOM.
    fn alloc_promoted_block(
        &mut self,
        cache: &mut crate::gc_slab::DomainMajorSlabCache,
        wosize: Wosize,
        tag: BlockTag,
    ) -> OlangResult<RuntimeValue>;

    /// Shades a newly promoted child value when incremental major `Marking` is active.
    ///
    /// # Arguments
    /// * `child` - Promoted or major-heap [`RuntimeValue`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on corrupted block metadata.
    ///
    /// # Safety
    /// Caller must ensure `child` is a valid live [`RuntimeValue`].
    unsafe fn shade_if_marking(&mut self, child: RuntimeValue) -> OlangResult<()>;
}

impl<M: OsMemoryPort> MinorPromotionSink for MajorHeap<M> {
    fn alloc_promoted_block(
        &mut self,
        cache: &mut crate::gc_slab::DomainMajorSlabCache,
        wosize: Wosize,
        tag: BlockTag,
    ) -> OlangResult<RuntimeValue> {
        self.alloc_shr_with_domain_cache(cache, wosize, tag, 0)
    }

    unsafe fn shade_if_marking(&mut self, child: RuntimeValue) -> OlangResult<()> {
        if self.phase() == MajorGcPhase::Marking {
            // SAFETY: Caller guarantees `child` is a valid live `RuntimeValue`.
            unsafe { self.shade_value(child)? };
        }
        Ok(())
    }
}

/// Atomically claims and evacuates a non-zero non-`Infix` young block `resolved` (`GcColor::Zero -> One -> Three`)
/// so parallel STW minor-GC workers racing on a shared young block promote it at most once.
///
/// # Arguments
/// * `cache` - Promoting worker's [`crate::gc_slab::DomainMajorSlabCache`].
/// * `sink` - Destination [`MinorPromotionSink`].
/// * `promotion_queue` - Worker-local Cheney worklist of newly promoted scannable major blocks.
/// * `stats` - Worker-local [`MinorGcStats`] updated on winning promotion.
/// * `resolved` - Young non-`Infix`, non-`Forward` block with `wosize >= 1`.
///
/// # Returns
/// Promoted major-heap [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on malformed block headers or major-heap OOM.
///
/// # Safety
/// Caller must ensure `resolved` points to a valid live young block inside a paused mutator nursery.
unsafe fn atomic_claim_or_follow_young_block<S: MinorPromotionSink>(
    cache: &mut crate::gc_slab::DomainMajorSlabCache,
    sink: &mut S,
    promotion_queue: &mut Vec<RuntimeValue>,
    stats: &mut MinorGcStats,
    resolved: RuntimeValue,
) -> OlangResult<RuntimeValue> {
    let src_ptr = resolved.as_block_ptr()?;
    // SAFETY: `resolved` is a live young block with header at `src_ptr.sub(1)` and `wosize >= 1` at `src_ptr`.
    let hdr_atomic = unsafe { AtomicU64::from_ptr(src_ptr.sub(1)) };
    // SAFETY: `src_ptr` is 8-byte-aligned field 0 of `resolved`.
    let field0_atomic = unsafe { AtomicU64::from_ptr(src_ptr) };

    loop {
        let raw_hdr = hdr_atomic.load(Ordering::Acquire);
        let hdr = DecodedHeader::from_raw(raw_hdr);
        match hdr.color {
            GcColor::Three => {
                return Ok(RuntimeValue::from_raw(
                    field0_atomic.load(Ordering::Acquire),
                ));
            }
            GcColor::One => {
                core::hint::spin_loop();
            }
            GcColor::Zero | GcColor::Two => {
                let claiming_hdr = hdr.with_color_raw(GcColor::One);
                if hdr_atomic
                    .compare_exchange(raw_hdr, claiming_hdr, Ordering::AcqRel, Ordering::Acquire)
                    .is_err()
                {
                    continue;
                }
                let wosize = Wosize::new(hdr.wosize_words)?;
                let major_copy = match sink.alloc_promoted_block(cache, wosize, hdr.tag) {
                    Ok(blk) => blk,
                    Err(err) => {
                        hdr_atomic.store(raw_hdr, Ordering::Release);
                        return Err(err);
                    }
                };
                let dst_ptr = major_copy.as_block_ptr()?;
                let words_usize = usize::try_from(hdr.wosize_words).unwrap_or(0);
                // SAFETY: Winning worker holds exclusive `GcColor::One` claim over `src_ptr[0..words_usize]`.
                unsafe {
                    match words_usize {
                        1 => dst_ptr.write(src_ptr.read()),
                        2 => {
                            dst_ptr.write(src_ptr.read());
                            dst_ptr.add(1).write(src_ptr.add(1).read());
                        }
                        3 => {
                            dst_ptr.write(src_ptr.read());
                            dst_ptr.add(1).write(src_ptr.add(1).read());
                            dst_ptr.add(2).write(src_ptr.add(2).read());
                        }
                        _ => core::ptr::copy_nonoverlapping(src_ptr, dst_ptr, words_usize),
                    }
                }
                field0_atomic.store(major_copy.raw(), Ordering::Release);
                hdr_atomic.store(hdr.with_color_raw(GcColor::Three), Ordering::Release);
                stats.promoted_words = stats.promoted_words.saturating_add(hdr.wosize_words);
                if hdr.is_scannable() {
                    promotion_queue.push(major_copy);
                }
                return Ok(major_copy);
            }
        }
    }
}

/// Promotes a single young block residing in any nursery of `nurseries` (resolving `Infix_tag`
/// interior pointers and `Forward_tag` chains) into `sink` using lock-free atomic header CAS.
///
/// # Arguments
/// * `nurseries` - Active domain [`YoungNurseryBounds`] intervals participating in this minor GC.
/// * `cache` - Promoting worker's [`crate::gc_slab::DomainMajorSlabCache`].
/// * `sink` - Destination [`MinorPromotionSink`].
/// * `promotion_queue` - Cheney-style worklist of newly promoted scannable major blocks.
/// * `stats` - Updated [`MinorGcStats`].
/// * `candidate` - Candidate [`RuntimeValue`] read from a root or promoted block field.
///
/// # Returns
/// Updated [`RuntimeValue`] (promoted major address, shortcut target, or unchanged major/immediate value).
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on malformed headers or major-heap OOM.
///
/// # Safety
/// Caller must ensure `candidate` is a valid live [`RuntimeValue`] while all nurseries are paused at STW.
pub unsafe fn evacuate_value_in_nurseries<S: MinorPromotionSink>(
    nurseries: &[YoungNurseryBounds],
    cache: &mut crate::gc_slab::DomainMajorSlabCache,
    sink: &mut S,
    promotion_queue: &mut Vec<RuntimeValue>,
    stats: &mut MinorGcStats,
    candidate: RuntimeValue,
) -> OlangResult<RuntimeValue> {
    if !is_young_in_nurseries(nurseries, candidate) {
        return Ok(candidate);
    }
    // Shortcut `Forward_tag (250)` chains before copying so wrapper blocks are not needlessly promoted!
    // SAFETY: `candidate` lies inside a paused young nursery.
    let resolved = unsafe { candidate.shortcut_forward()? };
    if !is_young_in_nurseries(nurseries, resolved) {
        return Ok(resolved);
    }

    // SAFETY: `resolved` lies inside a paused young nursery; `wosize` and `tag` bits are immutable during minor GC.
    let hdr = unsafe { resolved.read_header()? };
    if hdr.wosize_words == 0 {
        return Ok(RuntimeValue::atom(hdr.tag));
    }

    // Handle `Infix_tag (249)` interior closure pointers by evacuating the enclosing `Closure_tag (247)` first!
    if hdr.tag == BlockTag::Infix {
        let offset_words = usize::try_from(hdr.wosize_words).unwrap_or(0);
        // SAFETY: Valid `Infix_tag` points inside its enclosing `Closure_tag` block in the minor heap.
        let parent_young = unsafe { resolved.resolve_enclosing_closure()? };
        // SAFETY: `parent_young` is a live `Closure_tag` block in the minor heap.
        let parent_major = unsafe {
            evacuate_value_in_nurseries(
                nurseries,
                cache,
                sink,
                promotion_queue,
                stats,
                parent_young,
            )?
        };
        let parent_major_ptr = parent_major.as_block_ptr()?;
        // SAFETY: Promoted `Closure_tag` has identical `wosize`, so `parent_major_ptr.add(offset_words)`
        // points to the exact corresponding `Infix_tag` interior closure inside `parent_major`.
        let infix_major_ptr = unsafe { parent_major_ptr.add(offset_words) };
        return RuntimeValue::from_block_ptr(infix_major_ptr);
    }

    // SAFETY: `resolved` is a live young non-`Infix` block with `wosize >= 1`.
    unsafe { atomic_claim_or_follow_young_block(cache, sink, promotion_queue, stats, resolved) }
}

/// Evacuates a domain worker's deduplicated `slot_ptrs` and drains its transitive Cheney `promotion_queue`
/// into `sink` (safe for parallel execution across active domains during coordinated STW minor GC).
///
/// # Arguments
/// * `nurseries` - Slice of all active domain [`YoungNurseryBounds`] intervals.
/// * `cache` - Worker domain's [`crate::gc_slab::DomainMajorSlabCache`].
/// * `sink` - Worker's [`MinorPromotionSink`].
/// * `slot_ptrs` - Deduplicated mutable `*mut u64` root and `DomainRefTable` slot pointers owned by this worker.
/// * `stats` - Worker domain's [`MinorGcStats`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on corrupted block headers or major-heap OOM.
///
/// # Safety
/// Caller must ensure all mutators are paused at STW, `slot_ptrs` are disjoint across workers (or updated
/// atomically), and every slot in `slot_ptrs` holds a valid [`RuntimeValue`].
pub unsafe fn evacuate_minor_roots_parallel_worker<S: MinorPromotionSink>(
    nurseries: &[YoungNurseryBounds],
    cache: &mut crate::gc_slab::DomainMajorSlabCache,
    sink: &mut S,
    slot_ptrs: &[*mut u64],
    stats: &mut MinorGcStats,
) -> OlangResult<()> {
    let mut promotion_queue: Vec<RuntimeValue> = Vec::new();

    for &slot_ptr in slot_ptrs {
        // SAFETY: Every collected root / `DomainRefTable` slot is 8-byte-aligned and dereferenceable at STW.
        let slot_atomic = unsafe { AtomicU64::from_ptr(slot_ptr) };
        let cur = RuntimeValue::from_raw(slot_atomic.load(Ordering::Acquire));
        // SAFETY: `cur` is a live runtime value.
        let updated = unsafe {
            evacuate_value_in_nurseries(nurseries, cache, sink, &mut promotion_queue, stats, cur)?
        };
        if updated != cur {
            slot_atomic.store(updated.raw(), Ordering::Release);
        }
    }

    // Cheney-style transitive evacuation of fields inside newly promoted scannable major blocks
    // exclusively claimed and allocated by THIS worker!
    while let Some(promoted_blk) = promotion_queue.pop() {
        // SAFETY: `promoted_blk` was just allocated by this worker in `sink` with `hdr.is_scannable() == true`.
        let hdr = unsafe { promoted_blk.read_header()? };
        let ptr = promoted_blk.as_block_ptr()?;
        let len = usize::try_from(hdr.wosize_words).unwrap_or(0);
        let mut idx = usize::from(hdr.tag == BlockTag::Closure);
        while idx < len {
            // SAFETY: `idx < len` inside `promoted_blk`.
            let field_ptr = unsafe { ptr.add(idx) };
            // SAFETY: `field_ptr` is exclusively owned by this worker until STW ends.
            let raw_word = unsafe { field_ptr.read() };
            let maybe_infix = DecodedHeader::from_raw(raw_word);
            if hdr.tag == BlockTag::Closure && maybe_infix.tag == BlockTag::Infix {
                idx = idx.saturating_add(2);
                continue;
            }
            let child = RuntimeValue::from_raw(raw_word);
            // SAFETY: `child` is a valid runtime value copied from the young block.
            let promoted_child = unsafe {
                evacuate_value_in_nurseries(
                    nurseries,
                    cache,
                    sink,
                    &mut promotion_queue,
                    stats,
                    child,
                )?
            };
            if promoted_child != child {
                // SAFETY: `field_ptr` belongs to `promoted_blk` exclusively scanned by this worker.
                unsafe { field_ptr.write(promoted_child.raw()) };
            }
            // SAFETY: `promoted_child` is now in the major heap or immediate.
            unsafe { sink.shade_if_marking(promoted_child)? };
            idx = idx.saturating_add(1);
        }
    }
    Ok(())
}

/// Bundled root sources passed to [`collect_minor`] for a domain's minor GC cycle.
pub struct MinorRootBundle<'a> {
    /// `@olang_frametable_*` PC lookup registry.
    pub frametables: &'a FrametableRegistry,
    /// Active fiber, parent handler fibers, and reachable suspended continuation fibers.
    pub fiber_stacks: &'a [FiberStackRoots],
    /// Global C FFI root registry.
    pub globals: &'a GlobalRootSet,
    /// Domain's `caml_modify` major-to-minor [`RememberedSet`].
    pub remembered_set: &'a mut RememberedSet,
    /// Additional explicit `*mut u64` root slots (e.g. `Domain.DLS` slots or VM registers).
    pub extra_root_slots: &'a [*mut u64],
}

/// Runs a complete generational minor GC on `domain_state`, promoting live young blocks into `sink`.
///
/// # Arguments
/// * `domain_state` - Owning [`CamlDomainState`].
/// * `sink` - [`MinorPromotionSink`] receiving promoted objects.
/// * `roots` - [`MinorRootBundle`] aggregating all root sources.
/// * `stats` - Updated [`MinorGcStats`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on corrupted frametables, FFI root blocks, or major OOM.
///
/// # Safety
/// Caller must ensure `domain_state` is at a safepoint and all root pointers in `roots` and
/// `domain_state.local_roots` reference valid live [`RuntimeValue`] slots.
pub unsafe fn collect_minor_with_sink<S: MinorPromotionSink>(
    domain_state: &mut CamlDomainState,
    sink: &mut S,
    roots: &mut MinorRootBundle<'_>,
    stats: &mut MinorGcStats,
) -> OlangResult<()> {
    let mut slot_ptrs: Vec<*mut u64> = Vec::new();

    for fiber in roots.fiber_stacks {
        // SAFETY: Caller guarantees fiber stack frames are pinned and valid.
        unsafe { fiber.collect_root_slots(roots.frametables, &mut slot_ptrs)? };
    }
    // SAFETY: Caller guarantees `domain_state.local_roots` forms a valid `CamlRootsBlock` chain.
    unsafe { collect_c_local_roots(domain_state.local_roots.as_mut_ptr(), &mut slot_ptrs)? };
    roots.globals.collect_minor_slots(&mut slot_ptrs);
    roots.remembered_set.collect_slots(&mut slot_ptrs);
    slot_ptrs.extend_from_slice(roots.extra_root_slots);
    // Include `domain_state.dls_root` directly as a root slot!
    slot_ptrs.push(core::ptr::from_mut::<u64>(&mut domain_state.dls_root));

    // Deduplicate root slot addresses in-place without allocating a heap `BTreeSet`.
    slot_ptrs.sort_unstable();
    slot_ptrs.dedup();

    let single_nursery = [YoungNurseryBounds::from_domain_state(domain_state)];
    // SAFETY: `domain_state` is at a safepoint and `slot_ptrs` are deduplicated valid root slots.
    unsafe {
        evacuate_minor_roots_parallel_worker(
            &single_nursery,
            &mut domain_state.major_slab_cache,
            sink,
            &slot_ptrs,
            stats,
        )?;
    }

    roots.globals.clear_dirty_generational();
    roots.remembered_set.clear();
    stats.minor_allocated_words = stats.effective_minor_words(domain_state);
    stats.accounted_arena_words = 0;
    domain_state.young_ptr = domain_state.young_end;
    stats.minor_collections = stats.minor_collections.saturating_add(1);
    Ok(())
}

/// Runs a complete generational minor GC on `domain_state`, promoting live young blocks into `major_heap`.
///
/// # Arguments
/// * `domain_state` - Owning [`CamlDomainState`].
/// * `major_heap` - Shared [`MajorHeap`] receiving promoted objects.
/// * `roots` - [`MinorRootBundle`] aggregating all root sources.
/// * `stats` - Updated [`MinorGcStats`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on corrupted frametables, FFI root blocks, or major OOM.
///
/// # Safety
/// Caller must ensure `domain_state` is at a safepoint and all root pointers in `roots` and
/// `domain_state.local_roots` reference valid live [`RuntimeValue`] slots.
pub unsafe fn collect_minor<M: OsMemoryPort>(
    domain_state: &mut CamlDomainState,
    major_heap: &mut MajorHeap<M>,
    roots: &mut MinorRootBundle<'_>,
    stats: &mut MinorGcStats,
) -> OlangResult<()> {
    // SAFETY: Caller upholds all `collect_minor_with_sink` invariants.
    unsafe { collect_minor_with_sink(domain_state, major_heap, roots, stats) }
}

/// Runs generational minor GC while walking `native_stack_ranges` via [`FrametableRegistry`]
/// (`gc.statepoint` `StackMaps`), evacuating into `sink`, and updating derived interior pointer slots.
///
/// # Arguments
/// * `domain_state` - Owning [`CamlDomainState`].
/// * `sink` - [`MinorPromotionSink`] receiving promoted objects.
/// * `roots` - [`MinorRootBundle`] aggregating frametables, globals, remembered set, and extra roots.
/// * `native_stack_ranges` - `(low_sp, stack_top)` native/fiber stack ranges walked via `roots.frametables`.
/// * `arch` - Target [`StackMapArch`].
/// * `stats` - Updated [`MinorGcStats`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on corrupted root metadata or major-heap OOM.
///
/// # Safety
/// Caller must ensure `domain_state` is at a safepoint and all stack ranges and root slots are valid.
pub unsafe fn collect_minor_with_stackmaps_and_sink<S: MinorPromotionSink>(
    domain_state: &mut CamlDomainState,
    sink: &mut S,
    roots: &mut MinorRootBundle<'_>,
    native_stack_ranges: &[(usize, usize)],
    arch: StackMapArch,
    stats: &mut MinorGcStats,
) -> OlangResult<()> {
    let mut stackmap_slots = Vec::new();
    let mut derived_fixups = Vec::new();
    // SAFETY: Caller guarantees `native_stack_ranges` belong to pinned mutator/fiber stacks.
    unsafe {
        roots.frametables.walk_native_stack_ranges(
            native_stack_ranges,
            arch,
            &mut stackmap_slots,
            &mut derived_fixups,
        );
    }
    let mut combined_extra = Vec::with_capacity(
        stackmap_slots
            .len()
            .saturating_add(roots.extra_root_slots.len()),
    );
    combined_extra.extend(stackmap_slots);
    for &slot in roots.extra_root_slots {
        let addr = slot.expose_provenance();
        if !derived_fixups
            .iter()
            .any(|f| f.derived_slot.expose_provenance() == addr)
        {
            combined_extra.push(slot);
        }
    }
    let mut inner_bundle = MinorRootBundle {
        frametables: roots.frametables,
        fiber_stacks: roots.fiber_stacks,
        globals: roots.globals,
        remembered_set: roots.remembered_set,
        extra_root_slots: &combined_extra,
    };
    // SAFETY: Delegating to `collect_minor_with_sink` with validated base-pointer root slots.
    unsafe { collect_minor_with_sink(domain_state, sink, &mut inner_bundle, stats)? };
    // SAFETY: Applying post-promotion deltas to derived interior pointer stack slots.
    unsafe { apply_post_promotion_fixups(&derived_fixups) };
    Ok(())
}

/// Runs generational minor GC while walking `native_stack_ranges` via [`FrametableRegistry`]
/// (`gc.statepoint` `StackMaps`) and updating derived interior pointer slots after Cheney promotion.
///
/// # Arguments
/// * `domain_state` - Owning [`CamlDomainState`].
/// * `major_heap` - Shared [`MajorHeap`] receiving promoted objects.
/// * `roots` - [`MinorRootBundle`] aggregating frametables, globals, remembered set, and extra roots.
/// * `native_stack_ranges` - `(low_sp, stack_top)` native/fiber stack ranges walked via `roots.frametables`.
/// * `arch` - Target [`StackMapArch`].
/// * `stats` - Updated [`MinorGcStats`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on corrupted root metadata or major-heap OOM.
///
/// # Safety
/// Caller must ensure `domain_state` is at a safepoint and all stack ranges and root slots are valid.
pub unsafe fn collect_minor_with_stackmaps<M: OsMemoryPort>(
    domain_state: &mut CamlDomainState,
    major_heap: &mut MajorHeap<M>,
    roots: &mut MinorRootBundle<'_>,
    native_stack_ranges: &[(usize, usize)],
    arch: StackMapArch,
    stats: &mut MinorGcStats,
) -> OlangResult<()> {
    // SAFETY: Caller upholds all `collect_minor_with_stackmaps_and_sink` invariants.
    unsafe {
        collect_minor_with_stackmaps_and_sink(
            domain_state,
            major_heap,
            roots,
            native_stack_ranges,
            arch,
            stats,
        )
    }
}
