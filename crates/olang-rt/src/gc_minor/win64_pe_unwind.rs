// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Windows `x86_64` and `ARM64` `.pdata` / `.xdata` virtual unwinders and frame-pointer bridging.

use super::{FrameSlotContext, FrametableRegistry};
use crate::frametable::{
    CompactCallSiteEntry, DerivedPointerFixup, FrameUnwindCursor, SavedCsrSlot, StackMapArch,
    UnwoundFrame,
};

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

    /// Packs the non-volatile `Win64` integer registers, `Rsp`, and `Rip` back into a [`crate::arch::MachineContext`].
    ///
    /// # Returns
    /// Populated `Win64` [`crate::arch::MachineContext`] (`words[0..10]` = `rbx, rbp, rdi, rsi, r12..r15, rsp, rip`).
    #[must_use]
    pub const fn to_win64_machine_context(&self) -> crate::arch::MachineContext {
        let [
            _,
            _,
            _,
            reg_bx,
            stack_ptr,
            frame_base,
            src_idx,
            dest_idx,
            _,
            _,
            _,
            _,
            r12_val,
            r13_val,
            r14_val,
            r15_val,
        ] = self.gpr;
        let mut mc = crate::arch::MachineContext::zeroed();
        let [w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, ..] = &mut mc.words;
        *w0 = reg_bx;
        *w1 = frame_base;
        *w2 = dest_idx;
        *w3 = src_idx;
        *w4 = r12_val;
        *w5 = r13_val;
        *w6 = r14_val;
        *w7 = r15_val;
        *w8 = stack_ptr;
        *w9 = self.rip;
        mc
    }
}

/// Register-context seed origin for Windows `.pdata` virtual stack unwinding.
#[derive(Clone, Copy)]
pub enum Win32UnwindSeedKind {
    /// Unwinding begins from a registered paused fiber or `BlockingSection` [`crate::arch::MachineContext`].
    PausedMachineContext,
    /// Unwinding begins from a live `ntdll!RtlCaptureContext` snapshot on the calling Win32 thread.
    LiveCaptureContext,
}

/// Checks whether `[low_sp .. stack_top)` is eligible for Windows host `.pdata` virtual unwinding.
///
/// Permits unwinding whenever `low_sp < stack_top` and either `seed_kind` is
/// [`Win32UnwindSeedKind::PausedMachineContext`] or `[low_sp .. stack_top]` lies wholly inside the calling
/// Win32 thread's `NT_TIB` `[StackLimit .. StackBase]` bounds (preventing cross-stack `RtlVirtualUnwind`
/// faults across adjacent `VirtualAlloc` fiber segments or `BlockingSection` peer thread stacks).
///
/// # Arguments
/// * `seed_kind` - [`Win32UnwindSeedKind`] indicating paused-context vs live `RtlCaptureContext` seeding.
/// * `range` - Candidate `(low_sp, stack_top)` stack interval.
/// * `teb_base_and_limit` - Optional `(StackBase, StackLimit)` pair read from the calling thread's `NT_TIB`.
///
/// # Returns
/// `true` if host `.pdata` unwinding may proceed safely on `range`.
#[must_use]
pub const fn win32_range_allows_host_unwind(
    seed_kind: Win32UnwindSeedKind,
    range: (usize, usize),
    teb_base_and_limit: Option<(usize, usize)>,
) -> bool {
    let (low_sp, stack_top) = range;
    if low_sp >= stack_top {
        return false;
    }
    match seed_kind {
        Win32UnwindSeedKind::PausedMachineContext => true,
        Win32UnwindSeedKind::LiveCaptureContext => match teb_base_and_limit {
            Some((teb_top, teb_limit)) => low_sp >= teb_limit && stack_top <= teb_top,
            None => true,
        },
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
        // SAFETY: Forwarding caller-guaranteed `[low_sp .. stack_top)` stack precondition without TEB gating.
        unsafe { Self::try_from_range_with_teb_and_backend(low_sp, stack_top, None, backend) }
    }

    /// Anchors an exact `.pdata`-backed `Win64` unwind cursor while optionally gating live
    /// `RtlCaptureContext` unwinding against the calling Win32 thread's `NT_TIB` `(StackBase, StackLimit)`.
    ///
    /// # Arguments
    /// * `low_sp` - Lower stack address bound.
    /// * `stack_top` - Upper stack address bound.
    /// * `teb_bounds` - Optional `(StackBase, StackLimit)` pair of the calling Win32 thread.
    /// * `backend` - [`Win64UnwindBackend`] capture, `.pdata` lookup, and unwind provider.
    ///
    /// # Returns
    /// `Some(Win64VirtualUnwindCursor)` positioned at the first frame inside `(low_sp .. stack_top]`, else `None`.
    ///
    /// # Safety
    /// Caller must ensure `[low_sp .. stack_top)` is a readable pinned stack range.
    #[must_use]
    pub unsafe fn try_from_range_with_teb_and_backend(
        low_sp: usize,
        stack_top: usize,
        teb_bounds: Option<(usize, usize)>,
        backend: Win64UnwindBackend,
    ) -> Option<Self> {
        let paused_opt = crate::arch::lookup_paused_context_entry_by_sp(low_sp);
        let seed_kind = if paused_opt.is_some() {
            Win32UnwindSeedKind::PausedMachineContext
        } else {
            Win32UnwindSeedKind::LiveCaptureContext
        };
        if !win32_range_allows_host_unwind(seed_kind, (low_sp, stack_top), teb_bounds) {
            return None;
        }
        let (mut ctx, read_low, mc_addr_opt) = if let Some((mc, mc_addr)) = paused_opt {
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
                || stack_top.saturating_sub(cap_sp) > 128 * 1024 * 1024
                || low_sp.saturating_sub(cap_sp) > 64 * 1024
            {
                return None;
            }
            (captured, cap_sp, None)
        };

        let mut nv_ptrs =
            Win64NonvolatileContextPointers::seed_from_paused_win64_mc_addr(mc_addr_opt);
        let mut allow_leaf_ret = true;
        loop {
            let [_, _, _, _, cur_rsp_u64, ..] = ctx.gpr;
            let cur_pc = ctx.rip;
            let cur_sp = usize::try_from(cur_rsp_u64).unwrap_or(0);
            if cur_pc == 0 || cur_sp < read_low || cur_sp.saturating_add(8) > stack_top {
                return None;
            }
            let mut image_base: u64 = 0;
            // SAFETY: `lookup_fn` performs a read-only `.pdata` table query for `cur_pc`.
            let fn_entry = unsafe { (backend.lookup_fn)(cur_pc, &raw mut image_base) };
            if fn_entry.is_null() {
                // Microsoft Win64 ABI leaf-frame rule: a Frame-0 leaf function without `.pdata`
                // (`raw_switch_stacks`) holds its caller's 8-byte return RIP directly at `[RSP]`.
                // SAFETY: `[read_low .. stack_top)` is a caller-validated readable stack range.
                let leaf_ret = allow_leaf_ret
                    .then(|| unsafe { super::read_aligned_stack_u64(cur_sp, read_low, stack_top) })
                    .flatten()
                    .unwrap_or(0);
                if leaf_ret == 0 {
                    return None;
                }
                allow_leaf_ret = false;
                ctx.rip = leaf_ret;
                let [_, _, _, _, rsp_mut, ..] = &mut ctx.gpr;
                *rsp_mut = cur_rsp_u64.saturating_add(8);
            } else {
                allow_leaf_ret = false;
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
        if control_pc == 0
            || prev_sp < self.stack_bounds.0
            || prev_sp.saturating_add(8) > self.stack_bounds.1
        {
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

/// Unwinds past `caml_release_runtime_system` on `Win64` using `.pdata` (`backend`) to snapshot
/// the frozen caller's exact [`crate::arch::MachineContext`] without assuming `SysV` `[rbp, rbp + 8]` links.
///
/// # Arguments
/// * `fallback_sp` - Stack pointer inside `caml_release_runtime_system` / `try_systhread_release_domain`.
/// * `stack_bounds` - Active `(stack_base, stack_top)` interval of the calling thread or fiber.
/// * `teb_bounds` - Optional `(StackBase, StackLimit)` pair of the calling Win32 thread.
/// * `backend` - [`Win64UnwindBackend`] `.pdata` capture, lookup, and virtual-unwind provider.
///
/// # Returns
/// Pair `(effective_low_sp, optional_paused_mc)` positioned at the frozen caller above `fallback_sp`.
///
/// # Safety
/// Caller must ensure `[fallback_sp .. stack_bounds.1)` is a readable live stack when `stack_bounds.0 < stack_bounds.1`.
#[must_use]
pub unsafe fn unwind_win64_blocking_caller_with_backend(
    fallback_sp: usize,
    stack_bounds: (usize, usize),
    teb_bounds: Option<(usize, usize)>,
    backend: Win64UnwindBackend,
) -> (usize, Option<crate::arch::MachineContext>) {
    if stack_bounds.0 >= stack_bounds.1 {
        return (fallback_sp, None);
    }
    // SAFETY: Caller guarantees `[fallback_sp .. stack_bounds.1)` belongs to the live calling stack.
    let Some(cur) = (unsafe {
        Win64VirtualUnwindCursor::try_from_range_with_teb_and_backend(
            fallback_sp,
            stack_bounds.1,
            teb_bounds,
            backend,
        )
    }) else {
        return (fallback_sp, None);
    };
    let (_, caller_sp) = cur.current_pc_and_sp();
    let mut frozen_mc = cur.ctx.to_win64_machine_context();
    let [_, _, _, _, _, _, _, _, _, rip_slot, ..] = &mut frozen_mc.words;
    *rip_slot = rip_slot.saturating_sub(1);
    (caller_sp, Some(frozen_mc))
}

/// Host `x86_64-pc-windows-msvc` wrapper invoking [`unwind_win64_blocking_caller_with_backend`]
/// with `ntdll` `.pdata` tables and the calling thread's live `NT_TIB` stack bounds.
///
/// # Arguments
/// * `fallback_sp` - Stack pointer inside `caml_release_runtime_system` / `try_systhread_release_domain`.
/// * `stack_bounds` - Active `(stack_base, stack_top)` interval of the calling thread or fiber.
///
/// # Returns
/// Pair `(effective_low_sp, optional_paused_mc)`.
#[cfg(all(windows, target_arch = "x86_64"))]
#[must_use]
pub(crate) fn unwind_host_win64_blocking_caller(
    fallback_sp: usize,
    stack_bounds: (usize, usize),
) -> (usize, Option<crate::arch::MachineContext>) {
    let (sb, sl, _) = crate::arch::read_current_win32_teb_stack_bounds();
    let teb = (
        usize::try_from(sb).unwrap_or(usize::MAX),
        usize::try_from(sl).unwrap_or(0),
    );
    // SAFETY: Executed directly on the calling Win64 thread's live stack gated by `NT_TIB` `teb`.
    unsafe {
        unwind_win64_blocking_caller_with_backend(
            fallback_sp,
            stack_bounds,
            Some(teb),
            win64_ntdll::host_backend(),
        )
    }
}

/// Thin `ntdll` FFI adapter supplying [`Win64UnwindBackend`] on `x86_64-pc-windows-msvc`.
#[cfg(all(windows, target_arch = "x86_64"))]
pub(super) mod win64_ntdll {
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
    ///
    /// # Safety
    /// `image_base` must be either `NULL` or a valid writable pointer to a `u64` slot.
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
    ///
    /// # Safety
    /// `fn_entry`, `ctx`, and `nv_ptrs` must point to valid Win64 unwind structures for a live stack frame.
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
    pub(in crate::gc_minor) fn host_backend() -> Win64UnwindBackend {
        Win64UnwindBackend {
            capture_fn: RtlCaptureContext,
            lookup_fn: host_lookup_fn,
            virtual_unwind_fn: host_virtual_unwind,
        }
    }
}

/// `PE32+` `.pdata` function table entry on Windows `ARM64` (`8` bytes: `[BeginAddress, UnwindData]`).
#[repr(C)]
pub struct PeRuntimeFunctionArm64 {
    /// Function start RVA.
    pub begin_address: u32,
    /// Packed or `.xdata` unwind word.
    pub unwind_data: u32,
}

/// `KNONVOLATILE_CONTEXT_POINTERS` on Windows `ARM64` tracking stack spill addresses of `X19..X30` and `D8..D15`.
#[repr(C)]
pub struct WinArm64NonvolatileContextPointers {
    /// Saved `X19..X28, Fp (X29), Lr (X30)` 64-bit spill pointers.
    pub integer_context: [*mut u64; 12],
    /// Saved `D8..D15` 64-bit spill pointers.
    pub floating_context: [*mut u64; 8],
}

impl WinArm64NonvolatileContextPointers {
    /// Seeds `integer_context[0..11]` (`X19..X29`) from a paused Windows `ARM64` fiber's live
    /// [`crate::arch::MachineContext`] base address (`mc_mut_addr`) so unspilled CSR roots in
    /// `MachineContext.words` are relocated in place across minor GC and `Gc.compact`.
    ///
    /// # Arguments
    /// * `mc_mut_addr` - Optional live mutable `MachineContext` base address.
    ///
    /// # Returns
    /// Initialized [`WinArm64NonvolatileContextPointers`].
    #[must_use]
    pub fn seed_from_paused_arm64_mc_addr(mc_mut_addr: Option<usize>) -> Self {
        let mut integer_context = [core::ptr::null_mut(); 12];
        if let Some(base) = mc_mut_addr.filter(|&addr| addr != 0) {
            for (idx, dst) in integer_context.iter_mut().take(11).enumerate() {
                *dst = core::ptr::with_exposed_provenance_mut::<u64>(
                    base.saturating_add(idx.saturating_mul(8)),
                );
            }
        }
        Self {
            integer_context,
            floating_context: [core::ptr::null_mut(); 8],
        }
    }
}

/// Windows `ARM64` `ARM64_NT_CONTEXT` register snapshot (`912` bytes, 16-byte aligned) mutated by `RtlVirtualUnwind`.
#[repr(C, align(16))]
pub struct WinArm64UnwindContext {
    /// `ContextFlags` and `Cpsr`.
    pub flags_and_cpsr: [u32; 2],
    /// General-purpose registers `X0..X28`.
    pub x: [u64; 29],
    /// Frame pointer `Fp` (`X29`).
    pub fp: u64,
    /// Link register `Lr` (`X30`).
    pub lr: u64,
    /// Stack pointer `Sp`.
    pub sp: u64,
    /// Program counter `Pc`.
    pub pc: u64,
    /// NEON `V0..V31`, `Fpcr`/`Fpsr`, and debug register tail (`640` bytes).
    pub tail: [u64; 80],
}

impl WinArm64UnwindContext {
    /// Creates an all-zero [`WinArm64UnwindContext`].
    ///
    /// # Returns
    /// Zero-initialized [`WinArm64UnwindContext`].
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            flags_and_cpsr: [0; 2],
            x: [0; 29],
            fp: 0,
            lr: 0,
            sp: 0,
            pc: 0,
            tail: [0; 80],
        }
    }

    /// Seeds a [`WinArm64UnwindContext`] from a paused Windows `ARM64` fiber [`crate::arch::MachineContext`].
    ///
    /// # Arguments
    /// * `mc` - Paused `ARM64` [`crate::arch::MachineContext`] (`words[0..12]` = `x19..x30`, `words[20..22]` = `sp, pc`).
    ///
    /// # Returns
    /// Populated [`WinArm64UnwindContext`].
    #[must_use]
    pub const fn from_arm64_machine_context(mc: &crate::arch::MachineContext) -> Self {
        let [
            x19,
            x20,
            x21,
            x22,
            x23,
            x24,
            x25,
            x26,
            x27,
            x28,
            fp_reg,
            lr_reg,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            sp_reg,
            pc_reg,
            ..,
        ] = mc.words;
        Self {
            flags_and_cpsr: [0; 2],
            x: [
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, x19, x20, x21, x22, x23,
                x24, x25, x26, x27, x28,
            ],
            fp: fp_reg,
            lr: lr_reg,
            sp: sp_reg,
            pc: pc_reg,
            tail: [0; 80],
        }
    }
}

/// Pluggable register-capture, `.pdata` lookup, and single-frame virtual-unwind function table for [`WinArm64VirtualUnwindCursor`].
pub struct WinArm64UnwindBackend {
    /// Captures the calling thread's live Windows `ARM64` register context (`ntdll!RtlCaptureContext`).
    pub capture_fn: unsafe extern "system" fn(ctx: *mut WinArm64UnwindContext),
    /// Resolves `control_pc` to its `.pdata` [`PeRuntimeFunctionArm64`] entry (or `NULL` for leaf/unregistered PCs).
    pub lookup_fn:
        unsafe fn(control_pc: u64, image_base: *mut u64) -> *const PeRuntimeFunctionArm64,
    /// Virtually unwinds one Windows `ARM64` activation frame, updating `ctx` and `nv_ptrs`.
    pub virtual_unwind_fn: unsafe fn(
        image_base: u64,
        control_pc: u64,
        fn_entry: *const PeRuntimeFunctionArm64,
        ctx: *mut WinArm64UnwindContext,
        nv_ptrs: *mut WinArm64NonvolatileContextPointers,
    ),
}

/// Portable Windows `ARM64` `.pdata` / `.xdata` virtual stack-unwinding cursor implementing [`FrameUnwindCursor`].
pub struct WinArm64VirtualUnwindCursor {
    /// Active register snapshot advanced across virtual-unwind steps.
    ctx: WinArm64UnwindContext,
    /// Cumulative saved CSR spill addresses from inner frames.
    nv_ptrs: WinArm64NonvolatileContextPointers,
    /// Pinned `(low_sp, stack_top)` bounds of the scanned thread or fiber stack.
    stack_bounds: (usize, usize),
    /// `.pdata` lookup and virtual-unwind dispatch table (`ntdll` on Windows ARM64, deterministic double in tests).
    backend: WinArm64UnwindBackend,
    /// Whether the initial frame anchored at the first `.pdata` return PC has been emitted.
    emitted_initial: bool,
    /// Whether unwinding has reached a leaf/unregistered PC or exited `stack_bounds`.
    finished: bool,
}

impl WinArm64VirtualUnwindCursor {
    /// Anchors an exact `.pdata`-backed Windows `ARM64` unwind cursor from either a paused fiber
    /// [`crate::arch::MachineContext`] at `low_sp` or `backend.capture_fn` on the live mutator stack.
    ///
    /// Handles Microsoft Windows `ARM64` ABI Frame-0 leaf functions without `.pdata` entries
    /// (such as naked `raw_switch_stacks`, where `SP` and CSRs are untouched and `LR` holds the
    /// caller return address) and resolves caller return addresses via `cur_pc - 4` (`bl`/`blr` site).
    ///
    /// # Arguments
    /// * `low_sp` - Lower stack address bound.
    /// * `stack_top` - Upper stack address bound.
    /// * `backend` - [`WinArm64UnwindBackend`] capture, `.pdata` lookup, and unwind provider.
    ///
    /// # Returns
    /// `Some(WinArm64VirtualUnwindCursor)` positioned at the first frame with `low_sp < sp <= stack_top`,
    /// or `None` for synthetic unit-test stack arrays or out-of-range stacks.
    ///
    /// # Safety
    /// Caller must ensure `[low_sp .. stack_top)` is a readable pinned stack range.
    #[must_use]
    pub unsafe fn try_from_range_with_backend(
        low_sp: usize,
        stack_top: usize,
        backend: WinArm64UnwindBackend,
    ) -> Option<Self> {
        // SAFETY: Forwarding caller-guaranteed `[low_sp .. stack_top)` stack precondition without TEB gating.
        unsafe { Self::try_from_range_with_teb_and_backend(low_sp, stack_top, None, backend) }
    }

    /// Anchors an exact `.pdata`-backed Windows `ARM64` unwind cursor while optionally gating live
    /// `RtlCaptureContext` unwinding against the calling Win32 thread's `NT_TIB` `(StackBase, StackLimit)`.
    ///
    /// # Arguments
    /// * `low_sp` - Lower stack address bound.
    /// * `stack_top` - Upper stack address bound.
    /// * `teb_bounds` - Optional `(StackBase, StackLimit)` pair of the calling Win32 thread.
    /// * `backend` - [`WinArm64UnwindBackend`] capture, `.pdata` lookup, and unwind provider.
    ///
    /// # Returns
    /// `Some(WinArm64VirtualUnwindCursor)` positioned at the first frame inside `(low_sp .. stack_top]`, else `None`.
    ///
    /// # Safety
    /// Caller must ensure `[low_sp .. stack_top)` is a readable pinned stack range.
    #[must_use]
    pub unsafe fn try_from_range_with_teb_and_backend(
        low_sp: usize,
        stack_top: usize,
        teb_bounds: Option<(usize, usize)>,
        backend: WinArm64UnwindBackend,
    ) -> Option<Self> {
        let paused_opt = crate::arch::lookup_paused_context_entry_by_sp(low_sp);
        let seed_kind = if paused_opt.is_some() {
            Win32UnwindSeedKind::PausedMachineContext
        } else {
            Win32UnwindSeedKind::LiveCaptureContext
        };
        if !win32_range_allows_host_unwind(seed_kind, (low_sp, stack_top), teb_bounds) {
            return None;
        }
        let (mut ctx, read_low, mc_addr_opt) = if let Some((mc, mc_addr)) = paused_opt {
            (
                WinArm64UnwindContext::from_arm64_machine_context(&mc),
                low_sp,
                mc_addr,
            )
        } else {
            let mut captured = WinArm64UnwindContext::zeroed();
            // SAFETY: `capture_fn` snapshots the calling thread's live ARM64 register context.
            unsafe { (backend.capture_fn)(&raw mut captured) };
            let cap_sp = usize::try_from(captured.sp).unwrap_or(0);
            if cap_sp > low_sp
                || stack_top.saturating_sub(cap_sp) > 128 * 1024 * 1024
                || low_sp.saturating_sub(cap_sp) > 64 * 1024
            {
                return None;
            }
            (captured, cap_sp, None)
        };

        let mut nv_ptrs =
            WinArm64NonvolatileContextPointers::seed_from_paused_arm64_mc_addr(mc_addr_opt);
        let mut is_frame0 = true;
        loop {
            let cur_pc = ctx.pc;
            let cur_sp = usize::try_from(ctx.sp).unwrap_or(0);
            if cur_pc == 0 || cur_sp < read_low || cur_sp >= stack_top {
                return None;
            }
            let lookup_pc = if is_frame0 {
                cur_pc
            } else {
                cur_pc.saturating_sub(4)
            };
            let mut image_base: u64 = 0;
            // SAFETY: `lookup_fn` performs a read-only `.pdata` table query for `lookup_pc`.
            let fn_entry = unsafe { (backend.lookup_fn)(lookup_pc, &raw mut image_base) };
            if fn_entry.is_null() {
                let leaf_lr = crate::eh_frame::strip_aarch64_pac(ctx.lr);
                if !is_frame0 || leaf_lr == 0 || leaf_lr == cur_pc {
                    return None;
                }
                is_frame0 = false;
                ctx.pc = leaf_lr;
                continue;
            }
            is_frame0 = false;
            // SAFETY: Virtually unwinding one ARM64 activation frame inside `[read_low .. stack_top]`.
            unsafe {
                (backend.virtual_unwind_fn)(
                    image_base,
                    lookup_pc,
                    fn_entry,
                    &raw mut ctx,
                    &raw mut nv_ptrs,
                );
            }
            ctx.pc = crate::eh_frame::strip_aarch64_pac(ctx.pc);
            let next_sp = usize::try_from(ctx.sp).unwrap_or(0);
            if ctx.pc == 0
                || next_sp < cur_sp
                || (next_sp == cur_sp && ctx.pc == cur_pc)
                || next_sp > stack_top
            {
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

    /// Constructs a seeded [`WinArm64VirtualUnwindCursor`] starting at `(pc, sp)`.
    ///
    /// # Arguments
    /// * `pc` - Initial return PC (`ControlPc`).
    /// * `sp` - Initial stack pointer (`Sp`) at `pc`.
    /// * `stack_bounds` - Enclosing `(low_sp, stack_top)` bounds.
    /// * `backend` - [`WinArm64UnwindBackend`] `.pdata` lookup and unwind provider.
    ///
    /// # Returns
    /// Seeded [`WinArm64VirtualUnwindCursor`].
    #[must_use]
    pub const fn seeded_with_backend(
        pc: u64,
        sp: u64,
        stack_bounds: (usize, usize),
        backend: WinArm64UnwindBackend,
    ) -> Self {
        let mut ctx = WinArm64UnwindContext::zeroed();
        ctx.sp = sp;
        ctx.pc = pc;
        Self {
            ctx,
            nv_ptrs: WinArm64NonvolatileContextPointers {
                integer_context: [core::ptr::null_mut(); 12],
                floating_context: [core::ptr::null_mut(); 8],
            },
            stack_bounds,
            backend,
            emitted_initial: false,
            finished: false,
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
        if control_pc == 0 || prev_sp < self.stack_bounds.0 || prev_sp >= self.stack_bounds.1 {
            self.finished = true;
            return None;
        }
        let lookup_pc = control_pc.saturating_sub(4);
        let mut image_base: u64 = 0;
        // SAFETY: Querying `.pdata` entry for caller call-site `lookup_pc` (`return_pc - 4`).
        let fn_entry = unsafe { (self.backend.lookup_fn)(lookup_pc, &raw mut image_base) };
        if fn_entry.is_null() {
            self.finished = true;
            return None;
        }
        // SAFETY: Virtually unwinding one frame inside pinned `self.stack_bounds`.
        unsafe {
            (self.backend.virtual_unwind_fn)(
                image_base,
                lookup_pc,
                fn_entry,
                &raw mut self.ctx,
                &raw mut self.nv_ptrs,
            );
        }
        self.ctx.pc = crate::eh_frame::strip_aarch64_pac(self.ctx.pc);
        let next_pc = self.ctx.pc;
        let next_sp = usize::try_from(self.ctx.sp).unwrap_or(0);
        if next_pc == 0
            || next_sp < prev_sp
            || (next_sp == prev_sp && next_pc == control_pc)
            || next_sp > self.stack_bounds.1
        {
            self.finished = true;
            return None;
        }
        Some(self.snapshot_current())
    }
}

/// Thin `ntdll` FFI adapter supplying [`WinArm64UnwindBackend`] on `aarch64-pc-windows-msvc`.
#[cfg(all(windows, target_arch = "aarch64"))]
pub(super) mod win_arm64_ntdll {
    use core::ffi::c_void;

    use super::{
        PeRuntimeFunctionArm64, WinArm64NonvolatileContextPointers, WinArm64UnwindBackend,
        WinArm64UnwindContext,
    };

    unsafe extern "system" {
        /// Captures the executing thread's architectural register context on Windows `ARM64`.
        fn RtlCaptureContext(context_record: *mut WinArm64UnwindContext);

        /// Looks up the `.pdata` [`PeRuntimeFunctionArm64`] covering `control_pc`.
        fn RtlLookupFunctionEntry(
            control_pc: u64,
            image_base: *mut u64,
            history_table: *mut c_void,
        ) -> *const PeRuntimeFunctionArm64;

        /// Virtually unwinds one `.pdata`/`.xdata` activation frame, updating `context_record` and `context_pointers`.
        fn RtlVirtualUnwind(
            handler_type: u32,
            image_base: u64,
            control_pc: u64,
            function_entry: *const PeRuntimeFunctionArm64,
            context_record: *mut WinArm64UnwindContext,
            handler_data: *mut *mut c_void,
            establisher_frame: *mut u64,
            context_pointers: *mut WinArm64NonvolatileContextPointers,
        ) -> *mut c_void;
    }

    /// Queries `ntdll!RtlLookupFunctionEntry` without a history table.
    ///
    /// # Arguments
    /// * `control_pc` - Candidate code address.
    /// * `image_base` - Output slot receiving the module image base.
    ///
    /// # Returns
    /// Pointer to [`PeRuntimeFunctionArm64`], or `NULL` if leaf/unregistered.
    ///
    /// # Safety
    /// `image_base` must be either `NULL` or a valid writable pointer to a `u64` slot.
    unsafe fn host_lookup_fn(
        control_pc: u64,
        image_base: *mut u64,
    ) -> *const PeRuntimeFunctionArm64 {
        // SAFETY: Read-only `.pdata` table query in `ntdll`.
        unsafe { RtlLookupFunctionEntry(control_pc, image_base, core::ptr::null_mut()) }
    }

    /// Invokes `ntdll!RtlVirtualUnwind` with `UNW_FLAG_NHANDLER` (`0`).
    ///
    /// # Arguments
    /// * `image_base` - Module image base returned by [`host_lookup_fn`].
    /// * `control_pc` - Active instruction address.
    /// * `fn_entry` - Non-null [`PeRuntimeFunctionArm64`] descriptor.
    /// * `ctx` - Mutable [`WinArm64UnwindContext`] updated to the caller frame.
    /// * `nv_ptrs` - Mutable [`WinArm64NonvolatileContextPointers`] updated with CSR spill addresses.
    ///
    /// # Safety
    /// `fn_entry`, `ctx`, and `nv_ptrs` must point to valid Windows `ARM64` unwind structures for a live stack frame.
    unsafe fn host_virtual_unwind(
        image_base: u64,
        control_pc: u64,
        fn_entry: *const PeRuntimeFunctionArm64,
        ctx: *mut WinArm64UnwindContext,
        nv_ptrs: *mut WinArm64NonvolatileContextPointers,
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

    /// Returns the production `ntdll` [`WinArm64UnwindBackend`] binding `RtlCaptureContext` directly
    /// without an intermediate wrapper frame.
    ///
    /// # Returns
    /// Host `ntdll` [`WinArm64UnwindBackend`].
    pub(in crate::gc_minor) fn host_backend() -> WinArm64UnwindBackend {
        WinArm64UnwindBackend {
            capture_fn: RtlCaptureContext,
            lookup_fn: host_lookup_fn,
            virtual_unwind_fn: host_virtual_unwind,
        }
    }
}

impl FrametableRegistry {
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
    pub(super) unsafe fn walk_single_range_word_scan(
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
}
