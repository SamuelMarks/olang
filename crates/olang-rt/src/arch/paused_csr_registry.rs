// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Paused-fiber `MachineContext` CSR relocation registry (`PAUSED_CONTEXTS_BY_SP`) and native `HostFiberArchPort`.

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

#[cfg(not(target_family = "wasm"))]
use olang_error::{OlangError, OlangResult};

use crate::frametable::StackMapArch;
#[cfg(not(target_family = "wasm"))]
use crate::ports::{FiberArchPort, FiberEntryFn, StackContextId};

use super::MachineContext;
#[cfg(all(not(target_family = "wasm"), not(all(windows, target_arch = "x86_64"))))]
use super::capture_safepoint_paused_context_in_place;
#[cfg(windows)]
use super::read_current_win32_teb_stack_bounds;
#[cfg(not(target_family = "wasm"))]
use super::{
    MACHINE_CONTEXT_WORDS, init_host_machine_context, raw_jump_to_context, raw_switch_stacks,
};

/// Snapshot of a paused fiber [`MachineContext`] paired with its optional live mutable heap address.
type PausedContextEntry = (MachineContext, Option<usize>);

/// Keyed map from paused fiber `saved_sp` addresses to [`PausedContextEntry`] descriptors.
type PausedContextMap = BTreeMap<usize, PausedContextEntry>;

/// Global index mapping paused fiber `saved_sp` addresses to [`PausedContextEntry`] records.
///
/// Enables GC unwinders to virtually unwind paused fiber stacks and relocate heap pointers residing
/// directly inside suspended fiber [`MachineContext::words`] callee-saved GPR slots.
static PAUSED_CONTEXTS_BY_SP: OnceLock<Mutex<PausedContextMap>> = OnceLock::new();

/// Extracts the architecture stack pointer (`sp` / `rsp` / `%r15` / `r1`) saved inside `mc`.
///
/// # Arguments
/// * `mc` - Saved [`MachineContext`].
///
/// # Returns
/// Saved stack pointer (`0` if uninitialized).
#[cfg(not(target_family = "wasm"))]
#[must_use]
pub fn extract_machine_context_sp(mc: &MachineContext) -> usize {
    mc.extract_sp_for_arch(StackMapArch::current_host())
}

/// Extracts the architecture frame pointer (`x29` / `rbp` / `s0` / `%r11` / `r31`) saved inside `mc`.
///
/// # Arguments
/// * `mc` - Saved [`MachineContext`].
///
/// # Returns
/// Saved frame pointer (`0` if uninitialized).
#[cfg(not(target_family = "wasm"))]
#[must_use]
pub fn extract_machine_context_fp(mc: &MachineContext) -> usize {
    mc.extract_fp_for_arch(StackMapArch::current_host())
}

/// Returns the global paused [`MachineContext`] index keyed by stack pointer (`low_sp`).
///
/// # Returns
/// Static mutex-guarded `BTreeMap<usize, (MachineContext, Option<usize>)>`.
fn paused_contexts_table() -> &'static Mutex<BTreeMap<usize, (MachineContext, Option<usize>)>> {
    PAUSED_CONTEXTS_BY_SP.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Records `mc` under non-zero `sp` in the global paused-context index without a pinned mutable slot address.
///
/// # Arguments
/// * `sp` - Paused stack pointer (`low_sp`).
/// * `mc` - Saved [`MachineContext`] at `sp`.
pub fn record_paused_context_for_sp(sp: usize, mc: MachineContext) {
    if sp != 0 {
        let mut map = paused_contexts_table()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev_ptr = map
            .get(&sp)
            .and_then(|(old_mc, ptr)| (*old_mc == mc).then_some(*ptr))
            .flatten();
        let _ = map.insert(sp, (mc, prev_ptr));
    }
}

/// Records `mc` together with its live heap-pinned `mc_mut_ptr` under non-zero `sp` so GC unwinders
/// can relocate heap pointers residing inside `(*mc_mut_ptr).words` in place during minor GC and `Gc.compact`.
///
/// # Arguments
/// * `sp` - Paused stack pointer (`low_sp`).
/// * `mc` - Saved [`MachineContext`] snapshot at `sp`.
/// * `mc_mut_ptr` - Nullable live mutable pointer to the pinned [`MachineContext`] owning `mc`.
pub fn record_paused_context_with_ptr_for_sp(
    sp: usize,
    mc: MachineContext,
    mc_mut_ptr: *mut MachineContext,
) {
    if sp != 0 {
        let addr_opt = (!mc_mut_ptr.is_null()).then(|| mc_mut_ptr.expose_provenance());
        let mut map = paused_contexts_table()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(addr) = addr_opt {
            map.retain(|_, &mut (_, ptr_opt)| ptr_opt != Some(addr));
        }
        let _ = map.insert(sp, (mc, addr_opt));
    }
}

/// Records `mc` under `sp` when `mc_opt` is `Some(mc)`, returning `sp` when recorded or `0` when `None`.
///
/// # Arguments
/// * `sp` - Paused stack pointer (`low_sp`).
/// * `mc_opt` - Optional [`MachineContext`] captured above a blocking C call.
///
/// # Returns
/// `sp` when `mc_opt` was `Some`, or `0` when `None`.
#[must_use]
pub fn record_optional_paused_context_for_sp(sp: usize, mc_opt: Option<MachineContext>) -> usize {
    mc_opt.map_or(0, |mc| {
        record_paused_context_for_sp(sp, mc);
        sp
    })
}

/// Removes any cached [`MachineContext`] associated with `sp` when a fiber context is destroyed.
///
/// # Arguments
/// * `sp` - Paused stack pointer (`low_sp`) to evict.
pub fn remove_paused_context_for_sp(sp: usize) {
    if sp != 0 {
        let mut map = paused_contexts_table()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ = map.remove(&sp);
    }
}

/// Evicts all paused-context entries whose stack-pointer keys fall within `[low_addr ..= high_addr]`.
///
/// # Arguments
/// * `low_addr` - Inclusive lower address of a recycled or unmapped stack segment.
/// * `high_addr` - Inclusive upper address of a recycled or unmapped stack segment.
pub fn remove_paused_contexts_in_range(low_addr: usize, high_addr: usize) {
    let mut map = paused_contexts_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    map.retain(|&sp, _| sp < low_addr || sp > high_addr);
}

/// Evicts any paused-context table entries matching either `sp` or heap-pinned `mc_addr`.
///
/// # Arguments
/// * `sp` - Saved stack pointer (`0` when uninitialized).
/// * `mc_addr` - Heap address of the pinned [`MachineContext`] being resumed, exported, or destroyed.
pub fn evict_paused_context_sp_and_addr(sp: usize, mc_addr: usize) {
    let mut map = paused_contexts_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _ = map.remove(&sp);
    map.retain(|_, &mut (_, ptr_opt)| ptr_opt != Some(mc_addr));
}

/// Evicts any paused-context table entries matching `mc`'s saved stack pointer or heap address.
///
/// # Arguments
/// * `mc` - Heap-pinned [`MachineContext`] being resumed, imported, exported, or destroyed.
#[cfg(not(target_family = "wasm"))]
pub fn evict_paused_context_for_pinned_mc(mc: &MachineContext) {
    evict_paused_context_sp_and_addr(
        extract_machine_context_sp(mc),
        core::ptr::from_ref::<MachineContext>(mc).addr(),
    );
}

/// Captures a paused `(outer_sp, Some(MachineContext))` at the frozen caller above a blocking C call.
///
/// Steps above `caml_release_runtime_system` to avoid stack-frame mutation races while the blocking C
/// call executes below `outer_sp`.
///
/// # Arguments
/// * `fallback_sp` - Fallback stack pointer inside `caml_release_runtime_system` if FP stepping stops early.
/// * `stack_bounds` - Active `(stack_base, stack_top)` interval of the calling thread/fiber.
///
/// # Returns
/// Pair `(effective_low_sp, optional_paused_mc)`.
#[inline(never)]
#[must_use]
pub fn capture_blocking_caller_paused_context(
    fallback_sp: usize,
    stack_bounds: (usize, usize),
) -> (usize, Option<MachineContext>) {
    #[cfg(target_family = "wasm")]
    {
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
        let _ = stack_bounds;
        (fallback_sp, None)
    }
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        crate::gc_minor::unwind_host_win64_blocking_caller(fallback_sp, stack_bounds)
    }
    #[cfg(all(not(target_family = "wasm"), not(all(windows, target_arch = "x86_64"))))]
    {
        let mut rel_mc = MachineContext {
            words: [0_u64; MACHINE_CONTEXT_WORDS],
        };
        let rel_sp = capture_safepoint_paused_context_in_place!(&mut rel_mc);
        unwind_blocking_caller_from_captured_mc(
            StackMapArch::current_host(),
            rel_sp,
            &rel_mc,
            fallback_sp,
            stack_bounds,
        )
    }
}

/// Steps 3 frame-pointer records above a captured safepoint [`MachineContext`] to locate the
/// frozen OCaml caller frame above `caml_release_runtime_system`.
///
/// # Arguments
/// * `host_arch` - Target [`StackMapArch`] governing [`MachineContext`] and FP record layout.
/// * `rel_sp` - Stack pointer extracted from `rel_mc` (`0` when unavailable).
/// * `rel_mc` - Captured safepoint [`MachineContext`] of `capture_blocking_caller_paused_context`.
/// * `fallback_sp` - Fallback stack pointer returned when FP stepping terminates early.
/// * `stack_bounds` - Active `(stack_base, stack_top)` interval of the calling thread or fiber.
///
/// # Returns
/// Pair `(effective_low_sp, optional_paused_mc)`.
#[must_use]
pub fn unwind_blocking_caller_from_captured_mc(
    host_arch: StackMapArch,
    rel_sp: usize,
    rel_mc: &MachineContext,
    fallback_sp: usize,
    stack_bounds: (usize, usize),
) -> (usize, Option<MachineContext>) {
    if rel_sp == 0 || stack_bounds.0 >= stack_bounds.1 {
        return (fallback_sp, None);
    }
    let mut state =
        crate::eh_frame::DwarfUnwindRegs::from_machine_context_for_arch(host_arch, rel_mc);
    let mut csrs = [None; crate::eh_frame::DWARF_REG_FILE_LEN];
    let read_low = rel_sp.min(stack_bounds.0);
    // SAFETY: `[read_low .. stack_bounds.1)` is the caller-validated readable stack interval.
    let read_stack = |addr: usize| unsafe {
        crate::gc_minor::read_aligned_stack_u64(addr, read_low, stack_bounds.1)
    };
    let Some(_rel_fn_frame) = crate::eh_frame::unwind_fp_record_fallback(
        &mut state,
        &mut csrs,
        (read_low, stack_bounds.1),
        &read_stack,
    ) else {
        return (fallback_sp, None);
    };
    let Some(_blocking_fn_frame) = crate::eh_frame::unwind_fp_record_fallback(
        &mut state,
        &mut csrs,
        (read_low, stack_bounds.1),
        &read_stack,
    ) else {
        return (fallback_sp, None);
    };
    let Some(frozen_caller) = crate::eh_frame::unwind_fp_record_fallback(
        &mut state,
        &mut csrs,
        (read_low, stack_bounds.1),
        &read_stack,
    ) else {
        return (fallback_sp, None);
    };
    let frozen_mc = MachineContext::from_pc_sp_fp_lr_for_arch(
        host_arch,
        frozen_caller.return_pc.saturating_sub(1),
        frozen_caller.call_sp,
        frozen_caller.frame_fp,
        frozen_caller.return_pc,
    );
    (frozen_caller.call_sp, Some(frozen_mc))
}

/// Looks up the saved [`MachineContext`] of a paused fiber whose stack begins at `sp`.
///
/// # Arguments
/// * `sp` - Lower stack address (`low_sp`) of a candidate fiber scan interval.
///
/// # Returns
/// `Some(MachineContext)` if `sp` belongs to a registered paused fiber, else `None`.
#[must_use]
pub fn lookup_paused_context_by_sp(sp: usize) -> Option<MachineContext> {
    lookup_paused_context_entry_by_sp(sp).map(|(mc, _)| mc)
}

/// Looks up `(MachineContext, Option<live_mc_mut_addr>)` for a paused fiber whose stack begins at `sp`.
///
/// # Arguments
/// * `sp` - Lower stack address (`low_sp`) of a candidate fiber scan interval.
///
/// # Returns
/// `Some((mc, optional_mc_mut_addr))` when `sp` is registered, else `None`.
#[must_use]
pub fn lookup_paused_context_entry_by_sp(sp: usize) -> Option<(MachineContext, Option<usize>)> {
    let map = paused_contexts_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    map.get(&sp).copied()
}

/// Looks up the live mutable [`MachineContext`] base address (`usize` with exposed provenance) for `sp`.
///
/// # Arguments
/// * `sp` - Lower stack address (`low_sp`) of a paused fiber.
///
/// # Returns
/// `Some(mc_mut_addr)` when `sp` has a live pinned [`MachineContext`] pointer registered, else `None`.
#[must_use]
pub fn lookup_paused_context_mut_addr_by_sp(sp: usize) -> Option<usize> {
    lookup_paused_context_entry_by_sp(sp).and_then(|(_, ptr_opt)| ptr_opt)
}

/// Checks whether `slot_addr` is an 8-byte-aligned word inside the live [`MachineContext`] registered for `low_sp`.
///
/// # Arguments
/// * `low_sp` - Paused fiber stack lower bound (`sp` key in the paused-context registry).
/// * `slot_addr` - Candidate 8-byte-aligned CSR slot virtual address.
///
/// # Returns
/// `true` iff `low_sp` has a live `mc_mut_addr` and `[slot_addr .. slot_addr + 8)` lies within that [`MachineContext`].
#[must_use]
pub fn is_paused_context_word_slot(low_sp: usize, slot_addr: usize) -> bool {
    let Some(mc_addr) = lookup_paused_context_mut_addr_by_sp(low_sp) else {
        return false;
    };
    let mc_end = mc_addr.saturating_add(size_of::<MachineContext>());
    slot_addr.trailing_zeros() >= 3 && slot_addr >= mc_addr && slot_addr.saturating_add(8) <= mc_end
}

/// Synchronized table of heap-pinned [`MachineContext`] instances inside [`HostFiberArchPort`].
///
/// Stored as a contiguous `Vec` rather than a `BTreeMap` so `opt-level = 0` debug context switches on
/// `2 KiB` (`Dynamic2KiB`) fiber segments use `< 64` bytes of stack instead of `~1.9 KiB` of generic
/// `BTreeMap` search frames.
#[cfg(not(target_family = "wasm"))]
#[derive(Debug, Default)]
struct HostFiberArchState {
    /// Monotonic context identifier generator.
    next_id: u64,
    /// Heap-pinned `Box<MachineContext>` slots whose raw addresses stay stable across vector pushes/removals.
    slots: Vec<(StackContextId, Box<MachineContext>)>,
}

#[cfg(not(target_family = "wasm"))]
impl HostFiberArchState {
    /// Appends a newly allocated `(id, Box<MachineContext>)` pair and returns `id`.
    ///
    /// # Arguments
    /// * `mc` - Initialized [`MachineContext`].
    ///
    /// # Returns
    /// Monotonically allocated [`StackContextId`].
    fn push_slot(&mut self, mc: &MachineContext) -> StackContextId {
        self.next_id = self.next_id.saturating_add(1);
        let id = StackContextId(self.next_id);
        self.slots.push((id, Box::new(*mc)));
        id
    }

    /// Looks up `*const MachineContext` for `id` with a zero-iterator loop (`< 48`-byte stack frame).
    ///
    /// # Arguments
    /// * `id` - Target [`StackContextId`].
    ///
    /// # Returns
    /// `Some(*const MachineContext)` when registered, or `None`.
    fn find_const_ptr(&self, id: StackContextId) -> Option<*const MachineContext> {
        let slice = self.slots.as_slice();
        let mut idx = 0_usize;
        while let Some((slot_id, boxed)) = slice.get(idx) {
            if *slot_id == id {
                return Some(core::ptr::from_ref::<MachineContext>(&**boxed));
            }
            idx = idx.saturating_add(1);
        }
        None
    }

    /// Looks up `*mut MachineContext` for `id` with a zero-iterator loop (`< 48`-byte stack frame).
    ///
    /// # Arguments
    /// * `id` - Target [`StackContextId`].
    ///
    /// # Returns
    /// `Some(*mut MachineContext)` when registered, or `None`.
    fn find_mut_ptr(&mut self, id: StackContextId) -> Option<*mut MachineContext> {
        let slice = self.slots.as_mut_slice();
        let mut idx = 0_usize;
        while let Some((slot_id, boxed)) = slice.get_mut(idx) {
            if *slot_id == id {
                return Some(core::ptr::from_mut::<MachineContext>(&mut **boxed));
            }
            idx = idx.saturating_add(1);
        }
        None
    }

    /// Removes and returns `Box<MachineContext>` for `id` if present.
    ///
    /// # Arguments
    /// * `id` - Target [`StackContextId`].
    ///
    /// # Returns
    /// Removed `Box<MachineContext>`, or `None` if unknown.
    fn remove_slot(&mut self, id: StackContextId) -> Option<Box<MachineContext>> {
        let slice = self.slots.as_slice();
        let mut idx = 0_usize;
        while let Some((slot_id, _)) = slice.get(idx) {
            if *slot_id == id {
                return Some(self.slots.swap_remove(idx).1);
            }
            idx = idx.saturating_add(1);
        }
        None
    }
}

/// Production [`FiberArchPort`] executing real `aarch64` / `x86_64` callee-saved register & stack switches.
#[cfg(not(target_family = "wasm"))]
#[derive(Debug, Default)]
pub struct HostFiberArchPort {
    /// Synchronized pinned context table.
    state: Mutex<HostFiberArchState>,
}

#[cfg(not(target_family = "wasm"))]
impl HostFiberArchPort {
    /// Creates a new [`HostFiberArchPort`].
    ///
    /// # Returns
    /// Fresh [`HostFiberArchPort`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

#[cfg(not(target_family = "wasm"))]
impl FiberArchPort for HostFiberArchPort {
    fn create_root_context(&self) -> OlangResult<StackContextId> {
        #[cfg(not(windows))]
        let root_mc = MachineContext::zeroed();
        #[cfg(windows)]
        let root_mc = {
            let mut mc = MachineContext::zeroed();
            let (sb, sl, ds) = read_current_win32_teb_stack_bounds();
            let [.., w30, w31, w32, _, _, _, _, _, _, _, _, _, _, _] = &mut mc.words;
            *w30 = sb;
            *w31 = sl;
            *w32 = ds;
            mc
        };
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = guard.push_slot(&root_mc);
        drop(guard);
        Ok(id)
    }

    fn init_stack_context(
        &self,
        stack_base: *mut u8,
        stack_byte_len: usize,
        entry: FiberEntryFn,
        arg: usize,
    ) -> OlangResult<StackContextId> {
        let ctx = init_host_machine_context(stack_base, stack_byte_len, entry, arg)?;
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = guard.push_slot(&ctx);
        drop(guard);
        Ok(id)
    }

    unsafe fn switch_stacks(&self, from: StackContextId, to: StackContextId) -> OlangResult<()> {
        let (from_ptr, to_ptr) = self.resolve_switch_ptrs(from, to)?;
        // SAFETY: Both `from_ptr` and `to_ptr` point to heap-pinned `Box<MachineContext>` instances
        // that remain allocated while active, and `self.state` lock was dropped inside `resolve_switch_ptrs`.
        unsafe { raw_switch_stacks(from_ptr, to_ptr) };
        Ok(())
    }

    fn destroy_context(&self, ctx: StackContextId) -> OlangResult<()> {
        let removed = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove_slot(ctx)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "arch",
                reason: format!("unknown host fiber context {}", ctx.0),
            })?;
        evict_paused_context_for_pinned_mc(&removed);
        Ok(())
    }
}

#[cfg(not(target_family = "wasm"))]
impl HostFiberArchPort {
    /// Resolves `(from_ptr, to_ptr)` under `self.state` in an isolated leaf stack frame so mutex/map
    /// temporaries are popped before [`raw_switch_stacks`] executes on a `2 KiB` fiber segment.
    ///
    /// # Arguments
    /// * `from` - Source [`StackContextId`].
    /// * `to` - Destination [`StackContextId`].
    ///
    /// # Returns
    /// Pair `(from_mc_ptr, to_mc_ptr)`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `from == to` or either ID is unknown.
    #[inline(never)]
    fn resolve_switch_ptrs(
        &self,
        from: StackContextId,
        to: StackContextId,
    ) -> OlangResult<(*mut MachineContext, *const MachineContext)> {
        if from == to {
            return Err(OlangError::RuntimeFault {
                subsystem: "arch",
                reason: format!("cannot switch host fiber context {} onto itself", from.0),
            });
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let f_ptr = guard
            .find_mut_ptr(from)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "arch",
                reason: format!("unknown source host fiber context {}", from.0),
            })?;
        let t_ptr = guard
            .find_const_ptr(to)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "arch",
                reason: format!("unknown target host fiber context {}", to.0),
            })?;
        drop(guard);
        Ok((f_ptr, t_ptr))
    }

    /// Evicts any stale paused-context table entries referencing `ctx` when `ctx` becomes active.
    ///
    /// # Arguments
    /// * `ctx` - Resuming or active [`StackContextId`].
    pub fn clear_paused_context(&self, ctx: StackContextId) {
        let pair_opt = {
            let guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // SAFETY: `find_const_ptr` points to a live heap-pinned `Box<MachineContext>` while `guard` is held.
            guard
                .find_const_ptr(ctx)
                .map(|p| (extract_machine_context_sp(unsafe { &*p }), p.addr()))
        };
        if let Some((sp, mc_addr)) = pair_opt {
            evict_paused_context_sp_and_addr(sp, mc_addr);
        }
    }

    /// Reads the saved stack pointer (`sp` on `aarch64`, `rsp` on `x86_64`) for `ctx`, if registered.
    ///
    /// # Arguments
    /// * `ctx` - [`StackContextId`] registered in `self`.
    ///
    /// # Returns
    /// `Some(saved_sp_addr)` when `ctx` exists and has a non-zero saved stack pointer, else `None`.
    #[must_use]
    pub fn saved_sp(&self, ctx: StackContextId) -> Option<usize> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: `find_mut_ptr` points to a live heap-pinned `Box<MachineContext>` while `guard` is held.
        let mc_pair = guard.find_mut_ptr(ctx).map(|p| (unsafe { *p }, p));
        drop(guard);
        let (mc, mc_ptr) = mc_pair?;
        let sp = extract_machine_context_sp(&mc);
        if sp != 0 {
            record_paused_context_with_ptr_for_sp(sp, mc, mc_ptr);
            Some(sp)
        } else {
            None
        }
    }

    /// Returns the stable heap-pinned `*mut MachineContext` address for `ctx` while `ctx` remains
    /// registered in `self`, enabling zero-lock `raw_switch_stacks` fast paths.
    ///
    /// # Arguments
    /// * `ctx` - Registered [`StackContextId`].
    ///
    /// # Returns
    /// `Some(*mut MachineContext)` if `ctx` is registered, else `None`.
    #[must_use]
    pub fn context_mut_ptr(&self, ctx: StackContextId) -> Option<*mut MachineContext> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.find_mut_ptr(ctx)
    }

    /// Looks up `(from_ptr, to_ptr)` without constructing any [`OlangResult`] or `format!` stack temporaries
    /// (`< 96`-byte stack frame on `2 KiB` `Dynamic2KiB` fibers).
    ///
    /// # Arguments
    /// * `from` - Source [`StackContextId`].
    /// * `to` - Destination [`StackContextId`].
    ///
    /// # Returns
    /// `Some((from_mc_ptr, to_mc_ptr))` when `from != to` and both exist, else `None`.
    #[inline(never)]
    pub(crate) fn try_lookup_switch_ptrs_fast(
        &self,
        from: StackContextId,
        to: StackContextId,
    ) -> Option<(*mut MachineContext, *const MachineContext)> {
        if from == to {
            return None;
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let f_ptr = guard.find_mut_ptr(from)?;
        let t_ptr = guard.find_const_ptr(to)?;
        drop(guard);
        Some((f_ptr, t_ptr))
    }

    /// Cold error-reporting path for [`Self::resolve_switch_ptrs_or_abort`] constructing the diagnostic
    /// [`OlangError`] only when [`Self::try_lookup_switch_ptrs_fast`] fails.
    ///
    /// # Arguments
    /// * `from` - Source [`StackContextId`].
    /// * `to` - Destination [`StackContextId`].
    /// * `abort_fn` - Diverging error handler.
    #[cold]
    #[inline(never)]
    fn cold_abort_invalid_switch(
        &self,
        from: StackContextId,
        to: StackContextId,
        abort_fn: fn(&OlangError) -> !,
    ) -> ! {
        let _ = self;
        let err = OlangError::RuntimeFault {
            subsystem: "arch",
            reason: format!("invalid host fiber switch {} -> {}", from.0, to.0),
        };
        abort_fn(&err)
    }

    /// Resolves `(from_ptr, to_ptr)` in an isolated `< 96`-byte leaf frame and invokes `abort_fn` on error so
    /// [`Self::switch_stacks_or_abort`] holds zero `OlangResult` stack temporaries across [`raw_switch_stacks`].
    ///
    /// # Arguments
    /// * `from` - Source [`StackContextId`].
    /// * `to` - Destination [`StackContextId`].
    /// * `abort_fn` - Diverging error handler invoked if `from` or `to` is invalid.
    ///
    /// # Returns
    /// Pair `(from_mc_ptr, to_mc_ptr)`.
    #[inline(never)]
    fn resolve_switch_ptrs_or_abort(
        &self,
        from: StackContextId,
        to: StackContextId,
        abort_fn: fn(&OlangError) -> !,
    ) -> (*mut MachineContext, *const MachineContext) {
        self.try_lookup_switch_ptrs_fast(from, to)
            .unwrap_or_else(|| self.cold_abort_invalid_switch(from, to, abort_fn))
    }

    /// Switches from `from` to `to` with a minimal `< 32`-byte stack frame (zero `OlangResult` stack
    /// temporaries across [`raw_switch_stacks`]), invoking `abort_fn` on invalid context IDs.
    ///
    /// # Arguments
    /// * `from` - Source [`StackContextId`].
    /// * `to` - Destination [`StackContextId`].
    /// * `abort_fn` - Diverging error handler invoked if `from` or `to` is invalid.
    ///
    /// # Safety
    /// Caller must ensure `from` and `to` follow [`FiberArchPort::switch_stacks`] invariants.
    pub unsafe fn switch_stacks_or_abort(
        &self,
        from: StackContextId,
        to: StackContextId,
        abort_fn: fn(&OlangError) -> !,
    ) {
        let (from_ptr, to_ptr) = self.resolve_switch_ptrs_or_abort(from, to, abort_fn);
        // SAFETY: `from_ptr` and `to_ptr` point to heap-pinned `MachineContext` slots with `self.state` unlocked.
        unsafe { raw_switch_stacks(from_ptr, to_ptr) };
    }

    /// Resolves `to` under `self.state` in an isolated leaf frame so mutex temporaries pop before [`raw_jump_to_context`].
    ///
    /// # Arguments
    /// * `to` - Valid [`StackContextId`] registered in `self`.
    ///
    /// # Returns
    /// Pointer to the heap-pinned target [`MachineContext`].
    #[inline(never)]
    fn resolve_jump_ptr(&self, to: StackContextId) -> *const MachineContext {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.find_const_ptr(to).unwrap_or(core::ptr::null())
    }

    /// Permanently resumes `to` without saving the departing completed fiber's registers (`-> !`).
    ///
    /// # Arguments
    /// * `to` - Valid [`StackContextId`] registered in `self`.
    ///
    /// # Safety
    /// Caller must ensure `to` is a valid live context in `self` whose stack is ready to resume.
    pub unsafe fn jump_to_context_noreturn(&self, to: StackContextId) -> ! {
        let to_ptr = self.resolve_jump_ptr(to);
        // SAFETY: Caller guarantees `to` exists in `self.slots` so `to_ptr` is non-null and valid.
        unsafe { raw_jump_to_context(to_ptr) }
    }

    /// Exports and removes a suspended fiber's [`MachineContext`] from this domain's [`HostFiberArchPort`]
    /// so the continuation can migrate across OS domains.
    ///
    /// # Arguments
    /// * `ctx` - Suspended [`StackContextId`] to detach.
    ///
    /// # Returns
    /// Removed [`MachineContext`] snapshot.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `ctx` is not registered in `self`.
    pub fn export_and_remove_context(&self, ctx: StackContextId) -> OlangResult<MachineContext> {
        let removed = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove_slot(ctx)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "arch",
                reason: format!("unknown host fiber context {} on export", ctx.0),
            })?;
        let mc = *removed;
        evict_paused_context_for_pinned_mc(&removed);
        Ok(mc)
    }

    /// Imports a migrated [`MachineContext`] into this domain's [`HostFiberArchPort`] prior to resumption.
    ///
    /// # Arguments
    /// * `mc` - Migrated [`MachineContext`] snapshot.
    ///
    /// # Returns
    /// Fresh [`StackContextId`] registered in `self`.
    #[must_use]
    pub fn import_context(&self, mc: MachineContext) -> StackContextId {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = guard.push_slot(&mc);
        drop(guard);
        id
    }
}
