// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `<caml/callback.h>`, `<caml/domain.h>`, `<caml/weak.h>`, `<caml/finalise.h>`, and `<caml/memprof.h>` C FFI entrypoints.

use crate::arch::ArchCatchOutcome;
use crate::domain::{CamlDomainState, DomainExecMode};
use crate::ffi::{
    CamlSize, CamlValue, EXCEPTION_RESULT_TAG, active_nursery_spans, active_thread_domain_count,
    c_str_bytes, caml_acquire_runtime_system, caml_callback, caml_callback2, caml_callback3,
    caml_callbackN, caml_release_runtime_system, caml_stat_alloc, caml_stat_alloc_noexc,
    caml_stat_strdup, catch_caml_exception, ensure_thread_domain_ptr, from_c_val, global_runtime,
    program_entry, promote_current_domain_minor, signals, tls_get_domain_ctx, to_c_val,
    with_global_inner,
};
use crate::gc_major::MajorSliceMode;
use crate::value::{RuntimeValue, ephe_none_sentinel_raw};
use olang_types::CAbiBlockTag;
use olang_types::ocaml_abi::{BlockTag, Wosize};
use std::ffi::{c_char, c_uint, c_void};
use std::sync::atomic::{AtomicUsize, Ordering};

use super::{
    CAML_ADDR_EXTERNAL, CAML_ADDR_IMMEDIATE, CAML_ADDR_MAJOR, CAML_ADDR_YOUNG, CamlResult,
    caml_domain_external_lock_hook, caml_domain_external_unlock_hook,
    copy_bytes_into_nullable_stat_buf, startup_with_argv_and_hooks,
};

/// Duplicates NUL-terminated C string `s` onto the `caml_stat_*` heap without raising (`<caml/memory.h>`).
///
/// # Arguments
/// * `s` - NUL-terminated C string (`NULL` duplicates `""`).
///
/// # Returns
/// Newly allocated NUL-terminated `*mut c_char`, or `NULL` on OOM.
///
/// # Safety
/// Caller must pass `NULL` or a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_stat_strdup_noexc(s: *const c_char) -> *mut c_char {
    // SAFETY: `s` is `NULL` or NUL-terminated per contract.
    let bytes = unsafe { c_str_bytes(s) };
    let total = u64::try_from(bytes.len().saturating_add(1)).unwrap_or(1);
    // SAFETY: Allocating `bytes.len() + 1` off-heap bytes without raising.
    let dst = unsafe { caml_stat_alloc_noexc(total) }.cast::<u8>();
    // SAFETY: `dst` is either `NULL` or has `bytes.len() + 1` writable bytes.
    unsafe { copy_bytes_into_nullable_stat_buf(dst, bytes) }
}

/// Concatenates `nargs` NUL-terminated C strings from `strs` into a newly allocated buffer (`<caml/memory.h>`).
///
/// # Arguments
/// * `nargs` - Number of string pointers in `strs` (`<= 0` returns `""`).
/// * `strs` - Pointer to `nargs` nullable C string pointers.
///
/// # Returns
/// Newly allocated NUL-terminated `*mut c_char` freeable with `caml_stat_free`.
///
/// # Safety
/// Caller must ensure `strs` points to `nargs` readable `const char *` entries when `nargs > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_stat_strconcat_array(
    nargs: i32,
    strs: *const *const c_char,
) -> *mut c_char {
    let count = usize::try_from(nargs).unwrap_or(0);
    if count == 0 || strs.is_null() {
        // SAFETY: Duplicating empty string `""`.
        return unsafe { caml_stat_strdup(c"".as_ptr()) };
    }
    let mut combined = Vec::new();
    for idx in 0..count {
        // SAFETY: `idx < count` and `strs` is non-null.
        let p = unsafe { *strs.add(idx) };
        // SAFETY: Each entry is `NULL` or NUL-terminated.
        combined.extend_from_slice(unsafe { c_str_bytes(p) });
    }
    let total = u64::try_from(combined.len().saturating_add(1)).unwrap_or(1);
    // SAFETY: Allocating `combined.len() + 1` bytes via `caml_stat_alloc`.
    let dst = unsafe { caml_stat_alloc(total) }.cast::<u8>();
    // SAFETY: `dst` is non-null with `combined.len() + 1` writable bytes.
    unsafe { copy_bytes_into_nullable_stat_buf(dst, &combined) }
}

/// Converts an [`ArchCatchOutcome`] into a `<caml/callback.h>` [`CamlResult`].
///
/// # Arguments
/// * `outcome` - Captured [`ArchCatchOutcome`].
///
/// # Returns
/// Structured [`CamlResult`].
const fn outcome_to_caml_result(outcome: ArchCatchOutcome) -> CamlResult {
    match outcome {
        ArchCatchOutcome::Returned(bits) => CamlResult {
            data: bits.cast_signed(),
            is_exception: 0,
        },
        ArchCatchOutcome::Raised(bucket) => CamlResult {
            data: bucket.cast_signed(),
            is_exception: 1,
        },
    }
}

/// Initializes the runtime from `argv` and executes `@__olang_linked_units_init`, catching any
/// uncaught OCaml exception as `Make_exception_result(exn)` (`<caml/callback.h>`).
///
/// # Arguments
/// * `argv` - Optional NUL-pointer-terminated C argument vector.
///
/// # Returns
/// `Val_unit` on normal startup, or `(bucket | 2)` (`Is_exception_result`) on uncaught exception.
///
/// # Safety
/// Caller must pass `NULL` or a NUL-pointer-terminated array of valid NUL-terminated C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_startup_exn(argv: *mut *mut c_char) -> CamlValue {
    program_entry::olang_rt_enable_all_subsystems();
    match catch_caml_exception(|| {
        // SAFETY: Caller upholds `argv` NUL-terminated contract.
        unsafe { startup_with_argv_and_hooks(argv) };
        RuntimeValue::UNIT
    }) {
        ArchCatchOutcome::Returned(bits) => bits.cast_signed(),
        ArchCatchOutcome::Raised(bucket) => bucket.cast_signed() | EXCEPTION_RESULT_TAG,
    }
}

/// Applies `closure` to `arg`, returning a structured [`CamlResult`] (`<caml/callback.h>`).
///
/// # Arguments
/// * `closure` - OCaml `Closure_tag` `value`.
/// * `arg` - Argument `value`.
///
/// # Returns
/// [`CamlResult`] carrying normal return `value` or uncaught exception packet.
///
/// # Safety
/// Caller must pass valid live OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_callback_res(closure: CamlValue, arg: CamlValue) -> CamlResult {
    outcome_to_caml_result(catch_caml_exception(|| {
        // SAFETY: Inside `catch_caml_exception` trap.
        from_c_val(unsafe { caml_callback(closure, arg) })
    }))
}

/// Applies `closure` to `arg1`, `arg2`, returning a structured [`CamlResult`] (`<caml/callback.h>`).
///
/// # Arguments
/// * `closure` - OCaml `Closure_tag` `value`.
/// * `arg1` - First argument.
/// * `arg2` - Second argument.
///
/// # Returns
/// [`CamlResult`] carrying normal return `value` or uncaught exception packet.
///
/// # Safety
/// Caller must pass valid live OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_callback2_res(
    closure: CamlValue,
    arg1: CamlValue,
    arg2: CamlValue,
) -> CamlResult {
    outcome_to_caml_result(catch_caml_exception(|| {
        // SAFETY: Inside `catch_caml_exception` trap.
        from_c_val(unsafe { caml_callback2(closure, arg1, arg2) })
    }))
}

/// Applies `closure` to `arg1`, `arg2`, `arg3`, returning a structured [`CamlResult`] (`<caml/callback.h>`).
///
/// # Arguments
/// * `closure` - OCaml `Closure_tag` `value`.
/// * `arg1` - First argument.
/// * `arg2` - Second argument.
/// * `arg3` - Third argument.
///
/// # Returns
/// [`CamlResult`] carrying normal return `value` or uncaught exception packet.
///
/// # Safety
/// Caller must pass valid live OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_callback3_res(
    closure: CamlValue,
    arg1: CamlValue,
    arg2: CamlValue,
    arg3: CamlValue,
) -> CamlResult {
    outcome_to_caml_result(catch_caml_exception(|| {
        // SAFETY: Inside `catch_caml_exception` trap.
        from_c_val(unsafe { caml_callback3(closure, arg1, arg2, arg3) })
    }))
}

/// Applies `closure` to `narg` arguments in `args`, returning a structured [`CamlResult`] (`<caml/callback.h>`).
///
/// # Arguments
/// * `closure` - OCaml `Closure_tag` `value`.
/// * `narg` - Number of arguments.
/// * `args` - Argument array pointer.
///
/// # Returns
/// [`CamlResult`] carrying normal return `value` or uncaught exception packet.
///
/// # Safety
/// Caller must pass `narg` readable `CamlValue`s at `args`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_callbackN_res(
    closure: CamlValue,
    narg: i32,
    args: *mut CamlValue,
) -> CamlResult {
    outcome_to_caml_result(catch_caml_exception(|| {
        // SAFETY: Inside `catch_caml_exception` trap.
        from_c_val(unsafe { caml_callbackN(closure, narg, args) })
    }))
}

/// Returns the calling domain's dense slot index (`0..Max_domains - 1`), or `-1` if unattached (`<caml/domain.h>`).
///
/// # Returns
/// Dense domain index in `0..127`, or `-1` on unattached foreign C threads.
#[unsafe(no_mangle)]
pub extern "C" fn caml_domain_index() -> i32 {
    let raw = tls_get_domain_ctx();
    if raw.is_null() {
        -1
    } else {
        // SAFETY: `raw` is the calling OS thread's live `ThreadDomainContext`.
        let idx = unsafe { (*raw).state.domain_index };
        i32::try_from(idx).unwrap_or(0)
    }
}

/// Reports whether at most one OS thread domain is currently attached (`<caml/domain.h>`).
///
/// # Returns
/// `1` when single-domain, `0` when multiple domains are attached.
#[unsafe(no_mangle)]
pub extern "C" fn caml_domain_alone() -> i32 {
    i32::from(active_thread_domain_count() <= 1)
}

/// Reports whether the calling OS thread is attached and currently in `Mutator` mode (`<caml/domain.h>`).
///
/// # Returns
/// `1` if holding the mutator domain lock, `0` if unattached or inside a blocking section.
#[unsafe(no_mangle)]
pub extern "C" fn caml_domain_is_holding_lock() -> i32 {
    let raw = tls_get_domain_ctx();
    if raw.is_null() {
        return 0;
    }
    // SAFETY: `raw` is the calling OS thread's live `ThreadDomainContext`.
    let dom = unsafe { (*raw).state.domain_id_typed() };
    i32::from(global_runtime().stw.domain_mode(dom).ok() == Some(DomainExecMode::Mutator))
}

/// Acquires the calling thread's domain runtime lock (`<caml/domain.h>`).
///
/// # Safety
/// Pairs with [`caml_domain_unlock`] / [`caml_release_runtime_system`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_domain_lock() {
    // SAFETY: Delegating to `caml_acquire_runtime_system`.
    unsafe { caml_acquire_runtime_system() };
}

/// Releases the calling thread's domain runtime lock (`<caml/domain.h>`).
///
/// # Safety
/// Caller must not access unrooted OCaml heap blocks until [`caml_domain_lock`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_domain_unlock() {
    // SAFETY: Delegating to `caml_release_runtime_system`.
    unsafe { caml_release_runtime_system() };
}

/// Clears [`caml_domain_external_lock_hook`] and [`caml_domain_external_unlock_hook`] (`<caml/domain.h>`).
#[unsafe(no_mangle)]
pub extern "C" fn caml_reset_domain_lock() {
    let _ = caml_domain_external_lock_hook.store_hook(None);
    let _ = caml_domain_external_unlock_hook.store_hook(None);
}

/// Classifies runtime word `v` into immediate, young nursery, major heap/atom, or external pointer (`<caml/address_class.h>`).
///
/// # Arguments
/// * `v` - Candidate OCaml `value` or foreign pointer word.
///
/// # Returns
/// [`CAML_ADDR_IMMEDIATE`], [`CAML_ADDR_YOUNG`], [`CAML_ADDR_MAJOR`], or [`CAML_ADDR_EXTERNAL`].
#[unsafe(no_mangle)]
pub extern "C" fn caml_classify_address(v: CamlValue) -> i32 {
    let rv = from_c_val(v);
    if rv.is_immediate() {
        return CAML_ADDR_IMMEDIATE;
    }
    if !rv.is_block() {
        return CAML_ADDR_EXTERNAL;
    }
    let addr = usize::try_from(rv.raw()).unwrap_or(0);
    let in_young = {
        let guard = active_nursery_spans()
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.values().any(|&(s, e)| (s..e).contains(&addr))
    };
    if in_young {
        return CAML_ADDR_YOUNG;
    }
    let atom_lo = RuntimeValue::atom(BlockTag::Structured(0)).raw();
    let atom_hi = RuntimeValue::atom(BlockTag::Custom).raw();
    let is_atom = (atom_lo..=atom_hi).contains(&rv.raw()) || rv.raw() == ephe_none_sentinel_raw();
    let in_major = is_atom || with_global_inner(|inner| inner.major_heap.has_block_raw(rv.raw()));
    if in_major {
        CAML_ADDR_MAJOR
    } else {
        CAML_ADDR_EXTERNAL
    }
}

/// Synchronously promotes all live blocks from the calling domain's minor nursery (`<caml/minor_gc.h>`).
///
/// # Safety
/// Caller must ensure live C locals are rooted via `CAMLparam*` / `CAMLlocal*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_minor_collection() {
    let _ = promote_current_domain_minor();
}

/// Polls pending signals/GC interrupts while keeping `v` rooted across any minor promotion (`<caml/minor_gc.h>`).
///
/// # Arguments
/// * `v` - Live OCaml `value` preserved across GC/signal polling.
///
/// # Returns
/// Updated `v` after any minor promotion.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_check_urgent_gc(v: CamlValue) -> CamlValue {
    let mut slot = from_c_val(v).raw();
    let ds = ensure_thread_domain_ptr();
    // SAFETY: Linking `slot` into `ds->local_roots` across minor promotion and signal delivery.
    unsafe {
        let prev = (*ds).local_roots;
        let mut roots_blk = crate::domain::CamlRootsBlock {
            next: prev,
            ntables: 1,
            nitems: 1,
            tables: [
                crate::domain::AbiPtr64::from_mut_ptr(&raw mut slot),
                crate::domain::AbiPtr64::null(),
                crate::domain::AbiPtr64::null(),
                crate::domain::AbiPtr64::null(),
                crate::domain::AbiPtr64::null(),
            ],
        };
        (*ds).local_roots = crate::domain::AbiPtr64::from_mut_ptr(&raw mut roots_blk);
        let _ = promote_current_domain_minor();
        signals::poll_and_deliver_pending_signals();
        (*ds).local_roots = prev;
    }
    slot.cast_signed()
}

/// Slow-path minor-nursery refill hook (`<caml/minor_gc.h>`).
///
/// # Arguments
/// * `dom_st` - Active `*mut CamlDomainState`.
/// * `wosize` - Requested payload word count.
/// * `flags` - Allocation dispatch flags.
///
/// # Safety
/// Safe on an attached mutator domain with live locals rooted.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_small_dispatch(
    dom_st: *mut CamlDomainState,
    wosize: CamlValue,
    flags: i32,
) {
    let _ = (dom_st, wosize, flags);
    let _ = promote_current_domain_minor();
}

/// Advances the major GC by `howmuch` work units (`<= 0` selects automatic `512`-unit slice, `<caml/major_gc.h>`).
///
/// # Arguments
/// * `howmuch` - Requested work budget (`<= 0` for automatic pacing).
///
/// # Returns
/// Executed work budget (`intnat`).
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_major_collection_slice(howmuch: CamlValue) -> CamlValue {
    let budget = if howmuch <= 0 { 512 } else { howmuch };
    let tagged = to_c_val(RuntimeValue::from_i64_wrapping(budget));
    let _ = program_entry::invoke_stdlib_prim_by_name("caml_gc_major_slice", &[tagged]);
    budget
}

/// Finishes the active major GC cycle (`<caml/major_gc.h>`).
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_finish_major_cycle() {
    let _ =
        program_entry::invoke_stdlib_prim_by_name("caml_gc_major", &[to_c_val(RuntimeValue::UNIT)]);
}

/// Shades/darkens `v` during an active SATB major-marking phase (`<caml/major_gc.h>`).
///
/// # Arguments
/// * `state` - Ignored opaque scanning state (`NULL` allowed).
/// * `v` - Live OCaml `value` to shade.
/// * `ignored` - Optional slot pointer (`NULL` allowed).
///
/// # Safety
/// Caller must pass a valid immediate or live OCaml block `v`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_darken(state: *mut c_void, v: CamlValue, ignored: *mut CamlValue) {
    let _ = (state, ignored);
    crate::ffi::shade_old_value_if_marking(from_c_val(v));
}

/// Allocates a `wosize`-word block with `tag` in the shared major heap without raising (`<caml/shared_heap.h>`).
///
/// # Arguments
/// * `wosize` - Payload word count (`0` returns `Atom(tag)`).
/// * `tag` - Block header tag (`0..=255`).
///
/// # Returns
/// Allocated major-heap `value`, or `0` (`(value)0`) on invalid tag or invalid `wosize`.
///
/// # Safety
/// Safe on any thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_shr_noexc(wosize: CamlSize, tag: c_uint) -> CamlValue {
    let Ok(valid_tag) = CAbiBlockTag::new(tag) else {
        return 0;
    };
    let bt = BlockTag::from_byte(valid_tag.to_byte());
    if wosize == 0 {
        return to_c_val(RuntimeValue::atom(bt));
    }
    let Ok(wo) = Wosize::new(wosize) else {
        return 0;
    };
    with_global_inner(|g| {
        g.major_heap
            .alloc_shr(wo, bt, RuntimeValue::UNIT.raw(), None)
    })
    .map_or(0, to_c_val)
}

/// Process-wide tracked dependent off-heap memory bytes credited via [`caml_alloc_dependent_memory`].
static DEPENDENT_MEMORY_BYTES: AtomicUsize = AtomicUsize::new(0);

/// Adjusts major-GC pacing proportional to off-heap consumption `res` against `max` (`<caml/shared_heap.h>`).
///
/// # Arguments
/// * `res` - Newly consumed off-heap units/bytes.
/// * `max` - Full-cycle threshold units/bytes.
///
/// # Safety
/// Safe on any thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_adjust_gc_speed(res: CamlSize, max: CamlSize) {
    if res == 0 || max == 0 {
        return;
    }
    let scaled = res.saturating_mul(64).checked_div(max).unwrap_or(0);
    let work_budget = usize::try_from(scaled.clamp(1, 1024)).unwrap_or(64);
    with_global_inner(|g| {
        // SAFETY: Empty root slice for opportunistic non-compacting idle mark/sweep slice.
        let _ = unsafe {
            g.major_heap
                .major_slice(MajorSliceMode::Idle { work_budget }, &[])
        };
    });
}

/// Credits `bsz` bytes of dependent off-heap memory toward major-GC pacing (`<caml/shared_heap.h>`).
///
/// # Arguments
/// * `bsz` - Off-heap byte count allocated by a custom block.
///
/// # Safety
/// Safe on any thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_dependent_memory(bsz: CamlSize) {
    let add = usize::try_from(bsz).unwrap_or(usize::MAX);
    let _ = DEPENDENT_MEMORY_BYTES.fetch_add(add, Ordering::Relaxed);
    // SAFETY: Pacing major GC against 64 KiB off-heap quantum.
    unsafe { caml_adjust_gc_speed(bsz, 65_536) };
}

/// Debits `bsz` bytes of freed dependent off-heap memory (`<caml/shared_heap.h>`).
///
/// # Arguments
/// * `bsz` - Off-heap byte count released by a custom block finalizer.
///
/// # Safety
/// Safe on any thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_free_dependent_memory(bsz: CamlSize) {
    let sub = usize::try_from(bsz).unwrap_or(0);
    let _ = DEPENDENT_MEMORY_BYTES.try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
        Some(cur.saturating_sub(sub))
    });
}

/// Returns the collision-free `caml_ephe_none` empty-slot sentinel (`<caml/weak.h>`).
///
/// # Returns
/// Raw `caml_ephe_none` `value`.
#[unsafe(no_mangle)]
pub extern "C" fn caml_ephe_none_value() -> CamlValue {
    ephe_none_sentinel_raw().cast_signed()
}

/// Allocates a weak pointer array of `len` slots (`<caml/weak.h>`).
///
/// # Arguments
/// * `len` - Tagged `Val_int(n)` slot count.
///
/// # Returns
/// Weak array `value`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_weak_create(len: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_weak_create", &[len])
}

/// Allocates a `K`-key ephemeron with `num_keys` key slots (`<caml/weak.h>`).
///
/// # Arguments
/// * `num_keys` - Tagged `Val_int(k)` key count.
///
/// # Returns
/// Ephemeron `value`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_ephe_create(num_keys: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_ephemeron_create", &[num_keys])
}

/// Sets or clears slot `n` of weak array `ar` to `el` (`None` / `Some x`, `<caml/weak.h>`).
///
/// # Arguments
/// * `ar` - Weak array `value`.
/// * `n` - Tagged slot index.
/// * `el` - `Val_none` or `Some(v)`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_weak_set(ar: CamlValue, n: CamlValue, el: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_weak_set", &[ar, n, el])
}

/// Reads slot `n` of weak array `ar` as `'a option` (`<caml/weak.h>`).
///
/// # Arguments
/// * `ar` - Weak array `value`.
/// * `n` - Tagged slot index.
///
/// # Returns
/// `None` or `Some(v)`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_weak_get(ar: CamlValue, n: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_weak_get", &[ar, n])
}

/// Reads a shallow copy of slot `n` of weak array `ar` as `'a option` (`<caml/weak.h>`).
///
/// # Arguments
/// * `ar` - Weak array `value`.
/// * `n` - Tagged slot index.
///
/// # Returns
/// `None` or `Some(copy)`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_weak_get_copy(ar: CamlValue, n: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_weak_get_copy", &[ar, n])
}

/// Checks whether slot `n` of weak array `ar` is inhabited (`<caml/weak.h>`).
///
/// # Arguments
/// * `ar` - Weak array `value`.
/// * `n` - Tagged slot index.
///
/// # Returns
/// `Val_true` or `Val_false`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_weak_check(ar: CamlValue, n: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_weak_check", &[ar, n])
}

/// Blits `len` weak slots from `ars[ofs..]` into `ard[ofd..]` (`<caml/weak.h>`).
///
/// # Arguments
/// * `ars` - Source weak array.
/// * `ofs` - Tagged source offset.
/// * `ard` - Destination weak array.
/// * `ofd` - Tagged destination offset.
/// * `len` - Tagged slot count.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_weak_blit(
    ars: CamlValue,
    ofs: CamlValue,
    ard: CamlValue,
    ofd: CamlValue,
    len: CamlValue,
) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_weak_blit", &[ars, ofs, ard, ofd, len])
}

/// Reads key `idx` of `ephe` as `'k option` (`<caml/weak.h>`).
///
/// # Arguments
/// * `ephe` - Ephemeron `value`.
/// * `idx` - Tagged key index.
///
/// # Returns
/// `None` or `Some(k)`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_ephe_get_key(ephe: CamlValue, idx: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_ephemeron_get_key", &[ephe, idx])
}

/// Stores `k` into key slot `idx` of `ephe` (`<caml/weak.h>`).
///
/// # Arguments
/// * `ephe` - Ephemeron `value`.
/// * `idx` - Tagged key index.
/// * `k` - Key `value`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_ephe_set_key(
    ephe: CamlValue,
    idx: CamlValue,
    k: CamlValue,
) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_ephemeron_set_key", &[ephe, idx, k])
}

/// Clears key slot `idx` of `ephe` (`<caml/weak.h>`).
///
/// # Arguments
/// * `ephe` - Ephemeron `value`.
/// * `idx` - Tagged key index.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_ephe_unset_key(ephe: CamlValue, idx: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_ephemeron_unset_key", &[ephe, idx])
}

/// Tests whether key slot `idx` of `ephe` is live (`<caml/weak.h>`).
///
/// # Arguments
/// * `ephe` - Ephemeron `value`.
/// * `idx` - Tagged key index.
///
/// # Returns
/// `Val_true` or `Val_false`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_ephe_check_key(ephe: CamlValue, idx: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_ephemeron_check_key", &[ephe, idx])
}

/// Reads the data slot of `ephe` as `'d option` (`<caml/weak.h>`).
///
/// # Arguments
/// * `ephe` - Ephemeron `value`.
///
/// # Returns
/// `None` or `Some(d)`.
///
/// # Safety
/// Caller must pass a valid ephemeron `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_ephe_get_data(ephe: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_ephemeron_get_data", &[ephe])
}

/// Stores `d` into the data slot of `ephe` (`<caml/weak.h>`).
///
/// # Arguments
/// * `ephe` - Ephemeron `value`.
/// * `d` - Data `value`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_ephe_set_data(ephe: CamlValue, d: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_ephemeron_set_data", &[ephe, d])
}

/// Clears the data slot of `ephe` (`<caml/weak.h>`).
///
/// # Arguments
/// * `ephe` - Ephemeron `value`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass a valid ephemeron `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_ephe_unset_data(ephe: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_ephemeron_unset_data", &[ephe])
}

/// Tests whether the data slot of `ephe` is inhabited (`<caml/weak.h>`).
///
/// # Arguments
/// * `ephe` - Ephemeron `value`.
///
/// # Returns
/// `Val_true` or `Val_false`.
///
/// # Safety
/// Caller must pass a valid ephemeron `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_ephe_check_data(ephe: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_ephemeron_check_data", &[ephe])
}

/// Registers first-class OCaml finalizer closure `f` on heap block `v` (`<caml/finalise.h>`).
///
/// # Arguments
/// * `f` - Closure `v -> unit`.
/// * `v` - Target heap block `value`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_final_register(f: CamlValue, v: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_final_register", &[f, v])
}

/// Registers finalizer-last closure `f : unit -> unit` on heap block `v` (`<caml/finalise.h>`).
///
/// # Arguments
/// * `f` - Closure `unit -> unit`.
/// * `v` - Target heap block `value`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_final_register_called_without_value(
    f: CamlValue,
    v: CamlValue,
) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_final_register_called_without_value", &[f, v])
}

/// Signals that pending finalizers may run (`<caml/finalise.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_final_release(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_final_release", &[unit])
}

/// Starts a `Gc.Memprof` statistical memory-profiling session (`<caml/memprof.h>`).
///
/// # Arguments
/// * `rate` - Boxed `Double_tag` sampling rate `lambda`.
/// * `callstack_size` - Tagged `Val_int(n)` callstack capture depth.
/// * `tracker` - 5-field `Gc.Memprof.tracker` record `value`.
///
/// # Returns
/// `Gc.Memprof.t` session handle `value`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_memprof_start(
    rate: CamlValue,
    callstack_size: CamlValue,
    tracker: CamlValue,
) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name(
        "caml_memprof_start",
        &[rate, callstack_size, tracker],
    )
}

/// Stops the active `Gc.Memprof` session (`<caml/memprof.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_memprof_stop(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_memprof_stop", &[unit])
}

/// Discards callbacks for a stopped `Gc.Memprof.t` `profile` (`<caml/memprof.h>`).
///
/// # Arguments
/// * `profile` - Stopped `Gc.Memprof.t` handle `value`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass a valid `Gc.Memprof.t` `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_memprof_discard(profile: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_memprof_discard", &[profile])
}
