// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Complete 100%-branch-coverage integration suite for Phase W2 (`Wave 00C`) WebAssembly runtime support:
//! `AbiPtr64<T>`, `WasmPageArenaManager`, `SimulatedWasmLinearMemory`, exact-arity `1..=80` closure
//! and `0..=16` C-external dispatch, `Infix_tag` closure GC scans, `ShadowStackRootMode::ExactShadowStackActive`,
//! `WasmTryCallHook` / `WasmEhMode`, `AsyncifyFiberScheduler`, `WasmFxFiberScheduler`, `DomainThreadingSupport`,
//! `WasmHostIoPort` / `SimulatedWasmHostIo`, WASI argv population, and `olang_wasm_*` linear-memory exports.

use std::collections::HashSet;
use std::ffi::{CString, c_void};
use std::ptr;

use olang_error::{OlangError, OlangResult};
use olang_rt::arch::wasm_fiber::{
    AsyncifyFiberScheduler, AsyncifyHeader, AsyncifyStackPartition, AsyncifyState,
    AsyncifyTrampolineAction, SimulatedAsyncifyBackend, SimulatedWasmFxBackend, WasmFxContPort,
    WasmFxContRef, WasmFxFiberScheduler, WasmFxResumeOutcome,
};
use olang_rt::arch::{
    ArchCatchOutcome, MIN_FIBER_STACK_BYTES, MachineContext, WasmEhMode, WasmTryBodyFn,
    active_wasm_eh_asyncify_vtable, active_wasm_eh_mode, olang_rt_register_wasm_eh_asyncify_vtable,
    olang_rt_register_wasm_eh_throw_trampoline, olang_rt_register_wasm_eh_trampoline,
    olang_rt_register_wasm_sp_hooks, wasm_eh_begin_unwind, wasm_eh_try_call, wasm_get_shadow_sp,
    wasm_set_shadow_sp,
};
use olang_rt::config::{DEFAULT_WASM_MINOR_HEAP_WORDS, MinorHeapWords, OcamlRunparamConfig};
use olang_rt::domain::{
    AbiPtr64, CamlDomainState, CamlRootsBlock, DomainId, OFFSET_C_STACK, OFFSET_CURRENT_STACK,
    OFFSET_DLS_ROOT, OFFSET_DOMAIN_ID, OFFSET_EXN_HANDLER, OFFSET_LOCAL_ROOTS,
    OFFSET_REMEMBERED_SET, OFFSET_YOUNG_END, OFFSET_YOUNG_LIMIT, OFFSET_YOUNG_PTR,
    OFFSET_YOUNG_START,
};
use olang_rt::eh_frame::DwarfUnwindRegs;
use olang_rt::ffi::bigarray::{alloc_bigarray_buffer, free_bigarray_buffer};
use olang_rt::ffi::fiber_engine::{FiberGuardMode, FiberSegmentSizing};
use olang_rt::ffi::program_entry::{
    decode_wasm32_ptr_for_host, encode_wasm32_ptr_for_host, olang_rt_enable_exact_shadow_stack_gc,
    olang_rt_run_main, olang_rt_set_shadow_stack_root_mode, olang_rt_stdlib_prim,
    olang_rt_wasi_populate_argv, olang_wasm_alloc, olang_wasm_alloc_ocaml_string, olang_wasm_free,
    olang_wasm_ocaml_string_len, olang_wasm_ocaml_string_ptr, populate_argv_from_vec,
};
use olang_rt::ffi::runtime_ops::{
    olang_rt_alloc_stack, olang_rt_apply_n, olang_rt_c_call_gc, olang_rt_domain_spawn,
    olang_rt_perform, olang_rt_raise, olang_rt_runstack,
};
use olang_rt::ffi::{
    caml_alloc_shr, caml_alloc_small, caml_copy_string, caml_domain_state_ptr,
    caml_local_roots_ptr, caml_modify, catch_caml_exception, from_c_val,
    promote_current_domain_minor, write_block_words_unchecked,
};
use olang_rt::frametable::{ShadowStackRootMode, StackMapArch};
use olang_rt::gc_major::{MajorHeap, MajorSliceMode};
use olang_rt::gc_minor::FrametableRegistry;
use olang_rt::ports::{
    ArenaRegion, DomainThreadingSupport, FiberArchPort, HostSyncPort, OsMemoryPort, OsSyncPort,
    SINGLE_THREADED_WASM_SPAWN_ERR, SimulatedMemoryPort, SimulatedWasmHostIo,
    SimulatedWasmHostIoState, SimulatedWasmLinearMemory, StackContextId, ThreadTask,
    WASM_PAGE_BYTES, WasmHostIoPort, WasmMulticoreThreadsPolicy, WasmPageArenaManager,
    active_domain_threading_support, active_wasm_host_io_port,
    olang_rt_enable_wasm_multicore_threads, set_domain_threading_override,
    set_wasm_host_io_override, set_wasm_multicore_threads_enabled,
};
use olang_rt::value::RuntimeValue;
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, Wosize};

/// Exercises `<T as Clone>::clone` through a generic trait bound without `clippy::clone_on_copy`.
///
/// # Arguments
/// * `val` - Value to clone.
///
/// # Returns
/// Cloned `T`.
fn clone_via_bound<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Exercises `<T as Default>::default` through a generic trait bound.
///
/// # Returns
/// Default-constructed `T`.
fn default_via_bound<T: Default>() -> T {
    T::default()
}

/// Non-panicking assertion helper for `OlangResult<()>` tests.
///
/// # Arguments
/// * `cond` - Condition expected to evaluate to `true`.
/// * `msg` - Diagnostic failure message.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `!cond`.
fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::RuntimeFault {
            subsystem: "wasm_runtime_test",
            reason: msg.to_owned(),
        })
    }
}

/// Encodes a signed integer into tagged OCaml `RuntimeValue` `i64` bits.
///
/// # Arguments
/// * `n` - Signed 63-bit integer.
///
/// # Returns
/// Tagged `i64` word `(n << 1) | 1`.
const fn ti(n: i64) -> i64 {
    RuntimeValue::from_i64_wrapping(n).raw().cast_signed()
}

/// Converts a thin `extern "C"` function pointer to its `usize` code address without `as` casts.
///
/// # Arguments
/// * `func` - Thin function pointer (`size_of::<F>() == size_of::<usize>()`).
///
/// # Returns
/// Exposed numeric code address.
const fn fn_addr<F: Copy>(func: F) -> usize {
    const { assert!(size_of::<F>() == size_of::<usize>()) };
    // SAFETY: `F` is a thin function pointer with pointer-width size and alignment.
    unsafe { ptr::from_ref(&func).cast::<usize>().read() }
}

/// Allocates a C-heap `String_tag` block from `text` via `caml_copy_string`.
///
/// # Arguments
/// * `text` - ASCII/UTF-8 string literal without interior NUL bytes.
///
/// # Returns
/// Raw `i64` OCaml `RuntimeValue` bits.
fn mk_str(text: &str) -> i64 {
    let cs = CString::new(text).unwrap_or_default();
    // SAFETY: `cs.as_ptr()` is a valid NUL-terminated C string.
    unsafe { caml_copy_string(cs.as_ptr()) }
}

/// Invokes `olang_rt_stdlib_prim` for `prim` with `args`.
///
/// # Arguments
/// * `prim` - Runtime primitive name.
/// * `args` - Raw `i64` argument slice.
///
/// # Returns
/// Raw `i64` result word.
fn call_prim(prim: &str, args: &[i64]) -> i64 {
    olang_rt::ffi::program_entry::olang_rt_enable_all_subsystems();
    let p_str = mk_str(prim);
    let n = i64::try_from(args.len()).unwrap_or(0);
    // SAFETY: `p_str` is a live `String_tag` block and `args` spans `n` words.
    unsafe { olang_rt_stdlib_prim(p_str, n, args.as_ptr()) }
}

/// Verifies `AbiPtr64<T>` methods, derived/manual traits, and fixed 64-bit `CamlDomainState`/`CamlRootsBlock` offsets.
///
/// # Errors
/// Returns [`OlangError`] if any layout offset or pointer conversion invariant fails.
fn verify_abi_ptr64_and_fixed_domain_layout() -> OlangResult<()> {
    let null_p: AbiPtr64<u64> = AbiPtr64::default();
    let raw_p: AbiPtr64<u64> = AbiPtr64::from_raw_u64(0x1234_5678);
    let mut cell = 77_u64;
    let mut_p = AbiPtr64::from_mut_ptr(&raw mut cell);
    let const_p = AbiPtr64::from_const_ptr(&raw const cell);
    let cloned_p = clone_via_bound(&mut_p);
    let copied_p = mut_p;
    let mut set = HashSet::new();
    let _ = set.insert(mut_p);
    let _ = set.insert(null_p);
    let dbg = format!("{mut_p:?} {raw_p:?}");
    // SAFETY: `mut_p` and `const_p` wrap `&mut cell` on this stack frame.
    unsafe {
        mut_p.as_mut_ptr().write(88);
        ensure(const_p.as_const_ptr().read() == 88, "AbiPtr64 read/write")?;
    }
    ensure(
        null_p == AbiPtr64::null()
            && null_p.is_null()
            && !mut_p.is_null()
            && mut_p == const_p
            && cloned_p == copied_p
            && mut_p != null_p
            && raw_p.raw() == 0x1234_5678
            && raw_p.addr() == 0x1234_5678
            && AbiPtr64::<u8>::from_raw_u64(mut_p.raw()).addr() == mut_p.addr()
            && set.len() == 2
            && dbg.contains("AbiPtr64"),
        "AbiPtr64 traits and accessors",
    )?;
    let sim = SimulatedMemoryPort::new();
    let arena = sim.allocate_arena(4096, 16)?;
    let ds = CamlDomainState::from_minor_arena(DomainId(5), arena);
    ensure(
        ds.domain_id == 5
            && ds.domain_id_usize() == 5
            && ds.domain_id_typed() == DomainId(5)
            && core::mem::offset_of!(CamlDomainState, young_ptr) == OFFSET_YOUNG_PTR
            && core::mem::offset_of!(CamlDomainState, young_limit) == OFFSET_YOUNG_LIMIT
            && core::mem::offset_of!(CamlDomainState, young_start) == OFFSET_YOUNG_START
            && core::mem::offset_of!(CamlDomainState, young_end) == OFFSET_YOUNG_END
            && core::mem::offset_of!(CamlDomainState, current_stack) == OFFSET_CURRENT_STACK
            && core::mem::offset_of!(CamlDomainState, c_stack) == OFFSET_C_STACK
            && core::mem::offset_of!(CamlDomainState, exn_handler) == OFFSET_EXN_HANDLER
            && core::mem::offset_of!(CamlDomainState, dls_root) == OFFSET_DLS_ROOT
            && core::mem::offset_of!(CamlDomainState, remembered_set) == OFFSET_REMEMBERED_SET
            && core::mem::offset_of!(CamlDomainState, local_roots) == OFFSET_LOCAL_ROOTS
            && core::mem::offset_of!(CamlDomainState, domain_id) == OFFSET_DOMAIN_ID
            && size_of::<CamlRootsBlock>() == 64,
        "CamlDomainState & CamlRootsBlock fixed 64-bit offsets",
    )?;
    // SAFETY: Releasing `arena` allocated from `sim`.
    unsafe { sim.release_arena(arena) }
}

/// Verifies Wasm `OcamlRunparamConfig` defaults, fiber platform defaults, and 16-byte SIMD `Bigarray` allocation.
///
/// # Errors
/// Returns [`OlangError`] if any config or SIMD buffer check fails.
fn verify_wasm_config_and_simd_bigarray_buffers() -> OlangResult<()> {
    let def_w = OcamlRunparamConfig::DEFAULT_WASM;
    let plat = OcamlRunparamConfig::platform_default();
    let parsed = OcamlRunparamConfig::parse_with_default("s=128k,o=110", def_w);
    let env_none = OcamlRunparamConfig::from_env_pair_with_default(None, None, def_w);
    let env_pri =
        OcamlRunparamConfig::from_env_pair_with_default(Some("s=256k"), Some("s=64k"), def_w);
    let env_leg = OcamlRunparamConfig::from_env_pair_with_default(None, Some("i=16k"), def_w);
    ensure(
        DEFAULT_WASM_MINOR_HEAP_WORDS == 65_536
            && MinorHeapWords::DEFAULT_WASM.words() == 65_536
            && def_w.minor_heap.byte_len() == 524_288
            && plat.minor_heap.words() >= 65_536
            && parsed.minor_heap.words() == 131_072
            && env_none == def_w
            && env_pri.minor_heap.words() == 262_144
            && env_leg.major_slice.value() == 16_384
            && FiberSegmentSizing::platform_default() == FiberSegmentSizing::Dynamic2KiB
            && FiberSegmentSizing::platform_default().usable_bytes() == 2048
            && matches!(
                FiberGuardMode::platform_default(),
                FiberGuardMode::HardwareProtNone | FiberGuardMode::Unprotected
            ),
        "Wasm OcamlRunparamConfig and FiberStackPool defaults",
    )?;

    let (p0, cap0) = alloc_bigarray_buffer(0)?;
    let (p64, cap64) = alloc_bigarray_buffer(64)?;
    ensure(
        !p0.is_null()
            && cap0 == 1
            && p0.expose_provenance().trailing_zeros() >= 4
            && !p64.is_null()
            && cap64 == 64
            && p64.expose_provenance().trailing_zeros() >= 4
            && alloc_bigarray_buffer(usize::MAX).is_err()
            && alloc_bigarray_buffer(1_usize << 60).is_err(),
        "SIMD128 16-byte Bigarray allocator & error paths",
    )?;
    // SAFETY: `p0` and `p64` were allocated by `alloc_bigarray_buffer`; null and overflow layouts are safe no-ops.
    unsafe {
        free_bigarray_buffer(ptr::null_mut(), 16);
        free_bigarray_buffer(ptr::without_provenance_mut::<c_void>(16), usize::MAX);
        free_bigarray_buffer(p0, cap0);
        free_bigarray_buffer(p64, cap64);
    }
    Ok(())
}

/// Global linear-memory fixture used by `grow_from_thread_local_sim` callback in `WasmPageArenaManager` tests.
static GLOBAL_TEST_LINEAR_MEM: std::sync::OnceLock<SimulatedWasmLinearMemory> =
    std::sync::OnceLock::new();

/// Callback adapter forwarding `WasmMemoryGrowFn` requests to [`GLOBAL_TEST_LINEAR_MEM`].
///
/// # Arguments
/// * `delta_pages` - Requested `64 KiB` page count.
///
/// # Returns
/// Newly committed region base address, or `None` on simulated OOM.
fn grow_from_global_sim(delta_pages: usize) -> Option<usize> {
    GLOBAL_TEST_LINEAR_MEM
        .get_or_init(|| {
            SimulatedWasmLinearMemory::new(8).unwrap_or_else(|_| {
                // Unreachable for 8 pages (`512 KiB`), fallback 1 page.
                SimulatedWasmLinearMemory::new(1).unwrap_or_else(|_| std::process::abort())
            })
        })
        .grow(delta_pages)
}

/// Always-OOM `WasmMemoryGrowFn` returning `None`.
///
/// # Arguments
/// * `_delta_pages` - Requested page count.
///
/// # Returns
/// Always `None`.
const fn grow_always_oom(_delta_pages: usize) -> Option<usize> {
    None
}

/// Deliberately misaligned `WasmMemoryGrowFn` returning address `8` to cover post-grow alignment failure.
///
/// # Arguments
/// * `delta_pages` - Requested page count (`> 0` returns `Some(8)`).
///
/// # Returns
/// Misaligned address `Some(8)` when `delta_pages > 0`, else `None`.
const fn grow_misaligned(delta_pages: usize) -> Option<usize> {
    if delta_pages > 0 { Some(8) } else { None }
}

/// Exercises `SimulatedWasmLinearMemory` and `WasmPageArenaManager` (`BiBOP` carving, coalescing, resets, and errors).
///
/// # Errors
/// Returns [`OlangError`] if any linear-memory page carving, coalescing, or error branch fails.
fn verify_wasm_page_arena_manager_and_coalescing() -> OlangResult<()> {
    ensure(
        WASM_PAGE_BYTES == 65_536
            && SimulatedWasmLinearMemory::new(0).is_err()
            && SimulatedWasmLinearMemory::new(usize::MAX).is_err()
            && SimulatedWasmLinearMemory::new(usize::MAX / WASM_PAGE_BYTES).is_err()
            && SimulatedWasmLinearMemory::new(1_usize << 44).is_err(),
        "SimulatedWasmLinearMemory validation & overflow errors",
    )?;
    let local_sim = SimulatedWasmLinearMemory::new(2)?;
    let sim_dbg = format!("{local_sim:?}");
    ensure(
        (local_sim.base_addr() & (WASM_PAGE_BYTES - 1)) == 0
            && local_sim.committed_pages() == 0
            && local_sim.grow(usize::MAX).is_none()
            && local_sim.grow(3).is_none()
            && local_sim.grow(1).is_some()
            && local_sim.committed_pages() == 1
            && sim_dbg.contains("SimulatedWasmLinearMemory"),
        "SimulatedWasmLinearMemory grow & bounds",
    )?;

    let oom_mgr = WasmPageArenaManager::new(grow_always_oom);
    let mis_mgr = WasmPageArenaManager::new(grow_misaligned);
    ensure(
        oom_mgr.reserve_arena(0, 16).is_err()
            && oom_mgr.reserve_arena(usize::MAX, 8).is_err()
            && oom_mgr.reserve_arena(usize::MAX - 15, 131_072).is_err()
            && oom_mgr.reserve_arena(32_768, 32_768).is_err()
            && oom_mgr.allocate_arena(32_768, 32_768).is_err()
            && mis_mgr.reserve_arena(65_536, 65_536).is_err(),
        "WasmPageArenaManager validation, overflow, OOM, and misaligned-grow errors",
    )?;

    let _ = GLOBAL_TEST_LINEAR_MEM.set(SimulatedWasmLinearMemory::new(8)?);
    let mgr = WasmPageArenaManager::new(grow_from_global_sim);
    let mgr_dbg = format!("{mgr:?}");
    // Carve two `32 KiB` BiBOP slabs from a single `64 KiB` Wasm page with zero waste!
    let slab_a = mgr.allocate_arena(32_768, 32_768)?;
    let slab_b = mgr.allocate_arena(32_768, 32_768)?;
    let page_c = mgr.allocate_arena(65_536, 65_536)?;
    let page_d = mgr.allocate_arena(65_536, 65_536)?;
    ensure(
        mgr.grown_pages() == 3
            && mgr.free_range_count() == 0
            && mgr.free_bytes() == 0
            && mgr.active_region_count() == 4
            && mgr_dbg.contains("WasmPageArenaManager"),
        "2 BiBOP 32 KiB slabs fit in 1 Wasm 64 KiB page",
    )?;
    exercise_wasm_arena_coalesce_reset_and_major_heap(&mgr, slab_a, slab_b, page_c, page_d)
}

/// Exercises left/right/both-side free-range coalescing, prefix/suffix residual splitting, `reset_arena_pages`,
/// and `MajorHeap<WasmPageArenaManager>` over `mgr`.
///
/// # Arguments
/// * `mgr` - Active [`WasmPageArenaManager`].
/// * `slab_a` - First `32 KiB` arena `[0 .. 32 KiB)`.
/// * `slab_b` - Second `32 KiB` arena `[32 KiB .. 64 KiB)`.
/// * `page_c` - Third `64 KiB` arena `[64 KiB .. 128 KiB)`.
/// * `page_d` - Fourth `64 KiB` arena `[128 KiB .. 192 KiB)`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_wasm_arena_coalesce_reset_and_major_heap(
    mgr: &WasmPageArenaManager,
    slab_a: ArenaRegion,
    slab_b: ArenaRegion,
    page_c: ArenaRegion,
    page_d: ArenaRegion,
) -> OlangResult<()> {
    let null_reg = ArenaRegion::from_parts(ptr::null_mut(), 0, 8, ptr::null_mut(), 64, 0);
    let zero_len_reg = ArenaRegion::from_parts(slab_a.word_ptr(), 0, 8, slab_a.raw_base(), 0, 0);
    let wrong_len_reg = ArenaRegion::from_parts(slab_a.word_ptr(), 8, 8, slab_a.raw_base(), 16, 0);
    // SAFETY: Testing error guards, `reset_arena_pages`, and coalescing `release_arena` transitions.
    unsafe {
        slab_a.word_ptr().write(0xCAFE_BABE);
        mgr.reset_arena_pages(slab_a)?;
        ensure(
            slab_a.word_ptr().read() == 0 && mgr.reset_count() == 1,
            "reset_arena_pages zeroes memory",
        )?;
        ensure(
            mgr.release_arena(null_reg).is_err()
                && mgr.release_arena(zero_len_reg).is_err()
                && mgr.release_arena(wrong_len_reg).is_err()
                && mgr.reset_arena_pages(null_reg).is_err()
                && mgr.reset_arena_pages(zero_len_reg).is_err()
                && mgr.reset_arena_pages(wrong_len_reg).is_err(),
            "release/reset null, zero-len, and wrong-len guards",
        )?;

        // Free `slab_b` `[32K..64K)` and `page_d` `[128K..192K)` (non-adjacent -> 2 free ranges),
        // then free `page_c` `[64K..128K)` (coalesces BOTH left with `slab_b` and right with `page_d` -> `[32K..192K)`!).
        mgr.release_arena(slab_b)?;
        ensure(
            mgr.release_arena(slab_b).is_err() && mgr.reset_arena_pages(slab_b).is_err(),
            "double release & inactive reset rejected",
        )?;
        mgr.release_arena(page_d)?;
        ensure(mgr.free_range_count() == 2, "two disjoint free ranges")?;
        mgr.release_arena(page_c)?;
        ensure(
            mgr.free_range_count() == 1 && mgr.free_bytes() == 163_840,
            "three-way left+right coalescing into [32K..192K)",
        )?;

        // Request a `64 KiB`-aligned `64 KiB` block from `[32K..192K)`: leaves `[32K..64K)` prefix AND `[128K..192K)` suffix!
        let carved_mid = mgr.reserve_arena(65_536, 65_536)?;
        ensure(
            mgr.free_range_count() == 2 && mgr.grown_pages() == 3,
            "prefix + suffix residual splitting without growing pages",
        )?;
        // Request a `96 KiB` block (larger than either `32K` or `64K` free range -> skips free ranges and grows 2 pages!).
        let grown_big = mgr.reserve_arena(98_304, 32_768)?;
        mgr.release_arena(slab_a)?;
        mgr.release_arena(carved_mid)?;
        mgr.release_arena(grown_big)?;
    }

    let mut wasm_major = MajorHeap::new(WasmPageArenaManager::new(grow_from_global_sim));
    let blk = wasm_major.alloc_shr(Wosize::new(2)?, BlockTag::Structured(0), 1, None)?;
    // SAFETY: `wasm_major` owns all blocks allocated inside its `WasmPageArenaManager` slabs and `&[]` roots are valid.
    unsafe {
        let _ = wasm_major.major_slice(MajorSliceMode::Standard { work_budget: 1024 }, &[])?;
        let _ = wasm_major.major_slice(MajorSliceMode::Standard { work_budget: 1024 }, &[])?;
    }
    ensure(
        blk.is_block(),
        "MajorHeap runs cleanly over WasmPageArenaManager",
    )
}

/// Generates an exact-arity `extern "C"` test closure function summing all `i64` parameters.
macro_rules! define_sum_closure_fn {
    ($fn_name:ident ( $($arg:ident),+ )) => {
        const unsafe extern "C" fn $fn_name(
            _ds: *mut CamlDomainState,
            $($arg: i64),+
        ) -> i64 {
            let mut acc = 0_i64;
            $( acc = acc.saturating_add($arg >> 1); )+
            ti(acc)
        }
    };
}

/// Generates an exact-arity `extern "C"` test external C function summing all `i64` parameters.
macro_rules! define_sum_cext_fn {
    ($fn_name:ident ()) => {
        const unsafe extern "C" fn $fn_name() -> i64 {
            ti(777)
        }
    };
    ($fn_name:ident ( $($arg:ident),+ )) => {
        const unsafe extern "C" fn $fn_name( $($arg: i64),+ ) -> i64 {
            let mut acc = 0_i64;
            $( acc = acc.saturating_add($arg >> 1); )+
            ti(acc)
        }
    };
}

/// Instantiates `test_cl_1 .. test_cl_80` and returns `(arity, code_addr)` for all 80 exact closure arities.
macro_rules! build_80_closure_table {
    ( $( $arity:literal : $fn_name:ident [ $($arg:ident),+ ] ),+ $(,)? ) => {{
        $( define_sum_closure_fn!($fn_name ( $($arg),+ )); )+
        [ $( {
            let fp: unsafe extern "C" fn(*mut CamlDomainState, $(closure_ty_i64!($arg)),+) -> i64 = $fn_name;
            ($arity, fn_addr(fp))
        } ),+ ]
    }};
}

/// Maps any identifier token to `i64` in test function-pointer signatures.
macro_rules! closure_ty_i64 {
    ($id:ident) => {
        i64
    };
}

/// Instantiates `test_cext_0 .. test_cext_16` and returns `(arity, code_addr)` for all 17 C external arities.
macro_rules! build_17_cext_table {
    ( $( $arity:literal : $fn_name:ident [ $($arg:ident),* ] ),+ $(,)? ) => {{
        $( define_sum_cext_fn!($fn_name ( $($arg),* )); )+
        [ $( {
            let fp: unsafe extern "C" fn($(closure_ty_i64!($arg)),*) -> i64 = $fn_name;
            ($arity, fn_addr(fp))
        } ),+ ]
    }};
}

/// Returns the `(arity, code_addr)` table for arities `1..=40`.
///
/// # Returns
/// Fixed 40-element `(usize, usize)` array.
fn closure_table_1_to_40() -> [(usize, usize); 40] {
    build_80_closure_table! {
        1: cl01 [a0],
        2: cl02 [a0,a1],
        3: cl03 [a0,a1,a2],
        4: cl04 [a0,a1,a2,a3],
        5: cl05 [a0,a1,a2,a3,a4],
        6: cl06 [a0,a1,a2,a3,a4,a5],
        7: cl07 [a0,a1,a2,a3,a4,a5,a6],
        8: cl08 [a0,a1,a2,a3,a4,a5,a6,a7],
        9: cl09 [a0,a1,a2,a3,a4,a5,a6,a7,a8],
        10: cl10 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9],
        11: cl11 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10],
        12: cl12 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11],
        13: cl13 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12],
        14: cl14 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13],
        15: cl15 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14],
        16: cl16 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15],
        17: cl17 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16],
        18: cl18 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17],
        19: cl19 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18],
        20: cl20 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19],
        21: cl21 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20],
        22: cl22 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21],
        23: cl23 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22],
        24: cl24 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23],
        25: cl25 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24],
        26: cl26 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25],
        27: cl27 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26],
        28: cl28 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27],
        29: cl29 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28],
        30: cl30 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29],
        31: cl31 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30],
        32: cl32 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31],
        33: cl33 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32],
        34: cl34 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33],
        35: cl35 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34],
        36: cl36 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35],
        37: cl37 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36],
        38: cl38 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37],
        39: cl39 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38],
        40: cl40 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39],
    }
}

/// Returns the `(arity, code_addr)` table for arities `41..=80`.
///
/// # Returns
/// Fixed 40-element `(usize, usize)` array.
fn closure_table_41_to_80() -> [(usize, usize); 40] {
    build_80_closure_table! {
        41: cl41 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40],
        42: cl42 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41],
        43: cl43 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42],
        44: cl44 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43],
        45: cl45 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44],
        46: cl46 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45],
        47: cl47 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46],
        48: cl48 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47],
        49: cl49 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48],
        50: cl50 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49],
        51: cl51 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50],
        52: cl52 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51],
        53: cl53 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52],
        54: cl54 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53],
        55: cl55 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54],
        56: cl56 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55],
        57: cl57 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55,a56],
        58: cl58 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55,a56,a57],
        59: cl59 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55,a56,a57,a58],
        60: cl60 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55,a56,a57,a58,a59],
        61: cl61 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55,a56,a57,a58,a59,a60],
        62: cl62 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55,a56,a57,a58,a59,a60,a61],
        63: cl63 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55,a56,a57,a58,a59,a60,a61,a62],
        64: cl64 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55,a56,a57,a58,a59,a60,a61,a62,a63],
        65: cl65 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55,a56,a57,a58,a59,a60,a61,a62,a63,a64],
        66: cl66 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55,a56,a57,a58,a59,a60,a61,a62,a63,a64,a65],
        67: cl67 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55,a56,a57,a58,a59,a60,a61,a62,a63,a64,a65,a66],
        68: cl68 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55,a56,a57,a58,a59,a60,a61,a62,a63,a64,a65,a66,a67],
        69: cl69 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55,a56,a57,a58,a59,a60,a61,a62,a63,a64,a65,a66,a67,a68],
        70: cl70 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55,a56,a57,a58,a59,a60,a61,a62,a63,a64,a65,a66,a67,a68,a69],
        71: cl71 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55,a56,a57,a58,a59,a60,a61,a62,a63,a64,a65,a66,a67,a68,a69,a70],
        72: cl72 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55,a56,a57,a58,a59,a60,a61,a62,a63,a64,a65,a66,a67,a68,a69,a70,a71],
        73: cl73 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55,a56,a57,a58,a59,a60,a61,a62,a63,a64,a65,a66,a67,a68,a69,a70,a71,a72],
        74: cl74 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55,a56,a57,a58,a59,a60,a61,a62,a63,a64,a65,a66,a67,a68,a69,a70,a71,a72,a73],
        75: cl75 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55,a56,a57,a58,a59,a60,a61,a62,a63,a64,a65,a66,a67,a68,a69,a70,a71,a72,a73,a74],
        76: cl76 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55,a56,a57,a58,a59,a60,a61,a62,a63,a64,a65,a66,a67,a68,a69,a70,a71,a72,a73,a74,a75],
        77: cl77 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55,a56,a57,a58,a59,a60,a61,a62,a63,a64,a65,a66,a67,a68,a69,a70,a71,a72,a73,a74,a75,a76],
        78: cl78 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55,a56,a57,a58,a59,a60,a61,a62,a63,a64,a65,a66,a67,a68,a69,a70,a71,a72,a73,a74,a75,a76,a77],
        79: cl79 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55,a56,a57,a58,a59,a60,a61,a62,a63,a64,a65,a66,a67,a68,a69,a70,a71,a72,a73,a74,a75,a76,a77,a78],
        80: cl80 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32,a33,a34,a35,a36,a37,a38,a39,a40,a41,a42,a43,a44,a45,a46,a47,a48,a49,a50,a51,a52,a53,a54,a55,a56,a57,a58,a59,a60,a61,a62,a63,a64,a65,a66,a67,a68,a69,a70,a71,a72,a73,a74,a75,a76,a77,a78,a79],
    }
}

/// Returns the `(arity, code_addr)` table for C externals taking `0..=16` arguments.
///
/// # Returns
/// Fixed 17-element `(usize, usize)` array.
fn cext_table_0_to_16() -> [(usize, usize); 17] {
    build_17_cext_table! {
        0: cext00 [],
        1: cext01 [a0],
        2: cext02 [a0,a1],
        3: cext03 [a0,a1,a2],
        4: cext04 [a0,a1,a2,a3],
        5: cext05 [a0,a1,a2,a3,a4],
        6: cext06 [a0,a1,a2,a3,a4,a5],
        7: cext07 [a0,a1,a2,a3,a4,a5,a6],
        8: cext08 [a0,a1,a2,a3,a4,a5,a6,a7],
        9: cext09 [a0,a1,a2,a3,a4,a5,a6,a7,a8],
        10: cext10 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9],
        11: cext11 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10],
        12: cext12 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11],
        13: cext13 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12],
        14: cext14 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13],
        15: cext15 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14],
        16: cext16 [a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15],
    }
}

/// Exercises every single `1..=80` exact closure dispatch arm (plus `0`, `81`, null) and every `0..=16`
/// `olang_rt_c_call_gc` C-external arm (plus `-1`, `17`, null).
///
/// # Errors
/// Returns [`OlangError`] if any exact-arity call returns an unexpected sum.
fn verify_exact_arity_80_closures_and_16_c_externals() -> OlangResult<()> {
    // SAFETY: Allocating `Closure_tag` blocks and invoking `olang_rt_apply_n` / `olang_rt_c_call_gc`.
    unsafe {
        let ds = caml_domain_state_ptr();
        for &(arity, code_addr) in closure_table_1_to_40()
            .iter()
            .chain(closure_table_41_to_80().iter())
        {
            let arity_u64 = u64::try_from(arity).unwrap_or(1);
            let cl = from_c_val(caml_alloc_shr(2, u32::from(BlockTag::Closure.to_byte())));
            let code_u64 = u64::try_from(code_addr).unwrap_or(0);
            write_block_words_unchecked(cl, &[code_u64, (arity_u64 << 1) | 1]);
            let mut args = Vec::with_capacity(arity);
            let mut expected = 0_i64;
            for i in 1..=arity {
                let v = i64::try_from(i).unwrap_or(0);
                expected = expected.saturating_add(v);
                args.push(ti(v));
            }
            let out = olang_rt_apply_n(
                ds,
                cl.raw().cast_signed(),
                i64::try_from(arity).unwrap_or(0),
                args.as_ptr(),
            );
            ensure(out == ti(expected), "exact closure arity 1..=80 sum")?;
        }

        // Cover `code_addr == 0` and `arity == 81` (`> 80` raising `Invalid_argument`).
        let cl_null = from_c_val(caml_alloc_shr(2, u32::from(BlockTag::Closure.to_byte())));
        write_block_words_unchecked(cl_null, &[0, (1_u64 << 1) | 1]);
        let cl_81 = from_c_val(caml_alloc_shr(2, u32::from(BlockTag::Closure.to_byte())));
        let (_, addr1) = closure_table_1_to_40().first().copied().unwrap_or((1, 0));
        write_block_words_unchecked(
            cl_81,
            &[u64::try_from(addr1).unwrap_or(0), (81_u64 << 1) | 1],
        );
        let args81 = [ti(1); 81];
        let null_exn = catch_caml_exception(|| {
            let _ = olang_rt_apply_n(ds, cl_null.raw().cast_signed(), 1, args81.as_ptr());
            RuntimeValue::UNIT
        });
        let wide_exn = catch_caml_exception(|| {
            let _ = olang_rt_apply_n(ds, cl_81.raw().cast_signed(), 81, args81.as_ptr());
            RuntimeValue::UNIT
        });
        ensure(
            matches!(null_exn, ArchCatchOutcome::Raised(_))
                && matches!(wide_exn, ArchCatchOutcome::Raised(_)),
            "null code_addr and >80 closure raise Invalid_argument",
        )?;

        for &(arity, c_addr) in &cext_table_0_to_16() {
            let mut args = Vec::with_capacity(arity);
            let mut expected = 0_i64;
            for i in 1..=arity {
                let v = i64::try_from(i).unwrap_or(0);
                expected = expected.saturating_add(v);
                args.push(ti(v));
            }
            let fn_ptr = ptr::with_exposed_provenance::<c_void>(c_addr);
            let out =
                olang_rt_c_call_gc(ds, fn_ptr, i64::try_from(arity).unwrap_or(0), args.as_ptr());
            let want = if arity == 0 { ti(777) } else { ti(expected) };
            ensure(out == want, "exact c_call_gc arity 0..=16")?;
        }
        let (_, addr0) = cext_table_0_to_16().first().copied().unwrap_or((0, 0));
        let p0 = ptr::with_exposed_provenance::<c_void>(addr0);
        let args17 = [ti(1); 17];
        let c_null_exn = catch_caml_exception(|| {
            let _ = olang_rt_c_call_gc(ds, ptr::null(), 1, args17.as_ptr());
            RuntimeValue::UNIT
        });
        let c_neg_exn = catch_caml_exception(|| {
            let _ = olang_rt_c_call_gc(ds, p0, -1, args17.as_ptr());
            RuntimeValue::UNIT
        });
        let c_wide_exn = catch_caml_exception(|| {
            let _ = olang_rt_c_call_gc(ds, p0, 17, args17.as_ptr());
            RuntimeValue::UNIT
        });
        ensure(
            matches!(c_null_exn, ArchCatchOutcome::Raised(_))
                && matches!(c_neg_exn, ArchCatchOutcome::Raised(_))
                && matches!(c_wide_exn, ArchCatchOutcome::Raised(_)),
            "c_call_gc null, negative, and >16 raise Invalid_argument",
        )
    }
}

/// Yielding fiber body rooting a young value in a `CamlRootsBlock` across `%perform` for `ExactShadowStackActive` GC.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `_arg` - Unused input word.
///
/// # Returns
/// Field 0 of the promoted young tuple after resumption.
unsafe extern "C" fn exact_shadow_fiber_body(ds: *mut CamlDomainState, _arg: i64) -> i64 {
    // SAFETY: Allocating young block, rooting in `CamlRootsBlock`, yielding via `olang_rt_perform`, and reading back.
    unsafe {
        let y_fib = from_c_val(caml_alloc_small(1, 0));
        write_block_words_unchecked(y_fib, &[ti(919).cast_unsigned()]);
        let mut slot = y_fib.raw();
        let head = caml_local_roots_ptr();
        let prev = *head;
        let mut frame = CamlRootsBlock {
            next: prev,
            ntables: 1,
            nitems: 1,
            tables: [
                AbiPtr64::from_mut_ptr(&raw mut slot),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
            ],
        };
        *head = AbiPtr64::from_mut_ptr(&raw mut frame);
        let _ = olang_rt_perform(ds.cast::<c_void>(), ti(1));
        *head = prev;
        let p = ptr::with_exposed_provenance::<u64>(usize::try_from(slot).unwrap_or(0));
        p.read().cast_signed()
    }
}

/// Identity unary closure (`fun x -> x`) used when resuming suspended continuations.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `x` - Value word.
///
/// # Returns
/// `x` unchanged.
const unsafe extern "C" fn cl_identity(_ds: *mut CamlDomainState, x: i64) -> i64 {
    x
}

/// Exercises `ShadowStackRootMode`, `StackMapArch::{Wasm32, Wasm64}`, `Infix_tag` closure GC loops,
/// and `olang_rt_enable_exact_shadow_stack_gc()` across minor and full-major GC cycles.
///
/// # Errors
/// Returns [`OlangError`] if any `ExactShadowStackActive` promotion or `Infix_tag` scan check fails.
fn verify_exact_shadow_stack_gc_and_infix_closure_scans() -> OlangResult<()> {
    let m_def = ShadowStackRootMode::default();
    let m_con = ShadowStackRootMode::ConservativeFallback;
    let m_ex = ShadowStackRootMode::ExactShadowStackActive;
    let mut m_set = HashSet::new();
    let _ = m_set.insert(clone_via_bound(&m_con));
    let _ = m_set.insert(m_ex);
    let regs32 = DwarfUnwindRegs::from_live_seed(StackMapArch::Wasm32, 0x100, 0x200, 0x300, 0);
    let regs64 = DwarfUnwindRegs::from_live_seed(StackMapArch::Wasm64, 0x100, 0x200, 0x300, 0);
    let ft = FrametableRegistry::new();
    ft.set_shadow_stack_root_mode(m_ex);
    ensure(
        m_def == ShadowStackRootMode::target_default()
            && !m_con.is_exact()
            && m_ex.is_exact()
            && m_set.len() == 2
            && !format!("{m_ex:?} {regs32:?} {regs64:?}").is_empty()
            && ft.is_exact_shadow_stack_mode()
            && ft.shadow_stack_root_mode() == m_ex
            && StackMapArch::Wasm32.sp_dwarf_reg() == 7
            && StackMapArch::Wasm64.fp_dwarf_reg() == 6
            && !StackMapArch::Wasm32.is_callee_saved_reg(19)
            && !StackMapArch::Wasm64.is_callee_saved_reg(12)
            && StackMapArch::Wasm32.encode_csr_mask(&[6, 12]) == 0
            && StackMapArch::Wasm64.decode_csr_mask(1 << 6) == vec![6],
        "ShadowStackRootMode & StackMapArch::Wasm32/Wasm64 traits and helpers",
    )?;
    ft.set_shadow_stack_root_mode(m_con);
    ensure(
        ft.shadow_stack_root_mode() == m_con,
        "reset FrametableRegistry mode",
    )?;

    let infix_hdr = GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix).raw();
    // SAFETY: Testing conservative + `ExactShadowStackActive` minor & major GC over `Infix_tag` closures and fibers.
    unsafe {
        let _ = caml_domain_state_ptr();
        // 1. Conservative minor GC over a `MajorHeap` `Closure_tag` containing an interior `Infix_tag` header:
        let cl_cons = from_c_val(caml_alloc_shr(5, u32::from(BlockTag::Closure.to_byte())));
        let y_cons = caml_alloc_small(1, 0);
        write_block_words_unchecked(from_c_val(y_cons), &[ti(404).cast_unsigned()]);
        write_block_words_unchecked(cl_cons, &[0x1111, 3, infix_hdr, 0x2222, 3]);
        caml_modify(cl_cons.as_block_ptr()?.add(4).cast::<i64>(), y_cons);
        let mut cons_root = cl_cons.raw();
        let head = caml_local_roots_ptr();
        let prev0 = *head;
        let mut frame0 = CamlRootsBlock {
            next: prev0,
            ntables: 1,
            nitems: 1,
            tables: [
                AbiPtr64::from_mut_ptr(&raw mut cons_root),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
            ],
        };
        *head = AbiPtr64::from_mut_ptr(&raw mut frame0);
        promote_current_domain_minor()?;
        *head = prev0;

        // 2. Enable `ExactShadowStackActive` and exercise suspended fiber + dirty `Infix_tag` closure across minor & major GC!
        olang_rt_enable_exact_shadow_stack_gc();
        let res = run_exact_shadow_gc_cycle(infix_hdr);
        olang_rt_set_shadow_stack_root_mode(ShadowStackRootMode::ConservativeFallback);
        res
    }
}

/// Runs minor + full-major GC while `ExactShadowStackActive` is enabled, verifying promotion of rooted
/// young blocks, dirty `Infix_tag` closure fields, and suspended continuation `local_roots`.
///
/// # Arguments
/// * `infix_hdr` - Encoded `Infix_tag` interior header word.
///
/// # Errors
/// Returns [`OlangError`] on failure.
///
/// # Safety
/// Must be called on an attached runtime thread domain; caller restores `ConservativeFallback`.
unsafe fn run_exact_shadow_gc_cycle(infix_hdr: u64) -> OlangResult<()> {
    // SAFETY: All heap allocations are rooted in `CamlRootsBlock` across `caml_gc_minor` and `caml_gc_full_major`.
    unsafe {
        let fib_fp: unsafe extern "C" fn(*mut CamlDomainState, i64) -> i64 =
            exact_shadow_fiber_body;
        let id_fp: unsafe extern "C" fn(*mut CamlDomainState, i64) -> i64 = cl_identity;
        let fib_fn_addr = u64::try_from(fn_addr(fib_fp)).unwrap_or(0);
        let id_fn_addr = u64::try_from(fn_addr(id_fp)).unwrap_or(0);
        let cl_fib = from_c_val(caml_alloc_shr(2, u32::from(BlockTag::Closure.to_byte())));
        write_block_words_unchecked(cl_fib, &[fib_fn_addr, 3]);
        let cl_id = from_c_val(caml_alloc_shr(2, u32::from(BlockTag::Closure.to_byte())));
        write_block_words_unchecked(cl_id, &[id_fn_addr, 3]);

        let cont0 = olang_rt_alloc_stack(1, 1, 1);
        let k_susp = olang_rt_runstack(cont0, cl_fib.raw().cast_signed(), 1);

        let y_dirty = from_c_val(caml_alloc_small(1, 0));
        write_block_words_unchecked(y_dirty, &[ti(515).cast_unsigned()]);
        let dirty_infix_cl = from_c_val(caml_alloc_shr(5, u32::from(BlockTag::Closure.to_byte())));
        write_block_words_unchecked(
            dirty_infix_cl,
            &[0x3333, 3, infix_hdr, 0x4444, y_dirty.raw()],
        );

        let mut roots_arr = [k_susp.cast_unsigned(), cl_id.raw(), dirty_infix_cl.raw()];
        let head = caml_local_roots_ptr();
        let prev = *head;
        let mut frame = CamlRootsBlock {
            next: prev,
            ntables: 1,
            nitems: 3,
            tables: [
                AbiPtr64::from_mut_ptr(roots_arr.as_mut_ptr()),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
            ],
        };
        *head = AbiPtr64::from_mut_ptr(&raw mut frame);
        let _ = call_prim("caml_gc_minor", &[]);
        let _ = call_prim("caml_gc_full_major", &[]);
        *head = prev;

        let [k_u, id_u, dcl_u] = roots_arr;
        let resumed = call_prim("%resume", &[k_u.cast_signed(), id_u.cast_signed(), ti(0)]);
        let promoted_child = RuntimeValue::from_raw(dcl_u).read_field(4)?.read_field(0)?;
        ensure(
            resumed == ti(919) && promoted_child.raw().cast_signed() == ti(515),
            "ExactShadowStackActive minor + major GC preserved fiber & Infix_tag closure roots",
        )
    }
}

/// Counter recording invocations of `test_native_wasm_throw_hook`.
static THROW_HOOK_LAST_PAYLOAD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Simulated native Wasm EH `try_table` trampoline returning `0` when `arg < 100`, or `1` (`Raised`) otherwise.
///
/// # Arguments
/// * `_jmp_ctx` - Active `MachineContext` pointer.
/// * `body` - Body function pointer.
/// * `arg` - Body argument.
/// * `out_payload` - Output `u64` slot.
///
/// # Returns
/// `0` on normal return or `1` on simulated Wasm tag catch.
///
/// # Safety
/// `out_payload` must be a valid writable `*mut u64`.
unsafe extern "C" fn test_native_wasm_try_hook(
    _jmp_ctx: *mut MachineContext,
    body: WasmTryBodyFn,
    arg: usize,
    out_payload: *mut u64,
) -> i32 {
    if arg >= 100 {
        // SAFETY: `out_payload` is stack-pinned in `wasm_eh_try_call`.
        unsafe { out_payload.write(u64::try_from(arg).unwrap_or(0) ^ 0xBEEF) };
        1
    } else {
        let res = body(arg);
        // SAFETY: `out_payload` is stack-pinned in `wasm_eh_try_call`.
        unsafe { out_payload.write(res) };
        0
    }
}

/// Simulated native Wasm EH `throw $__olang_caml_exn` trampoline recording `raised_payload`.
///
/// # Arguments
/// * `_jmp_ctx` - Active `MachineContext` pointer.
/// * `raised_payload` - Raised exception packet bits.
///
/// # Safety
/// Lock-free atomic store.
unsafe extern "C" fn test_native_wasm_throw_hook(
    _jmp_ctx: *const MachineContext,
    raised_payload: u64,
) {
    THROW_HOOK_LAST_PAYLOAD.store(raised_payload, std::sync::atomic::Ordering::SeqCst);
}

/// Normal `WasmTryBodyFn` doubling `arg`.
///
/// # Arguments
/// * `arg` - Input word.
///
/// # Returns
/// `arg * 2` as `u64`.
extern "C" fn wasm_try_body_normal(arg: usize) -> u64 {
    u64::try_from(arg).unwrap_or(0).saturating_mul(2)
}

/// Unwinding `WasmTryBodyFn` invoking `wasm_eh_begin_unwind` on the `*mut MachineContext` passed via `ctx_addr`.
///
/// # Arguments
/// * `ctx_addr` - Exposed address of the enclosing `MachineContext`.
///
/// # Returns
/// `0` after arming Asyncify/portable unwind state.
extern "C" fn wasm_try_body_unwind(ctx_addr: usize) -> u64 {
    let ctx_ptr = ptr::with_exposed_provenance::<MachineContext>(ctx_addr);
    // SAFETY: `ctx_ptr` points to the enclosing `MachineContext` in `verify_wasm_eh_trampolines_and_asyncify_unwind`.
    unsafe {
        wasm_eh_begin_unwind(ctx_ptr, 0xCAFE_7777, active_wasm_eh_asyncify_vtable());
    }
    0
}

/// Exercises `WasmEhMode`, `olang_rt_register_wasm_eh_*`, `wasm_eh_try_call`, and `wasm_eh_begin_unwind`.
///
/// # Errors
/// Returns [`OlangError`] if any native Wasm EH hook or Asyncify unwind state transition fails.
fn verify_wasm_eh_trampolines_and_asyncify_unwind() -> OlangResult<()> {
    SimulatedAsyncifyBackend::reset();
    olang_rt_register_wasm_eh_trampoline(None);
    olang_rt_register_wasm_eh_throw_trampoline(None);
    olang_rt_register_wasm_eh_asyncify_vtable(None);

    let m0 = WasmEhMode::default();
    let m1 = WasmEhMode::NativeWasmTag;
    let mut eh_set = HashSet::new();
    let _ = eh_set.insert(clone_via_bound(&m0));
    let _ = eh_set.insert(m1);
    ensure(
        m0 == WasmEhMode::AsyncifyUnwind
            && active_wasm_eh_mode() == WasmEhMode::AsyncifyUnwind
            && active_wasm_eh_asyncify_vtable().is_none()
            && eh_set.len() == 2
            && !format!("{m0:?} {m1:?}").is_empty(),
        "WasmEhMode traits & initial state",
    )?;

    let mut ctx = MachineContext::zeroed();
    let ctx_addr = (&raw mut ctx).expose_provenance();
    // SAFETY: Exercising null `jmp_ctx`, portable fallback, Asyncify unwind, and native Wasm EH hooks.
    unsafe {
        let null_ret = wasm_eh_try_call(ptr::null_mut(), wasm_try_body_normal, 21, None);
        wasm_eh_begin_unwind(
            ptr::null(),
            0x1111,
            Some(SimulatedAsyncifyBackend::vtable()),
        );
        let port_ok = wasm_eh_try_call(&raw mut ctx, wasm_try_body_normal, 15, None);
        let port_exn = wasm_eh_try_call(&raw mut ctx, wasm_try_body_unwind, ctx_addr, None);

        let vt = SimulatedAsyncifyBackend::vtable();
        olang_rt_register_wasm_eh_asyncify_vtable(Some(vt));
        ensure(
            active_wasm_eh_asyncify_vtable().is_some(),
            "asyncify vtable registered",
        )?;
        let as_ok = wasm_eh_try_call(&raw mut ctx, wasm_try_body_normal, 9, Some(vt));
        let as_exn = wasm_eh_try_call(&raw mut ctx, wasm_try_body_unwind, ctx_addr, Some(vt));
        ensure(
            SimulatedAsyncifyBackend::current_state() == AsyncifyState::Normal
                && null_ret == ArchCatchOutcome::Returned(42)
                && port_ok == ArchCatchOutcome::Returned(30)
                && port_exn == ArchCatchOutcome::Raised(0xCAFE_7777)
                && as_ok == ArchCatchOutcome::Returned(18)
                && as_exn == ArchCatchOutcome::Raised(0xCAFE_7777),
            "portable & Asyncify wasm_eh_try_call outcomes",
        )?;

        olang_rt_register_wasm_eh_trampoline(Some(test_native_wasm_try_hook));
        olang_rt_register_wasm_eh_throw_trampoline(Some(test_native_wasm_throw_hook));
        ensure(
            active_wasm_eh_mode() == WasmEhMode::NativeWasmTag,
            "NativeWasmTag active",
        )?;
        let nat_ok = wasm_eh_try_call(&raw mut ctx, wasm_try_body_normal, 12, None);
        let nat_exn = wasm_eh_try_call(&raw mut ctx, wasm_try_body_normal, 128, None);
        wasm_eh_begin_unwind(&raw const ctx, 0xABCD_EF01, None);
        ensure(
            nat_ok == ArchCatchOutcome::Returned(24)
                && nat_exn == ArchCatchOutcome::Raised(128 ^ 0xBEEF)
                && THROW_HOOK_LAST_PAYLOAD.load(std::sync::atomic::Ordering::SeqCst) == 0xABCD_EF01,
            "NativeWasmTag try_hook and throw_hook outcomes",
        )?;
    }

    olang_rt_register_wasm_eh_trampoline(None);
    olang_rt_register_wasm_eh_throw_trampoline(None);
    olang_rt_register_wasm_eh_asyncify_vtable(None);
    SimulatedAsyncifyBackend::reset();
    Ok(())
}

/// Dummy `FiberEntryFn` aborting if ever invoked directly outside simulated schedulers.
///
/// # Arguments
/// * `_arg` - Unused fiber argument.
extern "C" fn dummy_wasm_fiber_entry(_arg: usize) -> ! {
    std::process::abort()
}

/// Exercises `AsyncifyHeader`, `AsyncifyState`, `AsyncifyStackPartition`, `SimulatedAsyncifyBackend`,
/// and every state-machine branch of `AsyncifyFiberScheduler`.
///
/// # Errors
/// Returns [`OlangError`] if any Asyncify fiber scheduler transition or error guard fails.
fn verify_asyncify_fiber_scheduler_all_branches() -> OlangResult<()> {
    SimulatedAsyncifyBackend::reset();
    let hdr_def = AsyncifyHeader::default();
    let st_def = AsyncifyState::default();
    let mut h_set = HashSet::new();
    let _ = h_set.insert(clone_via_bound(&hdr_def));
    let mut s_set = HashSet::new();
    let _ = s_set.insert(clone_via_bound(&st_def));
    let sim_be = clone_via_bound(&default_via_bound::<SimulatedAsyncifyBackend>());
    ensure(
        st_def == AsyncifyState::Normal
            && AsyncifyState::from_raw(0) == AsyncifyState::Normal
            && AsyncifyState::from_raw(1) == AsyncifyState::Unwinding
            && AsyncifyState::from_raw(2) == AsyncifyState::Rewinding
            && AsyncifyState::from_raw(99) == AsyncifyState::Normal
            && AsyncifyState::Normal.to_raw() == 0
            && AsyncifyState::Unwinding.to_raw() == 1
            && AsyncifyState::Rewinding.to_raw() == 2
            && sim_be == SimulatedAsyncifyBackend
            && h_set.len() == 1
            && s_set.len() == 1
            && AsyncifyStackPartition::carve(0, MIN_FIBER_STACK_BYTES).is_err(),
        "AsyncifyState, AsyncifyHeader, and carve error bounds",
    )?;

    let vt = SimulatedAsyncifyBackend::vtable();
    // SAFETY: Exercising null and non-null `AsyncifyHeader` pointers on `SimulatedAsyncifyBackend`.
    unsafe {
        (vt.start_unwind)(ptr::null_mut());
        (vt.stop_unwind)();
        (vt.start_rewind)(ptr::null_mut());
        (vt.stop_rewind)();
    }

    let mem = SimulatedMemoryPort::new();
    let arena = mem.allocate_arena(65_536, 16)?;
    let part = AsyncifyStackPartition::carve(arena.raw_base().expose_provenance(), 65_536)?;
    let mut p_set = HashSet::new();
    let _ = p_set.insert(clone_via_bound(&part));
    ensure(
        p_set.len() == 1
            && !format!("{hdr_def:?} {st_def:?} {part:?} {vt:?} {sim_be:?}").is_empty(),
        "AsyncifyStackPartition traits",
    )?;

    let uninit_sched = AsyncifyFiberScheduler::new();
    let r0 = uninit_sched.create_root_context()?;
    let c0 =
        uninit_sched.init_stack_context(arena.raw_base(), 65_536, dummy_wasm_fiber_entry, 7)?;
    // SAFETY: Testing missing-vtable error branches on `uninit_sched`.
    unsafe {
        ensure(
            uninit_sched.switch_stacks(r0, r0).is_err()
                && uninit_sched.switch_stacks(r0, c0).is_err()
                && uninit_sched.prepare_return_to_context(r0).is_err()
                && uninit_sched.poll_trampoline_step().is_err(),
            "AsyncifyFiberScheduler unconfigured vtable guards",
        )?;
    }
    uninit_sched.set_vtable(Some(vt));
    exercise_asyncify_scheduler_transitions(&mem, arena, vt)
}

/// Drives full `Normal -> Unwinding -> StartChild -> RewindSuspended -> Rewinding` and error transitions
/// on [`AsyncifyFiberScheduler`].
///
/// # Arguments
/// * `mem` - Backing [`SimulatedMemoryPort`].
/// * `arena` - `64 KiB` 16-byte-aligned fiber stack arena.
/// * `vt` - Simulated [`olang_rt::arch::wasm_fiber::AsyncifyVtable`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_asyncify_scheduler_transitions(
    mem: &SimulatedMemoryPort,
    arena: ArenaRegion,
    vt: olang_rt::arch::wasm_fiber::AsyncifyVtable,
) -> OlangResult<()> {
    SimulatedAsyncifyBackend::reset();
    let sched = AsyncifyFiberScheduler::with_vtable(vt);
    let root = sched.create_root_context()?;
    ensure(
        sched
            .init_stack_context(ptr::null_mut(), 64, dummy_wasm_fiber_entry, 0)
            .is_err()
            && sched.partition_of(root).is_none()
            && sched.saved_sp(root).is_none()
            && sched.update_saved_sp(StackContextId(999), 16).is_err()
            && matches!(
                sched.poll_trampoline_step()?,
                AsyncifyTrampolineAction::Idle
            ),
        "AsyncifyFiberScheduler initial queries & Idle trampoline",
    )?;
    let child = sched.init_stack_context(arena.raw_base(), 65_536, dummy_wasm_fiber_entry, 55)?;
    let ghost = sched.init_stack_context(arena.raw_base(), 65_536, dummy_wasm_fiber_entry, 66)?;
    sched.update_saved_sp(child, 0x8000)?;
    ensure(
        sched.partition_of(child).is_some()
            && sched.saved_sp(child) == Some(0x8000)
            && !format!("{sched:?}").is_empty(),
        "child partition & saved_sp",
    )?;

    // SAFETY: Exercising full Asyncify unwind/trampoline/rewind cycle and all error branches.
    unsafe {
        ensure(
            sched.switch_stacks(root, StackContextId(999)).is_err()
                && sched.switch_stacks(StackContextId(999), child).is_err()
                && sched
                    .prepare_return_to_context(StackContextId(999))
                    .is_err(),
            "unknown source/target guards",
        )?;
        sched.switch_stacks(root, child)?;
        ensure(
            sched.switch_stacks(child, root).is_err(),
            "switch_stacks while already Unwinding rejected",
        )?;
        let step1 = sched.poll_trampoline_step()?;
        ensure(
            matches!(step1, AsyncifyTrampolineAction::StartChild { arg: 55, .. })
                && !format!("{step1:?}").is_empty(),
            "first trampoline poll starts unstarted child",
        )?;

        // Suspend child back to root (exercises `ensure_header_addr` cached non-zero path on root & child!):
        let ret_hdr = sched.prepare_return_to_context(root)?;
        let (active_hdr, transitions) = SimulatedAsyncifyBackend::snapshot_metrics();
        ensure(
            ret_hdr == active_hdr && transitions >= 2,
            "prepare_return_to_context unwinds",
        )?;
        let step2 = sched.poll_trampoline_step()?;
        ensure(
            matches!(step2, AsyncifyTrampolineAction::RewindSuspended { ctx, .. } if ctx == root)
                && SimulatedAsyncifyBackend::current_state() == AsyncifyState::Rewinding,
            "second trampoline poll starts rewinding suspended root",
        )?;
        sched.switch_stacks(root, child)?;
        ensure(
            SimulatedAsyncifyBackend::current_state() == AsyncifyState::Normal,
            "switch_stacks in Rewinding stops rewind",
        )?;

        // Destroyed-target error during `poll_trampoline_step` and destroyed-source error during `Rewinding`:
        sched.switch_stacks(root, ghost)?;
        sched.destroy_context(ghost)?;
        ensure(
            sched.destroy_context(ghost).is_err() && sched.poll_trampoline_step().is_err(),
            "destroyed pending target & double destroy rejected",
        )?;
        SimulatedAsyncifyBackend::set_state(AsyncifyState::Rewinding);
        ensure(
            sched.switch_stacks(StackContextId(888), root).is_err(),
            "rewinding unknown source context rejected",
        )?;
        SimulatedAsyncifyBackend::reset();
        sched.destroy_context(child)?;
        sched.destroy_context(root)?;
        mem.release_arena(arena)
    }
}

/// Exercises `WasmFxContRef`, `WasmFxResumeOutcome`, and direct `SimulatedWasmFxBackend` operations.
///
/// # Errors
/// Returns [`OlangError`] if any `WasmFX` typed-continuation primitive check fails.
fn verify_wasmfx_port_primitives() -> OlangResult<()> {
    let r_def = WasmFxContRef::default();
    let r_two = WasmFxContRef(2);
    let out_ret = WasmFxResumeOutcome::Returned(42);
    let out_sus = WasmFxResumeOutcome::Suspended {
        tag_id: 7,
        payload: 99,
        next_cont: r_two,
    };
    let mut fx_set = HashSet::new();
    let _ = fx_set.insert(clone_via_bound(&r_def));
    let _ = fx_set.insert(r_two);
    let mut outcomes_seen = HashSet::new();
    let _ = outcomes_seen.insert(clone_via_bound(&out_ret));
    let _ = outcomes_seen.insert(out_sus);
    ensure(
        r_def < r_two
            && fx_set.len() == 2
            && outcomes_seen.len() == 2
            && !format!("{r_def:?} {out_ret:?} {out_sus:?}").is_empty(),
        "WasmFxContRef & WasmFxResumeOutcome traits",
    )?;

    let sim_fx = SimulatedWasmFxBackend::new();
    ensure(
        sim_fx.cont_suspend(7, 123).is_err(),
        "unhandled cont_suspend",
    )?;
    sim_fx.set_suspend_reply(Some(888));
    ensure(
        sim_fx.cont_suspend(7, 123)? == 888
            && sim_fx.cont_resume(WasmFxContRef(999), 7).is_err()
            && sim_fx.cont_drop(WasmFxContRef(999)).is_err(),
        "SimulatedWasmFxBackend suspend reply & unknown cont errors",
    )?;
    let c_direct = sim_fx.cont_new(dummy_wasm_fiber_entry, 10)?;
    let _ = sim_fx.cont_resume(c_direct, 7)?;
    ensure(
        sim_fx.cont_resume(c_direct, 7).is_err(),
        "already consumed cont_resume",
    )
}

/// Exercises `WasmFxContRef`, `WasmFxResumeOutcome`, `SimulatedWasmFxBackend`, and `WasmFxFiberScheduler`.
///
/// # Errors
/// Returns [`OlangError`] if any `WasmFX` typed-continuation port or scheduler check fails.
fn verify_wasmfx_continuation_scheduler_all_branches() -> OlangResult<()> {
    verify_wasmfx_port_primitives()?;

    let mem = SimulatedMemoryPort::new();
    let arena = mem.allocate_arena(65_536, 16)?;
    let sched = WasmFxFiberScheduler::new(SimulatedWasmFxBackend::new(), 7);
    let root = sched.create_root_context()?;
    sched.port().script_fail_next_new();
    ensure(
        sched
            .init_stack_context(ptr::null_mut(), 64, dummy_wasm_fiber_entry, 0)
            .is_err()
            && sched
                .init_stack_context(arena.raw_base(), 65_536, dummy_wasm_fiber_entry, 1)
                .is_err()
            && sched.saved_sp(root).is_none()
            && sched.last_outcome().is_none()
            && !format!("{sched:?}").is_empty(),
        "WasmFxFiberScheduler init_stack_context guards",
    )?;

    let child = sched.init_stack_context(arena.raw_base(), 65_536, dummy_wasm_fiber_entry, 77)?;
    let bad_tag_child =
        sched.init_stack_context(arena.raw_base(), 65_536, dummy_wasm_fiber_entry, 11)?;
    let drop_err_child =
        sched.init_stack_context(arena.raw_base(), 65_536, dummy_wasm_fiber_entry, 22)?;
    ensure(sched.saved_sp(child).is_some(), "WasmFx child saved_sp")?;

    // SAFETY: Exercising WasmFX `switch_stacks` (suspend, resume return, root switch, tag mismatch) & `destroy_context`.
    unsafe {
        ensure(
            sched.switch_stacks(root, root).is_err()
                && sched.switch_stacks(StackContextId(999), child).is_err()
                && sched.switch_stacks(root, StackContextId(999)).is_err(),
            "WasmFx switch_stacks validation guards",
        )?;
        sched.port().script_next_suspend(7, 0xFACE);
        sched.switch_stacks(root, child)?;
        ensure(
            matches!(
                sched.last_outcome(),
                Some(WasmFxResumeOutcome::Suspended {
                    payload: 0xFACE,
                    ..
                })
            ),
            "WasmFx switch_stacks suspended outcome",
        )?;
        sched.switch_stacks(child, root)?;
        sched.switch_stacks(root, child)?;
        ensure(
            sched.last_outcome() == Some(WasmFxResumeOutcome::Returned(77)),
            "WasmFx switch_stacks resumed return outcome",
        )?;

        sched.port().script_next_suspend(99, 0);
        ensure(
            sched.switch_stacks(root, bad_tag_child).is_err(),
            "WasmFx unhandled tag mismatch error",
        )?;
        // Drop `drop_err_child`'s underlying continuation ref early (`WasmFxContRef(3)`) so `destroy_context` hits `cont_drop` `Err`!
        let _ = sched.port().cont_drop(WasmFxContRef(3));
        ensure(
            sched.destroy_context(StackContextId(999)).is_err()
                && sched.destroy_context(drop_err_child).is_err(),
            "WasmFx destroy_context unknown & cont_drop error branches",
        )?;
        let fresh_child =
            sched.init_stack_context(arena.raw_base(), 65_536, dummy_wasm_fiber_entry, 33)?;
        sched.destroy_context(fresh_child)?;
        sched.destroy_context(bad_tag_child)?;
        sched.destroy_context(child)?;
        sched.destroy_context(root)?;
        mem.release_arena(arena)
    }
}

/// Entrypoint raising an uncaught `Failure("wasm_boom")` inside `olang_rt_run_main` to test `"olang_host"` `stderr`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
///
/// # Returns
/// Never returns normally (`raises` OCaml exception).
unsafe extern "C" fn failing_wasm_main(_ds: *mut CamlDomainState) -> i64 {
    let _ = call_prim("caml_ml_open_descriptor_out", &[ti(1)]);
    // SAFETY: Raising built-in `Failure` via `caml_failwith`.
    unsafe { olang_rt::ffi::caml_failwith(c"wasm_boom".as_ptr()) }
}

/// Dummy thread body for testing `HostSyncPort::spawn_thread` rejection under `SingleThreadedWasm`.
///
/// # Arguments
/// * `arg` - Input word.
///
/// # Returns
/// `arg` as `u64`.
fn unreachable_thread_body(arg: usize) -> u64 {
    u64::try_from(arg).unwrap_or(0)
}

/// Exercises `DomainThreadingSupport::SingleThreadedWasm`, `WasmHostIoPort` / `SimulatedWasmHostIo`,
/// WASI `Sys.argv` population, and all 5 `olang_wasm_*` linear-memory JS/Host string exports.
///
/// # Errors
/// Returns [`OlangError`] if any freestanding host bridge, single-threaded `Domain`, or Wasm ABI check fails.
fn verify_freestanding_host_bridge_threading_and_wasm_exports() -> OlangResult<()> {
    let default_cap = DomainThreadingSupport::target_default();
    let single_wasm_cap = DomainThreadingSupport::SingleThreadedWasm;
    let mut cap_set = HashSet::new();
    let _ = cap_set.insert(clone_via_bound(&default_cap));
    let _ = cap_set.insert(single_wasm_cap);
    set_domain_threading_override(Some(single_wasm_cap));
    let sync = HostSyncPort::new();
    let th_err = sync.spawn_thread(ThreadTask {
        entry: unreachable_thread_body,
        arg: 1,
    });
    let rec_cnt = call_prim("caml_recommended_domain_count", &[]);
    let sp_prim_exn = catch_caml_exception(|| {
        let _ = call_prim("caml_domain_spawn", &[ti(0), ti(0)]);
        RuntimeValue::UNIT
    });
    let sp_op_exn = catch_caml_exception(|| {
        // SAFETY: Invoking `olang_rt_domain_spawn` inside `catch_caml_exception` under `SingleThreadedWasm`.
        let _ = unsafe { olang_rt_domain_spawn(ti(0)) };
        RuntimeValue::UNIT
    });
    let cur_mode = active_domain_threading_support();
    set_domain_threading_override(None);
    ensure(
        cur_mode == single_wasm_cap
            && active_domain_threading_support() == default_cap
            && cap_set.len() == 2
            && th_err.is_err()
            && SINGLE_THREADED_WASM_SPAWN_ERR.contains("wasm32-wasip1-threads")
            && rec_cnt == ti(1)
            && matches!(sp_prim_exn, ArchCatchOutcome::Raised(_))
            && matches!(sp_op_exn, ArchCatchOutcome::Raised(_)),
        "SingleThreadedWasm Domain.spawn Sys_error & recommended_domain_count == 1",
    )?;

    exercise_wasm_host_io_bridge()?;
    exercise_wasi_argv_and_wasm_string_abi()
}

/// Exercises `WasmHostIoPort` and `SimulatedWasmHostIo` across partial writes, errors, stdout/stderr flushes,
/// uncaught exception reporting, clock queries, and `Random.self_init` entropy.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_wasm_host_io_bridge() -> OlangResult<()> {
    SimulatedWasmHostIo::reset(2_500_000_000, 0x1234_5678_9ABC_DEF0);
    let st_dbg = format!("{:?}", SimulatedWasmHostIoState::default());
    let sim_io = clone_via_bound(&default_via_bound::<SimulatedWasmHostIo>());
    let port = WasmHostIoPort::new(SimulatedWasmHostIo::vtable());
    let port_copy = clone_via_bound(&port);
    let _vt = port_copy.vtable();
    ensure(
        sim_io == SimulatedWasmHostIo
            && !st_dbg.is_empty()
            && !format!("{port:?}").is_empty()
            && port.write_stream(1, b"")? == 0,
        "WasmHostIoPort traits & empty write",
    )?;
    SimulatedWasmHostIo::inject_next_write_rc(2);
    ensure(port.write_stream(1, b"hello")? == 5, "partial write loop")?;
    SimulatedWasmHostIo::inject_next_write_rc(0);
    ensure(port.write_stream(1, b"x").is_err(), "0-byte write error")?;
    SimulatedWasmHostIo::inject_next_write_rc(-5);
    ensure(
        port.write_stream(2, b"x").is_err(),
        "negative errno write error",
    )?;
    SimulatedWasmHostIo::inject_next_write_rc(2);
    ensure(
        port.write_stream(2, b"err!")? == 4,
        "partial stderr write loop",
    )?;
    let (out0, err0) = SimulatedWasmHostIo::take_outputs();
    ensure(
        out0 == b"hello" && err0 == b"err!",
        "direct write_stream outputs",
    )?;

    set_wasm_host_io_override(Some(SimulatedWasmHostIo::vtable()));
    let out_ch = call_prim("caml_ml_open_descriptor_out", &[ti(1)]);
    let err_ch = call_prim("caml_ml_open_descriptor_out", &[ti(2)]);
    let msg_out = mk_str("out_line\n");
    let msg_err = mk_str("err_line\n");
    let _ = call_prim("caml_ml_output", &[out_ch, msg_out, ti(0), ti(9)]);
    let _ = call_prim("caml_ml_flush", &[out_ch]);
    let _ = call_prim("caml_ml_output", &[err_ch, msg_err, ti(0), ti(9)]);
    let _ = call_prim("caml_ml_flush", &[err_ch]);
    let t_sys = from_c_val(call_prim("caml_sys_time", &[ti(1)]));
    let t_unix = from_c_val(call_prim("caml_unix_gettimeofday", &[ti(1)]));
    let seed_arr = from_c_val(call_prim("caml_sys_random_seed", &[ti(1)]));
    // SAFETY: Running `failing_wasm_main` routes uncaught exception diagnostic to `WasmHostIoPort` `fd 2`.
    let rc_main = unsafe { olang_rt_run_main(Some(failing_wasm_main)) };
    let active_opt = active_wasm_host_io_port();
    set_wasm_host_io_override(None);
    let (out1, err1) = SimulatedWasmHostIo::take_outputs();
    // SAFETY: Reading boxed `Double_tag` results from `caml_sys_time` and `caml_unix_gettimeofday`.
    let (secs1, secs2) = unsafe { (t_sys.read_double()?, t_unix.read_double()?) };
    ensure(
        active_opt.is_some()
            && active_wasm_host_io_port().is_none()
            && rc_main == 2
            && out1 == b"out_line\n"
            && String::from_utf8_lossy(&err1).contains("err_line\n")
            && String::from_utf8_lossy(&err1).contains("wasm_boom")
            && (secs1 - 2.5).abs() < 1.0e-6
            && (secs2 - 2.5).abs() < 1.0e-6
            && seed_arr.is_block(),
        "freestanding olang_host stdout, stderr, uncaught exn, clock, and random_seed",
    )
}

/// Exercises `populate_argv_from_vec`, `olang_rt_wasi_populate_argv`, and all 5 `olang_wasm_*` exports.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_wasi_argv_and_wasm_string_abi() -> OlangResult<()> {
    populate_argv_from_vec(Vec::new());
    let argv_default = from_c_val(call_prim("caml_sys_argv", &[ti(1)]));
    populate_argv_from_vec(vec![String::from("wasi_mod.wasm"), String::from("--ok")]);
    let argv_custom = from_c_val(call_prim("caml_sys_argv", &[ti(1)]));
    olang_rt_wasi_populate_argv();
    let argv_env = from_c_val(call_prim("caml_sys_argv", &[ti(1)]));

    ensure(
        encode_wasm32_ptr_for_host(ptr::null()) == 0
            && decode_wasm32_ptr_for_host(0).is_null()
            && decode_wasm32_ptr_for_host(0xDEAD_BEEF).is_null()
            && olang_wasm_alloc(0) == 0,
        "wasm32 pointer aperture null & zero-length guards",
    )?;
    let buf_h = olang_wasm_alloc(16);
    let host_ptr = decode_wasm32_ptr_for_host(buf_h);
    ensure(
        buf_h != 0 && !host_ptr.is_null(),
        "olang_wasm_alloc non-zero",
    )?;
    // SAFETY: Writing 5 bytes into the 16-byte `olang_wasm_alloc` buffer and marshaling to/from OCaml `String_tag`.
    unsafe {
        ptr::copy_nonoverlapping(b"olang".as_ptr(), host_ptr, 5);
        let empty_a = olang_wasm_alloc_ocaml_string(0, 0);
        let empty_b = olang_wasm_alloc_ocaml_string(0xDEAD_BEEF, 4);
        let s_val = olang_wasm_alloc_ocaml_string(buf_h, 5);
        let s_len = olang_wasm_ocaml_string_len(s_val);
        let s_ptr1 = olang_wasm_ocaml_string_ptr(s_val);
        let s_ptr2 = olang_wasm_ocaml_string_ptr(s_val);
        let decoded_s = decode_wasm32_ptr_for_host(s_ptr1);
        let slice = core::slice::from_raw_parts(decoded_s.cast_const(), 5);
        ensure(
            argv_default.is_block()
                && argv_custom.read_header()?.wosize_words == 2
                && argv_env.is_block()
                && olang_wasm_ocaml_string_len(empty_a) == 0
                && olang_wasm_ocaml_string_len(empty_b) == 0
                && olang_wasm_ocaml_string_len(ti(0)) == 0
                && olang_wasm_ocaml_string_ptr(ti(0)) == 0
                && s_len == 5
                && s_ptr1 != 0
                && s_ptr1 == s_ptr2
                && slice == b"olang",
            "olang_wasm_* zero-copy string/bytes ABI & WASI argv",
        )?;
        olang_wasm_free(0, 16);
        olang_wasm_free(buf_h, 0);
        olang_wasm_free(0xDEAD_BEEF, 16);
        olang_wasm_free(buf_h, 16);
    }
    Ok(())
}

/// Simulated `__olang_wasm_get_sp` hook reading `MOCK_WASM_SP`.
///
/// # Returns
/// Current simulated shadow stack pointer.
///
/// # Safety
/// Safe atomic load for host unit testing.
unsafe extern "C" fn mock_get_wasm_sp() -> usize {
    MOCK_WASM_SP.load(std::sync::atomic::Ordering::Relaxed)
}

/// Simulated `__olang_wasm_set_sp` hook updating `MOCK_WASM_SP`.
///
/// # Arguments
/// * `new_sp` - Target shadow stack pointer.
///
/// # Safety
/// Safe atomic store for host unit testing.
unsafe extern "C" fn mock_set_wasm_sp(new_sp: usize) {
    MOCK_WASM_SP.store(new_sp, std::sync::atomic::Ordering::Relaxed);
}

/// Atomic cell backing [`mock_get_wasm_sp`] and [`mock_set_wasm_sp`].
static MOCK_WASM_SP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0x4000);

/// Exercises `olang_rt_register_wasm_sp_hooks` and `olang_rt_enable_wasm_multicore_threads`.
///
/// # Errors
/// Returns [`OlangError`] if any hook or threading-flag branch check fails.
fn verify_wasm_sp_hooks_and_multicore_flag() -> OlangResult<()> {
    olang_rt_register_wasm_sp_hooks(None, None);
    let unset_sp = wasm_get_shadow_sp();
    // SAFETY: Exercising unregistered and zero-value `wasm_set_shadow_sp` branches.
    unsafe {
        wasm_set_shadow_sp(0);
        wasm_set_shadow_sp(0x9000);
    }
    MOCK_WASM_SP.store(0x4000, std::sync::atomic::Ordering::Relaxed);
    olang_rt_register_wasm_sp_hooks(Some(mock_get_wasm_sp), Some(mock_set_wasm_sp));
    let before = wasm_get_shadow_sp();
    // SAFETY: Exercising registered `wasm_set_shadow_sp` with `0` (ignored) and non-zero.
    unsafe {
        wasm_set_shadow_sp(0);
        let unchanged = wasm_get_shadow_sp();
        wasm_set_shadow_sp(0x8800);
        let updated = wasm_get_shadow_sp();
        ensure(
            unset_sp == 0 && before == 0x4000 && unchanged == 0x4000 && updated == 0x8800,
            "wasm_get_shadow_sp & wasm_set_shadow_sp all branches",
        )?;
    }
    olang_rt_register_wasm_sp_hooks(None, None);

    set_domain_threading_override(None);
    olang_rt_enable_wasm_multicore_threads();
    let enabled_mode = active_domain_threading_support();
    set_wasm_multicore_threads_enabled(WasmMulticoreThreadsPolicy::ResetToTargetDefault);
    let reset_mode = active_domain_threading_support();
    set_wasm_multicore_threads_enabled(WasmMulticoreThreadsPolicy::ForceEnabled);
    let forced_mode = active_domain_threading_support();
    set_wasm_multicore_threads_enabled(WasmMulticoreThreadsPolicy::ResetToTargetDefault);
    ensure(
        enabled_mode == DomainThreadingSupport::MulticoreThreads
            && forced_mode == DomainThreadingSupport::MulticoreThreads
            && reset_mode == DomainThreadingSupport::target_default(),
        "olang_rt_enable_wasm_multicore_threads & reset branches",
    )
}

/// Runs the complete Phase W2 (`Wave 00C`) WebAssembly runtime unit and integration coverage suite.
///
/// # Errors
/// Returns [`OlangError`] if any subsystem check fails.
#[test]
fn phase_w2_wasm_runtime_complete_coverage() -> OlangResult<()> {
    let _ = olang_rt_raise;
    verify_abi_ptr64_and_fixed_domain_layout()?;
    verify_wasm_config_and_simd_bigarray_buffers()?;
    verify_wasm_page_arena_manager_and_coalescing()?;
    verify_exact_arity_80_closures_and_16_c_externals()?;
    verify_exact_shadow_stack_gc_and_infix_closure_scans()?;
    verify_wasm_eh_trampolines_and_asyncify_unwind()?;
    verify_wasm_sp_hooks_and_multicore_flag()?;
    verify_asyncify_fiber_scheduler_all_branches()?;
    verify_wasmfx_continuation_scheduler_all_branches()?;
    verify_freestanding_host_bridge_threading_and_wasm_exports()
}
