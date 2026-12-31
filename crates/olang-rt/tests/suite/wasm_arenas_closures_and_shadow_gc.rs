// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Phase W2 WebAssembly `AbiPtr64<T>`, `WasmPageArenaManager`, `1..=80` arity dispatch, and exact shadow-stack GC.

use olang_error::{OlangError, OlangResult};
use olang_rt::arch::ArchCatchOutcome;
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
    olang_rt_enable_exact_shadow_stack_gc, olang_rt_set_shadow_stack_root_mode,
    olang_rt_stdlib_prim,
};
use olang_rt::ffi::runtime_ops::{
    olang_rt_apply_n, olang_rt_c_call_gc, olang_rt_perform, olang_rt_raise,
};
use olang_rt::ffi::{
    caml_alloc_shr, caml_alloc_small, caml_copy_string, caml_domain_state_ptr,
    caml_local_roots_ptr, caml_modify, catch_caml_exception, from_c_val,
    promote_current_domain_minor, write_block_words_unchecked,
};
use olang_rt::frametable::{ShadowStackRootMode, StackMapArch};
use olang_rt::gc_major::{MajorHeap, MajorSliceMode};
use olang_rt::gc_minor::FrametableRegistry;
use olang_rt::ports::OsMemoryPort;
use olang_rt::ports::{
    ArenaRegion, SimulatedMemoryPort, SimulatedWasmLinearMemory, WASM_PAGE_BYTES,
    WasmPageArenaManager,
};
use olang_rt::value::RuntimeValue;
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, Wosize};
use std::collections::HashSet;
use std::ffi::{CString, c_void};
use std::ptr;

/// Exercises `<T as Clone>::clone` through a generic trait bound without `clippy::clone_on_copy`.
///
/// # Arguments
/// * `val` - Value to clone.
///
/// # Returns
/// Cloned `T`.
pub(super) fn clone_via_bound<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Exercises `<T as Default>::default` through a generic trait bound.
///
/// # Returns
/// Default-constructed `T`.
pub(super) fn default_via_bound<T: Default>() -> T {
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
pub(super) fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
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
pub(super) const fn ti(n: i64) -> i64 {
    RuntimeValue::from_i64_wrapping(n).raw().cast_signed()
}

/// Converts a thin `extern "C"` function pointer to its `usize` code address without `as` casts.
///
/// # Arguments
/// * `func` - Thin function pointer (`size_of::<F>() == size_of::<usize>()`).
///
/// # Returns
/// Exposed numeric code address.
pub(super) const fn fn_addr<F: Copy>(func: F) -> usize {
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
pub(super) fn mk_str(text: &str) -> i64 {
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
pub(super) fn call_prim(prim: &str, args: &[i64]) -> i64 {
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
pub(super) fn verify_abi_ptr64_and_fixed_domain_layout() -> OlangResult<()> {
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
pub(super) fn verify_wasm_config_and_simd_bigarray_buffers() -> OlangResult<()> {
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
pub(super) static GLOBAL_TEST_LINEAR_MEM: std::sync::OnceLock<SimulatedWasmLinearMemory> =
    std::sync::OnceLock::new();

/// Callback adapter forwarding `WasmMemoryGrowFn` requests to [`GLOBAL_TEST_LINEAR_MEM`].
///
/// # Arguments
/// * `delta_pages` - Requested `64 KiB` page count.
///
/// # Returns
/// Newly committed region base address, or `None` on simulated OOM.
pub(super) fn grow_from_global_sim(delta_pages: usize) -> Option<usize> {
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
pub(super) const fn grow_always_oom(_delta_pages: usize) -> Option<usize> {
    None
}

/// Deliberately misaligned `WasmMemoryGrowFn` returning address `8` to cover post-grow alignment failure.
///
/// # Arguments
/// * `delta_pages` - Requested page count (`> 0` returns `Some(8)`).
///
/// # Returns
/// Misaligned address `Some(8)` when `delta_pages > 0`, else `None`.
pub(super) const fn grow_misaligned(delta_pages: usize) -> Option<usize> {
    if delta_pages > 0 { Some(8) } else { None }
}

/// Exercises `SimulatedWasmLinearMemory` and `WasmPageArenaManager` (`BiBOP` carving, coalescing, resets, and errors).
///
/// # Errors
/// Returns [`OlangError`] if any linear-memory page carving, coalescing, or error branch fails.
pub(super) fn verify_wasm_page_arena_manager_and_coalescing() -> OlangResult<()> {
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
pub(super) fn exercise_wasm_arena_coalesce_reset_and_major_heap(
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
pub(super) fn closure_table_1_to_40() -> [(usize, usize); 40] {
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
pub(super) fn closure_table_41_to_80() -> [(usize, usize); 40] {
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
pub(super) fn cext_table_0_to_16() -> [(usize, usize); 17] {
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
pub(super) fn verify_exact_arity_80_closures_and_16_c_externals() -> OlangResult<()> {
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
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
pub(super) unsafe extern "C" fn exact_shadow_fiber_body(
    ds: *mut CamlDomainState,
    _arg: i64,
) -> i64 {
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
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
pub(super) const unsafe extern "C" fn cl_identity(_ds: *mut CamlDomainState, x: i64) -> i64 {
    x
}

/// Exercises `ShadowStackRootMode`, `StackMapArch::{Wasm32, Wasm64}`, `Infix_tag` closure GC loops,
/// and `olang_rt_enable_exact_shadow_stack_gc()` across minor and full-major GC cycles.
///
/// # Errors
/// Returns [`OlangError`] if any `ExactShadowStackActive` promotion or `Infix_tag` scan check fails.
pub(super) fn verify_exact_shadow_stack_gc_and_infix_closure_scans() -> OlangResult<()> {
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
        verify_closure_infix_byte_collision_minor_gc()?;

        // 2. Enable `ExactShadowStackActive` and exercise suspended fiber + dirty `Infix_tag` closure across minor & major GC!
        olang_rt_enable_exact_shadow_stack_gc();
        let res = super::wasm_eh_schedulers_and_host_bridge::run_exact_shadow_gc_cycle(infix_hdr);
        olang_rt_set_shadow_stack_root_mode(ShadowStackRootMode::ConservativeFallback);
        res
    }
}

/// Regression guard for `fuzz_0427` (seed `428`): verifies that a young `Closure_tag` capturing
/// `Val_int(-4)` (`0xFFFF_FFFF_FFFF_FFF9`, low byte `0xF9 == Infix_tag`) immediately before a young
/// `ref` cell promotes the trailing `ref` cell rather than skipping it as an `Infix_tag` code word.
///
/// # Errors
/// Returns [`OlangError`] if the captured `ref` cell is corrupted across minor GC + nursery reuse.
///
/// # Safety
/// Caller must hold an active attached runtime domain context on the current thread.
unsafe fn verify_closure_infix_byte_collision_minor_gc() -> OlangResult<()> {
    // SAFETY: Caller guarantees active domain TLS; local `CamlRootsBlock` is popped before return.
    unsafe {
        let head = caml_local_roots_ptr();
        let prev = *head;
        let neg4_u64 = ti(-4).cast_unsigned();
        let y_ref = caml_alloc_small(1, 0);
        write_block_words_unchecked(from_c_val(y_ref), &[ti(62).cast_unsigned()]);
        let y_clos = caml_alloc_small(4, u32::from(BlockTag::Closure.to_byte()));
        write_block_words_unchecked(
            from_c_val(y_clos),
            &[0x3333, (1_u64 << 62) | 3, neg4_u64, y_ref.cast_unsigned()],
        );
        let mut clos_root = y_clos.cast_unsigned();
        let mut frame_neg4 = CamlRootsBlock {
            next: prev,
            ntables: 1,
            nitems: 1,
            tables: [
                AbiPtr64::from_mut_ptr(&raw mut clos_root),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
            ],
        };
        *head = AbiPtr64::from_mut_ptr(&raw mut frame_neg4);
        promote_current_domain_minor()?;
        *head = prev;
        let _overwrite_nursery = caml_alloc_small(8, 0);
        let prom_ref = RuntimeValue::from_raw(clos_root).read_field(3)?;
        ensure(
            prom_ref.read_field(0)? == RuntimeValue::from_i64_wrapping(62),
            "young Closure_tag capturing Val_int(-4) promoted trailing young ref cell across minor GC",
        )
    }
}

/// Runs Phase W2 `AbiPtr64`, `WasmPageArenaManager`, `1..=80` arity closures, and exact shadow-stack GC.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn run_wasm_arenas_closures_and_shadow_gc_suite() -> OlangResult<()> {
    let _ = olang_rt_raise;
    verify_abi_ptr64_and_fixed_domain_layout()?;
    verify_wasm_config_and_simd_bigarray_buffers()?;
    verify_wasm_page_arena_manager_and_coalescing()?;
    verify_exact_arity_80_closures_and_16_c_externals()?;
    verify_exact_shadow_stack_gc_and_infix_closure_scans()
}
