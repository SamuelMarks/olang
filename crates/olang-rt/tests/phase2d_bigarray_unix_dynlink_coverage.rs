// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: docs/specs/08-runtime-representation-and-ffi.md
//! Phase 2D §8.3 & §0.3 comprehensive coverage suite for `Bigarray` `MappedFile` `munmap`
//! reclamation, complete POSIX & portable Win32 `Unix` subsystems, and 4-stage typestate-verified
//! `OLANGDYN\x02` `Dynlink` plugin loading.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{CString, c_char, c_void};
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use olang_error::{DynlinkErrorKind, OlangError, OlangResult};
use olang_ports::dynlib::{
    DynamicLibraryPort, DynlibSymbolVisibility, HostDynamicLibraryAdapter, HostDynlibOps,
    InMemoryDynlinkDouble, LoadedSectionRange, PluginLoadedSections, VirtualDynlibImage,
};
use olang_ports::fs::{InMemoryFs, StdFs};
use olang_ports::mmap::{
    InMemorySharedMmapDouble, MmapAccessMode, MmapRegionId, PosixMmapAdapter, SharedMmapPort,
    Win32FileMappingAdapter,
};
use olang_ports::unix_sys::{
    GroupRecord, HostUnixSyscallAdapter, IntervalTimerStatus, OsDescriptor,
    SimulatedUnixSyscallDouble, SyscallFaultMode, TerminalCanonicalPolicy, TerminalEchoPolicy,
    TerminalIoAttributes, UserPasswdRecord,
};
use olang_rt::domain::CamlDomainState;
use olang_rt::ffi::backtrace::{
    BacktraceSiteKind, EncodedBacktraceSite, encode_backtrace_sites_bytes,
    resolve_backtrace_debug_entry,
};
use olang_rt::ffi::bigarray::{
    BaBufferOrigin, CAML_BA_C_LAYOUT, CAML_BA_FLOAT64, CAML_BA_FORTRAN_LAYOUT, CAML_BA_MAPPED_FILE,
    CAML_BA_UINT8, align_down_mmap_span, alloc_bigarray_buffer, alloc_bigarray_checked,
    bigarray_finalize, is_mapped_bigarray_region_registered, register_mapped_bigarray_region,
    register_mapped_bigarray_region_with_port, release_ba_buffer_by_origin,
    release_mapped_region_with_port, unmap_registered_or_os_region,
};
use olang_rt::ffi::program_entry::olang_rt_stdlib_prim;
use olang_rt::ffi::unix_ops::dynlink::{
    DynlinkAllowedUnitsPolicy, DynlinkPolicyConfig, DynlinkRegistry, DynlinkSafetyPolicy,
    LegacyUnverifiedPluginPolicy, PLUGIN_BACKTRACE_SITES_SYMBOL, PLUGIN_DESCRIPTOR_SYMBOL,
    PLUGIN_DESCRIPTOR_V2_MAGIC, PLUGIN_INIT_SYMBOL_V2, ParsedPluginDescriptorV2, PluginFfiSafety,
    RawPluginPath, check_dlclose_status, compute_interface_sha256_tag, current_dynlink_policy,
    decode_plugin_descriptor_v2, decode_string_list_rv, dispatch_dynlink_prim,
    dispatch_dynlink_prim_with_port, encode_dynlink_error_ocaml_rv, encode_plugin_descriptor_v2,
    encode_string_list_bits, extract_dynlink_error_kind, format_caught_exn_summary,
    format_dynlink_error_tag, global_dynlink_registry, global_host_dynlib_adapter,
    host_dynamic_library_ops, load_verified_plugin, raise_dynlink_error,
    read_plugin_descriptor_from_addr, record_plugin_eh_frame_range, register_main_program_unit,
    registered_plugin_eh_frame_ranges, set_dynlink_policy,
};
use olang_rt::ffi::unix_ops::unix_ext::{
    MissingEntryDisposition, OcamlTerminalIoRecord, Win32FileAccess, Win32OpenDisposition,
    Win32SeekOrigin, Win32SockAddr, Win32UnixBridge, alloc_string_array_rv, decode_int_option_rv,
    decode_itimer_kind, decode_itimer_status_rv, decode_socket_float_opt, decode_socket_int_opt,
    decode_terminal_flow, decode_terminal_flush, decode_terminal_when, decode_win32_sockaddr_rv,
    dispatch_unix_ext_prim, dispatch_unix_ext_prim_with_port, encode_group_entry_bits,
    encode_int_option_bits, encode_itimer_status_bits, encode_passwd_entry_bits,
    encode_unix_error_option_bits, encode_win32_sockaddr_rv, global_win32_unix_bridge,
    raise_port_error_as_unix, seconds_f64_to_micros,
};
use olang_rt::ffi::{
    CamlValue, alloc_exn_packet_named, caml_alloc_shr, caml_copy_double, caml_copy_int64,
    caml_copy_string, caml_register_named_value, catch_caml_exception, from_c_val,
    raise_named_with_rust_str, to_c_val, write_block_words_unchecked,
};
use olang_rt::marshal::{MarshalCodeDigest, is_registered_code_pointer};
use olang_rt::value::RuntimeValue;
use olang_types::ocaml_abi::OcamlInt63;

/// Atomic counter incremented by our synthetic verified plugin initializer.
static VERIFIED_INIT_RUNS: AtomicUsize = AtomicUsize::new(0);

/// Non-panicking boolean check helper returning [`OlangResult`].
///
/// # Arguments
/// * `cond` - Condition expected to hold.
/// * `msg` - Failure diagnostic message.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] when `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::RuntimeFault {
            subsystem: "phase2d_bigarray_unix_dynlink_test",
            reason: msg.to_owned(),
        })
    }
}

/// Encodes `v` as a tagged 63-bit OCaml immediate integer (`Val_int(v)`).
///
/// # Arguments
/// * `v` - Untagged signed integer.
///
/// # Returns
/// Raw signed `i64` `RuntimeValue` word.
const fn ti(v: i64) -> i64 {
    RuntimeValue::from_i64_wrapping(v).raw().cast_signed()
}

/// Allocates an OCaml `String_tag` block from UTF-8 `&str` `s`.
///
/// # Arguments
/// * `s` - Source string slice.
///
/// # Returns
/// Raw signed `i64` `RuntimeValue` word.
fn mk_str(s: &str) -> i64 {
    mk_bytes(s.as_bytes())
}

/// Allocates an OCaml `String_tag` block from raw `bytes` (preserving interior NULs).
///
/// # Arguments
/// * `bytes` - Arbitrary byte slice.
///
/// # Returns
/// Raw signed `i64` `RuntimeValue` word.
fn mk_bytes(bytes: &[u8]) -> i64 {
    // SAFETY: Allocating `String_tag` via `caml_copy_string` and copying `bytes`.
    unsafe {
        let zeros = vec![b'x'; bytes.len().saturating_add(1)];
        let mut cstr_buf = zeros;
        if let Some(last) = cstr_buf.last_mut() {
            *last = 0;
        }
        let v = caml_copy_string(cstr_buf.as_ptr().cast::<c_char>());
        let rv = from_c_val(v);
        if let Ok(bptr) = rv.as_block_ptr() {
            ptr::copy_nonoverlapping(bytes.as_ptr(), bptr.cast::<u8>(), bytes.len());
        }
        v
    }
}

/// Reads an OCaml `String_tag` word into a Rust `String`.
///
/// # Arguments
/// * `raw` - Raw signed `i64` `RuntimeValue` word.
///
/// # Returns
/// UTF-8 lossy `String`.
fn rd_str(raw: i64) -> String {
    let rv = RuntimeValue::from_raw(raw.cast_unsigned());
    // SAFETY: `rv` is a live `String_tag` block allocated in the current test.
    let bytes = unsafe { rv.string_bytes() }.unwrap_or(b"");
    String::from_utf8_lossy(bytes).into_owned()
}

/// Boxes an `f64` into an OCaml `Double_tag` block.
///
/// # Arguments
/// * `x` - Floating-point value.
///
/// # Returns
/// Raw signed `i64` `RuntimeValue` word.
fn mk_f64(x: f64) -> i64 {
    // SAFETY: `caml_copy_double` allocates a 1-word `Double_tag` block.
    unsafe { caml_copy_double(x) }
}

/// Reads an `f64` from an OCaml `Double_tag` word.
///
/// # Arguments
/// * `raw` - Raw signed `i64` `RuntimeValue` word.
///
/// # Returns
/// Unboxed `f64`.
fn rd_f64(raw: i64) -> f64 {
    let rv = RuntimeValue::from_raw(raw.cast_unsigned());
    // SAFETY: `rv` is a live `Double_tag` block.
    let bits = unsafe { rv.read_field(0) }.map_or(0, RuntimeValue::raw);
    f64::from_bits(bits)
}

/// Allocates a structured block of `tag` with `fields`.
///
/// # Arguments
/// * `tag` - Structured block tag (`0..245`).
/// * `fields` - Raw signed `i64` field words.
///
/// # Returns
/// Raw signed `i64` `RuntimeValue` word.
fn mk_blk(tag: u8, fields: &[i64]) -> i64 {
    if fields.is_empty() {
        // SAFETY: Allocating 0-word atom block on major heap.
        return unsafe { caml_alloc_shr(0, u32::from(tag)) };
    }
    let words: Vec<u64> = fields.iter().map(|&w| w.cast_unsigned()).collect();
    // SAFETY: `caml_alloc_shr` allocates `words.len()` slots initialized immediately below.
    unsafe {
        let v = caml_alloc_shr(u64::try_from(words.len()).unwrap_or(0), u32::from(tag));
        write_block_words_unchecked(from_c_val(v), &words);
        v
    }
}

/// Builds an OCaml proper list from `elems`.
///
/// # Arguments
/// * `elems` - Ordered element `RuntimeValue` words.
///
/// # Returns
/// Head `RuntimeValue` bits (`Val_int(0)` when empty).
fn mk_list(elems: &[i64]) -> i64 {
    let mut acc = ti(0);
    for &item in elems.iter().rev() {
        acc = mk_blk(0, &[item, acc]);
    }
    acc
}

/// Invokes a runtime primitive by name via `olang_rt_stdlib_prim`.
///
/// # Arguments
/// * `name` - Primitive symbol name.
/// * `args` - Argument slice.
///
/// # Returns
/// Returned `RuntimeValue` word.
fn call_prim(name: &str, args: &[i64]) -> i64 {
    olang_rt::ffi::program_entry::olang_rt_enable_all_subsystems();
    let Ok(cs) = CString::new(name) else {
        return ti(0);
    };
    let param_count = i64::try_from(args.len()).unwrap_or(0);
    // SAFETY: Allocating `String_tag` primitive name and invoking `olang_rt_stdlib_prim`.
    unsafe {
        let prim_val = caml_copy_string(cs.as_ptr());
        olang_rt_stdlib_prim(prim_val, param_count, args.as_ptr())
    }
}

/// Asserts that `f` raises an OCaml exception across `catch_caml_exception`.
///
/// # Arguments
/// * `label` - Diagnostic context label.
/// * `f` - Closure expected to raise an OCaml exception.
///
/// # Returns
/// Caught exception bucket [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError`] if `f` returns normally without raising.
fn expect_exn(label: &str, mut f: impl FnMut()) -> OlangResult<RuntimeValue> {
    let outcome = catch_caml_exception(|| {
        f();
        RuntimeValue::UNIT
    });
    match outcome {
        olang_rt::arch::ArchCatchOutcome::Raised(raw) => Ok(RuntimeValue::from_raw(raw)),
        olang_rt::arch::ArchCatchOutcome::Returned(_) => {
            check(false, label)?;
            Ok(RuntimeValue::UNIT)
        }
    }
}

/// Creates an isolated temporary directory under `std::env::temp_dir()`.
///
/// # Arguments
/// * `tag` - Subdirectory suffix tag.
///
/// # Returns
/// Created directory [`PathBuf`].
///
/// # Errors
/// Returns [`OlangError::Io`] if directory creation fails.
fn make_temp_dir(tag: &str) -> OlangResult<PathBuf> {
    static SEQ: AtomicUsize = AtomicUsize::new(1);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("olang_phase2d_{tag}_{}_{n}", std::process::id()));
    fs::create_dir_all(&dir).map_err(|source| OlangError::Io {
        path: dir.clone(),
        source,
    })?;
    Ok(dir)
}

// ============================================================================
// Stage 1: `Unix.map_file` `munmap` Reclamation & `Bigarray` Provenance Tests
// ============================================================================

/// Verifies `BaBufferOrigin::MappedFile`, port-registered `munmap`, proxy refcounting, and OS `munmap`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn bigarray_mapped_file_reclamation_and_views_are_100_percent_covered() -> OlangResult<()> {
    let o_map = BaBufferOrigin::MappedFile { map_len: 4096 };
    let o_rust = BaBufferOrigin::RustAligned { alloc_bytes: 64 };
    let o_c = BaBufferOrigin::ExternalCMalloc;
    let o_bor = BaBufferOrigin::Borrowed;
    let o_map_copy = o_map;
    check(
        o_map == o_map_copy && o_map != o_rust && o_c != o_bor && !format!("{o_map:?}").is_empty(),
        "BaBufferOrigin equality and Debug",
    )?;

    let (null_p, null_l) = align_down_mmap_span(0, 0, 4096);
    check(null_p == 0 && null_l == 0, "align_down_mmap_span zero")?;
    let (al_p, al_l) = align_down_mmap_span(65_536, 4096, 4096);
    check(al_p == 65_536 && al_l == 4096, "aligned span unchanged")?;
    let (ua_p, ua_l) = align_down_mmap_span(65_536 + 128, 1000, 4096);
    let (np_p, np_l) = align_down_mmap_span(4096 + 100, 50, 3);
    check(
        ua_p == 65_536 && ua_l == 1128 && np_p == 4096 && np_l == 150,
        "unaligned span & non-power-of-two page_size fallback",
    )?;
    let fake_page = ptr::with_exposed_provenance_mut::<c_void>(65_536);
    let portless_ptr = ptr::with_exposed_provenance_mut::<c_void>(131_072);
    register_mapped_bigarray_region(131_072, MmapRegionId::new(77));

    // SAFETY: Null, zero-length, and registered-without-port unmap calls perform zero OS munmap.
    unsafe {
        unmap_registered_or_os_region(ptr::null_mut(), 128);
        unmap_registered_or_os_region(fake_page, 0);
        unmap_registered_or_os_region(portless_ptr, 64);
        release_ba_buffer_by_origin(ptr::null_mut(), o_map);
        release_ba_buffer_by_origin(fake_page, o_bor);
    }
    let (rbuf, rcap) = alloc_bigarray_buffer(32)?;
    // SAFETY: `rbuf` was allocated by `alloc_bigarray_buffer(32)` with capacity `rcap`.
    unsafe { release_ba_buffer_by_origin(rbuf, BaBufferOrigin::RustAligned { alloc_bytes: rcap }) };
    #[cfg(unix)]
    {
        // SAFETY: Allocating 16 bytes via `libc::malloc` to exercise `ExternalCMalloc` free path.
        let cm = unsafe { libc::malloc(16) };
        unsafe { release_ba_buffer_by_origin(cm, BaBufferOrigin::ExternalCMalloc) };
    }

    exercise_port_backed_bigarray_finalization()?;
    exercise_live_unix_map_file_and_bigarray_ops()
}

/// Exercises unproxied and proxied `CAML_BA_MAPPED_FILE` finalization against `SharedMmapPort` adapters.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_port_backed_bigarray_finalization() -> OlangResult<()> {
    let port: Arc<InMemorySharedMmapDouble> = Arc::new(InMemorySharedMmapDouble::new());
    let p1 = Path::new("/virtual/ba_unproxied.bin");
    let info1 = port.create_and_map(p1, 64, MmapAccessMode::ReadWriteShared)?;
    check(port.active_region_count() == 1, "1 active mmap region")?;
    let mut backing1 = vec![0xAB_u8; 64];
    let addr1 = backing1.as_mut_ptr().expose_provenance();
    let dyn_port: Arc<dyn SharedMmapPort> = port.clone();
    register_mapped_bigarray_region(0, info1.region_id);
    register_mapped_bigarray_region_with_port(0, info1.region_id, Arc::clone(&dyn_port));
    check(
        !is_mapped_bigarray_region_registered(0),
        "zero address ignored by registry",
    )?;
    check(
        !release_mapped_region_with_port(addr1, &*port)?,
        "unregistered address returns Ok(false)",
    )?;
    register_mapped_bigarray_region_with_port(addr1, info1.region_id, Arc::clone(&dyn_port));
    check(
        is_mapped_bigarray_region_registered(addr1),
        "region registered at addr1",
    )?;
    let ba1 = alloc_bigarray_checked(
        CAML_BA_UINT8 | CAML_BA_C_LAYOUT | CAML_BA_MAPPED_FILE,
        backing1.as_mut_ptr().cast::<c_void>(),
        &[64],
    )?;
    // SAFETY: Finalizing `ba1` once directly to verify deterministic unproxied `MappedFile` unmap.
    unsafe { bigarray_finalize(to_c_val(ba1)) };
    check(
        port.active_region_count() == 0 && !is_mapped_bigarray_region_registered(addr1),
        "unproxied bigarray_finalize unmapped region from SharedMmapPort",
    )?;

    let info2 = port.create_and_map(
        Path::new("/virtual/ba_proxied.bin"),
        32,
        MmapAccessMode::ReadWriteShared,
    )?;
    let mut backing2 = vec![7_u8; 32];
    let addr2 = backing2.as_mut_ptr().expose_provenance();
    register_mapped_bigarray_region_with_port(addr2, info2.region_id, Arc::clone(&dyn_port));
    let root_ba = alloc_bigarray_checked(
        CAML_BA_UINT8 | CAML_BA_C_LAYOUT | CAML_BA_MAPPED_FILE,
        backing2.as_mut_ptr().cast::<c_void>(),
        &[32],
    )?;
    let sub_ba_raw = call_prim("caml_ba_sub", &[root_ba.raw().cast_signed(), ti(4), ti(8)]);
    // SAFETY: Finalizing `root_ba` drops proxy refcount `2 -> 1`; region must stay active.
    unsafe { bigarray_finalize(to_c_val(root_ba)) };
    check(
        port.active_region_count() == 1,
        "proxy refcount=1 keeps SharedMmapPort region mapped",
    )?;
    // SAFETY: Finalizing `sub_ba_raw` drops proxy refcount `1 -> 0` and unmaps the region.
    unsafe { bigarray_finalize(sub_ba_raw) };
    check(
        port.active_region_count() == 0,
        "last proxy drop unmaps SharedMmapPort region",
    )?;
    exercise_posix_and_win32_mmap_port_releases()
}

/// Exercises `release_mapped_region_with_port` against `PosixMmapAdapter` and `Win32FileMappingAdapter`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_posix_and_win32_mmap_port_releases() -> OlangResult<()> {
    let mem_fs = InMemoryFs::new();
    let posix_port = PosixMmapAdapter::new(&mem_fs);
    let posix_info = posix_port.create_and_map(
        Path::new("/m/posix.bin"),
        16,
        MmapAccessMode::ReadWriteShared,
    )?;
    let win_port = Win32FileMappingAdapter::new(&StdFs);
    let dir = make_temp_dir("mmap_ports")?;
    let win_info =
        win_port.create_and_map(&dir.join("win32.bin"), 16, MmapAccessMode::ReadWriteShared)?;
    let mut backing3 = vec![9_u8; 16];
    let addr3 = backing3.as_mut_ptr().expose_provenance();
    register_mapped_bigarray_region(addr3, posix_info.region_id);
    check(
        release_mapped_region_with_port(addr3, &posix_port)?
            && posix_port.active_region_count() == 0,
        "release_mapped_region_with_port unmaps PosixMmapAdapter",
    )?;
    register_mapped_bigarray_region(addr3, MmapRegionId::new(win_info.region_id.raw()));
    check(
        release_mapped_region_with_port(addr3, &win_port)? && win_port.active_region_count() == 0,
        "release_mapped_region_with_port unmaps Win32FileMappingAdapter",
    )
}

/// Exercises `UnmapViewOfFile` inside [`olang_rt::ffi::bigarray::unmap_registered_or_os_region`] on Windows.
///
/// # Errors
/// Returns [`OlangError`] if anonymous Win32 section mapping fails.
#[cfg(windows)]
fn exercise_live_win32_unmap_view_of_file() -> OlangResult<()> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        /// Creates or opens a named or unnamed file mapping object for a specified file.
        fn CreateFileMappingW(
            h_file: *mut c_void,
            lp_file_mapping_attributes: *const c_void,
            fl_protect: u32,
            dw_maximum_size_high: u32,
            dw_maximum_size_low: u32,
            lp_name: *const u16,
        ) -> *mut c_void;
        /// Maps a view of a file mapping into the address space of a calling process.
        fn MapViewOfFile(
            h_file_mapping_object: *mut c_void,
            dw_desired_access: u32,
            dw_file_offset_high: u32,
            dw_file_offset_low: u32,
            dw_number_of_bytes_to_map: usize,
        ) -> *mut c_void;
        /// Closes an open Win32 object handle.
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }
    // SAFETY: Mapping a 64-byte anonymous pagefile section and unmapping via `unmap_registered_or_os_region`.
    unsafe {
        let invalid_handle = ptr::without_provenance_mut::<c_void>(usize::MAX);
        let h_map = CreateFileMappingW(invalid_handle, ptr::null(), 0x04, 0, 64, ptr::null());
        check(!h_map.is_null(), "Win32 CreateFileMappingW succeeded")?;
        let view = MapViewOfFile(h_map, 0x0002, 0, 0, 64);
        let _ = CloseHandle(h_map);
        check(!view.is_null(), "Win32 MapViewOfFile succeeded")?;
        unmap_registered_or_os_region(view, 64);
    }
    Ok(())
}

/// Exercises live `Unix.map_file` `munmap` finalization and `Bigarray` access/slice/reshape dispatchers.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_live_unix_map_file_and_bigarray_ops() -> OlangResult<()> {
    #[cfg(unix)]
    {
        let dir = make_temp_dir("live_map_file")?;
        let fpath = dir.join("mapped.dat");
        let fd_tagged = call_prim(
            "caml_unix_open",
            &[
                mk_str(&fpath.to_string_lossy()),
                mk_list(&[ti(2), ti(5), ti(6)]),
                ti(0o644),
            ],
        );
        let dims_arr = mk_blk(0, &[ti(128)]);
        let pos_zero = unsafe { caml_copy_int64(0) };
        let ba_raw = call_prim(
            "caml_unix_map_file",
            &[
                fd_tagged,
                pos_zero,
                ti(CAML_BA_UINT8),
                ti(CAML_BA_C_LAYOUT),
                RuntimeValue::TRUE.raw().cast_signed(),
                dims_arr,
            ],
        );
        let _ = call_prim("caml_ba_set_1", &[ba_raw, ti(0), ti(77)]);
        let got = call_prim("caml_ba_get_1", &[ba_raw, ti(0)]);
        check(got == ti(77), "Unix.map_file element read/write")?;
        let _ = call_prim("caml_unix_close", &[fd_tagged]);
        // SAFETY: Finalizing live `Unix.map_file` Bigarray triggers real `libc::munmap`.
        unsafe { bigarray_finalize(ba_raw) };
    }
    #[cfg(windows)]
    exercise_live_win32_unmap_view_of_file()?;

    let mat = call_prim(
        "caml_ba_create",
        &[
            ti(CAML_BA_FLOAT64),
            ti(CAML_BA_C_LAYOUT),
            mk_blk(0, &[ti(2), ti(3), ti(2)]),
        ],
    );
    let _ = call_prim("caml_ba_set_3", &[mat, ti(1), ti(2), ti(1), mk_f64(4.5)]);
    let v3 = rd_f64(call_prim("caml_ba_get_3", &[mat, ti(1), ti(2), ti(1)]));
    let _ = call_prim(
        "caml_ba_set_generic",
        &[mat, mk_blk(0, &[ti(0), ti(1), ti(0)]), mk_f64(9.25)],
    );
    let vg = rd_f64(call_prim(
        "caml_ba_get_generic",
        &[mat, mk_blk(0, &[ti(0), ti(1), ti(0)])],
    ));
    let sliced = call_prim("caml_ba_slice", &[mat, mk_blk(0, &[ti(0)])]);
    let _ = call_prim("caml_ba_set_2", &[sliced, ti(1), ti(0), mk_f64(3.5)]);
    let v2 = rd_f64(call_prim("caml_ba_get_2", &[sliced, ti(1), ti(0)]));
    let f_mat = call_prim("caml_ba_change_layout", &[mat, ti(CAML_BA_FORTRAN_LAYOUT)]);
    let f_sl = call_prim("caml_ba_slice", &[f_mat, mk_blk(0, &[ti(1)])]);
    let reshaped = call_prim("caml_ba_reshape", &[mat, mk_blk(0, &[ti(12)])]);
    check(
        (v3 - 4.5).abs() < 1e-9
            && (vg - 9.25).abs() < 1e-9
            && (v2 - 3.5).abs() < 1e-9
            && f_sl != 0
            && reshaped != 0,
        "Bigarray rank 1..3, generic, slice (C + Fortran), and reshape",
    )?;
    let _ = expect_exn("slice rank overflow", || {
        let _ = call_prim(
            "caml_ba_slice",
            &[mat, mk_blk(0, &[ti(0), ti(0), ti(0), ti(0)])],
        );
    })?;
    let _ = expect_exn("reshape size mismatch", || {
        let _ = call_prim("caml_ba_reshape", &[mat, mk_blk(0, &[ti(5)])]);
    })?;
    Ok(())
}

// ============================================================================
// Stage 2: Port-Injected `Unix` Extension Primitives & Codec Coverage
// ============================================================================

/// Covers all `unix_ext` codecs, `raise_port_error_as_unix`, and `dispatch_unix_ext_prim_with_port`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn port_injected_unix_extensions_and_error_mappings_are_100_percent_covered() -> OlangResult<()> {
    exercise_unix_ext_codecs_and_error_translators()?;
    let sim = SimulatedUnixSyscallDouble::new();
    sim.register_user(UserPasswdRecord {
        name: String::from("olang"),
        uid: 1000,
        gid: 1000,
        home_dir: PathBuf::from("/home/olang"),
        shell: PathBuf::from("/bin/sh"),
    });
    sim.register_group(GroupRecord {
        name: String::from("olang"),
        gid: 1000,
        members: vec![String::from("olang")],
    });
    sim.register_socket(OsDescriptor::new(3), None);
    exercise_port_termios_and_user_group(&sim)?;
    exercise_port_timers_netdb_sockopts_sigwait(&sim)?;
    exercise_port_fault_paths(&sim)?;
    let host_adapter = HostUnixSyscallAdapter::default();
    let alarm_prev = dispatch_unix_ext_prim_with_port("caml_unix_alarm", &[ti(0)], &host_adapter);
    check(alarm_prev == Some(ti(0)), "HostUnixSyscallAdapter alarm(0)")
}

/// Covers every helper encoder, decoder, and `OlangError -> Unix_error / Not_found` branch in `unix_ext`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_unix_ext_codecs_and_error_translators() -> OlangResult<()> {
    let empty_arr = alloc_string_array_rv(&[]);
    let two_arr = alloc_string_array_rv(&[b"alpha".to_vec(), b"beta".to_vec()]);
    check(
        empty_arr.is_block() && two_arr.is_block(),
        "alloc_string_array_rv empty & populated",
    )?;
    check(
        seconds_f64_to_micros(-2.0) == 0
            && seconds_f64_to_micros(f64::NAN) == 0
            && seconds_f64_to_micros(1.5) == 1_500_000,
        "seconds_f64_to_micros edge cases",
    )?;
    let st_non_blk = decode_itimer_status_rv(RuntimeValue::UNIT);
    let st_bits = encode_itimer_status_bits(IntervalTimerStatus {
        interval_micros: 250_000,
        value_micros: 500_000,
    });
    let st_dec = decode_itimer_status_rv(RuntimeValue::from_raw(st_bits.cast_unsigned()));
    // SAFETY: Allocating 2-element `Double_array_tag` (`254`) block to cover `BlockTag::DoubleArray` arm.
    let st_darr = unsafe {
        let fa = olang_rt::ffi::caml_alloc_float_array(2);
        let fa_rv = RuntimeValue::from_raw(fa.cast_unsigned());
        if let Ok(p) = fa_rv.as_block_ptr() {
            p.cast::<f64>().write(0.125);
            p.cast::<f64>().add(1).write(0.375);
        }
        decode_itimer_status_rv(fa_rv)
    };
    let pw_bits = encode_passwd_entry_bits(b"u", b"x", 1, 1, b"g", b"/h", b"/bin/sh");
    let gr_bits = encode_group_entry_bits(b"g", b"x", 1, &[b"u".to_vec()]);
    check(
        st_non_blk.interval_micros == 0
            && st_dec.value_micros == 500_000
            && st_darr.interval_micros == 125_000
            && st_darr.value_micros == 375_000
            && pw_bits != 0
            && gr_bits != 0,
        "itimer (tuple + Double_array_tag), passwd, and group encoders",
    )?;
    for ord in 0..=3 {
        let _ = decode_itimer_kind(ord);
        let _ = decode_terminal_when(ord);
        let _ = decode_terminal_flush(ord);
        let _ = decode_terminal_flow(ord);
    }
    for ord in 0..=10 {
        let _ = decode_socket_int_opt(ord);
    }
    let _ = (decode_socket_float_opt(0), decode_socket_float_opt(1));

    let tio_a = OcamlTerminalIoRecord::from_portable_attrs(TerminalIoAttributes::default());
    let tio_b = OcamlTerminalIoRecord::from_portable_attrs(TerminalIoAttributes {
        input_baud: 9600,
        output_baud: 9600,
        canonical: TerminalCanonicalPolicy::Raw,
        echo: TerminalEchoPolicy::Disabled,
        vmin: 1,
        vtime: 0,
    });
    let tio_rv = RuntimeValue::from_raw(tio_a.to_ocaml_bits().cast_unsigned());
    let tio_round = OcamlTerminalIoRecord::from_ocaml_rv(tio_rv);
    let tio_fallback = OcamlTerminalIoRecord::from_ocaml_rv(RuntimeValue::UNIT);
    let tio_short = OcamlTerminalIoRecord::from_ocaml_rv(RuntimeValue::from_raw(
        mk_blk(0, &[ti(1)]).cast_unsigned(),
    ));
    let t_true = RuntimeValue::TRUE.raw().cast_signed();
    let t_false = RuntimeValue::FALSE.raw().cast_signed();
    let tio_6_tt = OcamlTerminalIoRecord::from_ocaml_rv(RuntimeValue::from_raw(
        mk_blk(0, &[ti(9600), ti(9600), t_true, t_true, ti(1), ti(0)]).cast_unsigned(),
    ));
    let tio_6_ff = OcamlTerminalIoRecord::from_ocaml_rv(RuntimeValue::from_raw(
        mk_blk(0, &[ti(9600), ti(9600), t_false, t_false, ti(1), ti(0)]).cast_unsigned(),
    ));
    check(
        tio_a == tio_round
            && tio_a != tio_b
            && tio_b.to_portable_attrs().canonical == TerminalCanonicalPolicy::Raw
            && tio_fallback.c_csize == 8
            && tio_short.c_csize == 8
            && tio_6_tt != tio_6_ff
            && !format!("{tio_a:?}").is_empty(),
        "OcamlTerminalIoRecord 38-field and 6-field round-trip and equality",
    )?;
    check(
        decode_int_option_rv(RuntimeValue::from_raw(
            encode_int_option_bits(None).cast_unsigned(),
        ))
        .is_none()
            && decode_int_option_rv(RuntimeValue::from_raw(
                encode_int_option_bits(Some(7)).cast_unsigned(),
            )) == Some(7),
        "int option codec",
    )?;
    check(
        encode_unix_error_option_bits(None) == ti(0)
            && encode_unix_error_option_bits(Some(0)) == ti(0)
            && RuntimeValue::from_raw(encode_unix_error_option_bits(Some(2)).cast_unsigned())
                .is_block(),
        "unix error option codec",
    )?;
    exercise_error_kind_mappings()
}

/// Covers every `OlangError` and `std::io::ErrorKind` branch in `raise_port_error_as_unix`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_error_kind_mappings() -> OlangResult<()> {
    let nf_err = OlangError::Io {
        path: PathBuf::from("/missing"),
        source: std::io::Error::new(ErrorKind::NotFound, "missing"),
    };
    let _ = expect_exn("NotFound -> Not_found", || {
        raise_port_error_as_unix(
            &nf_err,
            "getpwnam",
            "u",
            MissingEntryDisposition::RaiseNotFound,
        );
    })?;
    let _ = expect_exn("NotFound -> ENOENT", || {
        raise_port_error_as_unix(
            &nf_err,
            "open",
            "u",
            MissingEntryDisposition::RaiseUnixEnoent,
        );
    })?;
    let perm_err = OlangError::Io {
        path: PathBuf::from("/perm"),
        source: std::io::Error::new(ErrorKind::PermissionDenied, "denied"),
    };
    let _ = expect_exn("RaiseNotFound with non-NotFound Io", || {
        raise_port_error_as_unix(
            &perm_err,
            "getpwnam",
            "u",
            MissingEntryDisposition::RaiseNotFound,
        );
    })?;
    let spawn_err = OlangError::ProcessSpawn {
        binary: PathBuf::from("/missing_bin"),
        args_summary: String::from("--v"),
        source: std::io::Error::new(ErrorKind::NotFound, "missing"),
    };
    let _ = expect_exn("ProcessSpawn -> Unix ENOENT", || {
        raise_port_error_as_unix(
            &spawn_err,
            "create_process",
            "/missing_bin",
            MissingEntryDisposition::RaiseUnixEnoent,
        );
    })?;
    let os_err = OlangError::Io {
        path: PathBuf::from("/os"),
        source: std::io::Error::from_raw_os_error(13),
    };
    let _ = expect_exn("raw_os_error", || {
        raise_port_error_as_unix(
            &os_err,
            "open",
            "",
            MissingEntryDisposition::RaiseUnixEnoent,
        );
    })?;
    for kind in [
        ErrorKind::PermissionDenied,
        ErrorKind::AlreadyExists,
        ErrorKind::InvalidInput,
        ErrorKind::BrokenPipe,
        ErrorKind::TimedOut,
        ErrorKind::Other,
    ] {
        let e = OlangError::Io {
            path: PathBuf::from("/k"),
            source: std::io::Error::new(kind, "synthetic"),
        };
        let _ = expect_exn("synthetic ErrorKind", || {
            raise_port_error_as_unix(&e, "op", "", MissingEntryDisposition::RaiseUnixEnoent);
        })?;
    }
    for dom_err in [
        OlangError::InvalidDomainValue {
            type_name: "fd",
            rejected_value: String::from("-1"),
            constraint: "non-negative",
        },
        OlangError::IntegerOutOfRange {
            value_repr: String::from("999"),
            bounds: "0..10",
        },
        OlangError::RuntimeFault {
            subsystem: "test",
            reason: String::from("fault"),
        },
    ] {
        let _ = expect_exn("non-Io OlangError", || {
            raise_port_error_as_unix(&dom_err, "op", "", MissingEntryDisposition::RaiseUnixEnoent);
        })?;
    }
    Ok(())
}

/// Exercises `termios`, user/group DB, credentials, `mkfifo`, and `utimes` on `SimulatedUnixSyscallDouble`.
///
/// # Arguments
/// * `sim` - [`SimulatedUnixSyscallDouble`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_port_termios_and_user_group(sim: &SimulatedUnixSyscallDouble) -> OlangResult<()> {
    let tio =
        dispatch_unix_ext_prim_with_port("caml_unix_tcgetattr", &[ti(0)], sim).unwrap_or_default();
    check(
        dispatch_unix_ext_prim_with_port("caml_unix_tcsetattr", &[ti(0), ti(1), tio], sim)
            .is_some()
            && dispatch_unix_ext_prim_with_port("caml_unix_tcsendbreak", &[ti(0), ti(0)], sim)
                .is_some()
            && dispatch_unix_ext_prim_with_port("caml_unix_tcdrain", &[ti(0)], sim).is_some()
            && dispatch_unix_ext_prim_with_port("caml_unix_tcflush", &[ti(0), ti(2)], sim)
                .is_some()
            && dispatch_unix_ext_prim_with_port("caml_unix_tcflow", &[ti(0), ti(1)], sim).is_some(),
        "port termios primitives",
    )?;
    let login =
        dispatch_unix_ext_prim_with_port("caml_unix_getlogin", &[ti(0)], sim).unwrap_or_default();
    check(rd_str(login) == "olang", "port getlogin")?;
    check(
        dispatch_unix_ext_prim_with_port("caml_unix_getpwnam", &[mk_str("olang")], sim).is_some()
            && dispatch_unix_ext_prim_with_port("caml_unix_getpwuid", &[ti(1000)], sim).is_some()
            && dispatch_unix_ext_prim_with_port("caml_unix_getgrnam", &[mk_str("olang")], sim)
                .is_some()
            && dispatch_unix_ext_prim_with_port("caml_unix_getgrgid", &[ti(1000)], sim).is_some()
            && dispatch_unix_ext_prim_with_port("caml_unix_getgroups", &[ti(0)], sim).is_some(),
        "port user/group DB primitives",
    )
}

/// Exercises `itimer`/`alarm`, `sockopt`, and `sigwait` on `SimulatedUnixSyscallDouble`.
///
/// # Arguments
/// * `sim` - [`SimulatedUnixSyscallDouble`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_port_timers_netdb_sockopts_sigwait(
    sim: &SimulatedUnixSyscallDouble,
) -> OlangResult<()> {
    let it_val = mk_blk(0, &[mk_f64(0.1), mk_f64(0.2)]);
    check(
        dispatch_unix_ext_prim_with_port("caml_unix_setitimer", &[ti(0), it_val], sim).is_some()
            && dispatch_unix_ext_prim_with_port("caml_unix_getitimer", &[ti(0)], sim).is_some()
            && dispatch_unix_ext_prim_with_port("caml_unix_alarm", &[ti(5)], sim).is_some(),
        "port interval timers",
    )?;
    let some_3 = mk_blk(0, &[ti(3)]);
    sim.enqueue_signal(10);
    check(
        dispatch_unix_ext_prim_with_port(
            "caml_unix_setsockopt_int",
            &[ti(3), ti(0), ti(8192)],
            sim,
        )
        .is_some()
            && dispatch_unix_ext_prim_with_port("caml_unix_getsockopt_int", &[ti(3), ti(0)], sim)
                == Some(ti(8192))
            && dispatch_unix_ext_prim_with_port(
                "caml_unix_setsockopt_optint",
                &[ti(3), ti(0), some_3],
                sim,
            )
            .is_some()
            && dispatch_unix_ext_prim_with_port(
                "caml_unix_getsockopt_optint",
                &[ti(3), ti(0)],
                sim,
            )
            .is_some()
            && dispatch_unix_ext_prim_with_port(
                "caml_unix_setsockopt_float",
                &[ti(3), ti(0), mk_f64(0.5)],
                sim,
            )
            .is_some()
            && dispatch_unix_ext_prim_with_port("caml_unix_getsockopt_float", &[ti(3), ti(0)], sim)
                .is_some()
            && dispatch_unix_ext_prim_with_port("caml_unix_getsockopt_error", &[ti(3)], sim)
                == Some(ti(0))
            && dispatch_unix_ext_prim_with_port("caml_unix_sigwait", &[mk_list(&[ti(10)])], sim)
                == Some(ti(10))
            && dispatch_unix_ext_prim_with_port("caml_unknown_prim", &[], sim).is_none(),
        "port sockopt and sigwait primitives",
    )
}

/// Exercises every fault-injected error branch in `dispatch_unix_ext_prim_with_port`.
///
/// # Arguments
/// * `_sim` - Reference [`SimulatedUnixSyscallDouble`] (unused; fresh unpopulated double exercises all failure paths).
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_port_fault_paths(_sim: &SimulatedUnixSyscallDouble) -> OlangResult<()> {
    let empty_sim = SimulatedUnixSyscallDouble::default();
    empty_sim.set_fault_mode(SyscallFaultMode::FailAll);
    let tio =
        OcamlTerminalIoRecord::from_portable_attrs(TerminalIoAttributes::default()).to_ocaml_bits();
    let it_val = mk_blk(0, &[mk_f64(0.1), mk_f64(0.1)]);
    let calls: &[(&str, Vec<i64>)] = &[
        ("caml_unix_tcgetattr", vec![ti(0)]),
        ("caml_unix_tcsetattr", vec![ti(0), ti(0), tio]),
        ("caml_unix_tcsendbreak", vec![ti(0), ti(0)]),
        ("caml_unix_tcdrain", vec![ti(0)]),
        ("caml_unix_tcflush", vec![ti(0), ti(0)]),
        ("caml_unix_tcflow", vec![ti(0), ti(0)]),
        ("caml_unix_getlogin", vec![ti(0)]),
        ("caml_unix_getpwnam", vec![mk_str("olang")]),
        ("caml_unix_getpwuid", vec![ti(1000)]),
        ("caml_unix_getgrnam", vec![mk_str("olang")]),
        ("caml_unix_getgrgid", vec![ti(1000)]),
        ("caml_unix_getgroups", vec![ti(0)]),
        ("caml_unix_getitimer", vec![ti(0)]),
        ("caml_unix_setitimer", vec![ti(0), it_val]),
        ("caml_unix_alarm", vec![ti(1)]),
        ("caml_unix_getsockopt_int", vec![ti(3), ti(0)]),
        ("caml_unix_setsockopt_int", vec![ti(3), ti(0), ti(1)]),
        ("caml_unix_getsockopt_optint", vec![ti(3), ti(0)]),
        ("caml_unix_setsockopt_optint", vec![ti(3), ti(0), ti(0)]),
        ("caml_unix_getsockopt_float", vec![ti(3), ti(0)]),
        (
            "caml_unix_setsockopt_float",
            vec![ti(3), ti(0), mk_f64(1.0)],
        ),
        ("caml_unix_getsockopt_error", vec![ti(3)]),
        ("caml_unix_sigwait", vec![mk_list(&[ti(10)])]),
    ];
    for (prim, args) in calls {
        let _ = expect_exn(prim, || {
            let _ = dispatch_unix_ext_prim_with_port(prim, args, &empty_sim);
        })?;
    }
    empty_sim.set_fault_mode(SyscallFaultMode::Normal);
    Ok(())
}

// ============================================================================
// Stage 3: Live POSIX `Unix` Extensions (`#[cfg(unix)]`)
// ============================================================================

/// Covers live POSIX `termios` (via real PTY + hooks), passwd/group/creds, `itimer`, `netdb`, `sockopt`, and `sigwait`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
fn live_posix_unix_extensions_are_100_percent_covered() -> OlangResult<()> {
    exercise_live_posix_termios()?;
    exercise_live_posix_user_group_and_creds()?;
    exercise_live_posix_timers_fs_and_netdb()?;
    exercise_live_posix_sockopts_and_sigwait()
}

/// Tests live POSIX `termios` on a real `posix_openpt` pseudo-terminal and all `termios` conversion branches.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
fn exercise_live_posix_termios() -> OlangResult<()> {
    use olang_rt::ffi::unix_ops::unix_ext::{
        apply_ocaml_record_to_termios, baud_to_speed_t, read_null_terminated_cstr_array,
        speed_t_to_baud, termios_to_ocaml_record,
    };
    check(
        speed_t_to_baud(libc::B9600) == 9600
            && speed_t_to_baud(777_777) == 38_400
            && baud_to_speed_t(115_200) == Some(libc::B115200)
            && baud_to_speed_t(12_345).is_none(),
        "POSIX speed_t baud table",
    )?;
    // SAFETY: Null pointer returns empty vector; valid null-terminated array copies strings.
    unsafe {
        check(
            read_null_terminated_cstr_array(ptr::null()).is_empty(),
            "null cstr array",
        )?;
        let mut s1 = *b"alias1\0";
        let arr = [s1.as_mut_ptr().cast::<c_char>(), ptr::null_mut()];
        let parsed = read_null_terminated_cstr_array(arr.as_ptr());
        check(parsed.len() == 1, "1-element cstr array")?;
    }

    // SAFETY: Zeroed `libc::termios` exercises `CS5`..`CS8`, `CSTOPB`, all 24 bool flags, and invalid baud.
    let mut synth: libc::termios = unsafe { core::mem::zeroed() };
    for (cs_mask, cs_num, stop_num, flags_mask) in [
        (libc::CS5, 5_u8, 1_u8, 0_u32),
        (libc::CS6, 6_u8, 2_u8, 0x00FF_FFFF_u32),
        (libc::CS7, 7_u8, 1_u8, 0x0055_5555_u32),
        (libc::CS8, 8_u8, 2_u8, 0x00AA_AAAA_u32),
    ] {
        let mut rec = termios_to_ocaml_record(&synth);
        rec.c_obaud = 9600;
        rec.c_ibaud = 9600;
        rec.c_csize = cs_num;
        rec.c_cstopb = stop_num;
        rec.bool_flags = flags_mask;
        check(
            apply_ocaml_record_to_termios(rec, &mut synth),
            "apply termios",
        )?;
        let back = termios_to_ocaml_record(&synth);
        check(
            back.c_csize == cs_num && (synth.c_cflag & libc::CSIZE) == cs_mask,
            "csize & termios round-trip",
        )?;
    }
    let mut bad_rec = termios_to_ocaml_record(&synth);
    bad_rec.c_obaud = 99_999;
    check(
        !apply_ocaml_record_to_termios(bad_rec, &mut synth),
        "invalid baud rejected",
    )?;
    exercise_live_pty_termios_syscalls()
}

/// Opens a live POSIX master/slave pseudo-terminal pair (`posix_openpt` + `grantpt` + `unlockpt` + `ptsname`)
/// and exercises `tcgetattr`..`tcflow` against both the live TTY slave and deterministic kernel hooks.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
fn exercise_live_pty_termios_syscalls() -> OlangResult<()> {
    // SAFETY: Opening an unprivileged POSIX master/slave PTY pair so `slave_fd` is a genuine TTY on macOS & Linux.
    let master_fd = unsafe { libc::posix_openpt(libc::O_RDWR | libc::O_NOCTTY) };
    if master_fd >= 0 {
        // SAFETY: `master_fd` is a valid master PTY descriptor from `posix_openpt`.
        let slave_fd = unsafe {
            if libc::grantpt(master_fd) == 0 && libc::unlockpt(master_fd) == 0 {
                let name_ptr = libc::ptsname(master_fd);
                if name_ptr.is_null() {
                    -1
                } else {
                    libc::open(name_ptr, libc::O_RDWR | libc::O_NOCTTY)
                }
            } else {
                -1
            }
        };
        if slave_fd >= 0 {
            let fd_tag = ti(i64::from(slave_fd));
            let got_tio = call_prim("caml_unix_tcgetattr", &[fd_tag]);
            for when in 0..=2 {
                let _ = call_prim("caml_unix_tcsetattr", &[fd_tag, ti(when), got_tio]);
            }
            let mut bad_ocaml = OcamlTerminalIoRecord::from_ocaml_rv(RuntimeValue::from_raw(
                got_tio.cast_unsigned(),
            ));
            bad_ocaml.c_ibaud = 12_345;
            let _ = expect_exn("tcsetattr bad baud", || {
                let _ = call_prim(
                    "caml_unix_tcsetattr",
                    &[fd_tag, ti(0), bad_ocaml.to_ocaml_bits()],
                );
            })?;
            let _ = call_prim("caml_unix_tcsendbreak", &[fd_tag, ti(0)]);
            let _ = call_prim("caml_unix_tcdrain", &[fd_tag]);
            for q in 0..=2 {
                let _ = call_prim("caml_unix_tcflush", &[fd_tag, ti(q)]);
            }
            for act in [1, 0, 3, 2] {
                let _ = catch_caml_exception(|| {
                    let _ = call_prim("caml_unix_tcflow", &[fd_tag, ti(act)]);
                    RuntimeValue::UNIT
                });
            }
            // SAFETY: Restoring output flow (`TCOON = 1`) and closing `slave_fd`.
            let _ = unsafe { libc::close(slave_fd) };
        }
        // SAFETY: Closing `master_fd`.
        let _ = unsafe { libc::close(master_fd) };
    }
    for bad_prim in [
        ("caml_unix_tcgetattr", vec![ti(-1)]),
        ("caml_unix_tcsetattr", vec![ti(-1), ti(0), ti(0)]),
        ("caml_unix_tcsendbreak", vec![ti(-1), ti(0)]),
        ("caml_unix_tcdrain", vec![ti(-1)]),
        ("caml_unix_tcflush", vec![ti(-1), ti(0)]),
        ("caml_unix_tcflow", vec![ti(-1), ti(0)]),
    ] {
        let _ = expect_exn(bad_prim.0, || {
            let _ = call_prim(bad_prim.0, &bad_prim.1);
        })?;
    }
    Ok(())
}

/// Tests live POSIX user/group DB (`getlogin`, `getpw*`, `getgr*`, `getgroups`) and delegates hooked credential checks.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
fn exercise_live_posix_user_group_and_creds() -> OlangResult<()> {
    use olang_rt::ffi::unix_ops::unix_ext::check_reentrant_db_status;
    let _ = catch_caml_exception(|| {
        let _ = call_prim("caml_unix_getlogin", &[ti(0)]);
        RuntimeValue::UNIT
    });
    // SAFETY: Current process UID/GID are valid existing IDs in the host passwd/group DB.
    let (cur_user_id, cur_group_id) = unsafe { (libc::getuid(), libc::getgid()) };
    let pw_by_uid = call_prim("caml_unix_getpwuid", &[ti(i64::from(cur_user_id))]);
    let pw_rv = RuntimeValue::from_raw(pw_by_uid.cast_unsigned());
    // SAFETY: Field 0 of `Unix.passwd_entry` is `pw_name : string`.
    let my_name_rv = unsafe { pw_rv.read_field(0) }.unwrap_or(RuntimeValue::UNIT);
    let pw_by_nam = call_prim("caml_unix_getpwnam", &[my_name_rv.raw().cast_signed()]);
    let gr_by_gid = call_prim("caml_unix_getgrgid", &[ti(i64::from(cur_group_id))]);
    let gr_rv = RuntimeValue::from_raw(gr_by_gid.cast_unsigned());
    // SAFETY: Field 0 of `Unix.group_entry` is `gr_name : string`.
    let gr_name_rv = unsafe { gr_rv.read_field(0) }.unwrap_or(RuntimeValue::UNIT);
    let gr_by_nam = call_prim("caml_unix_getgrnam", &[gr_name_rv.raw().cast_signed()]);
    let groups = call_prim("caml_unix_getgroups", &[ti(0)]);
    check(
        pw_by_nam != 0 && gr_by_nam != 0 && groups != 0,
        "live getpwuid/getpwnam/getgrgid/getgrnam/getgroups",
    )?;
    for nf_call in [
        ("caml_unix_getpwnam", vec![mk_str("__no_olang_user_999__")]),
        ("caml_unix_getpwuid", vec![ti(2_147_483_640)]),
        ("caml_unix_getgrnam", vec![mk_str("__no_olang_grp_999__")]),
        ("caml_unix_getgrgid", vec![ti(2_147_483_640)]),
    ] {
        let _ = expect_exn(nf_call.0, || {
            let _ = call_prim(nf_call.0, &nf_call.1);
        })?;
    }
    let _ = expect_exn("check_reentrant_db_status errno", || {
        check_reentrant_db_status(libc::ERANGE, 0, "getpwnam");
    })?;
    exercise_posix_credential_hooks(cur_user_id, cur_group_id)
}

/// Mock `initgroups` hook returning `0`.
///
/// # Returns
/// `0`.
///
/// # Safety
/// Test stub ignoring its raw pointer parameter.
#[cfg(unix)]
const unsafe fn ok_initgroups(_u: *const c_char, _g: u32) -> i32 {
    0
}

/// Mock `setuid`/`setgid` hook returning `0`.
///
/// # Returns
/// `0`.
///
/// # Safety
/// Test stub safe for any `u32`.
#[cfg(unix)]
const unsafe fn ok_u32(_v: u32) -> i32 {
    0
}

/// Mock `setsid` hook returning session ID `4242`.
///
/// # Returns
/// `4242`.
///
/// # Safety
/// Test stub with no side effects.
#[cfg(unix)]
const unsafe fn ok_setsid() -> i32 {
    4242
}

/// Mock `chroot` hook returning `0`.
///
/// # Returns
/// `0`.
///
/// # Safety
/// Test stub ignoring its raw pointer parameter.
#[cfg(unix)]
const unsafe fn ok_chroot(_p: *const c_char) -> i32 {
    0
}

/// Mock `getlogin` hook returning static `"olang_tty"`.
///
/// # Returns
/// Static NUL-terminated `"olang_tty"` pointer.
///
/// # Safety
/// Returns a `'static` NUL-terminated C string literal.
#[cfg(unix)]
const unsafe fn ok_login() -> *const c_char {
    c"olang_tty".as_ptr()
}

/// Mock `getlogin` hook returning `NULL`.
///
/// # Returns
/// `NULL`.
///
/// # Safety
/// Test stub returning null pointer.
#[cfg(unix)]
const unsafe fn null_login() -> *const c_char {
    ptr::null()
}

/// Mock `getgroups` hook returning `0` supplementary groups.
///
/// # Returns
/// `0`.
///
/// # Safety
/// Test stub performing no writes.
#[cfg(unix)]
const unsafe fn zero_groups(_c: i32, _l: *mut u32) -> i32 {
    0
}

/// Mock `sigwait` hook returning `EINVAL`.
///
/// # Returns
/// `libc::EINVAL`.
///
/// # Safety
/// Test stub performing no writes.
#[cfg(unix)]
const unsafe fn fail_sigwait(_s: *const libc::sigset_t, _o: *mut i32) -> i32 {
    libc::EINVAL
}

/// Exercises live harmless credential calls and deterministic `PosixExtKernelHooks` branches.
///
/// # Arguments
/// * `user_id` - Calling process UID.
/// * `group_id` - Calling process GID.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
fn exercise_posix_credential_hooks(user_id: u32, group_id: u32) -> OlangResult<()> {
    use olang_rt::ffi::unix_ops::unix_ext::{
        PosixExtKernelHooks, dispatch_unix_ext_prim_with_hooks,
    };
    for (p, args) in [
        ("caml_unix_setuid", vec![ti(i64::from(user_id))]),
        ("caml_unix_setgid", vec![ti(i64::from(group_id))]),
        (
            "caml_unix_initgroups",
            vec![mk_str("__no_olang_user__"), ti(i64::from(group_id))],
        ),
        (
            "caml_unix_chroot",
            vec![mk_str("/nonexistent_olang_chroot")],
        ),
        ("caml_unix_setsid", vec![ti(0)]),
    ] {
        let _ = catch_caml_exception(|| {
            let _ = call_prim(p, &args);
            RuntimeValue::UNIT
        });
    }
    let mut hooks = PosixExtKernelHooks {
        raw_initgroups: ok_initgroups,
        raw_setuid: ok_u32,
        raw_setgid: ok_u32,
        raw_setsid: ok_setsid,
        raw_chroot: ok_chroot,
        raw_getlogin: ok_login,
        raw_getgroups: zero_groups,
        ..PosixExtKernelHooks::default()
    };
    check(
        dispatch_unix_ext_prim_with_hooks("caml_unix_getlogin", &[ti(0)], hooks)
            .map(rd_str)
            .as_deref()
            == Some("olang_tty")
            && dispatch_unix_ext_prim_with_hooks("caml_unix_getgroups", &[ti(0)], hooks).is_some()
            && dispatch_unix_ext_prim_with_hooks(
                "caml_unix_initgroups",
                &[mk_str("u"), ti(1)],
                hooks,
            )
            .is_some()
            && dispatch_unix_ext_prim_with_hooks("caml_unix_setuid", &[ti(1)], hooks).is_some()
            && dispatch_unix_ext_prim_with_hooks("caml_unix_setgid", &[ti(1)], hooks).is_some()
            && dispatch_unix_ext_prim_with_hooks("caml_unix_setsid", &[ti(0)], hooks)
                == Some(ti(4242))
            && dispatch_unix_ext_prim_with_hooks("caml_unix_chroot", &[mk_str("/")], hooks)
                .is_some(),
        "hooked POSIX credential & getgroups(0) success",
    )?;
    hooks.raw_getlogin = null_login;
    let _ = expect_exn("null getlogin -> ENOENT", || {
        let _ = dispatch_unix_ext_prim_with_hooks("caml_unix_getlogin", &[ti(0)], hooks);
    })?;
    Ok(())
}

/// Tests live POSIX `getitimer`/`setitimer`/`alarm`, `unix_mkfifo`/`utimes`, and `netdb` lookups.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
fn exercise_live_posix_timers_fs_and_netdb() -> OlangResult<()> {
    let dir = make_temp_dir("posix_fs_netdb")?;
    let fifo = dir.join("test.fifo");
    let fifo_s = mk_str(&fifo.to_string_lossy());
    let _ = call_prim("unix_mkfifo", &[fifo_s, ti(0o600)]);
    let _ = call_prim("caml_unix_utimes", &[fifo_s, mk_f64(0.0), mk_f64(0.0)]);
    let _ = call_prim("caml_unix_utimes", &[fifo_s, mk_f64(0.0), mk_f64(1.0)]);
    let _ = call_prim(
        "caml_unix_utimes",
        &[fifo_s, mk_f64(-1.0), mk_f64(1_700_000_000.25)],
    );

    for kind in 0..=2 {
        let _ = call_prim("caml_unix_getitimer", &[ti(kind)]);
    }
    let zero_it = mk_blk(0, &[mk_f64(0.0), mk_f64(0.0)]);
    let _ = call_prim("caml_unix_setitimer", &[ti(2), zero_it]);
    check(call_prim("caml_unix_alarm", &[ti(0)]) == ti(0), "alarm(0)")?;

    let sa4 = mk_blk(1, &[mk_bytes(&[127, 0, 0, 1]), ti(80)]);
    let flags = mk_list(&[ti(0), ti(1), ti(2), ti(3), ti(4)]);
    let ni = call_prim("caml_unix_getnameinfo", &[sa4, mk_list(&[ti(1), ti(3)])]);
    check(ni != 0, "live getnameinfo NUMERICHOST|NUMERICSERV")?;
    let _ = catch_caml_exception(|| {
        let _ = call_prim("caml_unix_getnameinfo", &[sa4, flags]);
        RuntimeValue::UNIT
    });
    check(
        call_prim("caml_unix_gethostbyname", &[mk_str("127.0.0.1")]) != 0
            && call_prim("caml_unix_gethostbyname", &[mk_str("::1")]) != 0,
        "live gethostbyname IPv4 & IPv6 literals",
    )?;
    for bad_h in [
        mk_str(""),
        mk_bytes(b"bad\0host"),
        mk_str("nonexistent.invalid."),
    ] {
        let _ = expect_exn("gethostbyname Not_found", || {
            let _ = call_prim("caml_unix_gethostbyname", &[bad_h]);
        })?;
    }
    exercise_live_posix_addrinfo_proto_serv()
}

/// Mock `getaddrinfo` hook returning `0` while leaving `*res_out` null (`NULL`-chain safety check).
///
/// # Returns
/// `0`.
///
/// # Safety
/// Test stub performing no writes.
#[cfg(unix)]
const unsafe fn ok_null_getaddrinfo(
    _n: *const c_char,
    _s: *const c_char,
    _h: *const libc::addrinfo,
    _r: *mut *mut libc::addrinfo,
) -> i32 {
    0
}

/// Mock `getnameinfo` hook returning `libc::EAI_NONAME` (`Not_found` path on `gethostbyaddr`).
///
/// # Returns
/// `libc::EAI_NONAME`.
///
/// # Safety
/// Test stub performing no writes.
#[cfg(unix)]
const unsafe fn fail_getnameinfo(
    _sa: *const libc::sockaddr,
    _salen: libc::socklen_t,
    _h: *mut c_char,
    _hlen: libc::socklen_t,
    _s: *mut c_char,
    _slen: libc::socklen_t,
    _f: i32,
) -> i32 {
    libc::EAI_NONAME
}

/// Exercises multi-node `IPv6/IPv4/AF_UNIX` `extract_host_entry_from_addrinfo` chains and hooked `netdb` branches.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
fn exercise_addrinfo_multinode_and_netdb_hooks() -> OlangResult<()> {
    use olang_rt::ffi::unix_ops::unix_ext::{
        PosixExtKernelHooks, dispatch_unix_ext_prim_with_hooks, extract_host_entry_from_addrinfo,
    };
    // SAFETY: Stack-allocated 5-node `libc::addrinfo` chain testing empty canonname, null addr, AF_UNIX,
    // duplicate IPv6, mixed IPv4, and `h_name == query_name` (`aliases.is_empty()`).
    unsafe {
        let mut empty_c = *b"\0";
        let mut sun: libc::sockaddr_un = core::mem::zeroed();
        sun.sun_family = libc::sa_family_t::try_from(libc::AF_UNIX).unwrap_or(1);
        let mut sin6: libc::sockaddr_in6 = core::mem::zeroed();
        sin6.sin6_family = libc::sa_family_t::try_from(libc::AF_INET6).unwrap_or(10);
        sin6.sin6_addr.s6_addr = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
        let mut sin4: libc::sockaddr_in = core::mem::zeroed();
        sin4.sin_family = libc::sa_family_t::try_from(libc::AF_INET).unwrap_or(2);

        let mut n4: libc::addrinfo = core::mem::zeroed();
        n4.ai_family = libc::AF_INET;
        n4.ai_addr = (&raw mut sin4).cast::<libc::sockaddr>();

        let mut n3: libc::addrinfo = core::mem::zeroed();
        n3.ai_family = libc::AF_INET6;
        n3.ai_addr = (&raw mut sin6).cast::<libc::sockaddr>();
        n3.ai_next = &raw mut n4;

        let mut n2: libc::addrinfo = core::mem::zeroed();
        n2.ai_family = libc::AF_INET6;
        n2.ai_addr = (&raw mut sin6).cast::<libc::sockaddr>();
        n2.ai_next = &raw mut n3;
        check(
            extract_host_entry_from_addrinfo(&raw const n2, b"same.local")
                .is_some_and(|(h, al, _, _)| h == b"same.local" && al.is_empty()),
            "canon=None falls back to query_name with empty aliases",
        )?;
        let mut canon_v6 = *b"v6.canon\0";
        n2.ai_canonname = canon_v6.as_mut_ptr().cast::<c_char>();

        let mut n1_only_unix: libc::addrinfo = core::mem::zeroed();
        n1_only_unix.ai_family = libc::AF_UNIX;
        n1_only_unix.ai_addr = (&raw mut sun).cast::<libc::sockaddr>();
        check(
            extract_host_entry_from_addrinfo(&raw const n1_only_unix, b"u").is_none(),
            "AF_UNIX-only addrinfo returns None",
        )?;

        let mut n1: libc::addrinfo = n1_only_unix;
        n1.ai_next = &raw mut n2;

        let mut n0: libc::addrinfo = core::mem::zeroed();
        n0.ai_canonname = empty_c.as_mut_ptr().cast::<c_char>();
        n0.ai_addr = ptr::null_mut();
        n0.ai_next = &raw mut n1;

        let got6 = extract_host_entry_from_addrinfo(&raw const n0, b"v6.canon");
        check(
            got6.is_some_and(|(h, al, dom, ips)| {
                h == b"v6.canon" && al.is_empty() && dom == 2 && ips.len() == 1
            }),
            "5-node IPv6/IPv4/AF_UNIX addrinfo chain covered",
        )?;
    }

    let hooks = PosixExtKernelHooks {
        raw_getaddrinfo: ok_null_getaddrinfo,
        raw_getnameinfo: fail_getnameinfo,
        ..PosixExtKernelHooks::default()
    };
    let _ = expect_exn("hooked gethostbyname empty chain", || {
        let _ = dispatch_unix_ext_prim_with_hooks(
            "caml_unix_gethostbyname",
            &[mk_str("h.test")],
            hooks,
        );
    })?;
    let _ = expect_exn("hooked gethostbyaddr EAI_NONAME", || {
        let _ = dispatch_unix_ext_prim_with_hooks(
            "caml_unix_gethostbyaddr",
            &[mk_bytes(&[127, 0, 0, 1])],
            hooks,
        );
    })?;
    Ok(())
}

/// Tests `extract_host_entry_from_addrinfo`, `gethostbyaddr`, `getprotobyname`, and `getservbyname`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
fn exercise_live_posix_addrinfo_proto_serv() -> OlangResult<()> {
    use olang_rt::ffi::unix_ops::unix_ext::extract_host_entry_from_addrinfo;
    // SAFETY: Passing `NULL` and stack-constructed `libc::addrinfo` nodes with valid pointers.
    unsafe {
        check(
            extract_host_entry_from_addrinfo(ptr::null(), b"q").is_none(),
            "NULL addrinfo -> None",
        )?;
        let mut sin: libc::sockaddr_in = core::mem::zeroed();
        sin.sin_family = libc::sa_family_t::try_from(libc::AF_INET).unwrap_or(2);
        sin.sin_addr.s_addr = u32::from_ne_bytes([127, 0, 0, 1]);
        let mut canon_buf = *b"canon.local\0";
        let mut ai: libc::addrinfo = core::mem::zeroed();
        ai.ai_family = libc::AF_INET;
        ai.ai_addr = (&raw mut sin).cast::<libc::sockaddr>();
        ai.ai_canonname = canon_buf.as_mut_ptr().cast::<c_char>();
        let extracted = extract_host_entry_from_addrinfo(&raw const ai, b"alias.local");
        check(
            extracted.is_some_and(|(h, al, d, ips)| {
                h == b"canon.local" && al.len() == 1 && d == 1 && ips.len() == 1
            }),
            "extract_host_entry_from_addrinfo canonical + alias",
        )?;
    }
    let _ = catch_caml_exception(|| {
        let _ = call_prim("caml_unix_gethostbyaddr", &[mk_bytes(&[127, 0, 0, 1])]);
        RuntimeValue::UNIT
    });
    let _ = catch_caml_exception(|| {
        let _ = call_prim(
            "caml_unix_gethostbyaddr",
            &[mk_bytes(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1])],
        );
        RuntimeValue::UNIT
    });
    let _ = expect_exn("gethostbyaddr bad len", || {
        let _ = call_prim("caml_unix_gethostbyaddr", &[mk_bytes(&[1, 2, 3])]);
    })?;
    check(
        call_prim("caml_unix_getprotobyname", &[mk_str("tcp")]) != 0
            && call_prim("caml_unix_getservbyname", &[mk_str("ssh"), mk_str("tcp")]) != 0
            && call_prim("caml_unix_getservbyname", &[mk_str("ssh"), mk_str("")]) != 0,
        "live getprotobyname & getservbyname",
    )?;
    let _ = expect_exn("getprotobyname Not_found", || {
        let _ = call_prim("caml_unix_getprotobyname", &[mk_str("__no_proto_999__")]);
    })?;
    let _ = expect_exn("getservbyname Not_found", || {
        let _ = call_prim(
            "caml_unix_getservbyname",
            &[mk_str("__no_srv_999__"), mk_str("tcp")],
        );
    })?;
    exercise_addrinfo_multinode_and_netdb_hooks()
}

/// Tests live POSIX `getsockopt_*`/`setsockopt_*` on a real TCP socket and `sigwait` (live + hooked).
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
fn exercise_live_posix_sockopts_and_sigwait() -> OlangResult<()> {
    use olang_rt::ffi::unix_ops::unix_ext::{
        PosixExtKernelHooks, dispatch_unix_ext_prim_with_hooks,
    };
    let sock = call_prim("caml_unix_socket", &[ti(0), ti(1), ti(0), ti(0)]);
    let _ = call_prim("caml_unix_setsockopt_int", &[sock, ti(6), ti(1)]);
    let reuse = call_prim("caml_unix_getsockopt_int", &[sock, ti(6)]);
    let _ = call_prim("caml_unix_setsockopt_int", &[sock, ti(9), ti(1)]);
    let nodelay = call_prim("caml_unix_getsockopt_int", &[sock, ti(9)]);
    let _ = call_prim("caml_unix_setsockopt_optint", &[sock, ti(0), ti(0)]);
    let linger_none = call_prim("caml_unix_getsockopt_optint", &[sock, ti(0)]);
    let _ = call_prim(
        "caml_unix_setsockopt_optint",
        &[sock, ti(0), mk_blk(0, &[ti(2)])],
    );
    let linger_some = call_prim("caml_unix_getsockopt_optint", &[sock, ti(0)]);
    let _ = call_prim("caml_unix_setsockopt_float", &[sock, ti(0), mk_f64(0.25)]);
    let _ = call_prim("caml_unix_setsockopt_float", &[sock, ti(1), mk_f64(0.25)]);
    let rcv_t = rd_f64(call_prim("caml_unix_getsockopt_float", &[sock, ti(0)]));
    let snd_t = rd_f64(call_prim("caml_unix_getsockopt_float", &[sock, ti(1)]));
    let serr = call_prim("caml_unix_getsockopt_error", &[sock]);
    let _ = call_prim("caml_unix_close", &[sock]);
    check(
        reuse != ti(0)
            && nodelay != ti(0)
            && linger_none == ti(0)
            && linger_some != ti(0)
            && rcv_t >= 0.0
            && snd_t >= 0.0
            && serr == ti(0),
        "live TCP getsockopt/setsockopt int/optint/float/error",
    )?;

    let _ = expect_exn("sigwait empty mask", || {
        let _ = call_prim("caml_unix_sigwait", &[ti(0)]);
    })?;
    let err_hooks = PosixExtKernelHooks {
        raw_sigwait: fail_sigwait,
        ..PosixExtKernelHooks::default()
    };
    let _ = expect_exn("sigwait errno branch", || {
        let _ = dispatch_unix_ext_prim_with_hooks(
            "caml_unix_sigwait",
            &[mk_list(&[ti(libc::SIGUSR1.into())])],
            err_hooks,
        );
    })?;

    // Real kernel `libc::sigwait` on an isolated thread with `SIGUSR1` masked & self-queued.
    let joined = std::thread::spawn(|| -> bool {
        // SAFETY: Masking `SIGUSR1` on this worker thread, queueing `SIGUSR1`, and calling `sigwait`.
        unsafe {
            let mut set: libc::sigset_t = core::mem::zeroed();
            let _ = libc::sigemptyset(&raw mut set);
            let _ = libc::sigaddset(&raw mut set, libc::SIGUSR1);
            let _ = libc::pthread_sigmask(libc::SIG_BLOCK, &raw const set, ptr::null_mut());
            let _ = libc::pthread_kill(libc::pthread_self(), libc::SIGUSR1);
        }
        let got = call_prim(
            "caml_unix_sigwait",
            &[mk_list(&[ti(0), ti(-12), ti(i64::from(libc::SIGUSR1))])],
        );
        got == ti(-12)
    })
    .join()
    .unwrap_or(false);
    check(joined, "live thread-masked POSIX sigwait delivered SIGUSR1")
}

// ============================================================================
// Stage 4: Portable Cross-Platform `Win32UnixBridge` Coverage
// ============================================================================

/// Covers 100% of `Win32UnixBridge` file/dir/pipe/process/env/time/Winsock2 methods and `dispatch_prim`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn portable_win32_unix_bridge_is_100_percent_covered() -> OlangResult<()> {
    let bridge = Win32UnixBridge::new(
        Arc::new(InMemoryFs::new()),
        Arc::new(SimulatedUnixSyscallDouble::new()),
    );
    check(
        !format!("{bridge:?}").is_empty()
            && !format!("{:?}", Win32UnixBridge::host_default()).is_empty()
            && !format!("{:?}", global_win32_unix_bridge()).is_empty()
            && bridge.syscall_port().getgroups()?.is_empty(),
        "Win32UnixBridge constructors and Debug",
    )?;
    exercise_win32_env_time_and_fs(&bridge)?;
    exercise_win32_pipes_procs_and_winsock(&bridge)?;
    exercise_win32_dispatch_prim(&bridge)
}

/// Covers `Win32UnixBridge` environment, clock/sleep, file open/read/write/seek/stat/truncate, and directory streams.
///
/// # Arguments
/// * `b` - [`Win32UnixBridge`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_win32_env_time_and_fs(b: &Win32UnixBridge) -> OlangResult<()> {
    b.putenv("OLANG_W32", "ok")?;
    check(
        b.getenv("OLANG_W32").as_deref() == Some("ok")
            && b.environment().iter().any(|s| s == "OLANG_W32=ok"),
        "Win32 putenv/getenv/environment",
    )?;
    b.unsetenv("OLANG_W32")?;
    check(
        b.getenv("OLANG_W32").is_none()
            && b.putenv("BAD=KEY", "v").is_err()
            && b.putenv("", "v").is_err()
            && b.putenv("k\0", "v").is_err()
            && b.putenv("k", "v\0").is_err()
            && b.unsetenv("BAD=KEY").is_err()
            && b.unsetenv("").is_err()
            && b.unsetenv("k\0").is_err()
            && b.gettimeofday() > 0.0,
        "Win32 env validation & gettimeofday",
    )?;
    b.sleepf(-0.1);
    b.sleepf(f64::NAN);
    b.sleepf(f64::INFINITY);
    b.sleepf(0.000_05);

    b.mkdir_path(Path::new("/w32/dir"))?;
    let p = Path::new("/w32/dir/file.txt");
    check(
        b.open_file(
            p,
            Win32FileAccess::ReadOnly,
            Win32OpenDisposition::OpenExisting,
        )
        .is_err(),
        "OpenExisting on missing file errors",
    )?;
    let fd_w = b.open_file(
        p,
        Win32FileAccess::ReadWrite,
        Win32OpenDisposition::CreateNewExclusive,
    )?;
    check(
        b.open_file(
            p,
            Win32FileAccess::WriteOnly,
            Win32OpenDisposition::CreateNewExclusive,
        )
        .is_err(),
        "CreateNewExclusive on existing file errors",
    )?;
    check(b.write_fd(fd_w, b"hello")? == 5, "write_fd")?;
    let _ = b.lseek_fd(fd_w, 0, Win32SeekOrigin::Start)?;
    check(b.write_fd(fd_w, b"he")? == 2, "in-place partial write_fd")?;
    let _ = b.lseek_fd(fd_w, 0, Win32SeekOrigin::Start)?;
    check(b.write_fd(fd_w, b"hello")? == 5, "restore 5-byte write_fd")?;
    check(
        b.lseek_fd(fd_w, 0, Win32SeekOrigin::Start)? == 0
            && b.lseek_fd(fd_w, 2, Win32SeekOrigin::Current)? == 2
            && b.lseek_fd(fd_w, -5, Win32SeekOrigin::End)? == 0
            && b.lseek_fd(fd_w, -99, Win32SeekOrigin::Start).is_err(),
        "lseek_fd Start/Current/End & negative error",
    )?;
    let mut rbuf = [0_u8; 8];
    let n = b.read_fd(fd_w, &mut rbuf)?;
    let eof_n = b.read_fd(fd_w, &mut rbuf)?;
    let st1 = b.stat_path(p)?;
    let st2 = b.fstat_fd(fd_w)?;
    let st_dir = b.stat_path(Path::new("/w32/dir"))?;
    check(
        n == 5 && eof_n == 0 && st1 == st2 && st1 != st_dir && st1.byte_size == 5,
        "read_fd, EOF, stat_path, fstat_fd, Win32StatSummary equality",
    )?;
    b.ftruncate_fd(fd_w, 8)?;
    b.ftruncate_fd(fd_w, 3)?;
    b.close_fd(fd_w)?;
    b.truncate_path(p, 10)?;
    exercise_win32_dispositions_and_dirs(b, p, &mut rbuf)
}

/// Covers remaining `Win32OpenDisposition` modes, directory streams, `rename`/`unlink`, and unknown-fd errors.
///
/// # Arguments
/// * `b` - [`Win32UnixBridge`].
/// * `p` - Test file path.
/// * `rbuf` - Scratch read buffer.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_win32_dispositions_and_dirs(
    b: &Win32UnixBridge,
    p: &Path,
    rbuf: &mut [u8; 8],
) -> OlangResult<()> {
    let fd_app = b.open_file(
        p,
        Win32FileAccess::WriteOnly,
        Win32OpenDisposition::CreateAppend,
    )?;
    check(b.read_fd(fd_app, rbuf).is_err(), "read on WriteOnly errors")?;
    let _ = b.write_fd(fd_app, b"!")?;
    b.close_fd(fd_app)?;
    let fd_cim_new = b.open_file(
        Path::new("/w32/dir/sub/new1.txt"),
        Win32FileAccess::WriteOnly,
        Win32OpenDisposition::CreateIfMissing,
    )?;
    b.close_fd(fd_cim_new)?;
    let fd_cim_new2 = b.open_file(
        Path::new("/w32/dir/sub/new2.txt"),
        Win32FileAccess::WriteOnly,
        Win32OpenDisposition::CreateIfMissing,
    )?;
    b.close_fd(fd_cim_new2)?;
    let fd_cim = b.open_file(
        p,
        Win32FileAccess::WriteOnly,
        Win32OpenDisposition::CreateIfMissing,
    )?;
    b.close_fd(fd_cim)?;
    check(
        b.stat_path(Path::new("/w32/no_such_file")).is_err()
            && b.opendir_path(Path::new("/w32/no_such_dir")).is_err(),
        "stat_path and opendir_path NotFound",
    )?;
    let fd_ro = b.open_file(
        p,
        Win32FileAccess::ReadOnly,
        Win32OpenDisposition::OpenExisting,
    )?;
    check(
        b.write_fd(fd_ro, b"x").is_err() && b.ftruncate_fd(fd_ro, 1).is_err(),
        "write/ftruncate on ReadOnly errors",
    )?;
    b.close_fd(fd_ro)?;
    let fd_tr = b.open_file(
        p,
        Win32FileAccess::WriteOnly,
        Win32OpenDisposition::CreateTruncate,
    )?;
    b.close_fd(fd_tr)?;

    let dh = b.opendir_path(Path::new("/w32/dir"))?;
    check(b.readdir_next(dh)?.is_some(), "readdir_next entry")?;
    b.rewinddir_handle(dh)?;
    while b.readdir_next(dh)?.is_some() {}
    b.closedir_handle(dh)?;
    check(
        b.readdir_next(dh).is_err()
            && b.rewinddir_handle(dh).is_err()
            && b.closedir_handle(dh).is_err(),
        "closed dir_handle errors",
    )?;
    let p2 = Path::new("/w32/dir/renamed.txt");
    b.rename_path(p, p2)?;
    b.unlink_path(p2)?;
    let bad = OsDescriptor::new(999_999);
    check(
        b.close_fd(bad).is_err()
            && b.read_fd(bad, rbuf).is_err()
            && b.write_fd(bad, b"a").is_err()
            && b.lseek_fd(bad, 0, Win32SeekOrigin::Start).is_err()
            && b.fstat_fd(bad).is_err()
            && b.ftruncate_fd(bad, 0).is_err(),
        "unknown descriptor error paths",
    )
}

/// Covers `Win32UnixBridge` pipes, child processes, Winsock2 stream/datagram sockets, `select`, and `getaddrinfo`.
///
/// # Arguments
/// * `b` - [`Win32UnixBridge`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_win32_pipes_procs_and_winsock(b: &Win32UnixBridge) -> OlangResult<()> {
    let (pr, pw) = b.open_pipe()?;
    let mut pbuf = [0_u8; 4];
    let (empty_rr, _, _) = b.select_fds(&[pr], &[], &[])?;
    check(
        empty_rr.is_empty()
            && b.read_fd(pr, &mut pbuf)? == 0
            && b.write_fd(pr, b"x").is_err()
            && b.read_fd(pw, &mut pbuf).is_err(),
        "pipe empty select, empty read & wrong-end errors",
    )?;
    let _ = b.write_fd(pw, b"ping")?;
    let (rr, ww, _) = b.select_fds(&[pr], &[pw], &[])?;
    check(rr.len() == 1 && ww.len() == 1, "pipe select readiness")?;
    check(
        b.read_fd(pr, &mut pbuf)? == 4 && &pbuf == b"ping",
        "pipe read",
    )?;
    b.close_fd(pr)?;
    b.close_fd(pw)?;

    let pid = b.create_process(
        Path::new("cmd.exe"),
        &["/c".into(), "ver".into()],
        OsDescriptor::new(0),
        OsDescriptor::new(1),
        OsDescriptor::new(2),
    )?;
    let code = b.waitpid(pid)?;
    check(code.raw_code() == 0, "Win32 create_process/waitpid")?;

    let srv = b.socket();
    let cli = b.socket();
    check(
        b.listen(srv).is_err()
            && b.getsockname(srv).is_err()
            && b.getpeername(srv).is_err()
            && b.accept(srv).is_err(),
        "unbound/unconnected socket errors",
    )?;
    b.bind(
        srv,
        Win32SockAddr::Inet {
            octets: vec![127, 0, 0, 1],
            port: 0,
        },
    )?;
    let srv_addr = b.getsockname(srv)?;
    let dup = b.socket();
    check(b.bind(dup, srv_addr.clone()).is_err(), "EADDRINUSE")?;
    b.close_fd(dup)?;
    check(
        b.connect(cli, srv_addr.clone()).is_err(),
        "connect before listen",
    )?;
    b.listen(srv)?;
    let dup2 = b.socket();
    let (idle_rr, _, _) = b.select_fds(&[dup2], &[], &[])?;
    check(
        idle_rr.is_empty()
            && b.bind(dup2, srv_addr.clone()).is_err()
            && b.connect(OsDescriptor::new(888_888), srv_addr.clone())
                .is_err()
            && b.accept(srv).is_err(),
        "idle select, EADDRINUSE after listen, bad connect fd, accept EAGAIN",
    )?;
    b.close_fd(dup2)?;
    b.connect(cli, srv_addr.clone())?;
    let (srv_ready, _, _) = b.select_fds(&[srv], &[], &[])?;
    check(
        srv_ready.len() == 1,
        "listening srv ready with queued accept",
    )?;
    let (acc_fd, cli_ephem) = b.accept(srv)?;
    check(
        b.getpeername(cli)? == srv_addr && b.getpeername(acc_fd)? == cli_ephem,
        "connected stream peer addresses",
    )?;
    let mut sbuf = [0_u8; 8];
    check(
        b.recv_socket(acc_fd, &mut sbuf).is_err(),
        "empty recv EAGAIN",
    )?;
    check(b.send_socket(cli, b"hello", None)? == 5, "stream send")?;
    let (sr, sw, _) = b.select_fds(&[acc_fd], &[cli], &[])?;
    check(sr.len() == 1 && sw.len() == 1, "socket select readiness")?;
    let (got, _) = b.recv_socket(acc_fd, &mut sbuf)?;
    check(
        got == 5 && sbuf.get(..5) == Some(b"hello".as_slice()),
        "stream recv",
    )?;
    for s in [srv, cli, acc_fd] {
        b.shutdown_socket(s)?;
        b.close_fd(s)?;
    }
    exercise_win32_winsock_udp_and_errors(b, srv_addr)
}

/// Covers `Win32UnixBridge` UDP datagrams, unknown-socket errors, and `getaddrinfo` branches.
///
/// # Arguments
/// * `b` - [`Win32UnixBridge`].
/// * `srv_addr` - Sample [`Win32SockAddr`] for error probes.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_win32_winsock_udp_and_errors(
    b: &Win32UnixBridge,
    srv_addr: Win32SockAddr,
) -> OlangResult<()> {
    let mut sbuf = [0_u8; 8];
    let udp_a = b.socket();
    let udp_b = b.socket();
    let uaddr = Win32SockAddr::UnixPath(String::from("/w32/udp.sock"));
    b.bind(udp_b, uaddr.clone())?;
    check(
        b.send_socket(udp_a, b"x", None).is_err(),
        "unconnected send error",
    )?;
    check(
        b.send_socket(
            udp_a,
            b"x",
            Some(&Win32SockAddr::UnixPath(String::from("/w32/missing.sock"))),
        )
        .is_err(),
        "sendto unbound target error",
    )?;
    check(
        b.send_socket(udp_a, b"dgram", Some(&uaddr))? == 5,
        "sendto dgram",
    )?;
    let (dgot, _) = b.recv_socket(udp_b, &mut sbuf)?;
    check(dgot == 5, "recvfrom dgram")?;
    for s in [udp_a, udp_b] {
        b.shutdown_socket(s)?;
        b.close_fd(s)?;
    }
    let bad = OsDescriptor::new(888_888);
    check(
        b.bind(bad, srv_addr.clone()).is_err()
            && b.listen(bad).is_err()
            && b.connect(bad, srv_addr).is_err()
            && b.accept(bad).is_err()
            && b.getsockname(bad).is_err()
            && b.getpeername(bad).is_err()
            && b.send_socket(bad, b"x", None).is_err()
            && b.recv_socket(bad, &mut sbuf).is_err()
            && b.shutdown_socket(bad).is_err()
            && b.select_fds(&[bad], &[], &[]).is_err(),
        "bad socket fd errors",
    )?;
    check(
        b.getaddrinfo("", "").is_empty()
            && b.getaddrinfo("localhost", "bad_svc").is_empty()
            && !b.getaddrinfo("localhost", "80").is_empty()
            && !b.getaddrinfo("127.0.0.1", "80").is_empty()
            && !b.getaddrinfo("::1", "443").is_empty()
            && !b.getaddrinfo("", "8080").is_empty()
            && b.getaddrinfo("unknown_host", "").is_empty(),
        "Win32 getaddrinfo branches",
    )
}

/// Covers OCaml ABI `Win32UnixBridge::dispatch_prim` and `decode_win32_sockaddr_rv`/`encode_win32_sockaddr_rv`.
///
/// # Arguments
/// * `b` - [`Win32UnixBridge`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_win32_dispatch_prim(b: &Win32UnixBridge) -> OlangResult<()> {
    let u_sa = Win32SockAddr::UnixPath(String::from("/w32/rpc.sock"));
    let i_sa = Win32SockAddr::Inet {
        octets: vec![127, 0, 0, 1],
        port: 9001,
    };
    let ipv6_addr = Win32SockAddr::Inet {
        octets: vec![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        port: 9002,
    };
    check(
        u_sa < i_sa
            && decode_win32_sockaddr_rv(encode_win32_sockaddr_rv(&u_sa)) == u_sa
            && decode_win32_sockaddr_rv(encode_win32_sockaddr_rv(&i_sa)) == i_sa
            && decode_win32_sockaddr_rv(encode_win32_sockaddr_rv(&ipv6_addr)) == ipv6_addr,
        "Win32SockAddr Ord & OCaml IPv4/IPv6/Unix sockaddr codec",
    )?;
    let _ = expect_exn("bad sockaddr octets", || {
        let bad = RuntimeValue::from_raw(mk_blk(1, &[mk_bytes(&[1, 2, 3]), ti(1)]).cast_unsigned());
        let _ = decode_win32_sockaddr_rv(bad);
    })?;

    let _ = b.dispatch_prim("caml_unix_putenv", &[mk_str("W32K=W32V")]);
    let _ = b.dispatch_prim("caml_unix_putenv", &[mk_str("W32NOEQ")]);
    let _ = b.dispatch_prim("caml_unix_putenv", &[mk_str("W32K2"), mk_str("V2")]);
    check(
        b.dispatch_prim("caml_unix_getenv", &[mk_str("W32K")])
            .map(rd_str)
            .as_deref()
            == Some("W32V")
            && b.dispatch_prim("caml_unix_environment", &[ti(0)]).is_some()
            && b.dispatch_prim("caml_unix_unsetenv", &[mk_str("W32K")])
                .is_some()
            && b.dispatch_prim("caml_unix_gettimeofday", &[ti(0)])
                .is_some()
            && b.dispatch_prim("caml_unix_sleep", &[mk_f64(0.0)]).is_some(),
        "dispatch_prim env & time",
    )?;
    let _ = expect_exn("getenv Not_found", || {
        let _ = b.dispatch_prim("caml_unix_getenv", &[mk_str("MISSING_W32")]);
    })?;

    let _ = b.dispatch_prim("caml_unix_mkdir", &[mk_str("/d"), ti(0o755)]);
    let p_str = mk_str("/d/a.bin");
    let fd = b
        .dispatch_prim(
            "caml_unix_open",
            &[p_str, mk_list(&[ti(2), ti(6), ti(5)]), ti(0o644)],
        )
        .unwrap_or(ti(0));
    let raw_fd = RuntimeValue::from_raw(fd.cast_unsigned())
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    let _ = b.dispatch_prim(
        "caml_unix_write",
        &[ti(raw_fd), mk_str("abcd"), ti(0), ti(4)],
    );
    let _ = b.dispatch_prim("caml_unix_lseek", &[ti(raw_fd), ti(0), ti(0)]);
    let _ = b.dispatch_prim("caml_unix_lseek", &[ti(raw_fd), ti(0), ti(1)]);
    let _ = b.dispatch_prim("caml_unix_lseek", &[ti(raw_fd), ti(-4), ti(2)]);
    let _ = b.dispatch_prim(
        "caml_unix_select",
        &[mk_list(&[ti(raw_fd)]), ti(0), ti(0), mk_f64(0.0)],
    );
    let pos64 = unsafe { caml_copy_int64(0) };
    let _ = b.dispatch_prim("caml_unix_lseek_64", &[ti(raw_fd), pos64, ti(0)]);
    let rbuf = mk_str("0000");
    let _ = b.dispatch_prim("caml_unix_read", &[ti(raw_fd), rbuf, ti(0), ti(4)]);
    check(
        rd_str(rbuf) == "abcd",
        "dispatch_prim file write/lseek/read",
    )?;
    let _ = b.dispatch_prim("caml_unix_fstat", &[ti(raw_fd)]);
    let _ = b.dispatch_prim("caml_unix_fstat_64", &[ti(raw_fd)]);
    let _ = b.dispatch_prim("caml_unix_ftruncate", &[ti(raw_fd), ti(2)]);
    let sz64 = unsafe { caml_copy_int64(6) };
    let _ = b.dispatch_prim("caml_unix_ftruncate_64", &[ti(raw_fd), sz64]);
    let _ = b.dispatch_prim("caml_unix_close", &[ti(raw_fd)]);
    let _ = b.dispatch_prim("caml_unix_stat", &[p_str]);
    let _ = b.dispatch_prim("caml_unix_stat_64", &[p_str]);
    let _ = b.dispatch_prim("caml_unix_truncate", &[p_str, ti(4)]);
    let _ = b.dispatch_prim("caml_unix_truncate_64", &[p_str, sz64]);

    let dh_tag = b
        .dispatch_prim("caml_unix_opendir", &[mk_str("/d")])
        .unwrap_or(ti(0));
    let dh = RuntimeValue::from_raw(dh_tag.cast_unsigned())
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    let _ = b.dispatch_prim("caml_unix_readdir", &[ti(dh)]);
    let _ = b.dispatch_prim("caml_unix_rewinddir", &[ti(dh)]);
    let _ = b.dispatch_prim("caml_unix_readdir", &[ti(dh)]);
    let _ = expect_exn("dispatch readdir EOF", || {
        let _ = b.dispatch_prim("caml_unix_readdir", &[ti(dh)]);
    })?;
    let _ = b.dispatch_prim("caml_unix_closedir", &[ti(dh)]);
    let renamed_str = mk_str("/d/b.bin");
    let _ = b.dispatch_prim("caml_unix_rename", &[p_str, renamed_str]);
    let _ = b.dispatch_prim("caml_unix_unlink", &[renamed_str]);
    exercise_win32_dispatch_proc_and_sockets(b)
}

/// Covers `Win32UnixBridge::dispatch_prim` process/pipe and Winsock2/DNS/fallback arms.
///
/// # Arguments
/// * `b` - [`Win32UnixBridge`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_win32_dispatch_proc_and_sockets(b: &Win32UnixBridge) -> OlangResult<()> {
    let pipe_tup = b.dispatch_prim("caml_unix_pipe", &[ti(0)]).unwrap_or(ti(0));
    check(pipe_tup != ti(0), "dispatch_prim pipe")?;
    let argv = mk_blk(0, &[mk_str("prog"), mk_str("--ok")]);
    let envp = mk_blk(0, &[mk_str("K=1")]);
    let pid1 = b
        .dispatch_prim(
            "caml_unix_create_process",
            &[mk_str("prog"), argv, ti(0), ti(1), ti(2)],
        )
        .unwrap_or(ti(0));
    let raw_p1 = RuntimeValue::from_raw(pid1.cast_unsigned()).to_int64_or_zero_helper();
    let _ = b.dispatch_prim("caml_unix_waitpid", &[ti(0), ti(raw_p1)]);
    let pid2 = b
        .dispatch_prim(
            "caml_unix_create_process_env",
            &[mk_str("prog"), argv, envp, ti(0), ti(1), ti(2)],
        )
        .unwrap_or(ti(0));
    let raw_p2 = RuntimeValue::from_raw(pid2.cast_unsigned()).to_int64_or_zero_helper();
    let _ = b.dispatch_prim("caml_unix_waitpid", &[ti(0), ti(raw_p2)]);
    exercise_win32_dispatch_sockets(b)
}

/// Covers `Win32UnixBridge::dispatch_prim` Winsock2, `select`, `getaddrinfo`, and port fallback arms.
///
/// # Arguments
/// * `b` - [`Win32UnixBridge`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_win32_dispatch_sockets(b: &Win32UnixBridge) -> OlangResult<()> {
    let s_srv = b
        .dispatch_prim("caml_unix_socket", &[ti(0), ti(1), ti(0), ti(0)])
        .unwrap_or(ti(0))
        .untag_helper();
    let s_cli = b
        .dispatch_prim("caml_unix_socket", &[ti(0), ti(1), ti(0), ti(0)])
        .unwrap_or(ti(0))
        .untag_helper();
    let bind_sa = encode_win32_sockaddr_rv(&Win32SockAddr::Inet {
        octets: vec![127, 0, 0, 1],
        port: 0,
    })
    .raw()
    .cast_signed();
    let _ = b.dispatch_prim("caml_unix_bind", &[ti(s_srv), bind_sa]);
    let actual_sa = b
        .dispatch_prim("caml_unix_getsockname", &[ti(s_srv)])
        .unwrap_or(ti(0));
    let _ = b.dispatch_prim("caml_unix_listen", &[ti(s_srv), ti(4)]);
    let _ = b.dispatch_prim("caml_unix_connect", &[ti(s_cli), actual_sa]);
    let acc_pair = b
        .dispatch_prim("caml_unix_accept", &[ti(0), ti(s_srv)])
        .unwrap_or(ti(0));
    let acc_rv = RuntimeValue::from_raw(acc_pair.cast_unsigned());
    // SAFETY: `accept` returns 2-tuple `(fd, sockaddr)`.
    let s_acc = unsafe { acc_rv.read_field(0) }
        .unwrap_or(RuntimeValue::UNIT)
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    let _ = b.dispatch_prim("caml_unix_getpeername", &[ti(s_cli)]);
    let _ = b.dispatch_prim(
        "caml_unix_send",
        &[ti(s_cli), mk_str("hi"), ti(0), ti(2), ti(0)],
    );
    let _ = b.dispatch_prim(
        "caml_unix_select",
        &[
            mk_list(&[ti(s_acc)]),
            mk_list(&[ti(s_cli)]),
            ti(0),
            mk_f64(0.0),
        ],
    );
    let rbuf = mk_str("..");
    let _ = b.dispatch_prim("caml_unix_recv", &[ti(s_acc), rbuf, ti(0), ti(2), ti(0)]);
    let _ = b.dispatch_prim(
        "caml_unix_sendto",
        &[ti(s_cli), mk_str("yo"), ti(0), ti(2), ti(0), actual_sa],
    );
    let _ = b.dispatch_prim(
        "caml_unix_recvfrom",
        &[ti(s_srv), rbuf, ti(0), ti(2), ti(0)],
    );
    let _ = b.dispatch_prim("caml_unix_shutdown", &[ti(s_cli), ti(0)]);
    let _ = b.dispatch_prim(
        "caml_unix_getaddrinfo",
        &[mk_str("localhost"), mk_str("80"), ti(0)],
    );
    check(
        b.dispatch_prim("caml_unix_alarm", &[ti(0)]) == Some(ti(0))
            && b.dispatch_prim("caml_totally_unknown", &[]).is_none(),
        "dispatch_prim port fallback & None branch",
    )?;
    exercise_win32_dispatch_open_modes_and_errors(b)
}

/// Covers all `caml_unix_open` flag-decoding arms and every error-raising branch in `Win32UnixBridge::dispatch_prim`.
///
/// # Arguments
/// * `b` - [`Win32UnixBridge`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_win32_dispatch_open_modes_and_errors(b: &Win32UnixBridge) -> OlangResult<()> {
    let _ = b.dispatch_prim("caml_unix_mkdir", &[mk_str("/modes"), ti(0o755)]);
    for (p, flags) in [
        ("/modes/excl.bin", vec![ti(1), ti(5), ti(7)]),
        ("/modes/app.bin", vec![ti(1), ti(4)]),
        ("/modes/cim.bin", vec![ti(0), ti(5)]),
        ("/modes/cim.bin", vec![ti(0)]),
        ("/modes/excl.bin", vec![ti(0), ti(7)]),
    ] {
        let fd = b
            .dispatch_prim("caml_unix_open", &[mk_str(p), mk_list(&flags), ti(0o644)])
            .unwrap_or(ti(0))
            .untag_helper();
        let _ = b.dispatch_prim("caml_unix_close", &[ti(fd)]);
    }
    exercise_win32_dispatch_fault_matrix()
}

/// Exercises every `raise_port_error_as_unix` failure branch across `Win32UnixBridge::dispatch_prim`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_win32_dispatch_fault_matrix() -> OlangResult<()> {
    let sim = Arc::new(SimulatedUnixSyscallDouble::new());
    sim.set_fault_mode(SyscallFaultMode::FailAll);
    let fb = Win32UnixBridge::new(Arc::new(InMemoryFs::new()), sim);
    let sa = encode_win32_sockaddr_rv(&Win32SockAddr::UnixPath(String::from("/no.s")))
        .raw()
        .cast_signed();
    let argv = mk_blk(0, &[mk_str("p")]);
    let buf = mk_str("xx");
    let bad = ti(999_999);
    let errs: &[(&str, Vec<i64>)] = &[
        ("caml_unix_putenv", vec![mk_str("")]),
        ("caml_unix_unsetenv", vec![mk_str("BAD=K")]),
        ("caml_unix_open", vec![mk_str("/missing"), ti(0), ti(0o644)]),
        ("caml_unix_close", vec![bad]),
        ("caml_unix_read", vec![bad, buf, ti(0), ti(1)]),
        ("caml_unix_write", vec![bad, buf, ti(0), ti(1)]),
        ("caml_unix_lseek", vec![bad, ti(0), ti(0)]),
        ("caml_unix_stat", vec![mk_str("/missing")]),
        ("caml_unix_fstat", vec![bad]),
        ("caml_unix_truncate", vec![mk_str("/missing"), ti(0)]),
        ("caml_unix_ftruncate", vec![bad, ti(0)]),
        ("caml_unix_opendir", vec![mk_str("/missing_dir")]),
        ("caml_unix_readdir", vec![bad]),
        ("caml_unix_rewinddir", vec![bad]),
        ("caml_unix_closedir", vec![bad]),
        ("caml_unix_rename", vec![mk_str("/no_a"), mk_str("/no_b")]),
        ("caml_unix_unlink", vec![mk_str("/no_a")]),
        ("caml_unix_pipe", vec![ti(0)]),
        (
            "caml_unix_create_process",
            vec![mk_str("p"), argv, ti(0), ti(1), ti(2)],
        ),
        ("caml_unix_waitpid", vec![ti(0), ti(9999)]),
        ("caml_unix_bind", vec![bad, sa]),
        ("caml_unix_listen", vec![bad, ti(1)]),
        ("caml_unix_connect", vec![bad, sa]),
        ("caml_unix_accept", vec![ti(0), bad]),
        ("caml_unix_getsockname", vec![bad]),
        ("caml_unix_getpeername", vec![bad]),
        ("caml_unix_send", vec![bad, buf, ti(0), ti(1), ti(0)]),
        ("caml_unix_recv", vec![bad, buf, ti(0), ti(1), ti(0)]),
        ("caml_unix_shutdown", vec![bad, ti(0)]),
        (
            "caml_unix_select",
            vec![mk_list(&[bad]), ti(0), ti(0), mk_f64(0.0)],
        ),
    ];
    for (p, args) in errs {
        let _ = expect_exn(p, || {
            let _ = fb.dispatch_prim(p, args);
        })?;
    }
    let dir = make_temp_dir("w32_mkdir_fail")?;
    let blocking_file = dir.join("not_a_dir");
    fs::write(&blocking_file, b"x").map_err(|source| OlangError::Io {
        path: blocking_file.clone(),
        source,
    })?;
    let bad_sub = blocking_file.join("child");
    let host_b = Win32UnixBridge::host_default();
    let _ = expect_exn("caml_unix_mkdir under regular file", || {
        let _ = host_b.dispatch_prim(
            "caml_unix_mkdir",
            &[mk_str(&bad_sub.to_string_lossy()), ti(0o755)],
        );
    })?;
    Ok(())
}

/// Convenience extension trait keeping tagged-integer extraction concise in test helpers.
trait TestUntagExt {
    /// Extracts untagged `i64` from a `RuntimeValue` or raw word.
    ///
    /// # Returns
    /// Untagged `i64`.
    fn untag_helper(self) -> i64;
}

impl TestUntagExt for i64 {
    fn untag_helper(self) -> i64 {
        RuntimeValue::from_raw(self.cast_unsigned())
            .to_int63()
            .map_or(0, OcamlInt63::raw)
    }
}

/// Convenience extension on [`RuntimeValue`] for extracting untagged `i64`.
trait RvUntagExt {
    /// Extracts untagged `i64` or `0`.
    ///
    /// # Returns
    /// Untagged `i64`.
    fn to_int64_or_zero_helper(self) -> i64;
}

impl RvUntagExt for RuntimeValue {
    fn to_int64_or_zero_helper(self) -> i64 {
        self.to_int63().map_or(0, OcamlInt63::raw)
    }
}

// ============================================================================
// Stage 5: Typestate-Verified `OLANGDYN\x02` `Dynlink` Coverage
// ============================================================================

/// Synthetic plugin closure entrypoint registered in `@__olang_plugin_descriptor`'s code table.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `arg` - Argument word.
///
/// # Returns
/// `arg` unchanged.
const extern "C" fn synthetic_plugin_closure_fn(_ds: *mut CamlDomainState, arg: i64) -> i64 {
    arg
}

/// Synthetic plugin top-level initializer incrementing [`VERIFIED_INIT_RUNS`].
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
extern "C" fn synthetic_plugin_init_ok(_ds: *mut CamlDomainState) {
    let _ = VERIFIED_INIT_RUNS.fetch_add(1, Ordering::SeqCst);
}

/// Synthetic plugin top-level initializer raising `Failure("plugin_init_boom")`.
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
extern "C" fn synthetic_plugin_init_fail(_ds: *mut CamlDomainState) {
    raise_named_with_rust_str("Failure", "plugin_init_boom");
}

/// Covers `OLANGDYN\x02` binary codecs, all 4 phantom typestates, all 11 `DynlinkErrorKind`s, and FFI dispatch.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verified_dynlink_typestates_policies_and_codecs_are_100_percent_covered() -> OlangResult<()> {
    exercise_dynlink_descriptor_codec_and_corruptions()?;
    exercise_dynlink_typestates_and_all_policy_rejections()?;
    exercise_dynlink_ffi_dispatch_and_host_ops()
}

/// Covers `encode_plugin_descriptor_v2`, `decode_plugin_descriptor_v2`, `read_plugin_descriptor_from_addr`,
/// and every binary corruption rejection branch.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_dynlink_descriptor_codec_and_corruptions() -> OlangResult<()> {
    check(
        PluginFfiSafety::PureSafeOcaml.to_wire_byte() == 0
            && PluginFfiSafety::UsesUnsafeFfi.to_wire_byte() == 1
            && PluginFfiSafety::from_wire_byte(0) == Some(PluginFfiSafety::PureSafeOcaml)
            && PluginFfiSafety::from_wire_byte(1) == Some(PluginFfiSafety::UsesUnsafeFfi)
            && PluginFfiSafety::from_wire_byte(9).is_none()
            && DynlinkSafetyPolicy::from_bool_allow(true)
                == DynlinkSafetyPolicy::AllowUnsafeModules
            && DynlinkSafetyPolicy::from_bool_allow(false)
                == DynlinkSafetyPolicy::ForbidUnsafeModules,
        "PluginFfiSafety & DynlinkSafetyPolicy conversions",
    )?;
    let allow_set = DynlinkAllowedUnitsPolicy::AllowOnly(BTreeSet::from([String::from("Stdlib")]));
    let block_set = DynlinkAllowedUnitsPolicy::Prohibit(BTreeSet::from([String::from("Unix")]));
    check(
        DynlinkAllowedUnitsPolicy::DefaultAvailable.permits_unit("Anything")
            && allow_set.permits_unit("Stdlib")
            && !allow_set.permits_unit("Unix")
            && !block_set.permits_unit("Unix")
            && block_set.permits_unit("Stdlib"),
        "DynlinkAllowedUnitsPolicy::permits_unit",
    )?;

    let p = Path::new("/plugins/codec.cmxs");
    let sha_a = compute_interface_sha256_tag("PluginA", b"v1");
    let sha_std = compute_interface_sha256_tag("Stdlib", b"olang-5.5.2-stdlib");
    let full = ParsedPluginDescriptorV2 {
        ffi_safety: PluginFfiSafety::PureSafeOcaml,
        implements_interfaces: vec![String::from("PluginApi")],
        exported_units: vec![(String::from("PluginA"), sha_a)],
        imported_units: vec![(String::from("Stdlib"), sha_std)],
        stackmap_section: Some(LoadedSectionRange {
            virtual_addr: 0x1000,
            byte_len: 16,
        }),
        eh_frame_section: Some(LoadedSectionRange {
            virtual_addr: 0x2000,
            byte_len: 32,
        }),
        backtrace_sites_section: Some(LoadedSectionRange {
            virtual_addr: 0x3000,
            byte_len: 64,
        }),
        closure_code_table: Some(([0x42; 16], vec![0x4000, 0x4010])),
        global_roots: vec![0x5000],
        initializer_addr: Some(0x6000),
    };
    let enc_full = encode_plugin_descriptor_v2(&full);
    let dec_full = decode_plugin_descriptor_v2(&enc_full, p)?;
    let full_addr = u64::try_from(enc_full.as_ptr().expose_provenance()).unwrap_or(0);
    // SAFETY: `enc_full` is a live `OLANGDYN\x02` byte buffer in memory.
    let dec_from_ptr = unsafe { read_plugin_descriptor_from_addr(full_addr, p) }?;
    check(
        dec_full == full && dec_from_ptr == full && !format!("{dec_full:?}").is_empty(),
        "full OLANGDYN\\x02 round-trip",
    )?;

    let minimal = ParsedPluginDescriptorV2 {
        ffi_safety: PluginFfiSafety::UsesUnsafeFfi,
        implements_interfaces: Vec::new(),
        exported_units: Vec::new(),
        imported_units: Vec::new(),
        stackmap_section: None,
        eh_frame_section: None,
        backtrace_sites_section: None,
        closure_code_table: None,
        global_roots: Vec::new(),
        initializer_addr: None,
    };
    let enc_min = encode_plugin_descriptor_v2(&minimal);
    check(
        decode_plugin_descriptor_v2(&enc_min, p)? == minimal && minimal != full,
        "minimal OLANGDYN\\x02 round-trip",
    )?;
    exercise_descriptor_corruption_cases(&enc_full, &enc_min, p)
}

/// Writes `v.len()` as a little-endian `u32` into the `total_byte_len` header slot (`12..16`) of `v`.
///
/// # Arguments
/// * `v` - Mutable `OLANGDYN\x02` descriptor buffer (`>= 16` bytes).
///
/// # Returns
/// `v` with `v[12..16]` matching `v.len()`.
fn patch_desc_len(mut v: Vec<u8>) -> Vec<u8> {
    if let Ok(len_u32) = u32::try_from(v.len()) {
        let _ = v.splice(12..16, len_u32.to_le_bytes());
    }
    v
}

/// Builds malformed `OLANGDYN\x02` descriptors with valid `declared_len` exercising every body bound check.
///
/// # Arguments
/// * `enc_full` - Reference valid full descriptor.
///
/// # Returns
/// Vector of malformed `OLANGDYN\x02` byte vectors.
fn build_body_bound_corruption_vectors(enc_full: &[u8]) -> Vec<Vec<u8>> {
    let mk_hdr = |flags: u16, body: &[u8]| -> Vec<u8> {
        let mut out = PLUGIN_DESCRIPTOR_V2_MAGIC.to_vec();
        out.push(0);
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&0_u32.to_le_bytes());
        out.extend_from_slice(body);
        patch_desc_len(out)
    };
    let trunc_body = patch_desc_len(enc_full.get(..22).unwrap_or_default().to_vec());
    let empty_str = mk_hdr(0, &[1, 0, 0, 0, 0, 0, 0, 0]);
    let bad_utf8 = mk_hdr(0, &[1, 0, 0, 0, 1, 0, 0, 0, 0xFF]);
    let mut huge_ifaces_b = Vec::new();
    huge_ifaces_b.extend_from_slice(&70_000_u32.to_le_bytes());
    let mut huge_units_b = vec![0, 0, 0, 0];
    huge_units_b.extend_from_slice(&70_000_u32.to_le_bytes());
    let mut huge_fns_b = vec![0_u8; 12 + 16];
    huge_fns_b.extend_from_slice(&2_000_000_u32.to_le_bytes());
    let mut huge_roots_b = vec![0_u8; 12];
    huge_roots_b.extend_from_slice(&2_000_000_u32.to_le_bytes());
    vec![
        trunc_body,
        empty_str,
        bad_utf8,
        mk_hdr(0, &huge_ifaces_b),
        mk_hdr(0, &huge_units_b),
        mk_hdr(0x0008, &huge_fns_b),
        mk_hdr(0, &huge_roots_b),
    ]
}

/// Verifies that every malformed `OLANGDYN\x02` header/body mutation is rejected cleanly without panic.
///
/// # Arguments
/// * `enc_full` - Valid encoded full descriptor.
/// * `enc_min` - Valid encoded minimal descriptor.
/// * `p` - Diagnostic plugin path.
///
/// # Errors
/// Returns [`OlangError`] if any malformed input is accepted.
fn exercise_descriptor_corruption_cases(
    enc_full: &[u8],
    enc_min: &[u8],
    p: &Path,
) -> OlangResult<()> {
    check(
        decode_plugin_descriptor_v2(b"short", p).is_err(),
        "short slice",
    )?;
    let mut bad_magic = enc_min.to_vec();
    if let Some(s) = bad_magic.get_mut(..8) {
        s.copy_from_slice(b"BADMAGIC");
    }
    let mut bad_ver = enc_min.to_vec();
    if let Some(b) = bad_ver.get_mut(8) {
        *b = 0x99;
    }
    let mut bad_safety = enc_min.to_vec();
    if let Some(b) = bad_safety.get_mut(9) {
        *b = 7;
    }
    let mut bad_flags = enc_min.to_vec();
    if let Some(s) = bad_flags.get_mut(10..12) {
        s.copy_from_slice(&0x8000_u16.to_le_bytes());
    }
    let mut bad_len = enc_min.to_vec();
    if let Some(s) = bad_len.get_mut(12..16) {
        s.copy_from_slice(&8_u32.to_le_bytes());
    }
    let mut trailing = enc_min.to_vec();
    trailing.push(0xEE);
    let trailing = patch_desc_len(trailing);
    let oversized = vec![0_u8; 16 * 1024 * 1024 + 1];

    for bad in [
        bad_magic.as_slice(),
        bad_ver.as_slice(),
        bad_safety.as_slice(),
        bad_flags.as_slice(),
        bad_len.as_slice(),
        trailing.as_slice(),
        oversized.as_slice(),
        enc_full.get(..20).unwrap_or_default(),
    ] {
        check(
            decode_plugin_descriptor_v2(bad, p).is_err(),
            "corrupted header descriptor rejected",
        )?;
    }
    for body_bad in build_body_bound_corruption_vectors(enc_full) {
        check(
            decode_plugin_descriptor_v2(&body_bad, p).is_err(),
            "corrupted body descriptor rejected",
        )?;
    }

    // SAFETY: Testing `read_plugin_descriptor_from_addr` on null and 16+ byte buffers.
    unsafe {
        check(
            read_plugin_descriptor_from_addr(0, p).is_err()
                && read_plugin_descriptor_from_addr(
                    u64::try_from(bad_magic.as_ptr().expose_provenance()).unwrap_or(0),
                    p,
                )
                .is_err()
                && read_plugin_descriptor_from_addr(
                    u64::try_from(bad_ver.as_ptr().expose_provenance()).unwrap_or(0),
                    p,
                )
                .is_err()
                && read_plugin_descriptor_from_addr(
                    u64::try_from(bad_len.as_ptr().expose_provenance()).unwrap_or(0),
                    p,
                )
                .is_err(),
            "read_plugin_descriptor_from_addr error branches",
        )?;
    }
    Ok(())
}

/// Exercises the 4 phantom typestates (`RawPluginPath` -> `VerifiedPluginHeader` -> `RegisteredPluginSections`
/// -> `InitializedPlugin`), section registration, and all policy/digest/initializer rejection paths.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_dynlink_typestates_and_all_policy_rejections() -> OlangResult<()> {
    let double = InMemoryDynlinkDouble::new();
    let reg = DynlinkRegistry::with_empty_main_units(DynlinkPolicyConfig {
        safety_policy: DynlinkSafetyPolicy::ForbidUnsafeModules,
        legacy_policy: LegacyUnverifiedPluginPolicy::ForbidLegacyWithoutDescriptor,
        allowed_units: DynlinkAllowedUnitsPolicy::DefaultAvailable,
    });
    let std_sha = compute_interface_sha256_tag("Stdlib", b"test");
    reg.register_main_unit("Stdlib", std_sha);
    reg.register_main_unit("Stdlib", std_sha);
    let api_sha = compute_interface_sha256_tag("HostApi", b"v1");
    reg.register_public_interface("HostApi", Some(api_sha));

    // 1. NUL path & missing plugin -> CannotOpenDynamicLibrary.
    check(
        RawPluginPath::new(&double, "bad\0.cmxs", DynlibSymbolVisibility::GlobalPublic)
            .open_and_verify_with_registry(&reg)
            .is_err()
            && RawPluginPath::new(&double, "/no.cmxs", DynlibSymbolVisibility::GlobalPublic)
                .open_and_verify_with_registry(&reg)
                .is_err(),
        "NUL and missing plugin rejected",
    )?;

    // 2. Legacy without descriptor rejected under ForbidLegacyWithoutDescriptor & ForbidUnsafeModules.
    double.register_plugin(
        "/legacy.cmxs",
        VirtualDynlibImage {
            symbols: BTreeMap::new(),
            sections: PluginLoadedSections {
                text: LoadedSectionRange {
                    virtual_addr: 0,
                    byte_len: 0,
                },
                stackmaps: None,
                eh_frame: None,
            },
        },
    );
    check(
        RawPluginPath::new(
            &double,
            "/legacy.cmxs",
            DynlibSymbolVisibility::LocalPrivate,
        )
        .open_and_verify_with_registry(&reg)
        .is_err()
            && double.open_count() == 0,
        "legacy without descriptor rejected & handle closed",
    )?;
    reg.set_policy(DynlinkPolicyConfig {
        safety_policy: DynlinkSafetyPolicy::ForbidUnsafeModules,
        legacy_policy: LegacyUnverifiedPluginPolicy::AllowLegacyWhenUnsafeAllowed,
        allowed_units: DynlinkAllowedUnitsPolicy::DefaultAvailable,
    });
    check(
        RawPluginPath::new(
            &double,
            "/legacy.cmxs",
            DynlibSymbolVisibility::LocalPrivate,
        )
        .open_and_verify_with_registry(&reg)
        .is_err()
            && double.open_count() == 0,
        "legacy under ForbidUnsafeModules rejected & handle closed",
    )?;

    exercise_descriptor_policy_rejections(&double, &reg, std_sha, api_sha)?;
    exercise_full_4_stage_happy_and_failing_init(&double, &reg, std_sha, api_sha)
}

/// Encodes a test `OLANGDYN\x02` descriptor whose initializer points to `fail_init_addr`.
///
/// # Arguments
/// * `safety` - [`PluginFfiSafety`] flag.
/// * `ifaces` - Public interfaces implemented.
/// * `exports` - Exported `(unit, sha256)` pairs.
/// * `imports` - Imported `(unit, sha256)` pairs.
/// * `fail_init_addr` - Trap initializer address proving policy check rejects before Stage 4.
///
/// # Returns
/// Encoded `OLANGDYN\x02` descriptor bytes.
fn encode_trap_descriptor(
    safety: PluginFfiSafety,
    ifaces: Vec<String>,
    exports: Vec<(String, [u8; 32])>,
    imports: Vec<(String, [u8; 32])>,
    fail_init_addr: u64,
) -> Vec<u8> {
    encode_plugin_descriptor_v2(&ParsedPluginDescriptorV2 {
        ffi_safety: safety,
        implements_interfaces: ifaces,
        exported_units: exports,
        imported_units: imports,
        stackmap_section: None,
        eh_frame_section: None,
        backtrace_sites_section: None,
        closure_code_table: None,
        global_roots: Vec::new(),
        initializer_addr: Some(fail_init_addr),
    })
}

/// Builds the 7 `(virtual_path, visibility, encoded_descriptor)` policy-rejection test cases.
///
/// # Arguments
/// * `std_sha` - Registered `Stdlib` SHA-256 digest.
/// * `api_sha` - Expected `HostApi` SHA-256 digest.
/// * `faddr` - Trap initializer address proving rejection happens before Stage 4.
///
/// # Returns
/// Vector of `(path, visibility, descriptor_bytes)` cases.
fn build_rejection_descriptor_cases(
    std_sha: [u8; 32],
    api_sha: [u8; 32],
    faddr: u64,
) -> Vec<(&'static str, DynlibSymbolVisibility, Vec<u8>)> {
    let wrong_sha = [0xEE_u8; 32];
    let g_pub = DynlibSymbolVisibility::GlobalPublic;
    let l_priv = DynlibSymbolVisibility::LocalPrivate;
    let pure = PluginFfiSafety::PureSafeOcaml;
    vec![
        (
            "/unsafe.cmxs",
            g_pub,
            encode_trap_descriptor(
                PluginFfiSafety::UsesUnsafeFfi,
                vec![],
                vec![],
                vec![],
                faddr,
            ),
        ),
        (
            "/priv_iface1.cmxs",
            l_priv,
            encode_trap_descriptor(pure, vec![String::from("HostApi")], vec![], vec![], faddr),
        ),
        (
            "/priv_iface2.cmxs",
            l_priv,
            encode_trap_descriptor(
                pure,
                vec![],
                vec![(String::from("HostApi"), api_sha)],
                vec![],
                faddr,
            ),
        ),
        (
            "/unavail_imp.cmxs",
            g_pub,
            encode_trap_descriptor(
                pure,
                vec![],
                vec![],
                vec![(String::from("MissingUnit"), std_sha)],
                faddr,
            ),
        ),
        (
            "/bad_imp_sha.cmxs",
            g_pub,
            encode_trap_descriptor(
                pure,
                vec![],
                vec![],
                vec![(String::from("Stdlib"), wrong_sha)],
                faddr,
            ),
        ),
        (
            "/dup_exp_conflict.cmxs",
            l_priv,
            encode_trap_descriptor(
                pure,
                vec![],
                vec![
                    (String::from("DupU"), std_sha),
                    (String::from("DupU"), wrong_sha),
                ],
                vec![],
                faddr,
            ),
        ),
        (
            "/bad_public_iface_sha.cmxs",
            g_pub,
            encode_trap_descriptor(
                pure,
                vec![],
                vec![(String::from("HostApi"), wrong_sha)],
                vec![],
                faddr,
            ),
        ),
    ]
}

/// Registers virtual `OLANGDYN\x02` plugins testing `UnsafeFile`, `PrivateLibraryCannotImplementInterface`,
/// `UnavailableUnit`, `InconsistentImport`, and `InconsistentImplementation` rejections prior to initialization.
///
/// # Arguments
/// * `double` - [`InMemoryDynlinkDouble`].
/// * `reg` - Hermetic [`DynlinkRegistry`].
/// * `std_sha` - Registered `Stdlib` SHA-256 digest.
/// * `api_sha` - Expected `HostApi` SHA-256 digest.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_descriptor_policy_rejections(
    double: &InMemoryDynlinkDouble,
    reg: &DynlinkRegistry,
    std_sha: [u8; 32],
    api_sha: [u8; 32],
) -> OlangResult<()> {
    let fail_fn: extern "C" fn(*mut CamlDomainState) = synthetic_plugin_init_fail;
    // SAFETY: Function pointer and `usize` share identical representation on all targets.
    let faddr =
        u64::try_from(unsafe { ptr::from_ref(&fail_fn).cast::<usize>().read() }).unwrap_or(0);
    let cases = build_rejection_descriptor_cases(std_sha, api_sha, faddr);
    let empty_sec = PluginLoadedSections {
        text: LoadedSectionRange {
            virtual_addr: 0,
            byte_len: 0,
        },
        stackmaps: None,
        eh_frame: None,
    };
    for (vpath, vis, bytes) in &cases {
        let addr = u64::try_from(bytes.as_ptr().expose_provenance()).unwrap_or(0);
        double.register_plugin(
            *vpath,
            VirtualDynlibImage {
                symbols: BTreeMap::from([(String::from(PLUGIN_DESCRIPTOR_SYMBOL), addr)]),
                sections: empty_sec,
            },
        );
        check(
            load_verified_plugin(double, reg, Path::new(vpath), *vis).is_err()
                && double.open_count() == 0,
            vpath,
        )?;
    }
    exercise_prohibited_unit_sandboxing(double, reg, std_sha, faddr)
}

/// Verifies `DynlinkAllowedUnitsPolicy::Prohibit` rejects prohibited exports and imports prior to initialization.
///
/// # Arguments
/// * `double` - [`InMemoryDynlinkDouble`].
/// * `reg` - Hermetic [`DynlinkRegistry`].
/// * `std_sha` - Registered `Stdlib` SHA-256 digest.
/// * `fail_init_addr` - Trap initializer address proving rejection happens before Stage 4.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_prohibited_unit_sandboxing(
    double: &InMemoryDynlinkDouble,
    reg: &DynlinkRegistry,
    std_sha: [u8; 32],
    fail_init_addr: u64,
) -> OlangResult<()> {
    reg.set_policy(DynlinkPolicyConfig {
        safety_policy: DynlinkSafetyPolicy::ForbidUnsafeModules,
        legacy_policy: LegacyUnverifiedPluginPolicy::AllowLegacyWhenUnsafeAllowed,
        allowed_units: DynlinkAllowedUnitsPolicy::Prohibit(BTreeSet::from([
            String::from("BlockedExp"),
            String::from("Stdlib"),
        ])),
    });
    let b_exp = encode_plugin_descriptor_v2(&ParsedPluginDescriptorV2 {
        ffi_safety: PluginFfiSafety::PureSafeOcaml,
        implements_interfaces: Vec::new(),
        exported_units: vec![(String::from("BlockedExp"), std_sha)],
        imported_units: Vec::new(),
        stackmap_section: None,
        eh_frame_section: None,
        backtrace_sites_section: None,
        closure_code_table: None,
        global_roots: Vec::new(),
        initializer_addr: Some(fail_init_addr),
    });
    let b_imp = encode_plugin_descriptor_v2(&ParsedPluginDescriptorV2 {
        ffi_safety: PluginFfiSafety::PureSafeOcaml,
        implements_interfaces: Vec::new(),
        exported_units: Vec::new(),
        imported_units: vec![(String::from("Stdlib"), std_sha)],
        stackmap_section: None,
        eh_frame_section: None,
        backtrace_sites_section: None,
        closure_code_table: None,
        global_roots: Vec::new(),
        initializer_addr: Some(fail_init_addr),
    });
    for (p, buf) in [("/b_exp.cmxs", &b_exp), ("/b_imp.cmxs", &b_imp)] {
        let addr = u64::try_from(buf.as_ptr().expose_provenance()).unwrap_or(0);
        double.register_plugin(
            p,
            VirtualDynlibImage {
                symbols: BTreeMap::from([(String::from(PLUGIN_DESCRIPTOR_SYMBOL), addr)]),
                sections: PluginLoadedSections {
                    text: LoadedSectionRange {
                        virtual_addr: 0,
                        byte_len: 0,
                    },
                    stackmaps: None,
                    eh_frame: None,
                },
            },
        );
        check(
            load_verified_plugin(
                double,
                reg,
                Path::new(p),
                DynlibSymbolVisibility::GlobalPublic,
            )
            .is_err(),
            "prohibited export/import rejected",
        )?;
    }
    reg.set_policy(DynlinkPolicyConfig::default());
    Ok(())
}

/// Exercises a complete 4-stage verified load (stackmaps, `.eh_frame`, `OLANGBTS`, closure table, global roots,
/// initializer execution), duplicate `ModuleAlreadyLoaded` rejection, and failing-initializer rollback.
///
/// # Arguments
/// * `double` - [`InMemoryDynlinkDouble`].
/// * `reg` - Hermetic [`DynlinkRegistry`].
/// * `std_sha` - Registered `Stdlib` SHA-256 digest.
/// * `api_sha` - Expected `HostApi` SHA-256 digest.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_full_4_stage_happy_and_failing_init(
    double: &InMemoryDynlinkDouble,
    reg: &DynlinkRegistry,
    std_sha: [u8; 32],
    api_sha: [u8; 32],
) -> OlangResult<()> {
    let stackmap_hdr: [u8; 16] = [3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let eh_dummy: [u8; 16] = [0; 16];
    let bts_bytes = encode_backtrace_sites_bytes(&[EncodedBacktraceSite {
        pc_start: 0x0077_8800,
        pc_span: 32,
        inline_depth: 0,
        kind: BacktraceSiteKind::PhysicalCall,
        filename: String::from("plugin_host_api.ml"),
        defname: String::from("HostApi__run"),
        line: 42,
        start_col: 4,
        end_col: 18,
    }]);
    let mut root_slot = Box::pin(RuntimeValue::UNIT.raw().cast_signed());
    let root_addr =
        u64::try_from(ptr::from_mut::<CamlValue>(&mut *root_slot).expose_provenance()).unwrap_or(0);
    let clos_fn: extern "C" fn(*mut CamlDomainState, i64) -> i64 = synthetic_plugin_closure_fn;
    // SAFETY: Extracting code address of `synthetic_plugin_closure_fn`.
    let clos_addr =
        u64::try_from(unsafe { ptr::from_ref(&clos_fn).cast::<usize>().read() }).unwrap_or(0);
    let init_ok: extern "C" fn(*mut CamlDomainState) = synthetic_plugin_init_ok;
    // SAFETY: Extracting code address of `synthetic_plugin_init_ok`.
    let init_ok_addr =
        u64::try_from(unsafe { ptr::from_ref(&init_ok).cast::<usize>().read() }).unwrap_or(0);

    let sm_range = LoadedSectionRange {
        virtual_addr: u64::try_from(stackmap_hdr.as_ptr().expose_provenance()).unwrap_or(0),
        byte_len: stackmap_hdr.len(),
    };
    let eh_range = LoadedSectionRange {
        virtual_addr: u64::try_from(eh_dummy.as_ptr().expose_provenance()).unwrap_or(0),
        byte_len: eh_dummy.len(),
    };
    let bts_range = LoadedSectionRange {
        virtual_addr: u64::try_from(bts_bytes.as_ptr().expose_provenance()).unwrap_or(0),
        byte_len: bts_bytes.len(),
    };
    let code_dig = [0xAB_u8; 16];
    let desc_bytes = encode_plugin_descriptor_v2(&ParsedPluginDescriptorV2 {
        ffi_safety: PluginFfiSafety::PureSafeOcaml,
        implements_interfaces: vec![String::from("HostApi")],
        exported_units: vec![(String::from("HostApi"), api_sha)],
        imported_units: vec![(String::from("Stdlib"), std_sha)],
        stackmap_section: Some(sm_range),
        eh_frame_section: Some(eh_range),
        backtrace_sites_section: Some(bts_range),
        closure_code_table: Some((code_dig, vec![clos_addr])),
        global_roots: vec![root_addr],
        initializer_addr: None,
    });
    let desc_addr = u64::try_from(desc_bytes.as_ptr().expose_provenance()).unwrap_or(0);
    double.register_plugin(
        "/host_api.cmxs",
        VirtualDynlibImage {
            symbols: BTreeMap::from([
                (String::from(PLUGIN_DESCRIPTOR_SYMBOL), desc_addr),
                (String::from(PLUGIN_INIT_SYMBOL_V2), init_ok_addr),
                (
                    String::from(PLUGIN_BACKTRACE_SITES_SYMBOL),
                    bts_range.virtual_addr,
                ),
            ]),
            sections: PluginLoadedSections {
                text: LoadedSectionRange {
                    virtual_addr: clos_addr,
                    byte_len: 16,
                },
                stackmaps: Some(sm_range),
                eh_frame: Some(eh_range),
            },
        },
    );
    let _ = MarshalCodeDigest::new(code_dig);
    verify_host_api_4_stage_transitions(double, reg, api_sha, clos_addr, eh_range)?;
    exercise_duplicate_and_failing_plugin_init(double, reg)
}

/// Steps explicitly through `RawPluginPath` -> `VerifiedPluginHeader` -> `RegisteredPluginSections` -> `InitializedPlugin`.
///
/// # Arguments
/// * `double` - [`InMemoryDynlinkDouble`].
/// * `reg` - Hermetic [`DynlinkRegistry`].
/// * `api_sha` - Expected `HostApi` SHA-256 digest.
/// * `clos_addr` - Registered plugin closure address.
/// * `eh_range` - Registered plugin `.eh_frame` range.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_host_api_4_stage_transitions(
    double: &InMemoryDynlinkDouble,
    reg: &DynlinkRegistry,
    api_sha: [u8; 32],
    clos_addr: u64,
    eh_range: LoadedSectionRange,
) -> OlangResult<()> {
    let before_runs = VERIFIED_INIT_RUNS.load(Ordering::SeqCst);
    let stage1 = RawPluginPath::new(
        double,
        "/host_api.cmxs",
        DynlibSymbolVisibility::GlobalPublic,
    );
    check(!format!("{stage1:?}").is_empty(), "PluginLoader Debug")?;
    let stage2 = stage1.open_and_verify_with_registry(reg)?;
    check(
        stage2.handle().raw() != 0
            && stage2.loaded_sections().text.byte_len == 16
            && stage2.descriptor().is_some(),
        "VerifiedPluginHeader accessors",
    )?;
    let stage3 = stage2.register_sections();
    check(
        stage3.handle().raw() != 0,
        "RegisteredPluginSections::handle",
    )?;
    let stage4 = stage3.run_initializers_with_registry(reg)?;
    check(
        VERIFIED_INIT_RUNS.load(Ordering::SeqCst) == before_runs.saturating_add(1)
            && stage4.handle().raw() != 0
            && stage4.loaded_units() == [String::from("HostApi")]
            && decode_string_list_rv(RuntimeValue::from_raw(
                stage4.to_ocaml_unit_list_bits().cast_unsigned(),
            )) == vec![String::from("HostApi")]
            && reg.lookup_unit_digest("HostApi") == Some(api_sha)
            && is_registered_code_pointer(clos_addr)
            && registered_plugin_eh_frame_ranges().contains(&eh_range)
            && resolve_backtrace_debug_entry(0x0077_8804, 0).is_some(),
        "4-stage verified load registered stackmap/eh_frame/OLANGBTS/code_digest/root and ran init",
    )?;
    record_plugin_eh_frame_range(eh_range);
    record_plugin_eh_frame_range(LoadedSectionRange {
        virtual_addr: 0x1000,
        byte_len: 0,
    });
    record_plugin_eh_frame_range(LoadedSectionRange {
        virtual_addr: 0,
        byte_len: 0,
    });
    Ok(())
}

/// Verifies duplicate `GlobalPublic` `ModuleAlreadyLoaded` rejection and failing-initializer unit rollback.
///
/// # Arguments
/// * `double` - [`InMemoryDynlinkDouble`].
/// * `reg` - Hermetic [`DynlinkRegistry`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_duplicate_and_failing_plugin_init(
    double: &InMemoryDynlinkDouble,
    reg: &DynlinkRegistry,
) -> OlangResult<()> {
    check(
        load_verified_plugin(
            double,
            reg,
            Path::new("/host_api.cmxs"),
            DynlibSymbolVisibility::GlobalPublic,
        )
        .is_err(),
        "duplicate GlobalPublic load rejected with ModuleAlreadyLoaded",
    )?;

    // Failing initializer returns `LibraryModuleInitializersFailed` without committing unit.
    let init_fail: extern "C" fn(*mut CamlDomainState) = synthetic_plugin_init_fail;
    // SAFETY: Extracting code address of `synthetic_plugin_init_fail`.
    let init_fail_addr =
        u64::try_from(unsafe { ptr::from_ref(&init_fail).cast::<usize>().read() }).unwrap_or(0);
    let boom_sha = compute_interface_sha256_tag("BoomPlugin", b"v1");
    let boom_desc = encode_plugin_descriptor_v2(&ParsedPluginDescriptorV2 {
        ffi_safety: PluginFfiSafety::PureSafeOcaml,
        implements_interfaces: Vec::new(),
        exported_units: vec![(String::from("BoomPlugin"), boom_sha)],
        imported_units: Vec::new(),
        stackmap_section: None,
        eh_frame_section: None,
        backtrace_sites_section: None,
        closure_code_table: None,
        global_roots: Vec::new(),
        initializer_addr: Some(init_fail_addr),
    });
    double.register_plugin(
        "/boom.cmxs",
        VirtualDynlibImage {
            symbols: BTreeMap::from([(
                String::from(PLUGIN_DESCRIPTOR_SYMBOL),
                u64::try_from(boom_desc.as_ptr().expose_provenance()).unwrap_or(0),
            )]),
            sections: PluginLoadedSections {
                text: LoadedSectionRange {
                    virtual_addr: 0,
                    byte_len: 0,
                },
                stackmaps: None,
                eh_frame: None,
            },
        },
    );
    let boom_res = load_verified_plugin(
        double,
        reg,
        Path::new("/boom.cmxs"),
        DynlibSymbolVisibility::GlobalPublic,
    );
    check(
        boom_res.is_err() && reg.lookup_unit_digest("BoomPlugin").is_none(),
        "failing initializer caught and exported unit rolled back",
    )?;
    exercise_dynlink_section_and_visibility_edges(double, reg)
}

/// Builds the 3 `(main_collision, dup_same_export, private_edge)` encoded `OLANGDYN\x02` descriptors.
///
/// # Arguments
/// * `std_sha` - Registered `Stdlib` SHA-256 digest.
///
/// # Returns
/// Tuple `(main_coll_bytes, dup_same_bytes, priv_edge_bytes)`.
fn build_edge_case_plugin_descriptors(std_sha: [u8; 32]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let main_coll = encode_plugin_descriptor_v2(&ParsedPluginDescriptorV2 {
        ffi_safety: PluginFfiSafety::PureSafeOcaml,
        implements_interfaces: Vec::new(),
        exported_units: vec![(String::from("Stdlib"), std_sha)],
        imported_units: Vec::new(),
        stackmap_section: None,
        eh_frame_section: None,
        backtrace_sites_section: None,
        closure_code_table: None,
        global_roots: Vec::new(),
        initializer_addr: None,
    });
    let dup_sha = compute_interface_sha256_tag("DupSame", b"1");
    let dup_same = encode_plugin_descriptor_v2(&ParsedPluginDescriptorV2 {
        ffi_safety: PluginFfiSafety::PureSafeOcaml,
        implements_interfaces: Vec::new(),
        exported_units: vec![
            (String::from("DupSame"), dup_sha),
            (String::from("DupSame"), dup_sha),
        ],
        imported_units: Vec::new(),
        stackmap_section: Some(LoadedSectionRange {
            virtual_addr: 0,
            byte_len: 8,
        }),
        eh_frame_section: None,
        backtrace_sites_section: Some(LoadedSectionRange {
            virtual_addr: 0x1000,
            byte_len: 8,
        }),
        closure_code_table: None,
        global_roots: vec![0],
        initializer_addr: None,
    });
    let priv_edge = encode_plugin_descriptor_v2(&ParsedPluginDescriptorV2 {
        ffi_safety: PluginFfiSafety::PureSafeOcaml,
        implements_interfaces: Vec::new(),
        exported_units: vec![(String::from("PrivOnly"), dup_sha)],
        imported_units: Vec::new(),
        stackmap_section: Some(LoadedSectionRange {
            virtual_addr: 0x1000,
            byte_len: 8,
        }),
        eh_frame_section: None,
        backtrace_sites_section: Some(LoadedSectionRange {
            virtual_addr: 0,
            byte_len: 32,
        }),
        closure_code_table: None,
        global_roots: Vec::new(),
        initializer_addr: None,
    });
    (main_coll, dup_same, priv_edge)
}

/// Covers duplicate identical exports, `main_digests` collision, and `LocalPrivate` descriptor/section boundary guards.
///
/// # Arguments
/// * `double` - [`InMemoryDynlinkDouble`].
/// * `reg` - Hermetic [`DynlinkRegistry`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_dynlink_section_and_visibility_edges(
    double: &InMemoryDynlinkDouble,
    reg: &DynlinkRegistry,
) -> OlangResult<()> {
    let std_sha = reg.lookup_unit_digest("Stdlib").unwrap_or([0; 32]);
    let (main_coll, dup_same, priv_edge) = build_edge_case_plugin_descriptors(std_sha);
    let zero_text_sec = PluginLoadedSections {
        text: LoadedSectionRange {
            virtual_addr: 0x1000,
            byte_len: 0,
        },
        stackmaps: None,
        eh_frame: None,
    };
    double.register_plugin(
        "/main_coll.cmxs",
        VirtualDynlibImage {
            symbols: BTreeMap::from([(
                String::from(PLUGIN_DESCRIPTOR_SYMBOL),
                u64::try_from(main_coll.as_ptr().expose_provenance()).unwrap_or(0),
            )]),
            sections: zero_text_sec,
        },
    );
    double.register_plugin(
        "/dup_same.cmxs",
        VirtualDynlibImage {
            symbols: BTreeMap::from([
                (
                    String::from(PLUGIN_DESCRIPTOR_SYMBOL),
                    u64::try_from(dup_same.as_ptr().expose_provenance()).unwrap_or(0),
                ),
                (String::from(PLUGIN_BACKTRACE_SITES_SYMBOL), 0),
                (String::from(PLUGIN_INIT_SYMBOL_V2), 0),
            ]),
            sections: zero_text_sec,
        },
    );
    double.register_plugin(
        "/priv_edge.cmxs",
        VirtualDynlibImage {
            symbols: BTreeMap::from([(
                String::from(PLUGIN_DESCRIPTOR_SYMBOL),
                u64::try_from(priv_edge.as_ptr().expose_provenance()).unwrap_or(0),
            )]),
            sections: zero_text_sec,
        },
    );
    check(
        load_verified_plugin(
            double,
            reg,
            Path::new("/main_coll.cmxs"),
            DynlibSymbolVisibility::GlobalPublic,
        )
        .is_err()
            && load_verified_plugin(
                double,
                reg,
                Path::new("/dup_same.cmxs"),
                DynlibSymbolVisibility::GlobalPublic,
            )
            .is_ok()
            && load_verified_plugin(
                double,
                reg,
                Path::new("/priv_edge.cmxs"),
                DynlibSymbolVisibility::LocalPrivate,
            )
            .is_ok(),
        "main_digests collision, duplicate same-SHA export, and LocalPrivate descriptor edges",
    )
}

/// Covers all 11 `DynlinkErrorKind` encoders, FFI primitives, `HostDynamicLibraryAdapter`, and cleanup.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_dynlink_ffi_dispatch_and_host_ops() -> OlangResult<()> {
    let all_kinds = [
        DynlinkErrorKind::UnsafeFile,
        DynlinkErrorKind::NotABytecodeFile(String::from("a.cmxs")),
        DynlinkErrorKind::InconsistentImport(String::from("Stdlib")),
        DynlinkErrorKind::UnavailableUnit(String::from("Unix")),
        DynlinkErrorKind::LinkingError {
            file: String::from("a.cmxs"),
            detail: String::from("sym"),
        },
        DynlinkErrorKind::CorruptedInterface(String::from("a.cmi")),
        DynlinkErrorKind::CannotOpenDynamicLibrary(String::from("dlopen err")),
        DynlinkErrorKind::LibraryModuleInitializersFailed(String::from("Failure")),
        DynlinkErrorKind::InconsistentImplementation(String::from("ModA")),
        DynlinkErrorKind::ModuleAlreadyLoaded(String::from("ModA")),
        DynlinkErrorKind::PrivateLibraryCannotImplementInterface(String::from("Api")),
    ];
    for kind in &all_kinds {
        let _ = encode_dynlink_error_ocaml_rv(kind);
        check(
            !format_dynlink_error_tag(kind).is_empty(),
            "format_dynlink_error_tag",
        )?;
    }
    let non_obj_pkt = RuntimeValue::from_raw(mk_blk(0, &[ti(0)]).cast_unsigned());
    let int_arg_pkt =
        alloc_exn_packet_named("Failure", &[RuntimeValue::from_i64_wrapping(42).raw()]);
    check(
        format_caught_exn_summary(RuntimeValue::UNIT) == "<immediate-exn>"
            && format_caught_exn_summary(alloc_exn_packet_named("Not_found", &[])) == "Not_found"
            && format_caught_exn_summary(non_obj_pkt) == "Exn"
            && format_caught_exn_summary(int_arg_pkt) == "Failure",
        "format_caught_exn_summary immediate, nullary, non-object, and non-string arg",
    )?;
    let non_dyn = OlangError::RuntimeFault {
        subsystem: "dyn",
        reason: String::from("other"),
    };
    let dyn_err = OlangError::DynlinkError {
        plugin_path: PathBuf::from("/p"),
        kind: DynlinkErrorKind::UnsafeFile,
    };
    check(
        matches!(
            extract_dynlink_error_kind(&non_dyn),
            DynlinkErrorKind::CannotOpenDynamicLibrary(_)
        ) && extract_dynlink_error_kind(&dyn_err) == DynlinkErrorKind::UnsafeFile,
        "extract_dynlink_error_kind both arms",
    )?;

    // Test `raise_dynlink_error` both before and after registering `"Dynlink_error"`.
    let _ = expect_exn("raise_dynlink_error Failure fallback", || {
        raise_dynlink_error(&DynlinkErrorKind::UnsafeFile);
    })?;
    let ctor_val = mk_blk(248, &[mk_str("Dynlink.Error"), ti(999)]);
    // SAFETY: Registering extensible exception constructor under `"Dynlink_error"`.
    unsafe {
        let _ = caml_register_named_value(mk_str("Dynlink_error"), ctor_val);
    }
    let _ = expect_exn("raise_dynlink_error structured Dynlink_error", || {
        raise_dynlink_error(&DynlinkErrorKind::InconsistentImport(String::from("Foo")));
    })?;

    exercise_dynlink_prim_dispatch_and_host_loader()
}

/// Exercises `dispatch_dynlink_prim_with_port`, `dispatch_dynlink_prim`, and `host_dynamic_library_ops`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_dynlink_prim_dispatch_and_host_loader() -> OlangResult<()> {
    let double = InMemoryDynlinkDouble::new();
    let reg = DynlinkRegistry::new();
    double.register_plugin(
        "/ok_legacy.cmxs",
        VirtualDynlibImage {
            symbols: BTreeMap::new(),
            sections: PluginLoadedSections {
                text: LoadedSectionRange {
                    virtual_addr: 0,
                    byte_len: 0,
                },
                stackmaps: None,
                eh_frame: None,
            },
        },
    );
    let list_arg = encode_string_list_bits(&[String::from("Stdlib")]);
    for (p, args) in [
        ("caml_dynlink_is_native", vec![ti(0)]),
        (
            "caml_dynlink_load_shared",
            vec![
                mk_str("/ok_legacy.cmxs"),
                RuntimeValue::TRUE.raw().cast_signed(),
            ],
        ),
        (
            "caml_dynlink_load_shared",
            vec![
                mk_str("/ok_legacy.cmxs"),
                RuntimeValue::FALSE.raw().cast_signed(),
            ],
        ),
        ("caml_dynlink_get_main_units", vec![ti(0)]),
        ("caml_dynlink_public_dynamically_loaded_units", vec![ti(0)]),
        (
            "caml_dynlink_allow_unsafe_modules",
            vec![RuntimeValue::FALSE.raw().cast_signed()],
        ),
        ("caml_dynlink_set_allowed_units", vec![list_arg]),
        ("caml_dynlink_prohibit_units", vec![list_arg]),
        ("caml_dynlink_default_available_units", vec![ti(0)]),
        (
            "caml_dynlink_register_main_unit",
            vec![mk_str("CustomMain1"), mk_bytes(&[0x11; 32])],
        ),
        (
            "caml_dynlink_register_main_unit",
            vec![mk_str("CustomMain2"), mk_str("short_salt")],
        ),
    ] {
        check(
            dispatch_dynlink_prim_with_port(p, &args, &double, &reg).is_some(),
            p,
        )?;
    }
    check(
        dispatch_dynlink_prim_with_port("caml_unknown", &[], &double, &reg).is_none(),
        "unknown dynlink prim returns None",
    )?;
    let _ = expect_exn("load_shared NUL path", || {
        let _ = dispatch_dynlink_prim_with_port(
            "caml_dynlink_load_shared",
            &[mk_bytes(b"a\0b"), ti(0)],
            &double,
            &reg,
        );
    })?;
    exercise_global_dynlink_host_loader()
}

/// Exercises `global_dynlink_registry`, `check_dlclose_status`, and `HostDynamicLibraryAdapter`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_global_dynlink_host_loader() -> OlangResult<()> {
    register_main_program_unit(
        "Phase2dUnit",
        compute_interface_sha256_tag("Phase2dUnit", b"1"),
    );
    set_dynlink_policy(DynlinkPolicyConfig::default());
    check(
        current_dynlink_policy() == DynlinkPolicyConfig::default()
            && global_dynlink_registry()
                .lookup_unit_digest("Phase2dUnit")
                .is_some()
            && dispatch_dynlink_prim("caml_dynlink_get_main_units", &[ti(0)]).is_some()
            && dispatch_unix_ext_prim("caml_totally_unknown", &[]).is_none()
            && check_dlclose_status(0).is_ok()
            && check_dlclose_status(-1).is_err(),
        "global dynlink policy, manifest, and check_dlclose_status",
    )?;
    let ops: HostDynlibOps = host_dynamic_library_ops();
    check(
        (ops.raw_open)(Path::new("bad\0path"), DynlibSymbolVisibility::LocalPrivate).is_err()
            && (ops.raw_sections)(0).is_err(),
        "host raw_open NUL path and raw_sections null handle error",
    )?;
    #[cfg(unix)]
    {
        #[cfg(target_vendor = "apple")]
        let sys_lib = Path::new("/usr/lib/libSystem.B.dylib");
        #[cfg(not(target_vendor = "apple"))]
        let sys_lib = Path::new("libc.so.6");
        let adapter = global_host_dynlib_adapter();
        let h = adapter.open_library(sys_lib, DynlibSymbolVisibility::LocalPrivate)?;
        check(
            (ops.raw_symbol)(h.raw(), "bad\0sym").is_err()
                && adapter.lookup_symbol(h, "strlen").is_ok()
                && adapter.lookup_symbol(h, "__no_such_sym_999__").is_err()
                && adapter.loaded_sections(h).is_ok(),
            "HostDynamicLibraryAdapter open/symbol/sections",
        )?;
        adapter.close_library(h)?;
        let stage1 = RawPluginPath::new(adapter, sys_lib, DynlibSymbolVisibility::GlobalPublic);
        let stage4 = stage1
            .open_and_verify()?
            .register_sections()
            .run_initializers()?;
        check(
            stage4.loaded_units().is_empty(),
            "live RawPluginPath::open_and_verify & run_initializers",
        )?;
        exercise_live_compiled_c_plugin_sections(adapter)?;
    }
    #[cfg(windows)]
    exercise_live_win32_host_dynlib(&ops)?;
    let _ = HostDynamicLibraryAdapter::with_ops(ops);
    set_dynlink_policy(DynlinkPolicyConfig::default());
    Ok(())
}

/// Exercises `LoadLibraryW`, `GetProcAddress`, `host_raw_sections`, and `FreeLibrary` on Windows.
///
/// # Arguments
/// * `ops` - [`HostDynlibOps`] function table.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(windows)]
fn exercise_live_win32_host_dynlib(ops: &HostDynlibOps) -> OlangResult<()> {
    let sys_lib = Path::new("kernel32.dll");
    let adapter = global_host_dynlib_adapter();
    check(
        adapter
            .open_library(
                Path::new("__no_such_dll_olang_999__.dll"),
                DynlibSymbolVisibility::LocalPrivate,
            )
            .is_err()
            && (ops.raw_close)(0).is_err(),
        "Win32 LoadLibraryW missing DLL and FreeLibrary null handle error",
    )?;
    let h = adapter.open_library(sys_lib, DynlibSymbolVisibility::LocalPrivate)?;
    check(
        (ops.raw_symbol)(h.raw(), "bad\0sym").is_err()
            && adapter.lookup_symbol(h, "GetCurrentProcessId").is_ok()
            && adapter.lookup_symbol(h, "__no_such_sym_999__").is_err()
            && adapter.loaded_sections(h).is_ok(),
        "Win32 HostDynamicLibraryAdapter open/symbol/sections",
    )?;
    adapter.close_library(h)?;
    let stage1 = RawPluginPath::new(adapter, sys_lib, DynlibSymbolVisibility::GlobalPublic);
    let stage4 = stage1
        .open_and_verify()?
        .register_sections()
        .run_initializers()?;
    check(
        stage4.loaded_units().is_empty(),
        "Win32 live RawPluginPath::open_and_verify & run_initializers",
    )
}

/// Compiles a tiny 1-function C shared library exporting `__olang_plugin_init` and loads it via
/// [`HostDynamicLibraryAdapter`] to exercise `host_raw_sections` live `.text` image-slide resolution.
///
/// # Arguments
/// * `adapter` - [`HostDynamicLibraryAdapter`].
///
/// # Errors
/// Returns [`OlangError`] on compilation or dynamic loading failure.
#[cfg(unix)]
fn exercise_live_compiled_c_plugin_sections(
    adapter: &HostDynamicLibraryAdapter,
) -> OlangResult<()> {
    let dir = make_temp_dir("live_c_plugin")?;
    let c_src = dir.join("mini_plugin.c");
    let so_out = dir.join("mini_plugin.so");
    fs::write(&c_src, "void __olang_plugin_init(void *ds) { (void)ds; }\n").map_err(|source| {
        OlangError::Io {
            path: c_src.clone(),
            source,
        }
    })?;
    let status = std::process::Command::new("cc")
        .args(["-shared", "-fPIC"])
        .arg(&c_src)
        .arg("-o")
        .arg(&so_out)
        .status()
        .map_err(|source| OlangError::Io {
            path: c_src.clone(),
            source,
        })?;
    check(status.success(), "cc -shared mini_plugin.so succeeded")?;
    let h = adapter.open_library(&so_out, DynlibSymbolVisibility::LocalPrivate)?;
    let secs = adapter.loaded_sections(h)?;
    adapter.close_library(h)?;
    check(
        secs.text.byte_len > 0
            && olang_rt::ffi::unix_ops::dynlink::resolve_symbol_text_range(0).byte_len == 0,
        "host_raw_sections and resolve_symbol_text_range resolved all arms",
    )
}

/// Runs all 5 Phase 2D `Bigarray`, `Unix` (port-injected, live POSIX, and `Win32UnixBridge`), and verified `Dynlink` stages sequentially on domain 0.
///
/// # Errors
/// Returns [`OlangError`] on any invariant failure.
#[test]
fn phase2d_bigarray_unix_dynlink_all_stages() -> OlangResult<()> {
    bigarray_mapped_file_reclamation_and_views_are_100_percent_covered()?;
    port_injected_unix_extensions_and_error_mappings_are_100_percent_covered()?;
    #[cfg(unix)]
    live_posix_unix_extensions_are_100_percent_covered()?;
    portable_win32_unix_bridge_is_100_percent_covered()?;
    verified_dynlink_typestates_policies_and_codecs_are_100_percent_covered()
}
