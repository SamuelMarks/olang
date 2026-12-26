// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: docs/specs/08-runtime-representation-and-ffi.md
//! Phase 2D `Bigarray` `MappedFile` `munmap` reclamation, port-injected `Unix`, and live POSIX hooks.

use olang_error::{OlangError, OlangResult};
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
use olang_rt::ffi::bigarray::{
    BaBufferOrigin, CAML_BA_C_LAYOUT, CAML_BA_FLOAT64, CAML_BA_FORTRAN_LAYOUT, CAML_BA_MAPPED_FILE,
    CAML_BA_UINT8, align_down_mmap_span, alloc_bigarray_buffer, alloc_bigarray_checked,
    bigarray_finalize, is_mapped_bigarray_region_registered, register_mapped_bigarray_region,
    register_mapped_bigarray_region_with_port, release_ba_buffer_by_origin,
    release_mapped_region_with_port, unmap_registered_or_os_region,
};
#[cfg(unix)]
use olang_rt::ffi::caml_copy_int64;
use olang_rt::ffi::program_entry::olang_rt_stdlib_prim;
use olang_rt::ffi::unix_ops::unix_ext::{
    MissingEntryDisposition, OcamlTerminalIoRecord, alloc_string_array_rv, decode_int_option_rv,
    decode_itimer_kind, decode_itimer_status_rv, decode_socket_float_opt, decode_socket_int_opt,
    decode_terminal_flow, decode_terminal_flush, decode_terminal_when,
    dispatch_unix_ext_prim_with_port, encode_group_entry_bits, encode_int_option_bits,
    encode_itimer_status_bits, encode_passwd_entry_bits, encode_unix_error_option_bits,
    raise_port_error_as_unix, seconds_f64_to_micros,
};
use olang_rt::ffi::{
    caml_alloc_shr, caml_copy_double, caml_copy_string, catch_caml_exception, from_c_val, to_c_val,
    write_block_words_unchecked,
};
use olang_rt::value::RuntimeValue;
use std::ffi::{CString, c_char, c_void};
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Atomic counter incremented by our synthetic verified plugin initializer.
pub(super) static VERIFIED_INIT_RUNS: AtomicUsize = AtomicUsize::new(0);

/// Non-panicking boolean check helper returning [`OlangResult`].
///
/// # Arguments
/// * `cond` - Condition expected to hold.
/// * `msg` - Failure diagnostic message.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] when `cond` is `false`.
pub(super) fn check(cond: bool, msg: &str) -> OlangResult<()> {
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
pub(super) const fn ti(v: i64) -> i64 {
    RuntimeValue::from_i64_wrapping(v).raw().cast_signed()
}

/// Allocates an OCaml `String_tag` block from UTF-8 `&str` `s`.
///
/// # Arguments
/// * `s` - Source string slice.
///
/// # Returns
/// Raw signed `i64` `RuntimeValue` word.
pub(super) fn mk_str(s: &str) -> i64 {
    mk_bytes(s.as_bytes())
}

/// Allocates an OCaml `String_tag` block from raw `bytes` (preserving interior NULs).
///
/// # Arguments
/// * `bytes` - Arbitrary byte slice.
///
/// # Returns
/// Raw signed `i64` `RuntimeValue` word.
pub(super) fn mk_bytes(bytes: &[u8]) -> i64 {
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
pub(super) fn rd_str(raw: i64) -> String {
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
pub(super) fn mk_f64(x: f64) -> i64 {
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
pub(super) fn rd_f64(raw: i64) -> f64 {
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
pub(super) fn mk_blk(tag: u8, fields: &[i64]) -> i64 {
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
pub(super) fn mk_list(elems: &[i64]) -> i64 {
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
pub(super) fn call_prim(name: &str, args: &[i64]) -> i64 {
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
pub(super) fn expect_exn(label: &str, mut f: impl FnMut()) -> OlangResult<RuntimeValue> {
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
pub(super) fn make_temp_dir(tag: &str) -> OlangResult<PathBuf> {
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
pub(super) fn bigarray_mapped_file_reclamation_and_views_are_100_percent_covered() -> OlangResult<()>
{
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
pub(super) fn exercise_port_backed_bigarray_finalization() -> OlangResult<()> {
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
pub(super) fn exercise_posix_and_win32_mmap_port_releases() -> OlangResult<()> {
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
pub(super) fn exercise_live_win32_unmap_view_of_file() -> OlangResult<()> {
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
pub(super) fn exercise_live_unix_map_file_and_bigarray_ops() -> OlangResult<()> {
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
pub(super) fn port_injected_unix_extensions_and_error_mappings_are_100_percent_covered()
-> OlangResult<()> {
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
pub(super) fn exercise_unix_ext_codecs_and_error_translators() -> OlangResult<()> {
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
pub(super) fn exercise_error_kind_mappings() -> OlangResult<()> {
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
pub(super) fn exercise_port_termios_and_user_group(
    sim: &SimulatedUnixSyscallDouble,
) -> OlangResult<()> {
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
pub(super) fn exercise_port_timers_netdb_sockopts_sigwait(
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
pub(super) fn exercise_port_fault_paths(_sim: &SimulatedUnixSyscallDouble) -> OlangResult<()> {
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
pub(super) fn live_posix_unix_extensions_are_100_percent_covered() -> OlangResult<()> {
    exercise_live_posix_termios()?;
    exercise_live_posix_user_group_and_creds()?;
    super::p2d_win32_unix_bridge::exercise_live_posix_timers_fs_and_netdb()?;
    super::p2d_win32_unix_bridge::exercise_live_posix_sockopts_and_sigwait()
}

/// Tests live POSIX `termios` on a real `posix_openpt` pseudo-terminal and all `termios` conversion branches.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
pub(super) fn exercise_live_posix_termios() -> OlangResult<()> {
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
pub(super) fn exercise_live_pty_termios_syscalls() -> OlangResult<()> {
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
pub(super) fn exercise_live_posix_user_group_and_creds() -> OlangResult<()> {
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
    super::p2d_win32_unix_bridge::exercise_posix_credential_hooks(cur_user_id, cur_group_id)
}

/// Mock `initgroups` hook returning `0`.
///
/// # Returns
/// `0`.
///
/// # Safety
/// Test stub ignoring its raw pointer parameter.
#[cfg(unix)]
pub(super) const unsafe fn ok_initgroups(_u: *const c_char, _g: u32) -> i32 {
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
pub(super) const unsafe fn ok_u32(_v: u32) -> i32 {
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
pub(super) const unsafe fn ok_setsid() -> i32 {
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
pub(super) const unsafe fn ok_chroot(_p: *const c_char) -> i32 {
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
pub(super) const unsafe fn ok_login() -> *const c_char {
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
pub(super) const unsafe fn null_login() -> *const c_char {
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
pub(super) const unsafe fn zero_groups(_c: i32, _l: *mut u32) -> i32 {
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
pub(super) const unsafe fn fail_sigwait(_s: *const libc::sigset_t, _o: *mut i32) -> i32 {
    libc::EINVAL
}

/// Runs Phase 2D `Bigarray` mapped-file, port-injected `Unix`, and live POSIX stages sequentially.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn run_p2d_mmap_and_posix_hooks_suite() -> OlangResult<()> {
    bigarray_mapped_file_reclamation_and_views_are_100_percent_covered()?;
    port_injected_unix_extensions_and_error_mappings_are_100_percent_covered()?;
    #[cfg(unix)]
    live_posix_unix_extensions_are_100_percent_covered()?;
    Ok(())
}
