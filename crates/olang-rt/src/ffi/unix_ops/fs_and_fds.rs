// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! POSIX filesystem, directory (`DirHandleEntry`), pipe, `dup2`, `lockf`, and `Unix.map_file` primitives.

#[cfg(unix)]
use crate::ffi::{alloc_exn_packet_named, or_raise_invalid_arg, raise_raw_bucket_noreturn};
use crate::value::RuntimeValue;
#[cfg(unix)]
use olang_types::ocaml_abi::OcamlInt63;
#[cfg(unix)]
use std::collections::BTreeMap;
#[cfg(unix)]
use std::ffi::{CStr, c_char, c_void};
#[cfg(unix)]
use std::ptr;
#[cfg(unix)]
use std::sync::{Mutex, OnceLock};

#[cfg(unix)]
use super::ToPosixI64;
use super::proc_and_time::raise_unix_ordinal;
#[cfg(unix)]
use super::proc_and_time::{
    raise_last_os_error, require_nonnull_void, require_posix_nonneg, require_posix_ok,
};
#[cfg(unix)]
use super::{
    alloc_str_rv, alloc_tuple_or_adt, decode_bool_option, decode_int_list, tag_int, ubox_f64,
    ubox_i64, uboxed_i64, ucstr_arg, ui32, ui64, urv, ustr_vec,
};

/// Platform `O_RSYNC` constant (`libc::O_RSYNC` on Linux, `libc::O_SYNC` on Darwin/BSD).
#[cfg(all(unix, target_os = "linux"))]
const POSIX_O_RSYNC: i32 = libc::O_RSYNC;

/// Platform `O_RSYNC` fallback (`libc::O_SYNC` on Darwin/BSD where `O_RSYNC` is unified with `O_SYNC`).
#[cfg(all(unix, not(target_os = "linux")))]
const POSIX_O_RSYNC: i32 = libc::O_SYNC;

/// Table mapping `Unix.open_flag` ordinals (`0..=14`) to POSIX `open(2)` bitmasks.
#[cfg(unix)]
const OPEN_FLAG_TABLE: [i32; 15] = [
    libc::O_RDONLY,
    libc::O_WRONLY,
    libc::O_RDWR,
    libc::O_NONBLOCK,
    libc::O_APPEND,
    libc::O_CREAT,
    libc::O_TRUNC,
    libc::O_EXCL,
    libc::O_NOCTTY,
    libc::O_DSYNC,
    libc::O_SYNC,
    POSIX_O_RSYNC,
    0,
    libc::O_CLOEXEC,
    0,
];

/// Table mapping `Unix.seek_command` ordinals (`0..=2`) to POSIX `lseek(2)` `whence` constants.
#[cfg(unix)]
const SEEK_CMD_TABLE: [i32; 3] = [libc::SEEK_SET, libc::SEEK_CUR, libc::SEEK_END];

/// Table mapping `Unix.access_permission` ordinals (`0..=3`) to POSIX `access(2)` mode bits.
#[cfg(unix)]
const ACCESS_PERM_TABLE: [i32; 4] = [libc::R_OK, libc::W_OK, libc::X_OK, libc::F_OK];

/// Applies or clears `FD_CLOEXEC` on `fd` via `fcntl(F_GETFD / F_SETFD)`.
///
/// # Arguments
/// * `fd` - Open POSIX file descriptor.
/// * `enable` - `true` to set `FD_CLOEXEC`, `false` to clear it.
/// * `syscall` - Syscall name for `Unix_error`.
#[cfg(unix)]
pub(super) fn set_fd_cloexec(fd: i32, enable: bool, syscall: &str) {
    // SAFETY: `fcntl(fd, F_GETFD)` reads descriptor flags safely.
    let cur = unsafe { libc::fcntl(fd, libc::F_GETFD) };
    let _ = require_posix_nonneg(i64::from(cur), syscall, "");
    let next = if enable {
        cur | libc::FD_CLOEXEC
    } else {
        cur & !libc::FD_CLOEXEC
    };
    // SAFETY: `fcntl(fd, F_SETFD, next)` updates `FD_CLOEXEC`.
    let rc = unsafe { libc::fcntl(fd, libc::F_SETFD, next) };
    require_posix_ok(rc, syscall, "");
}

/// Applies or clears `O_NONBLOCK` on `fd` via `fcntl(F_GETFL / F_SETFL)`.
///
/// # Arguments
/// * `fd` - Open POSIX file descriptor.
/// * `enable` - `true` to set `O_NONBLOCK`, `false` to clear it.
/// * `syscall` - Syscall name for `Unix_error`.
#[cfg(unix)]
fn set_fd_nonblock(fd: i32, enable: bool, syscall: &str) {
    // SAFETY: `fcntl(fd, F_GETFL)` reads status flags safely.
    let cur = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    let _ = require_posix_nonneg(i64::from(cur), syscall, "");
    let next = if enable {
        cur | libc::O_NONBLOCK
    } else {
        cur & !libc::O_NONBLOCK
    };
    // SAFETY: `fcntl(fd, F_SETFL, next)` updates `O_NONBLOCK`.
    let rc = unsafe { libc::fcntl(fd, libc::F_SETFL, next) };
    require_posix_ok(rc, syscall, "");
}

/// Dispatches core descriptor I/O, seek, and truncation primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
pub(super) fn dispatch_unix_fd_io(prim: &str, params: &[i64]) -> Option<i64> {
    #[cfg(not(unix))]
    {
        let _ = params;
        if matches!(
            prim,
            "caml_unix_open"
                | "caml_unix_close"
                | "caml_unix_fsync"
                | "caml_unix_read"
                | "caml_unix_write"
                | "caml_unix_single_write"
                | "caml_unix_lseek"
                | "caml_unix_lseek_64"
                | "caml_unix_truncate"
                | "caml_unix_truncate_64"
                | "caml_unix_ftruncate"
                | "caml_unix_ftruncate_64"
                | "caml_unix_isatty"
        ) {
            raise_unix_ordinal(25, prim, "");
        }
        None
    }
    #[cfg(unix)]
    match prim {
        "caml_unix_open" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "open");
            let flag_ords = decode_int_list(urv(params, 1));
            let mut flags = libc::O_CLOEXEC;
            for ord in flag_ords {
                if ord == 14 {
                    flags &= !libc::O_CLOEXEC;
                } else if let Some(&bits) = usize::try_from(ord)
                    .ok()
                    .and_then(|u| OPEN_FLAG_TABLE.get(u))
                {
                    flags |= bits;
                }
            }
            let perm = libc::c_uint::try_from(ui64(params, 2) & 0o7777).unwrap_or(0o666);
            // SAFETY: Releasing runtime system around blocking `open(2)` with valid `c_path`.
            unsafe { crate::ffi::caml_release_runtime_system() };
            let fd = unsafe { libc::open(c_path.as_ptr(), flags, perm) };
            unsafe { crate::ffi::caml_acquire_runtime_system() };
            let valid_fd = require_posix_nonneg(i64::from(fd), "open", &path_s);
            Some(tag_int(valid_fd))
        }
        "caml_unix_close" => {
            let fd = ui32(params, 0);
            // SAFETY: Closing caller-provided descriptor `fd`.
            let rc = unsafe { libc::close(fd) };
            require_posix_ok(rc, "close", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_fsync" => {
            let fd = ui32(params, 0);
            // SAFETY: Releasing runtime system around blocking `fsync(2)`.
            unsafe { crate::ffi::caml_release_runtime_system() };
            let rc = unsafe { libc::fsync(fd) };
            unsafe { crate::ffi::caml_acquire_runtime_system() };
            require_posix_ok(rc, "fsync", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_read" => Some(exec_unix_read(params)),
        "caml_unix_write" => Some(exec_unix_write(params, true)),
        "caml_unix_single_write" => Some(exec_unix_write(params, false)),
        _ => dispatch_unix_seek_and_truncate(prim, params),
    }
}

/// Dispatches `lseek`, `truncate`, `ftruncate`, and `isatty` descriptor primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
#[cfg(unix)]
fn dispatch_unix_seek_and_truncate(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_unix_lseek" | "caml_unix_lseek_64" => {
            let fd = ui32(params, 0);
            let ofs = if prim == "caml_unix_lseek_64" {
                uboxed_i64(params, 1)
            } else {
                ui64(params, 1)
            };
            let cmd_idx = usize::try_from(ui64(params, 2)).unwrap_or(0);
            let whence = SEEK_CMD_TABLE
                .get(cmd_idx)
                .copied()
                .unwrap_or(libc::SEEK_SET);
            // SAFETY: `libc::lseek` is safe for any `(fd, ofs, whence)`.
            let pos = unsafe { libc::lseek(fd, ofs, whence) };
            let valid = require_posix_nonneg(pos, "lseek", "");
            Some(if prim == "caml_unix_lseek_64" {
                ubox_i64(valid)
            } else {
                tag_int(valid)
            })
        }
        "caml_unix_truncate" | "caml_unix_truncate_64" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "truncate");
            let len = if prim == "caml_unix_truncate_64" {
                uboxed_i64(params, 1)
            } else {
                ui64(params, 1)
            };
            // SAFETY: `c_path` is a valid NUL-terminated path.
            let rc = unsafe { libc::truncate(c_path.as_ptr(), len) };
            require_posix_ok(rc, "truncate", &path_s);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_ftruncate" | "caml_unix_ftruncate_64" => {
            let fd = ui32(params, 0);
            let len = if prim == "caml_unix_ftruncate_64" {
                uboxed_i64(params, 1)
            } else {
                ui64(params, 1)
            };
            // SAFETY: `ftruncate` is safe for any `(fd, len)`.
            let rc = unsafe { libc::ftruncate(fd, len) };
            require_posix_ok(rc, "ftruncate", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_isatty" => {
            let fd = ui32(params, 0);
            // SAFETY: `isatty` is thread-safe for any integer descriptor.
            let tty = unsafe { libc::isatty(fd) } == 1;
            Some(RuntimeValue::from_bool(tty).raw().cast_signed())
        }
        _ => None,
    }
}

/// Executes `caml_unix_read` via a bounce buffer while releasing the OCaml runtime lock.
///
/// # Arguments
/// * `params` - `[fd, bytes_buf, pos, len]`.
///
/// # Returns
/// Tagged count of bytes read.
#[cfg(unix)]
fn exec_unix_read(params: &[i64]) -> i64 {
    let fd = ui32(params, 0);
    let pos = usize::try_from(ui64(params, 2).max(0)).unwrap_or(0);
    let len = usize::try_from(ui64(params, 3).max(0)).unwrap_or(0);
    let mut tmp = vec![0_u8; len];
    // SAFETY: Releasing runtime system around blocking `read(2)` into owned `tmp` buffer.
    unsafe { crate::ffi::caml_release_runtime_system() };
    let n_read = unsafe { libc::read(fd, tmp.as_mut_ptr().cast::<c_void>(), tmp.len()) };
    unsafe { crate::ffi::caml_acquire_runtime_system() };
    let got_i64 = require_posix_nonneg(i64::try_from(n_read).unwrap_or(-1), "read", "");
    let got = usize::try_from(got_i64).unwrap_or(0);
    let buf_rv = urv(params, 1);
    // SAFETY: `buf_rv` is a mutable `String_tag` block re-fetched after `caml_acquire_runtime_system`.
    let blen = or_raise_invalid_arg(unsafe { buf_rv.string_len() });
    let bptr = or_raise_invalid_arg(buf_rv.as_block_ptr()).cast::<u8>();
    // SAFETY: `bptr` has `blen` writable payload bytes.
    let dst = unsafe { core::slice::from_raw_parts_mut(bptr, blen) };
    for (slot, &byte) in dst.iter_mut().skip(pos).zip(tmp.iter().take(got)) {
        *slot = byte;
    }
    tag_int(got_i64)
}

/// Executes `caml_unix_write` (`retry_all = true`) or `caml_unix_single_write` (`retry_all = false`).
///
/// # Arguments
/// * `params` - `[fd, bytes_buf, pos, len]`.
/// * `retry_all` - `true` to loop until all `len` bytes are written, `false` for a single syscall.
///
/// # Returns
/// Tagged count of bytes written.
#[cfg(unix)]
fn exec_unix_write(params: &[i64], retry_all: bool) -> i64 {
    let fd = ui32(params, 0);
    let pos = usize::try_from(ui64(params, 2).max(0)).unwrap_or(0);
    let len = usize::try_from(ui64(params, 3).max(0)).unwrap_or(0);
    let raw = ustr_vec(params, 1);
    let slice = raw.get(pos..pos.saturating_add(len)).unwrap_or_default();
    let syscall_name = if retry_all { "write" } else { "single_write" };
    if !retry_all {
        // SAFETY: Releasing runtime lock around single `write(2)` from owned `raw` buffer.
        unsafe { crate::ffi::caml_release_runtime_system() };
        let nw = unsafe { libc::write(fd, slice.as_ptr().cast::<c_void>(), slice.len()) };
        unsafe { crate::ffi::caml_acquire_runtime_system() };
        return tag_int(require_posix_nonneg(
            i64::try_from(nw).unwrap_or(-1),
            syscall_name,
            "",
        ));
    }
    let mut done = 0_usize;
    while done < slice.len() {
        let rem = slice.get(done..).unwrap_or_default();
        // SAFETY: Releasing runtime lock around `write(2)` on remaining slice `rem`.
        unsafe { crate::ffi::caml_release_runtime_system() };
        let nw = unsafe { libc::write(fd, rem.as_ptr().cast::<c_void>(), rem.len()) };
        unsafe { crate::ffi::caml_acquire_runtime_system() };
        let step = require_posix_nonneg(i64::try_from(nw).unwrap_or(-1), syscall_name, "");
        done = done.saturating_add(usize::try_from(step).unwrap_or(0));
    }
    tag_int(i64::try_from(done).unwrap_or(0))
}

/// Widens a platform `libc::mode_t` constant (`u16` on Darwin/BSD, `u32` on Linux) into `u32` in `const` context.
///
/// # Arguments
/// * `mode` - Platform `libc::mode_t` mask.
///
/// # Returns
/// Zero-extended `u32` mode mask.
#[cfg(all(unix, any(target_os = "linux", target_os = "android")))]
const fn widen_mode_const(mode: libc::mode_t) -> u32 {
    mode
}

/// Widens a 16-bit Darwin/BSD `libc::mode_t` constant into `u32` in `const` context without `as` casts.
///
/// # Arguments
/// * `mode` - 16-bit `libc::mode_t` mask.
///
/// # Returns
/// Zero-extended `u32` mode mask.
#[cfg(all(unix, not(any(target_os = "linux", target_os = "android"))))]
const fn widen_mode_const(mode: libc::mode_t) -> u32 {
    let [lo, hi] = mode.to_le_bytes();
    u32::from_le_bytes([lo, hi, 0, 0])
}

/// Maps POSIX `st_mode` file-type bits (`S_IFMT`) to `Unix.file_kind` constructor ordinals (`0..=6`).
///
/// # Arguments
/// * `mode_bits` - Raw `st_mode` value widened to `u32`.
///
/// # Returns
/// `Unix.file_kind` ordinal (`0`=`S_REG`, `1`=`S_DIR`, `2`=`S_CHR`, `3`=`S_BLK`, `4`=`S_LNK`, `5`=`S_FIFO`, `6`=`S_SOCK`).
#[cfg(unix)]
#[must_use]
pub const fn classify_posix_file_kind(mode_bits: u32) -> i64 {
    let fmt_bits = mode_bits & widen_mode_const(libc::S_IFMT);
    if fmt_bits == widen_mode_const(libc::S_IFDIR) {
        1
    } else if fmt_bits == widen_mode_const(libc::S_IFCHR) {
        2
    } else if fmt_bits == widen_mode_const(libc::S_IFBLK) {
        3
    } else if fmt_bits == widen_mode_const(libc::S_IFLNK) {
        4
    } else if fmt_bits == widen_mode_const(libc::S_IFIFO) {
        5
    } else if fmt_bits == widen_mode_const(libc::S_IFSOCK) {
        6
    } else {
        0
    }
}

/// Builds an OCaml `Unix.stats` (`is_64 = false`) or `Unix.LargeFile.stats` (`is_64 = true`) record.
///
/// # Arguments
/// * `st` - Populated `libc::stat` structure.
/// * `is_64` - `true` to box `st_size` as `int64`, `false` to tag as 63-bit `int`.
///
/// # Returns
/// Raw `i64` `RuntimeValue` record bits.
#[cfg(unix)]
fn build_unix_stats_record(st: &libc::stat, is_64: bool) -> i64 {
    let kind_ord = classify_posix_file_kind(u32::try_from(st.st_mode.to_posix_i64()).unwrap_or(0));
    let perm = st.st_mode.to_posix_i64() & 0o7777;
    let sz_i64 = st.st_size.to_posix_i64();
    let size_word = if is_64 {
        ubox_i64(sz_i64).cast_unsigned()
    } else {
        RuntimeValue::from_i64_wrapping(sz_i64).raw()
    };
    let to_ts = |sec: i64, nsec: i64| -> u64 {
        let s = crate::ffi::numeric_prims::i64_to_f64(sec);
        let ns = crate::ffi::numeric_prims::i64_to_f64(nsec) * 1.0e-9;
        ubox_f64(s + ns).cast_unsigned()
    };
    let atime_w = to_ts(st.st_atime.to_posix_i64(), st.st_atime_nsec.to_posix_i64());
    let mtime_w = to_ts(st.st_mtime.to_posix_i64(), st.st_mtime_nsec.to_posix_i64());
    let ctime_w = to_ts(st.st_ctime.to_posix_i64(), st.st_ctime_nsec.to_posix_i64());
    let fields = [
        RuntimeValue::from_i64_wrapping(st.st_dev.to_posix_i64()).raw(),
        RuntimeValue::from_i64_wrapping(st.st_ino.to_posix_i64()).raw(),
        RuntimeValue::from_i64_wrapping(kind_ord).raw(),
        RuntimeValue::from_i64_wrapping(perm).raw(),
        RuntimeValue::from_i64_wrapping(st.st_nlink.to_posix_i64()).raw(),
        RuntimeValue::from_i64_wrapping(st.st_uid.to_posix_i64()).raw(),
        RuntimeValue::from_i64_wrapping(st.st_gid.to_posix_i64()).raw(),
        RuntimeValue::from_i64_wrapping(st.st_rdev.to_posix_i64()).raw(),
        size_word,
        atime_w,
        mtime_w,
        ctime_w,
    ];
    alloc_tuple_or_adt(0, &fields).raw().cast_signed()
}

/// Snapshot state of an open `Unix.dir_handle` stream managed without exposing raw C pointers to GC.
#[cfg(unix)]
#[derive(Debug)]
struct DirHandleEntry {
    /// Ordered directory entry filenames collected at `opendir` time (including `"."` and `".."`).
    names: Vec<Vec<u8>>,
    /// Current read cursor into `names`.
    cursor: usize,
}

/// Returns the process-wide synchronized `Unix.dir_handle` table `(next_id, active_handles)`.
///
/// # Returns
/// Static mutex-guarded directory handle registry.
#[cfg(unix)]
fn dir_handle_table() -> &'static Mutex<(i64, BTreeMap<i64, DirHandleEntry>)> {
    static DIRS: OnceLock<Mutex<(i64, BTreeMap<i64, DirHandleEntry>)>> = OnceLock::new();
    DIRS.get_or_init(|| Mutex::new((1, BTreeMap::new())))
}

/// Executes `caml_unix_opendir`, reading POSIX directory entries via `libc::opendir`/`readdir`.
///
/// # Arguments
/// * `params` - `[dir_path_str]`.
///
/// # Returns
/// Tagged integer `Unix.dir_handle`.
#[cfg(unix)]
fn exec_unix_opendir(params: &[i64]) -> i64 {
    let (c_path, path_s) = ucstr_arg(params, 0, "opendir");
    // SAFETY: `c_path` is a valid NUL-terminated directory path.
    let dir_ptr = unsafe { libc::opendir(c_path.as_ptr()) };
    require_nonnull_void(dir_ptr.cast::<c_void>(), "opendir", &path_s);
    let mut names = Vec::new();
    loop {
        // SAFETY: `dir_ptr` is a valid open `DIR*` stream owned exclusively by this call.
        let ent = unsafe { libc::readdir(dir_ptr) };
        if ent.is_null() {
            break;
        }
        // SAFETY: `(*ent).d_name` is a NUL-terminated C filename inside `dirent`.
        let name_ptr = unsafe { (&raw const (*ent).d_name).cast::<c_char>() };
        // SAFETY: `name_ptr` points to a valid NUL-terminated C string.
        let bytes = unsafe { CStr::from_ptr(name_ptr) }.to_bytes().to_vec();
        names.push(bytes);
    }
    // SAFETY: Closing `dir_ptr` immediately after snapshotting entries so no OS FD can leak.
    let _ = unsafe { libc::closedir(dir_ptr) };
    let mut guard = dir_handle_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = guard.0;
    guard.0 = guard.0.saturating_add(1);
    guard.1.insert(id, DirHandleEntry { names, cursor: 0 });
    drop(guard);
    tag_int(id)
}

/// Dispatches `stat`, path manipulation, permission, `dup`, `fcntl`, `dir`, `pipe`, `lockf`, and `mmap` primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
pub(super) fn dispatch_unix_fs_and_desc(prim: &str, params: &[i64]) -> Option<i64> {
    if prim == "caml_unix_has_symlink" {
        return Some(RuntimeValue::from_bool(cfg!(unix)).raw().cast_signed());
    }
    #[cfg(not(unix))]
    {
        let _ = (prim, params);
        None
    }
    #[cfg(unix)]
    match prim {
        "caml_unix_stat" | "caml_unix_stat_64" | "caml_unix_lstat" | "caml_unix_lstat_64" => {
            let is_lstat = prim.starts_with("caml_unix_lstat");
            let sname = if is_lstat { "lstat" } else { "stat" };
            let (c_path, path_s) = ucstr_arg(params, 0, sname);
            // SAFETY: `libc::stat` is a plain-old-data C struct safe to zero-initialize.
            let mut st: libc::stat = unsafe { core::mem::zeroed() };
            // SAFETY: `c_path` and `&mut st` are valid pointers.
            let rc = if is_lstat {
                unsafe { libc::lstat(c_path.as_ptr(), &raw mut st) }
            } else {
                unsafe { libc::stat(c_path.as_ptr(), &raw mut st) }
            };
            require_posix_ok(rc, sname, &path_s);
            Some(build_unix_stats_record(&st, prim.ends_with("_64")))
        }
        "caml_unix_fstat" | "caml_unix_fstat_64" => {
            let fd = ui32(params, 0);
            // SAFETY: `libc::stat` is a plain-old-data C struct safe to zero-initialize.
            let mut st: libc::stat = unsafe { core::mem::zeroed() };
            // SAFETY: `fstat` writes into `st` for valid `fd`.
            let rc = unsafe { libc::fstat(fd, &raw mut st) };
            require_posix_ok(rc, "fstat", "");
            Some(build_unix_stats_record(&st, prim.ends_with("_64")))
        }
        "caml_unix_unlink" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "unlink");
            // SAFETY: `c_path` is a valid NUL-terminated path.
            require_posix_ok(unsafe { libc::unlink(c_path.as_ptr()) }, "unlink", &path_s);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_rename" => {
            let (c_src, src_s) = ucstr_arg(params, 0, "rename");
            let (c_dst, _) = ucstr_arg(params, 1, "rename");
            // SAFETY: `c_src` and `c_dst` are valid NUL-terminated paths.
            require_posix_ok(
                unsafe { libc::rename(c_src.as_ptr(), c_dst.as_ptr()) },
                "rename",
                &src_s,
            );
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => dispatch_unix_links_and_realpath(prim, params)
            .or_else(|| dispatch_unix_perm_dup_dir_mmap(prim, params)),
    }
}

/// Dispatches `link`, `symlink`, `readlink`, and `realpath` filesystem link primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
#[cfg(unix)]
fn dispatch_unix_links_and_realpath(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_unix_link" => {
            let follow = decode_bool_option(urv(params, 0), false);
            let (c_src, src_s) = ucstr_arg(params, 1, "link");
            let (c_dst, _) = ucstr_arg(params, 2, "link");
            let at_flags = if follow { libc::AT_SYMLINK_FOLLOW } else { 0 };
            // SAFETY: `c_src` and `c_dst` are valid NUL-terminated paths for `linkat`.
            let rc = unsafe {
                libc::linkat(
                    libc::AT_FDCWD,
                    c_src.as_ptr(),
                    libc::AT_FDCWD,
                    c_dst.as_ptr(),
                    at_flags,
                )
            };
            require_posix_ok(rc, "link", &src_s);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_symlink" => {
            let (c_tgt, tgt_s) = ucstr_arg(params, 1, "symlink");
            let (c_lnk, _) = ucstr_arg(params, 2, "symlink");
            // SAFETY: `c_tgt` and `c_lnk` are valid NUL-terminated paths.
            require_posix_ok(
                unsafe { libc::symlink(c_tgt.as_ptr(), c_lnk.as_ptr()) },
                "symlink",
                &tgt_s,
            );
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_readlink" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "readlink");
            let mut buf = vec![0_u8; 4096];
            // SAFETY: `buf` has `4096` writable bytes.
            let n = unsafe {
                libc::readlink(
                    c_path.as_ptr(),
                    buf.as_mut_ptr().cast::<c_char>(),
                    buf.len(),
                )
            };
            let len = usize::try_from(require_posix_nonneg(
                i64::try_from(n).unwrap_or(-1),
                "readlink",
                &path_s,
            ))
            .unwrap_or(0);
            Some(
                alloc_str_rv(buf.get(..len).unwrap_or_default())
                    .raw()
                    .cast_signed(),
            )
        }
        "caml_unix_realpath" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "realpath");
            // SAFETY: `realpath(c_path, NULL)` allocates a NUL-terminated buffer with `malloc` on success.
            let resolved = unsafe { libc::realpath(c_path.as_ptr(), ptr::null_mut()) };
            require_nonnull_void(resolved.cast::<c_void>(), "realpath", &path_s);
            // SAFETY: `resolved` is non-null and NUL-terminated; freed immediately after copying.
            let bytes = unsafe { CStr::from_ptr(resolved) }.to_bytes().to_vec();
            // SAFETY: `resolved` was allocated by `libc::realpath` via `malloc`.
            unsafe { libc::free(resolved.cast::<c_void>()) };
            Some(alloc_str_rv(&bytes).raw().cast_signed())
        }
        _ => None,
    }
}

/// Dispatches permissions, `dup`/`fcntl`, directories, `pipe`/`mkfifo`, `lockf`, and `map_file` primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
#[cfg(unix)]
fn dispatch_unix_perm_dup_dir_mmap(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_unix_chmod" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "chmod");
            let mode = libc::mode_t::try_from(ui64(params, 1) & 0o7777).unwrap_or(0);
            // SAFETY: `c_path` is a valid NUL-terminated path.
            require_posix_ok(
                unsafe { libc::chmod(c_path.as_ptr(), mode) },
                "chmod",
                &path_s,
            );
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_fchmod" => {
            let fd = ui32(params, 0);
            let mode = libc::mode_t::try_from(ui64(params, 1) & 0o7777).unwrap_or(0);
            // SAFETY: `fchmod` is safe for any `(fd, mode)`.
            require_posix_ok(unsafe { libc::fchmod(fd, mode) }, "fchmod", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_chown" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "chown");
            let uid = ui32(params, 1).cast_unsigned();
            let gid = ui32(params, 2).cast_unsigned();
            // SAFETY: `c_path` is a valid NUL-terminated path (`-1` maps to `u32::MAX` = unchanged in POSIX `chown`).
            require_posix_ok(
                unsafe { libc::chown(c_path.as_ptr(), uid, gid) },
                "chown",
                &path_s,
            );
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_fchown" => {
            let fd = ui32(params, 0);
            let uid = ui32(params, 1).cast_unsigned();
            let gid = ui32(params, 2).cast_unsigned();
            // SAFETY: `fchown` is safe for any `(fd, uid, gid)`.
            require_posix_ok(unsafe { libc::fchown(fd, uid, gid) }, "fchown", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_umask" => {
            let mask = libc::mode_t::try_from(ui64(params, 0) & 0o777).unwrap_or(0);
            // SAFETY: `umask` always succeeds and returns the previous process creation mask.
            let prev = unsafe { libc::umask(mask) };
            Some(tag_int(prev.to_posix_i64()))
        }
        "caml_unix_access" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "access");
            let mut mode = libc::F_OK;
            for ord in decode_int_list(urv(params, 1)) {
                if let Some(&bit) = usize::try_from(ord)
                    .ok()
                    .and_then(|u| ACCESS_PERM_TABLE.get(u))
                {
                    mode |= bit;
                }
            }
            // SAFETY: `c_path` is a valid NUL-terminated path.
            require_posix_ok(
                unsafe { libc::access(c_path.as_ptr(), mode) },
                "access",
                &path_s,
            );
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_dup" => {
            let cloexec = decode_bool_option(urv(params, 0), true);
            let fd = ui32(params, 1);
            let cmd = if cloexec {
                libc::F_DUPFD_CLOEXEC
            } else {
                libc::F_DUPFD
            };
            // SAFETY: `fcntl(fd, cmd, 0)` duplicates `fd` atomically with or without `FD_CLOEXEC`.
            let new_fd =
                require_posix_nonneg(i64::from(unsafe { libc::fcntl(fd, cmd, 0) }), "dup", "");
            Some(tag_int(new_fd))
        }
        "caml_unix_dup2" => {
            let cloexec = decode_bool_option(urv(params, 0), true);
            let src = ui32(params, 1);
            let dst = ui32(params, 2);
            // SAFETY: `dup2(src, dst)` duplicates `src` onto `dst`.
            let _ = require_posix_nonneg(i64::from(unsafe { libc::dup2(src, dst) }), "dup2", "");
            set_fd_cloexec(dst, cloexec, "dup2");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_set_nonblock" => {
            set_fd_nonblock(ui32(params, 0), true, "set_nonblock");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_clear_nonblock" => {
            set_fd_nonblock(ui32(params, 0), false, "clear_nonblock");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_set_close_on_exec" => {
            set_fd_cloexec(ui32(params, 0), true, "set_close_on_exec");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_clear_close_on_exec" => {
            set_fd_cloexec(ui32(params, 0), false, "clear_close_on_exec");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => dispatch_unix_dir_pipe_lock_mmap(prim, params),
    }
}

/// Dispatches `mkdir`, `rmdir`, `chdir`, `getcwd`, `opendir`..`closedir`, `pipe`, `mkfifo`, `lockf`, and `map_file`.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
#[cfg(unix)]
fn dispatch_unix_dir_pipe_lock_mmap(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_unix_mkdir" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "mkdir");
            let mode = libc::mode_t::try_from(ui64(params, 1) & 0o7777).unwrap_or(0o777);
            // SAFETY: `c_path` is a valid NUL-terminated path.
            require_posix_ok(
                unsafe { libc::mkdir(c_path.as_ptr(), mode) },
                "mkdir",
                &path_s,
            );
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_rmdir" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "rmdir");
            // SAFETY: `c_path` is a valid NUL-terminated path.
            require_posix_ok(unsafe { libc::rmdir(c_path.as_ptr()) }, "rmdir", &path_s);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_chdir" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "chdir");
            // SAFETY: `c_path` is a valid NUL-terminated path.
            require_posix_ok(unsafe { libc::chdir(c_path.as_ptr()) }, "chdir", &path_s);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_getcwd" => {
            let mut buf = vec![0_u8; 4096];
            // SAFETY: `buf` provides `4096` writable bytes to POSIX `getcwd`.
            let ptr = unsafe { libc::getcwd(buf.as_mut_ptr().cast::<c_char>(), buf.len()) };
            require_nonnull_void(ptr.cast::<c_void>(), "getcwd", "");
            // SAFETY: Non-null `ptr` points to a NUL-terminated path inside `buf`.
            let bytes = unsafe { CStr::from_ptr(ptr) }.to_bytes().to_vec();
            Some(alloc_str_rv(&bytes).raw().cast_signed())
        }
        "caml_unix_opendir" => Some(exec_unix_opendir(params)),
        "caml_unix_readdir" => Some(exec_unix_readdir(ui64(params, 0))),
        "caml_unix_rewinddir" => {
            let hid = ui64(params, 0);
            let ok = dir_handle_table()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .1
                .get_mut(&hid)
                .map(|e| e.cursor = 0)
                .is_some();
            if !ok {
                raise_unix_ordinal(3, "rewinddir", "");
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_closedir" => {
            let hid = ui64(params, 0);
            let removed = dir_handle_table()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .1
                .remove(&hid)
                .is_some();
            if !removed {
                raise_unix_ordinal(3, "closedir", "");
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_pipe" => {
            let cloexec = decode_bool_option(urv(params, 0), true);
            let mut fds = [0_i32; 2];
            // SAFETY: `fds` is a valid 2-element `c_int` array for `libc::pipe`.
            require_posix_ok(unsafe { libc::pipe(fds.as_mut_ptr()) }, "pipe", "");
            let [r_fd, w_fd] = fds;
            if cloexec {
                set_fd_cloexec(r_fd, true, "pipe");
                set_fd_cloexec(w_fd, true, "pipe");
            }
            let pair = alloc_tuple_or_adt(
                0,
                &[
                    RuntimeValue::from_i64_wrapping(i64::from(r_fd)).raw(),
                    RuntimeValue::from_i64_wrapping(i64::from(w_fd)).raw(),
                ],
            );
            Some(pair.raw().cast_signed())
        }
        "caml_unix_mkfifo" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "mkfifo");
            let mode = libc::mode_t::try_from(ui64(params, 1) & 0o7777).unwrap_or(0o666);
            // SAFETY: `c_path` is a valid NUL-terminated path.
            require_posix_ok(
                unsafe { libc::mkfifo(c_path.as_ptr(), mode) },
                "mkfifo",
                &path_s,
            );
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_lockf" => Some(exec_unix_lockf(params)),
        "caml_unix_map_file" | "caml_unix_map_file_bytecode" => Some(exec_unix_map_file(params)),
        _ => None,
    }
}

/// Reads the next filename from `Unix.dir_handle` `hid`, raising `End_of_file` at stream end or `EBADF` if closed.
///
/// # Arguments
/// * `hid` - Directory handle ID.
///
/// # Returns
/// Allocated `String_tag` word.
#[cfg(unix)]
fn exec_unix_readdir(hid: i64) -> i64 {
    /// Result of advancing a [`DirHandleEntry`] cursor under [`dir_handle_table`].
    enum Step {
        /// Next directory entry filename bytes.
        Entry(Vec<u8>),
        /// End of directory stream reached.
        Eof,
        /// Handle `hid` was closed or unknown.
        BadFd,
    }
    let step = {
        let mut guard = dir_handle_table()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(ent) = guard.1.get_mut(&hid) {
            if let Some(name) = ent.names.get(ent.cursor).cloned() {
                ent.cursor = ent.cursor.saturating_add(1);
                Step::Entry(name)
            } else {
                Step::Eof
            }
        } else {
            Step::BadFd
        }
    };
    match step {
        Step::Entry(bytes) => alloc_str_rv(&bytes).raw().cast_signed(),
        Step::Eof => {
            let pkt = alloc_exn_packet_named("End_of_file", &[]);
            // SAFETY: Raising `End_of_file` across active trap with mutex dropped.
            unsafe { raise_raw_bucket_noreturn(pkt.raw()) }
        }
        Step::BadFd => raise_unix_ordinal(3, "readdir", ""),
    }
}

/// Executes POSIX byte-range advisory locking (`caml_unix_lockf`).
///
/// # Arguments
/// * `params` - `[fd, lock_cmd, size]`.
///
/// # Returns
/// `Val_unit` bits.
#[cfg(unix)]
fn exec_unix_lockf(params: &[i64]) -> i64 {
    let fd = ui32(params, 0);
    let cmd_ord = ui64(params, 1);
    let size = ui64(params, 2);
    // SAFETY: `libc::flock` is a plain-old-data C struct safe to zero-initialize.
    let mut fl: libc::flock = unsafe { core::mem::zeroed() };
    fl.l_whence = libc::SEEK_CUR.try_into().unwrap_or(1);
    if size < 0 {
        fl.l_start = size;
        fl.l_len = 0_i64.saturating_sub(size);
    } else {
        fl.l_start = 0;
        fl.l_len = size;
    }
    let (fcntl_cmd, lock_ty) = match cmd_ord {
        0 => (libc::F_SETLK, libc::F_UNLCK),
        1 => (libc::F_SETLKW, libc::F_WRLCK),
        2 => (libc::F_SETLK, libc::F_WRLCK),
        3 => (libc::F_GETLK, libc::F_WRLCK),
        4 => (libc::F_SETLKW, libc::F_RDLCK),
        _ => (libc::F_SETLK, libc::F_RDLCK),
    };
    #[cfg(target_os = "linux")]
    let lock_short = i16::try_from(lock_ty).unwrap_or(0);
    #[cfg(not(target_os = "linux"))]
    let lock_short = lock_ty;
    fl.l_type = lock_short;
    // SAFETY: Releasing runtime system around potentially blocking `F_SETLKW` `fcntl`.
    unsafe { crate::ffi::caml_release_runtime_system() };
    let rc = unsafe { libc::fcntl(fd, fcntl_cmd, &raw mut fl) };
    unsafe { crate::ffi::caml_acquire_runtime_system() };
    require_posix_ok(rc, "lockf", "");
    #[cfg(target_os = "linux")]
    let unlck_short = i16::try_from(libc::F_UNLCK).unwrap_or(0);
    #[cfg(not(target_os = "linux"))]
    let unlck_short = libc::F_UNLCK;
    if cmd_ord == 3 && fl.l_type != unlck_short {
        raise_unix_ordinal(1, "lockf", "");
    }
    RuntimeValue::UNIT.raw().cast_signed()
}

/// Memory-maps an open file into a `Bigarray.Genarray.t` (`caml_unix_map_file` / `caml_unix_map_file_bytecode`).
///
/// # Arguments
/// * `params` - `[fd, pos_int64, kind, layout, shared_bool, dims_int_array]`.
///
/// # Returns
/// Allocated `Bigarray` `Custom_tag` bits.
#[cfg(unix)]
fn exec_unix_map_file(params: &[i64]) -> i64 {
    use crate::ffi::bigarray::{
        CAML_BA_KIND_MASK, CAML_BA_LAYOUT_MASK, CAML_BA_MANAGED, CAML_BA_MAPPED_FILE,
        alloc_bigarray_checked, checked_bigarray_bytes,
    };
    let fd = ui32(params, 0);
    let pos = uboxed_i64(params, 1);
    let kind = ui64(params, 2) & CAML_BA_KIND_MASK;
    let layout = ui64(params, 3) & CAML_BA_LAYOUT_MASK;
    let shared = urv(params, 4) != RuntimeValue::FALSE;
    let dims_rv = urv(params, 5);
    // SAFETY: `dims_rv` is a live OCaml `int array` validated by `Unix.map_file`.
    let d_hdr = or_raise_invalid_arg(unsafe { dims_rv.read_header() });
    let nd = usize::try_from(d_hdr.wosize_words).unwrap_or(0);
    let mut dims = Vec::with_capacity(nd);
    for i in 0..nd {
        // SAFETY: `i < nd`.
        let v = or_raise_invalid_arg(unsafe { dims_rv.read_field(i) });
        dims.push(v.to_int63().map_or(0, OcamlInt63::raw));
    }
    let byte_size = or_raise_invalid_arg(checked_bigarray_bytes(kind | layout, &dims));
    if byte_size == 0 {
        let empty = or_raise_invalid_arg(alloc_bigarray_checked(
            kind | layout | CAML_BA_MANAGED,
            ptr::null_mut(),
            &dims,
        ));
        return empty.raw().cast_signed();
    }
    // SAFETY: `fstat` inspects current file length to grow `shared` mappings when needed.
    let mut st: libc::stat = unsafe { core::mem::zeroed() };
    require_posix_ok(unsafe { libc::fstat(fd, &raw mut st) }, "map_file", "");
    let needed = pos.saturating_add(i64::try_from(byte_size).unwrap_or(0));
    if shared && st.st_size.to_posix_i64() < needed {
        // SAFETY: Extending shared backing file to cover `[pos .. pos + byte_size)`.
        require_posix_ok(unsafe { libc::ftruncate(fd, needed) }, "map_file", "");
    }
    // SAFETY: Querying kernel page size (`>= 4096`).
    let page_sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096);
    let delta = usize::try_from(pos.checked_rem(page_sz).unwrap_or(0)).unwrap_or(0);
    let aligned_off = pos.saturating_sub(i64::try_from(delta).unwrap_or(0));
    let map_len = delta.saturating_add(byte_size);
    let map_flags = if shared {
        libc::MAP_SHARED
    } else {
        libc::MAP_PRIVATE
    };
    // SAFETY: Mapping `map_len` bytes from `fd` at page-aligned offset `aligned_off`.
    let mut base = unsafe {
        libc::mmap(
            ptr::null_mut(),
            map_len,
            libc::PROT_READ | libc::PROT_WRITE,
            map_flags,
            fd,
            aligned_off,
        )
    };
    if base == libc::MAP_FAILED && !shared {
        // SAFETY: Read-only fallback for private mappings on `O_RDONLY` descriptors.
        base = unsafe {
            libc::mmap(
                ptr::null_mut(),
                map_len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                fd,
                aligned_off,
            )
        };
    }
    if base == libc::MAP_FAILED {
        raise_last_os_error("map_file", "");
    }
    // SAFETY: `delta < page_sz <= map_len` within the mapped region `base`.
    let data_ptr = unsafe { base.cast::<u8>().add(delta).cast::<c_void>() };
    let ba = or_raise_invalid_arg(alloc_bigarray_checked(
        kind | layout | CAML_BA_MAPPED_FILE,
        data_ptr,
        &dims,
    ));
    let mapped_words = u64::try_from(map_len.div_ceil(8)).unwrap_or(1).max(1);
    crate::ffi::memprof::maybe_sample_allocation(
        ba,
        mapped_words,
        crate::ffi::memprof::MemprofAllocGeneration::SharedMajor,
        crate::ffi::memprof::MemprofAllocSource::MapFile,
    );
    ba.raw().cast_signed()
}

// ============================================================================
// Processes, signals, UIDs/GIDs, and calendar/CPU time primitives
// ============================================================================
