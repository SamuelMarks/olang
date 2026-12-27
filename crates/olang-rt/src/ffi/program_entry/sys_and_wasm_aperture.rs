// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Optional subsystem enablement hooks, `Sys.*` command/env/time primitives, and `Wasm32PtrAperture` pointer translation.

use crate::domain::CamlDomainState;
use crate::ffi::{
    AllocTarget, alloc_block_internal, alloc_exn_packet_named, or_raise_invalid_arg,
    raise_named_with_rust_str, raise_raw_bucket_noreturn, with_channel_mut, with_global_inner,
    write_block_words_unchecked,
};
use crate::value::{FORWARD_TAG_BYTE, RuntimeValue};
use olang_types::ocaml_abi::BlockTag;
#[cfg(not(target_pointer_width = "32"))]
use std::sync::{Mutex, OnceLock};

use super::channels_io::{dispatch_channel_out_prim, flush_channel_by_id, unwrap_io_or_sys_error};
use super::scalar_and_format_prims::{
    alloc_str_bits, alloc_young_str_bits, arg_i64, arg_rv, dispatch_bytes_and_string_prim,
    dispatch_float_math_prim, dispatch_format_and_parse_prim, dispatch_marshal_only_prim,
    dispatch_percent_int_and_cmp, dispatch_runtime_events_ctl_prim,
};
use super::{ChannelLifecycle, HostOsType, register_at_exit_apply_hook};

/// Signature of a modularized `(prim, params) -> Option<i64>` runtime subsystem dispatcher.
type OptionalPrimHookFn = fn(&str, &[i64]) -> Option<i64>;

/// Signature of a modularized `(prim, params, caller_sp) -> Option<i64>` runtime subsystem dispatcher.
type OptionalSpPrimHookFn = fn(&str, &[i64], usize) -> Option<i64>;

/// Lock-free registration slot for `Unix` (`caml_unix_*`).
static HOOK_UNIX_PRIM: std::sync::atomic::AtomicPtr<()> =
    std::sync::atomic::AtomicPtr::new(core::ptr::null_mut());

/// Lock-free registration slot for `Dynlink` (`caml_dynlink_*`).
static HOOK_DYNLINK_PRIM: std::sync::atomic::AtomicPtr<()> =
    std::sync::atomic::AtomicPtr::new(core::ptr::null_mut());

/// Lock-free registration slot for `CamlinternalMod` / `CamlinternalOO` (`caml_mod_*`, `caml_oo_*`).
static HOOK_MOD_OO_PRIM: std::sync::atomic::AtomicPtr<()> =
    std::sync::atomic::AtomicPtr::new(core::ptr::null_mut());

/// Lock-free registration slot for `Bigarray` (`caml_ba_*`).
static HOOK_BIGARRAY_PRIM: std::sync::atomic::AtomicPtr<()> =
    std::sync::atomic::AtomicPtr::new(core::ptr::null_mut());

/// Lock-free registration slot for `Marshal` (`caml_output_value*`, `caml_input_value*`).
static HOOK_MARSHAL_PRIM: std::sync::atomic::AtomicPtr<()> =
    std::sync::atomic::AtomicPtr::new(core::ptr::null_mut());

/// Lock-free registration slot for `Runtime_events` (`caml_eventlog_*`).
static HOOK_RUNTIME_EVENTS_PRIM: std::sync::atomic::AtomicPtr<()> =
    std::sync::atomic::AtomicPtr::new(core::ptr::null_mut());

/// Lock-free registration slot for `Thread` (`systhreads` `caml_thread_*`).
static HOOK_SYSTHREAD_PRIM: std::sync::atomic::AtomicPtr<()> =
    std::sync::atomic::AtomicPtr::new(core::ptr::null_mut());

/// Stores a pure `OptionalPrimHookFn` pointer into `slot`.
///
/// # Arguments
/// * `slot` - Target `AtomicPtr<()>` hook slot.
/// * `hook` - Valid static [`OptionalPrimHookFn`] function pointer.
fn store_prim_hook(slot: &std::sync::atomic::AtomicPtr<()>, hook: OptionalPrimHookFn) {
    // SAFETY: Rust `fn(&str, &[i64]) -> Option<i64>` and `*mut ()` share identical pointer width/alignment.
    let ptr: *mut () = unsafe { core::ptr::from_ref(&hook).cast::<*mut ()>().read() };
    slot.store(ptr, std::sync::atomic::Ordering::Release);
}

/// Invokes `slot` if non-null, returning `None` when the subsystem has not been linked/enabled.
///
/// # Arguments
/// * `slot` - Target `AtomicPtr<()>` hook slot.
/// * `prim` - Primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` if `slot` is populated and handles `prim`, else `None`.
fn call_prim_hook(
    slot: &std::sync::atomic::AtomicPtr<()>,
    prim: &str,
    params: &[i64],
) -> Option<i64> {
    let ptr = core::hint::black_box(slot).load(std::sync::atomic::Ordering::Acquire);
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Non-null `ptr` was stored exclusively by `store_prim_hook` from an `OptionalPrimHookFn`.
    let hook: OptionalPrimHookFn = unsafe {
        core::ptr::from_ref(&ptr)
            .cast::<OptionalPrimHookFn>()
            .read()
    };
    hook(prim, params)
}

/// Dispatches `Bigarray` primitives when [`olang_rt_enable_bigarray_subsys`] has been called.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when enabled and matched, else `None`.
pub(in crate::ffi) fn try_dispatch_optional_bigarray_prim(
    prim: &str,
    params: &[i64],
) -> Option<i64> {
    call_prim_hook(&HOOK_BIGARRAY_PRIM, prim, params)
}

/// Dispatches `Marshal` primitives when [`olang_rt_enable_marshal_subsys`] has been called.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when enabled and matched, else `None`.
pub(in crate::ffi) fn try_dispatch_optional_marshal_prim(
    prim: &str,
    params: &[i64],
) -> Option<i64> {
    call_prim_hook(&HOOK_MARSHAL_PRIM, prim, params)
}

/// Dispatches `Runtime_events` control primitives when [`olang_rt_enable_runtime_events_subsys`] has been called.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when enabled and matched, else `None`.
pub(in crate::ffi) fn try_dispatch_optional_runtime_events_prim(
    prim: &str,
    params: &[i64],
) -> Option<i64> {
    call_prim_hook(&HOOK_RUNTIME_EVENTS_PRIM, prim, params)
}

/// Dispatches `Thread` (`systhreads`) primitives when [`olang_rt_enable_unix_subsys`] has been called.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
/// * `caller_sp` - Native stack pointer for GC scanning.
///
/// # Returns
/// `Some(result_bits)` when enabled and matched, else `None`.
pub(in crate::ffi) fn try_dispatch_optional_systhread_prim(
    prim: &str,
    params: &[i64],
    caller_sp: usize,
) -> Option<i64> {
    let ptr =
        core::hint::black_box(&HOOK_SYSTHREAD_PRIM).load(std::sync::atomic::Ordering::Acquire);
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Non-null `ptr` was stored exclusively from `systhreads::dispatch_systhread_prim`.
    let hook: OptionalSpPrimHookFn = unsafe {
        core::ptr::from_ref(&ptr)
            .cast::<OptionalSpPrimHookFn>()
            .read()
    };
    hook(prim, params, caller_sp)
}

/// Enables the optional `Unix` and `Thread` (`systhreads`) FFI dispatchers at program startup.
#[unsafe(no_mangle)]
pub extern "C" fn olang_rt_enable_unix_subsys() {
    store_prim_hook(
        &HOOK_UNIX_PRIM,
        crate::ffi::unix_ops::dispatch_unix_only_prim,
    );
    let sp_fn: OptionalSpPrimHookFn = crate::ffi::systhreads::dispatch_systhread_prim;
    // SAFETY: `OptionalSpPrimHookFn` and `*mut ()` share identical pointer width/alignment.
    let sp_ptr: *mut () = unsafe { core::ptr::from_ref(&sp_fn).cast::<*mut ()>().read() };
    HOOK_SYSTHREAD_PRIM.store(sp_ptr, std::sync::atomic::Ordering::Release);
}

/// Enables the optional `Dynlink` FFI dispatcher at program startup.
#[unsafe(no_mangle)]
pub extern "C" fn olang_rt_enable_dynlink_subsys() {
    store_prim_hook(
        &HOOK_DYNLINK_PRIM,
        crate::ffi::unix_ops::dispatch_dynlink_only_prim,
    );
}

/// Enables the optional `CamlinternalMod` and `CamlinternalOO` FFI dispatchers at program startup.
#[unsafe(no_mangle)]
pub extern "C" fn olang_rt_enable_mod_oo_subsys() {
    store_prim_hook(
        &HOOK_MOD_OO_PRIM,
        crate::ffi::unix_ops::dispatch_mod_oo_only_prim,
    );
}

/// Enables the optional `Bigarray` FFI dispatcher at program startup.
#[unsafe(no_mangle)]
pub extern "C" fn olang_rt_enable_bigarray_subsys() {
    crate::ffi::ensure_bigarray_custom_ops_registered();
    store_prim_hook(
        &HOOK_BIGARRAY_PRIM,
        crate::ffi::bigarray::dispatch_bigarray_stdlib_prim,
    );
}

/// Enables the optional `Marshal` FFI dispatcher at program startup.
#[unsafe(no_mangle)]
pub extern "C" fn olang_rt_enable_marshal_subsys() {
    store_prim_hook(&HOOK_MARSHAL_PRIM, dispatch_marshal_only_prim);
}

/// Enables the optional `Runtime_events` FFI dispatcher at program startup.
#[unsafe(no_mangle)]
pub extern "C" fn olang_rt_enable_runtime_events_subsys() {
    crate::ffi::ensure_runtime_events_mmap_configured();
    store_prim_hook(&HOOK_RUNTIME_EVENTS_PRIM, dispatch_runtime_events_ctl_prim);
}

/// Enables all optional `olang-rt` runtime subsystems (`Unix`, `Dynlink`, `ModOo`, `Bigarray`,
/// `Marshal`, `Runtime_events`) for C embedders (`caml_startup`) and in-process test harnesses.
#[unsafe(no_mangle)]
pub extern "C" fn olang_rt_enable_all_subsystems() {
    register_at_exit_apply_hook();
    olang_rt_enable_unix_subsys();
    olang_rt_enable_dynlink_subsys();
    olang_rt_enable_mod_oo_subsys();
    olang_rt_enable_bigarray_subsys();
    olang_rt_enable_marshal_subsys();
    olang_rt_enable_runtime_events_subsys();
}

/// Resets all optional subsystem dispatch hooks to unregistered (`NULL`) for dead-strip isolation tests.
pub fn olang_rt_reset_optional_subsystems() {
    for slot in [
        &HOOK_UNIX_PRIM,
        &HOOK_DYNLINK_PRIM,
        &HOOK_MOD_OO_PRIM,
        &HOOK_BIGARRAY_PRIM,
        &HOOK_MARSHAL_PRIM,
        &HOOK_RUNTIME_EVENTS_PRIM,
        &HOOK_SYSTHREAD_PRIM,
    ] {
        slot.store(core::ptr::null_mut(), std::sync::atomic::Ordering::Release);
    }
}

/// Dispatches `Sys` argv, OS configuration, and environment primitives.
///
/// # Arguments
/// * `prim` - C primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
pub(super) fn dispatch_sys_env_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_sys_get_argv" | "caml_sys_argv" => {
            let argv_vec = with_global_inner(|inner| inner.argv_strings.clone());
            let exe_s = argv_vec.first().map_or("olang", String::as_str);
            let exe_rv = RuntimeValue::from_raw(alloc_str_bits(exe_s.as_bytes()).cast_unsigned());
            let mut elem_words = Vec::with_capacity(argv_vec.len());
            for item in &argv_vec {
                elem_words.push(alloc_str_bits(item.as_bytes()).cast_unsigned());
            }
            let arr = or_raise_invalid_arg(alloc_block_internal(
                elem_words.len(),
                0,
                AllocTarget::MajorOnly,
            ));
            // SAFETY: `arr` has `elem_words.len()` slots.
            unsafe { write_block_words_unchecked(arr, &elem_words) };
            if prim == "caml_sys_argv" {
                return Some(arr.raw().cast_signed());
            }
            let pair = or_raise_invalid_arg(alloc_block_internal(2, 0, AllocTarget::MajorOnly));
            // SAFETY: `(executable_name, argv_array)` tuple.
            unsafe { write_block_words_unchecked(pair, &[exe_rv.raw(), arr.raw()]) };
            Some(pair.raw().cast_signed())
        }
        "caml_sys_executable_name" => {
            let exe =
                with_global_inner(|inner| inner.argv_strings.first().cloned().unwrap_or_default());
            Some(alloc_str_bits(exe.as_bytes()))
        }
        "caml_sys_get_config" => {
            let host_os = HostOsType::current_host();
            let os_rv = RuntimeValue::from_raw(
                alloc_str_bits(host_os.config_os_type_bytes()).cast_unsigned(),
            );
            let ws_rv = RuntimeValue::from_i64_wrapping(64);
            let be_rv = RuntimeValue::from_bool(cfg!(target_endian = "big"));
            let tup = or_raise_invalid_arg(alloc_block_internal(3, 0, AllocTarget::MajorOnly));
            // SAFETY: 3-tuple `(os_type, word_size, big_endian)`.
            unsafe { write_block_words_unchecked(tup, &[os_rv.raw(), ws_rv.raw(), be_rv.raw()]) };
            Some(tup.raw().cast_signed())
        }
        "caml_sys_const_word_size" => Some(RuntimeValue::from_i64_wrapping(64).raw().cast_signed()),
        "caml_sys_const_int_size" => Some(RuntimeValue::from_i64_wrapping(63).raw().cast_signed()),
        "caml_sys_const_big_endian" => Some(
            RuntimeValue::from_bool(cfg!(target_endian = "big"))
                .raw()
                .cast_signed(),
        ),
        "caml_sys_const_ostype_win32" => Some(
            RuntimeValue::from_bool(HostOsType::current_host().is_win32())
                .raw()
                .cast_signed(),
        ),
        "caml_sys_const_ostype_cygwin" => Some(
            RuntimeValue::from_bool(HostOsType::current_host().is_cygwin())
                .raw()
                .cast_signed(),
        ),
        "caml_sys_const_ostype_unix" => Some(
            RuntimeValue::from_bool(HostOsType::current_host().is_unix())
                .raw()
                .cast_signed(),
        ),
        "caml_sys_getenv" => {
            // SAFETY: `params[0]` is a `String_tag` environment variable name.
            let key_bytes = or_raise_invalid_arg(unsafe { arg_rv(params, 0).string_bytes() });
            let key = String::from_utf8_lossy(key_bytes);
            let Ok(val) = std::env::var(key.as_ref()) else {
                let pkt = alloc_exn_packet_named("Not_found", &[]);
                // SAFETY: Raising `Not_found` across active trap.
                unsafe { raise_raw_bucket_noreturn(pkt.raw()) };
            };
            Some(alloc_str_bits(val.as_bytes()))
        }
        "caml_sys_file_exists" => {
            // SAFETY: `params[0]` is a `String_tag` path.
            let p_bytes = or_raise_invalid_arg(unsafe { arg_rv(params, 0).string_bytes() });
            let exists = std::path::Path::new(String::from_utf8_lossy(p_bytes).as_ref()).exists();
            Some(RuntimeValue::from_bool(exists).raw().cast_signed())
        }
        "caml_sys_getcwd" => {
            let cwd = unwrap_io_or_sys_error(std::env::current_dir());
            Some(alloc_str_bits(cwd.to_string_lossy().as_bytes()))
        }
        _ => dispatch_sys_fs_and_proc_prim(prim, params)
            .or_else(|| dispatch_gc_obj_domain_prim(prim, params)),
    }
}

/// Extracts an UTF-8 path string from `params[idx]` (`String_tag`), raising `Invalid_argument` if invalid.
///
/// # Arguments
/// * `params` - Raw parameter slice.
/// * `idx` - Argument index.
///
/// # Returns
/// Borrowed-converted `String` path.
fn extract_sys_path_arg(params: &[i64], idx: usize) -> String {
    // SAFETY: `params[idx]` is a live `String_tag` block passed to a `Sys` primitive.
    let bytes = or_raise_invalid_arg(unsafe { arg_rv(params, idx).string_bytes() });
    String::from_utf8_lossy(bytes).into_owned()
}

/// Dispatches `Sys` filesystem mutation, directory listing, descriptor close, and `Sys.command` primitives.
///
/// # Arguments
/// * `prim` - C primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
fn dispatch_sys_fs_and_proc_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_sys_chdir" => {
            let dir = extract_sys_path_arg(params, 0);
            if let Err(err) = std::env::set_current_dir(&dir) {
                raise_named_with_rust_str("Sys_error", &format!("{dir}: {err}"));
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_sys_mkdir" => {
            let dir = extract_sys_path_arg(params, 0);
            let perm = u32::try_from(arg_i64(params, 1).max(0)).unwrap_or(0o777);
            #[cfg(unix)]
            let builder = {
                use std::os::unix::fs::DirBuilderExt as _;
                let mut b = std::fs::DirBuilder::new();
                b.mode(perm);
                b
            };
            #[cfg(not(unix))]
            let builder = {
                let _ = perm;
                std::fs::DirBuilder::new()
            };
            if let Err(err) = builder.create(&dir) {
                raise_named_with_rust_str("Sys_error", &format!("{dir}: {err}"));
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_sys_rmdir" => {
            let dir = extract_sys_path_arg(params, 0);
            if let Err(err) = std::fs::remove_dir(&dir) {
                raise_named_with_rust_str("Sys_error", &format!("{dir}: {err}"));
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_sys_read_directory" => {
            let dir = extract_sys_path_arg(params, 0);
            let rd = unwrap_io_or_sys_error(std::fs::read_dir(&dir));
            let mut names = Vec::new();
            for entry_res in rd {
                let entry = unwrap_io_or_sys_error(entry_res);
                names.push(entry.file_name().to_string_lossy().into_owned());
            }
            if names.is_empty() {
                return Some(
                    RuntimeValue::atom(BlockTag::Structured(0))
                        .raw()
                        .cast_signed(),
                );
            }
            let mut elem_words = Vec::with_capacity(names.len());
            for name in &names {
                elem_words.push(alloc_str_bits(name.as_bytes()).cast_unsigned());
            }
            let arr = or_raise_invalid_arg(alloc_block_internal(
                elem_words.len(),
                0,
                AllocTarget::MajorOnly,
            ));
            // SAFETY: `arr` has `elem_words.len()` slots.
            unsafe { write_block_words_unchecked(arr, &elem_words) };
            Some(arr.raw().cast_signed())
        }
        "caml_sys_remove" => {
            let path = extract_sys_path_arg(params, 0);
            if let Err(err) = std::fs::remove_file(&path) {
                raise_named_with_rust_str("Sys_error", &format!("{path}: {err}"));
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_sys_rename" => {
            let src = extract_sys_path_arg(params, 0);
            let dst = extract_sys_path_arg(params, 1);
            if let Err(err) = std::fs::rename(&src, &dst) {
                raise_named_with_rust_str("Sys_error", &format!("{src} -> {dst}: {err}"));
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_sys_system_command" => {
            Some(exec_sys_system_command(&extract_sys_path_arg(params, 0)))
        }
        "caml_sys_close" => Some(exec_sys_close(arg_i64(params, 0))),
        _ => None,
    }
}

/// Runs a shell command (`Sys.command`) while releasing the OCaml runtime system so concurrent domains
/// can run Major GC unimpeded while the child process executes.
///
/// # Arguments
/// * `cmd` - Shell command string.
///
/// # Returns
/// Tagged process exit code (`Val_int(status)`).
fn exec_sys_system_command(cmd: &str) -> i64 {
    #[cfg(windows)]
    let mut child = std::process::Command::new("cmd");
    #[cfg(windows)]
    let configured = child.args(["/C", cmd]);
    #[cfg(not(windows))]
    let mut child = std::process::Command::new("/bin/sh");
    #[cfg(not(windows))]
    let configured = child.args(["-c", cmd]);
    // SAFETY: Releasing STW mutator participation around blocking child process wait.
    unsafe { crate::ffi::caml_release_runtime_system() };
    let status_res = configured.status();
    unsafe { crate::ffi::caml_acquire_runtime_system() };
    let status = unwrap_io_or_sys_error(status_res);
    let code = i64::from(status.code().unwrap_or(128));
    RuntimeValue::from_i64_wrapping(code).raw().cast_signed()
}

/// Closes a synthetic `caml_sys_open` descriptor or raw POSIX file descriptor (`caml_sys_close`).
///
/// # Arguments
/// * `fd` - Descriptor integer.
///
/// # Returns
/// `Val_unit` bits.
fn exec_sys_close(fd: i64) -> i64 {
    if fd < 0 {
        raise_named_with_rust_str("Sys_error", "Bad file descriptor");
    }
    let _ = flush_channel_by_id(fd);
    let closed_in_table = with_channel_mut(fd, |ch| {
        let was_open = ch.state == ChannelLifecycle::Open;
        ch.file = None;
        ch.state = ChannelLifecycle::Closed;
        was_open
    });
    if let Some(was_open) = closed_in_table {
        if !was_open {
            raise_named_with_rust_str("Sys_error", "Bad file descriptor: already closed");
        }
        return RuntimeValue::UNIT.raw().cast_signed();
    }
    #[cfg(unix)]
    if let Ok(fd_i32) = i32::try_from(fd)
        && fd_i32 >= 3
    {
        // SAFETY: Closing caller-supplied raw POSIX file descriptor `>= 3`.
        if unsafe { libc::close(fd_i32) } != 0 {
            raise_named_with_rust_str("Sys_error", "Bad file descriptor");
        }
        return RuntimeValue::UNIT.raw().cast_signed();
    }
    raise_named_with_rust_str("Sys_error", "Bad file descriptor")
}

/// Dispatches `Obj`, `Lazy`, `Gc`, `Domain`, and `Printexc` runtime queries.
///
/// # Arguments
/// * `prim` - C primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
fn dispatch_gc_obj_domain_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_lazy_make_forward" => {
            let blk = or_raise_invalid_arg(alloc_block_internal(
                1,
                FORWARD_TAG_BYTE,
                AllocTarget::YoungPreferred,
            ));
            // SAFETY: 1-word `Forward_tag` block.
            unsafe { write_block_words_unchecked(blk, &[arg_rv(params, 0).raw()]) };
            Some(blk.raw().cast_signed())
        }
        _ => None,
    }
}

/// Unified table-driven dispatcher for `%...` intrinsics and `stdlib/*.ml` `caml_*` runtime primitives.
///
/// # Arguments
/// * `prim_str_bits` - Raw `String_tag` `RuntimeValue` naming the target `%...` or `caml_*` primitive.
/// * `num_args` - Number of `i64` parameters at `arg_ptr`.
/// * `arg_ptr` - Pointer to `num_args` `i64` parameter words (may be `NULL` when `num_args == 0`).
///
/// # Returns
/// Raw `i64` OCaml `RuntimeValue` result word.
///
/// # Safety
/// Caller must pass a live `String_tag` block in `prim_str_bits` and `num_args` readable words at `arg_ptr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_stdlib_prim(
    prim_str_bits: i64,
    num_args: i64,
    arg_ptr: *const i64,
) -> i64 {
    let mut out_res: i64 = 1;
    let out_addr = (&raw mut out_res).expose_provenance();
    let fiber_tag = crate::ffi::fiber_engine::run_on_domain_c_stack(|| {
        let name_rv = RuntimeValue::from_raw(prim_str_bits.cast_unsigned());
        // SAFETY: `name_rv` is validated on `c_stack`.
        let bytes = or_raise_invalid_arg(unsafe { name_rv.string_bytes() });
        let tag = crate::ffi::fiber_engine::classify_fiber_stack_prim_tag(bytes);
        if tag != 0 {
            return tag;
        }
        // SAFETY: Executing non-fiber primitive on `c_stack` with `fiber_tail_elig` cleared across callbacks.
        unsafe {
            let cur_ds = crate::ffi::ensure_thread_domain_ptr();
            let prev_elig = core::mem::replace(&mut (*cur_ds).fiber_tail_elig, 0);
            let res = olang_rt_stdlib_prim_inner(bytes, num_args, arg_ptr, out_addr);
            (*crate::ffi::ensure_thread_domain_ptr()).fiber_tail_elig = prev_elig;
            core::ptr::with_exposed_provenance_mut::<i64>(out_addr).write(res);
        }
        0
    });
    if fiber_tag == 0 {
        return out_res;
    }
    // SAFETY: `fiber_tag` is `1..=5` and `arg_ptr` has `num_args` readable words.
    unsafe {
        crate::ffi::fiber_engine::dispatch_fiber_stack_prim_by_tag(fiber_tag, num_args, arg_ptr)
    }
}

/// Non-inlined body of [`olang_rt_stdlib_prim`] so Rust locals and callee-saved register spills
/// reside strictly below `caller_sp` during conservative stack GC scans.
///
/// # Arguments
/// * `prim_bytes` - Validated raw UTF-8 primitive name bytes.
/// * `num_args` - Number of `i64` words at `arg_ptr`.
/// * `arg_ptr` - Argument array pointer.
/// * `caller_sp` - Stack pointer captured at the OCaml-to-Rust entry boundary.
///
/// # Returns
/// Resulting OCaml `RuntimeValue` bits.
///
/// # Safety
/// Caller must pass valid `prim_bytes` and `num_args` readable `i64` words at `arg_ptr`.
#[inline(never)]
unsafe fn olang_rt_stdlib_prim_inner(
    prim_bytes: &[u8],
    num_args: i64,
    arg_ptr: *const i64,
    caller_sp: usize,
) -> i64 {
    let _mutator = crate::ffi::ScopedMutatorEntry::enter(caller_sp);
    let prim = String::from_utf8_lossy(prim_bytes).into_owned();
    let params: &[i64] = match usize::try_from(num_args) {
        Ok(cnt) if cnt > 0 && !arg_ptr.is_null() => {
            // SAFETY: `arg_ptr` points to `cnt` valid `i64` words.
            unsafe { core::slice::from_raw_parts(arg_ptr, cnt) }
        }
        _ => &[],
    };

    if prim.starts_with('%')
        && let Some(res) = dispatch_percent_int_and_cmp(&prim, params)
    {
        return res;
    }
    if let Some(res) = dispatch_bytes_and_string_prim(&prim, params)
        .or_else(|| dispatch_float_math_prim(&prim, params))
        .or_else(|| dispatch_channel_out_prim(&prim, params))
        .or_else(|| dispatch_gc_obj_domain_prim(&prim, params))
        .or_else(|| {
            crate::ffi::concurrency_and_gc::dispatch_concurrency_gc_sys_prim(
                &prim, params, caller_sp,
            )
        })
        .or_else(|| call_prim_hook(&HOOK_MOD_OO_PRIM, &prim, params))
        .or_else(|| call_prim_hook(&HOOK_DYNLINK_PRIM, &prim, params))
        .or_else(|| call_prim_hook(&HOOK_UNIX_PRIM, &prim, params))
    {
        return res;
    }
    raise_named_with_rust_str(
        "Failure",
        &format!("unsupported runtime primitive '{prim}'"),
    )
}

/// Dispatches a named `caml_*` runtime primitive directly from a static ASCII name and `params` slice.
///
/// # Arguments
/// * `prim_name` - Static ASCII primitive identifier (e.g., `"caml_gc_minor"`).
/// * `params` - Ordered `CamlValue` arguments.
///
/// # Returns
/// Resulting `CamlValue`.
pub(in crate::ffi) fn invoke_stdlib_prim_by_name(prim_name: &str, params: &[i64]) -> i64 {
    olang_rt_enable_all_subsystems();
    crate::ffi::fiber_engine::run_on_domain_c_stack(|| {
        let sp_anchor: u64 = 0;
        let caller_sp = (&raw const sp_anchor).addr();
        let len_i64 = i64::try_from(params.len()).unwrap_or(0);
        // SAFETY: `prim_name.as_bytes()` and `params` are valid borrowed slices for this call.
        unsafe {
            olang_rt_stdlib_prim_inner(prim_name.as_bytes(), len_i64, params.as_ptr(), caller_sp)
        }
    })
}

/// Direct `caml_ml_string_length` entrypoint avoiding [`olang_rt_stdlib_prim`] link dependencies.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState` (unused; ABI-uniform with `oml.direct_call`).
/// * `s_bits` - Tagged `String_tag` block word.
///
/// # Returns
/// Tagged 63-bit byte length.
///
/// # Safety
/// Caller must pass a live `String_tag` block in `s_bits`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_io_string_len(ds: *mut CamlDomainState, s_bits: i64) -> i64 {
    let _ = ds;
    // SAFETY: `s_bits` is a live `String_tag` block.
    let len = or_raise_invalid_arg(unsafe {
        RuntimeValue::from_raw(s_bits.cast_unsigned()).string_len()
    });
    RuntimeValue::from_i64_wrapping(i64::try_from(len).unwrap_or(0))
        .raw()
        .cast_signed()
}

/// Direct `caml_format_int` entrypoint avoiding [`olang_rt_stdlib_prim`] link dependencies.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `fmt_bits` - Format `String_tag` block (`"%d"`, `"%x"`, `"%X"`, `"%o"`, `"%u"`).
/// * `n_bits` - Tagged 63-bit integer to format.
///
/// # Returns
/// Newly allocated `String_tag` block word.
///
/// # Safety
/// Caller must pass a live `String_tag` block in `fmt_bits`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_io_format_int(
    ds: *mut CamlDomainState,
    fmt_bits: i64,
    n_bits: i64,
) -> i64 {
    let _ = ds;
    dispatch_format_and_parse_prim("caml_format_int", &[fmt_bits, n_bits]).unwrap_or(1)
}

/// Direct `caml_ml_open_descriptor_out` entrypoint avoiding [`olang_rt_stdlib_prim`] link dependencies.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `fd_bits` - Tagged file descriptor integer (`1` = `stdout`, `2` = `stderr`).
///
/// # Returns
/// Tagged channel handle integer.
///
/// # Safety
/// Safe for any tagged 63-bit descriptor integer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_io_open_desc_out(ds: *mut CamlDomainState, fd_bits: i64) -> i64 {
    let _ = ds;
    dispatch_channel_out_prim("caml_ml_open_descriptor_out", &[fd_bits]).unwrap_or(1)
}

/// Direct `caml_ml_output` / `caml_ml_output_bytes` entrypoint avoiding [`olang_rt_stdlib_prim`] link dependencies.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `ch_bits` - Tagged output channel handle.
/// * `buf_bits` - Source `String_tag` block word.
/// * `pos_bits` - Tagged start byte offset.
/// * `len_bits` - Tagged byte count.
///
/// # Returns
/// `Val_unit` (`1`).
///
/// # Safety
/// Caller must pass a live `String_tag` block in `buf_bits`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_io_output(
    ds: *mut CamlDomainState,
    ch_bits: i64,
    buf_bits: i64,
    pos_bits: i64,
    len_bits: i64,
) -> i64 {
    let _ = ds;
    dispatch_channel_out_prim("caml_ml_output", &[ch_bits, buf_bits, pos_bits, len_bits])
        .unwrap_or(1)
}

/// Direct `caml_ml_output_char` entrypoint avoiding [`olang_rt_stdlib_prim`] link dependencies.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `ch_bits` - Tagged output channel handle.
/// * `byte_bits` - Tagged character code (`0..=255`).
///
/// # Returns
/// `Val_unit` (`1`).
///
/// # Safety
/// Safe for any tagged channel handle and byte integer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_io_output_char(
    ds: *mut CamlDomainState,
    ch_bits: i64,
    byte_bits: i64,
) -> i64 {
    let _ = ds;
    dispatch_channel_out_prim("caml_ml_output_char", &[ch_bits, byte_bits]).unwrap_or(1)
}

/// Domain-safe global flag controlling whether `Hashtbl.create` randomizes seeds by default.
static HASHTBL_RANDOMIZED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Domain-safe SplitMix-style counter producing distinct non-zero `Hashtbl` seeds.
static HASHTBL_SEED_COUNTER: std::sync::atomic::AtomicI64 =
    std::sync::atomic::AtomicI64::new(0x517c_c1b7);

/// Executes `Hashtbl` randomization control operations (`0` = randomize, `1` = query, `2` = fresh seed).
///
/// # Arguments
/// * `cmd` - Untagged command code (`0`, `1`, or `2`).
///
/// # Returns
/// Raw tagged `RuntimeValue` result (`i64`).
fn exec_hashtbl_ctl(cmd: i64) -> i64 {
    use std::sync::atomic::Ordering;
    match cmd {
        0 => {
            HASHTBL_RANDOMIZED.store(true, Ordering::SeqCst);
            RuntimeValue::UNIT.raw().cast_signed()
        }
        1 => RuntimeValue::from_bool(HASHTBL_RANDOMIZED.load(Ordering::SeqCst))
            .raw()
            .cast_signed(),
        _ => {
            let raw = HASHTBL_SEED_COUNTER.fetch_add(0x27d4_eb2f, Ordering::SeqCst);
            let mixed = (raw ^ (raw >> 15)).wrapping_mul(0x1656_67b1);
            let res = (mixed ^ (mixed >> 13)) & 0x3fff_ffff;
            let non_zero = res | 1;
            RuntimeValue::from_i64_wrapping(non_zero)
                .raw()
                .cast_signed()
        }
    }
}

/// Direct `caml_ml_flush` entrypoint avoiding [`olang_rt_stdlib_prim`] link dependencies.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `ch_bits` - Tagged output channel handle.
///
/// # Returns
/// `Val_unit` (`1`).
///
/// # Safety
/// Safe for any tagged output channel handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_io_flush(ds: *mut CamlDomainState, ch_bits: i64) -> i64 {
    let _ = ds;
    dispatch_channel_out_prim("caml_ml_flush", &[ch_bits]).unwrap_or(1)
}

/// Direct `caml_make_vect` entrypoint avoiding [`olang_rt_stdlib_prim`] link dependencies.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `len_bits` - Tagged length integer.
/// * `init_bits` - Initial element `RuntimeValue`.
///
/// # Returns
/// Allocated OCaml array `RuntimeValue` (`i64`).
///
/// # Safety
/// Caller must pass valid OCaml `RuntimeValue` bit patterns for `len_bits` and `init_bits`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_make_vect(
    ds: *mut CamlDomainState,
    len_bits: i64,
    init_bits: i64,
) -> i64 {
    let _ = ds;
    let anchor: u64 = 0;
    crate::ffi::concurrency_and_gc::make_vect_from_raw(
        len_bits,
        init_bits,
        (&raw const anchor).addr(),
    )
}

/// Direct `Hashtbl` randomization/seed control entrypoint avoiding module-state closure captures.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `cmd_bits` - Tagged integer command (`0` = `randomize`, `1` = `is_randomized`, `2` = `fresh_seed`).
///
/// # Returns
/// Tagged integer/boolean/unit result (`i64`).
///
/// # Safety
/// Safe for any tagged 63-bit integer `cmd_bits`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_hashtbl_ctl(ds: *mut CamlDomainState, cmd_bits: i64) -> i64 {
    let _ = ds;
    exec_hashtbl_ctl(cmd_bits >> 1)
}

/// Host-side bidirectional aperture table mapping 64-bit native heap addresses to 32-bit Wasm handles.
#[cfg(not(target_pointer_width = "32"))]
#[derive(Debug, Default)]
struct Wasm32PtrAperture {
    /// Next non-zero handle counter (`>= 0x0010_0000`).
    next_handle: u32,
    /// Forward map from synthetic 32-bit handle to native heap address.
    handle_to_addr: std::collections::BTreeMap<u32, usize>,
    /// Reverse map from native heap address to synthetic 32-bit handle.
    addr_to_handle: std::collections::BTreeMap<usize, u32>,
}

/// Returns the process-wide 64-bit-host [`Wasm32PtrAperture`] table.
///
/// # Returns
/// Static mutex-guarded [`Wasm32PtrAperture`].
#[cfg(not(target_pointer_width = "32"))]
fn wasm32_ptr_aperture() -> &'static Mutex<Wasm32PtrAperture> {
    static APERTURE: OnceLock<Mutex<Wasm32PtrAperture>> = OnceLock::new();
    APERTURE.get_or_init(|| {
        Mutex::new(Wasm32PtrAperture {
            next_handle: 0x0010_0000,
            handle_to_addr: std::collections::BTreeMap::new(),
            addr_to_handle: std::collections::BTreeMap::new(),
        })
    })
}

/// Encodes a byte pointer into a 32-bit Wasm linear-memory offset (`u32`) or host aperture handle.
///
/// # Arguments
/// * `ptr` - Raw byte pointer (`NULL` maps to `0`).
///
/// # Returns
/// 32-bit linear-memory offset on 32-bit Wasm targets, or synthetic non-zero `u32` handle on 64-bit hosts.
#[must_use]
pub fn encode_wasm32_ptr_for_host(ptr: *const u8) -> u32 {
    if ptr.is_null() {
        return 0;
    }
    let addr = ptr.expose_provenance();
    #[cfg(target_pointer_width = "32")]
    {
        u32::try_from(addr).unwrap_or(0)
    }
    #[cfg(not(target_pointer_width = "32"))]
    {
        let mut guard = wasm32_ptr_aperture()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(&existing) = guard.addr_to_handle.get(&addr) {
            return existing;
        }
        let handle = guard.next_handle;
        guard.next_handle = guard.next_handle.saturating_add(1);
        guard.handle_to_addr.insert(handle, addr);
        guard.addr_to_handle.insert(addr, handle);
        handle
    }
}

/// Decodes a 32-bit Wasm linear-memory offset (`u32`) or host aperture handle back into `*mut u8`.
///
/// # Arguments
/// * `ptr` - 32-bit linear-memory offset or host aperture handle (`0` returns `NULL`).
///
/// # Returns
/// Decoded `*mut u8`, or `NULL` when `ptr == 0` or unregistered on 64-bit hosts.
#[must_use]
pub fn decode_wasm32_ptr_for_host(ptr: u32) -> *mut u8 {
    if ptr == 0 {
        return core::ptr::null_mut();
    }
    #[cfg(target_pointer_width = "32")]
    {
        usize::try_from(ptr).map_or(
            core::ptr::null_mut(),
            core::ptr::with_exposed_provenance_mut,
        )
    }
    #[cfg(not(target_pointer_width = "32"))]
    {
        let guard = wasm32_ptr_aperture()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.handle_to_addr.get(&ptr).copied().map_or(
            core::ptr::null_mut(),
            core::ptr::with_exposed_provenance_mut,
        )
    }
}

/// Removes and decodes a 32-bit Wasm linear-memory pointer (`u32`) for [`olang_wasm_free`].
///
/// # Arguments
/// * `ptr` - Non-zero 32-bit linear-memory offset or host aperture handle.
///
/// # Returns
/// Decoded `*mut u8`, or `NULL` if unregistered on 64-bit hosts.
fn take_wasm32_ptr_for_free(ptr: u32) -> *mut u8 {
    #[cfg(target_pointer_width = "32")]
    {
        usize::try_from(ptr).map_or(
            core::ptr::null_mut(),
            core::ptr::with_exposed_provenance_mut,
        )
    }
    #[cfg(not(target_pointer_width = "32"))]
    {
        let mut guard = wasm32_ptr_aperture()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(addr) = guard.handle_to_addr.remove(&ptr) else {
            return core::ptr::null_mut();
        };
        guard.addr_to_handle.remove(&addr);
        drop(guard);
        core::ptr::with_exposed_provenance_mut(addr)
    }
}

/// Allocates a zeroed 16-byte-aligned linear-memory buffer of `byte_len` bytes for JS/Host callers.
///
/// # Arguments
/// * `byte_len` - Number of bytes to allocate (`0` returns `0`).
///
/// # Returns
/// 32-bit Wasm linear-memory byte offset (`0` when `byte_len == 0` or out of memory).
#[unsafe(no_mangle)]
pub extern "C" fn olang_wasm_alloc(byte_len: u32) -> u32 {
    if byte_len == 0 {
        return 0;
    }
    let len = usize::try_from(byte_len).unwrap_or(0);
    crate::ffi::bigarray::alloc_bigarray_buffer(len).map_or(0, |(p, _)| {
        encode_wasm32_ptr_for_host(p.cast::<u8>().cast_const())
    })
}

/// Releases a linear-memory buffer previously allocated by [`olang_wasm_alloc`].
///
/// # Arguments
/// * `ptr` - Linear-memory byte offset returned by [`olang_wasm_alloc`] (`0` is ignored).
/// * `byte_len` - Exact `byte_len` passed to [`olang_wasm_alloc`] (`0` is ignored).
///
/// # Safety
/// Caller must pass `(ptr, byte_len)` obtained from [`olang_wasm_alloc`] and not free it twice.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_wasm_free(ptr: u32, byte_len: u32) {
    if ptr == 0 || byte_len == 0 {
        return;
    }
    let raw = take_wasm32_ptr_for_free(ptr);
    if !raw.is_null() {
        let len = usize::try_from(byte_len).unwrap_or(0);
        // SAFETY: Caller guarantees `(raw, len)` matches a live `olang_wasm_alloc` buffer.
        unsafe { crate::ffi::bigarray::free_bigarray_buffer(raw.cast::<core::ffi::c_void>(), len) };
    }
}

/// Allocates a managed OCaml `String_tag` block copied from `[ptr .. ptr + byte_len)` in Wasm linear memory.
///
/// # Arguments
/// * `ptr` - 32-bit linear-memory source byte offset (ignored when `byte_len == 0`).
/// * `byte_len` - Number of UTF-8 / raw bytes to copy into the new OCaml string.
///
/// # Returns
/// 64-bit OCaml `value` (`i64`) pointing to the newly allocated `String_tag` block.
///
/// # Safety
/// When `byte_len > 0` and `ptr` resolves to a non-null address, `[ptr .. ptr + byte_len)` must be readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_wasm_alloc_ocaml_string(ptr: u32, byte_len: u32) -> i64 {
    if byte_len == 0 {
        return alloc_young_str_bits(&[]);
    }
    let src = decode_wasm32_ptr_for_host(ptr);
    if src.is_null() {
        return alloc_young_str_bits(&[]);
    }
    let len = usize::try_from(byte_len).unwrap_or(0);
    // SAFETY: Caller guarantees `[src .. src + len)` is readable in Wasm linear memory.
    let bytes = unsafe { core::slice::from_raw_parts(src.cast_const(), len) };
    alloc_young_str_bits(bytes)
}

/// Returns the 32-bit Wasm linear-memory byte offset of an OCaml `String_tag` / `Bytes` payload.
///
/// # Arguments
/// * `val` - 64-bit OCaml `value` (`i64`) referencing a live `String_tag` block.
///
/// # Returns
/// 32-bit linear-memory byte pointer to byte `0` of `val`, or `0` if `val` is not a `String_tag` block.
///
/// # Safety
/// If `val` is a block pointer (`val & 1 == 0`), it must reference a live OCaml heap block.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_wasm_ocaml_string_ptr(val: i64) -> u32 {
    let rv = RuntimeValue::from_raw(val.cast_unsigned());
    // SAFETY: `string_bytes()` checks immediate tag, alignment, non-nullness, and `BlockTag::String`.
    unsafe { rv.string_bytes() }.map_or(0, |bytes| encode_wasm32_ptr_for_host(bytes.as_ptr()))
}

/// Returns the exact logical byte length (`caml_string_length`) of an OCaml `String_tag` / `Bytes` value.
///
/// # Arguments
/// * `val` - 64-bit OCaml `value` (`i64`) referencing a live `String_tag` block.
///
/// # Returns
/// Exact byte length of `val` as `u32`, or `0` if `val` is not a `String_tag` block.
///
/// # Safety
/// If `val` is a block pointer (`val & 1 == 0`), it must reference a live OCaml heap block.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_wasm_ocaml_string_len(val: i64) -> u32 {
    let rv = RuntimeValue::from_raw(val.cast_unsigned());
    // SAFETY: `string_bytes()` checks immediate tag, alignment, non-nullness, and `BlockTag::String`.
    unsafe { rv.string_bytes() }.map_or(0, |bytes| u32::try_from(bytes.len()).unwrap_or(u32::MAX))
}
