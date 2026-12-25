// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Host `dlopen`/`LoadLibraryW`/freestanding dynamic library adapters, `Dynlink.Error` encoding, and FFI dispatch.

use crate::ffi::unix_ops::{alloc_str_rv, alloc_tuple_or_adt, build_ocaml_list, urv, ustr_vec};
use crate::ffi::{
    alloc_exn_packet_named, caml_named_value, or_raise_invalid_arg, raise_named_with_rust_str,
    raise_raw_bucket_noreturn,
};
use crate::value::RuntimeValue;
use olang_error::{DynlinkErrorKind, OlangError, OlangResult};
#[cfg(unix)]
use olang_ports::dynlib::LoadedSectionRange;
use olang_ports::dynlib::PluginLoadedSections;
use olang_ports::dynlib::{
    DynamicLibraryPort, DynlibHandle, DynlibSymbolVisibility, HostDynamicLibraryAdapter,
    HostDynlibOps,
};
use olang_types::ocaml_abi::BlockTag;
use std::collections::BTreeSet;
#[cfg(any(unix, windows))]
use std::ffi::{CString, c_void};
use std::path::{Path, PathBuf};
#[cfg(any(unix, windows))]
use std::ptr;
use std::sync::OnceLock;

#[cfg(not(unix))]
use super::loader_and_registry::EMPTY_LOADED_SECTIONS;
use super::{
    DynlinkAllowedUnitsPolicy, DynlinkRegistry, DynlinkSafetyPolicy, InitializedPlugin,
    RawPluginPath, compute_interface_sha256_tag, global_dynlink_registry,
};
#[cfg(unix)]
use super::{PLUGIN_DESCRIPTOR_SYMBOL, PLUGIN_INIT_SYMBOL_LEGACY, PLUGIN_INIT_SYMBOL_V2};

impl InitializedPlugin<'_> {
    /// Returns the active [`DynlibHandle`] of the initialized plugin.
    ///
    /// # Returns
    /// Active [`DynlibHandle`].
    #[must_use]
    pub const fn handle(&self) -> DynlibHandle {
        self.handle
    }

    /// Returns the ordered list of compilation unit names exported by this plugin (`&[]` for legacy).
    ///
    /// # Returns
    /// Slice of exported OCaml unit names.
    #[must_use]
    pub fn loaded_units(&self) -> &[String] {
        &self.loaded_units
    }

    /// Allocates an OCaml `string list` of [`Self::loaded_units`] (`Val_int(0)` when empty).
    ///
    /// # Returns
    /// Raw signed `i64` `RuntimeValue` word representing `string list`.
    #[must_use]
    pub fn to_ocaml_unit_list_bits(&self) -> i64 {
        encode_string_list_bits(&self.loaded_units)
    }
}

/// Formats a caught OCaml exception bucket `exn_rv` into a diagnostic string.
///
/// # Arguments
/// * `exn_rv` - Caught OCaml exception [`RuntimeValue`].
///
/// # Returns
/// Human-readable exception summary (e.g. `"Failure(\"boom\")"`).
#[must_use]
pub fn format_caught_exn_summary(exn_rv: RuntimeValue) -> String {
    // SAFETY: `read_header` returns `Err` for immediates without dereferencing.
    let Ok(hdr) = (unsafe { exn_rv.read_header() }) else {
        return String::from("<immediate-exn>");
    };
    let ctor_rv = if hdr.tag == BlockTag::Object {
        exn_rv
    } else {
        // SAFETY: Applied exception packet stores constructor in field `0`.
        unsafe { exn_rv.read_field(0) }.unwrap_or(RuntimeValue::UNIT)
    };
    // SAFETY: Reading constructor name `String_tag` from field `0` of extensible constructor block.
    let ctor_name = unsafe { ctor_rv.read_field(0) }
        .ok()
        .and_then(|s| unsafe { s.string_bytes() }.ok())
        .map_or_else(
            || String::from("Exn"),
            |b| String::from_utf8_lossy(b).into_owned(),
        );
    if hdr.tag != BlockTag::Object && hdr.wosize_words >= 2 {
        // SAFETY: `hdr.wosize_words >= 2` guarantees field `1` is in bounds.
        let arg_rv = unsafe { exn_rv.read_field(1) }.unwrap_or(RuntimeValue::UNIT);
        if let Ok(arg_bytes) = unsafe { arg_rv.string_bytes() } {
            return format!("{ctor_name}({:?})", String::from_utf8_lossy(arg_bytes));
        }
    }
    ctor_name
}

/// Allocates an OCaml `string list` from `items` (`Val_int(0)` for `&[]`).
///
/// # Arguments
/// * `items` - Slice of UTF-8 strings.
///
/// # Returns
/// Raw signed `i64` `RuntimeValue` bits.
#[must_use]
pub fn encode_string_list_bits(items: &[String]) -> i64 {
    let words: Vec<u64> = items
        .iter()
        .map(|s| alloc_str_rv(s.as_bytes()).raw())
        .collect();
    build_ocaml_list(&words).raw().cast_signed()
}

/// Decodes an OCaml `string list` [`RuntimeValue`] into `Vec<String>`.
///
/// # Arguments
/// * `list_rv` - Head [`RuntimeValue`] of the OCaml `string list`.
///
/// # Returns
/// Ordered `Vec<String>`.
#[must_use]
pub fn decode_string_list_rv(mut list_rv: RuntimeValue) -> Vec<String> {
    let mut out = Vec::new();
    while list_rv.is_block() {
        // SAFETY: Cons cell `[hd_str, tl]`.
        let hd = or_raise_invalid_arg(unsafe { list_rv.read_field(0) });
        // SAFETY: `hd` is an OCaml `String_tag` block.
        let bytes = or_raise_invalid_arg(unsafe { hd.string_bytes() });
        out.push(String::from_utf8_lossy(bytes).into_owned());
        // SAFETY: Cons cell `[hd_str, tl]`.
        list_rv = or_raise_invalid_arg(unsafe { list_rv.read_field(1) });
    }
    out
}

/// Encodes [`DynlinkErrorKind`] into its exact OCaml 5.5 `Dynlink.error` variant [`RuntimeValue`].
///
/// Matches `stdlib/dynlink.ml` declaration order:
/// - Immediate `0`: `Unsafe_file`
/// - Block tag `0`: `Not_a_bytecode_file of string`
/// - Block tag `1`: `Inconsistent_import of string`
/// - Block tag `2`: `Unavailable_unit of string`
/// - Block tag `3`: `Linking_error of string * linking_error` (`Undefined_global of string` = tag `0`)
/// - Block tag `4`: `Corrupted_interface of string`
/// - Block tag `5`: `Cannot_open_dynamic_library of exn` (`Sys_error of string`)
/// - Block tag `6`: `Library's_module_initializers_failed of exn` (`Failure of string`)
/// - Block tag `7`: `Inconsistent_implementation of string`
/// - Block tag `8`: `Module_already_loaded of string`
/// - Block tag `9`: `Private_library_cannot_implement_interface of string`
///
/// # Arguments
/// * `kind` - Borrowed [`DynlinkErrorKind`].
///
/// # Returns
/// Heap or immediate [`RuntimeValue`] encoding `Dynlink.error`.
#[must_use]
pub fn encode_dynlink_error_ocaml_rv(kind: &DynlinkErrorKind) -> RuntimeValue {
    match kind {
        DynlinkErrorKind::UnsafeFile => RuntimeValue::from_i64_wrapping(0),
        DynlinkErrorKind::NotABytecodeFile(s) => {
            alloc_tuple_or_adt(0, &[alloc_str_rv(s.as_bytes()).raw()])
        }
        DynlinkErrorKind::InconsistentImport(u) => {
            alloc_tuple_or_adt(1, &[alloc_str_rv(u.as_bytes()).raw()])
        }
        DynlinkErrorKind::UnavailableUnit(u) => {
            alloc_tuple_or_adt(2, &[alloc_str_rv(u.as_bytes()).raw()])
        }
        DynlinkErrorKind::LinkingError { file, detail } => {
            let undef = alloc_tuple_or_adt(0, &[alloc_str_rv(detail.as_bytes()).raw()]);
            alloc_tuple_or_adt(3, &[alloc_str_rv(file.as_bytes()).raw(), undef.raw()])
        }
        DynlinkErrorKind::CorruptedInterface(s) => {
            alloc_tuple_or_adt(4, &[alloc_str_rv(s.as_bytes()).raw()])
        }
        DynlinkErrorKind::CannotOpenDynamicLibrary(msg) => {
            let exn = alloc_exn_packet_named("Sys_error", &[alloc_str_rv(msg.as_bytes()).raw()]);
            alloc_tuple_or_adt(5, &[exn.raw()])
        }
        DynlinkErrorKind::LibraryModuleInitializersFailed(msg) => {
            let exn = alloc_exn_packet_named("Failure", &[alloc_str_rv(msg.as_bytes()).raw()]);
            alloc_tuple_or_adt(6, &[exn.raw()])
        }
        DynlinkErrorKind::InconsistentImplementation(u) => {
            alloc_tuple_or_adt(7, &[alloc_str_rv(u.as_bytes()).raw()])
        }
        DynlinkErrorKind::ModuleAlreadyLoaded(u) => {
            alloc_tuple_or_adt(8, &[alloc_str_rv(u.as_bytes()).raw()])
        }
        DynlinkErrorKind::PrivateLibraryCannotImplementInterface(u) => {
            alloc_tuple_or_adt(9, &[alloc_str_rv(u.as_bytes()).raw()])
        }
    }
}

/// Formats [`DynlinkErrorKind`] into a structured variant tag string for `Failure` FFI fallback.
///
/// # Arguments
/// * `kind` - Borrowed [`DynlinkErrorKind`].
///
/// # Returns
/// Structured string preserving exact variant and unit name (or raw loader message for `CannotOpenDynamicLibrary`).
#[must_use]
pub fn format_dynlink_error_tag(kind: &DynlinkErrorKind) -> String {
    match kind {
        DynlinkErrorKind::CannotOpenDynamicLibrary(msg) => msg.clone(),
        DynlinkErrorKind::NotABytecodeFile(s) => format!("Dynlink_error:NotABytecodeFile({s})"),
        DynlinkErrorKind::InconsistentImport(u) => format!("Dynlink_error:InconsistentImport({u})"),
        DynlinkErrorKind::UnavailableUnit(u) => format!("Dynlink_error:UnavailableUnit({u})"),
        DynlinkErrorKind::UnsafeFile => String::from("Dynlink_error:UnsafeFile"),
        DynlinkErrorKind::LinkingError { file, detail } => {
            format!("Dynlink_error:LinkingError({file},{detail})")
        }
        DynlinkErrorKind::CorruptedInterface(s) => format!("Dynlink_error:CorruptedInterface({s})"),
        DynlinkErrorKind::LibraryModuleInitializersFailed(m) => {
            format!("Dynlink_error:LibraryModuleInitializersFailed({m})")
        }
        DynlinkErrorKind::InconsistentImplementation(u) => {
            format!("Dynlink_error:InconsistentImplementation({u})")
        }
        DynlinkErrorKind::ModuleAlreadyLoaded(u) => {
            format!("Dynlink_error:ModuleAlreadyLoaded({u})")
        }
        DynlinkErrorKind::PrivateLibraryCannotImplementInterface(u) => {
            format!("Dynlink_error:PrivateLibraryCannotImplementInterface({u})")
        }
    }
}

/// Raises [`DynlinkErrorKind`] across the OCaml FFI boundary via registered `"Dynlink_error"` or structured `Failure`.
///
/// # Arguments
/// * `kind` - [`DynlinkErrorKind`] to raise.
pub fn raise_dynlink_error(kind: &DynlinkErrorKind) -> ! {
    // SAFETY: Probing `caml_named_value` with static NUL-terminated `"Dynlink_error"`.
    let named_ptr = unsafe { caml_named_value(c"Dynlink_error".as_ptr()) };
    if !named_ptr.is_null() {
        let payload = encode_dynlink_error_ocaml_rv(kind);
        let pkt = alloc_exn_packet_named("Dynlink_error", &[payload.raw()]);
        // SAFETY: Raising structured `Dynlink.Error(err)` bucket across active OCaml exception frame.
        unsafe { raise_raw_bucket_noreturn(pkt.raw()) }
    }
    let msg = format_dynlink_error_tag(kind);
    raise_named_with_rust_str("Failure", &msg)
}

// ============================================================================
// Cross-platform OS `HostDynlibOps` (`dlopen` on Unix, `LoadLibraryW` on Windows)
// ============================================================================

/// Opens a native shared library on the host OS (`dlopen` on Unix).
///
/// Opens a native shared object on Unix via `libc::dlopen`.
///
/// # Arguments
/// * `path` - Filesystem path to the shared library.
/// * `visibility` - [`DynlibSymbolVisibility`].
///
/// # Returns
/// Non-zero [`olang_types::RawDynlibHandle`] on success.
///
/// # Errors
/// Returns [`OlangError::DynamicLibraryOp`] if `path` contains a NUL byte or `dlopen` returns `NULL`.
#[cfg(unix)]
fn host_raw_open(
    path: &Path,
    visibility: DynlibSymbolVisibility,
) -> OlangResult<olang_types::RawDynlibHandle> {
    let path_str = path.to_string_lossy();
    let c_path = CString::new(path_str.as_bytes()).map_err(|_| {
        OlangError::dynamic_library_op(path, "open", "Dynlink: plugin path contains NUL byte")
    })?;
    let scope = match visibility {
        DynlibSymbolVisibility::LocalPrivate => libc::RTLD_LOCAL,
        DynlibSymbolVisibility::GlobalPublic => libc::RTLD_GLOBAL,
    };
    // SAFETY: `c_path` is a valid NUL-terminated path passed to POSIX `dlopen`.
    let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | scope) };
    if handle.is_null() {
        // SAFETY: `dlerror()` returns `NULL` or a thread-local NUL-terminated diagnostic string.
        let err_ptr = unsafe { libc::dlerror() };
        // SAFETY: `crate::ffi::c_str_bytes` handles `NULL` safely.
        let msg = String::from_utf8_lossy(unsafe { crate::ffi::c_str_bytes(err_ptr) }).into_owned();
        return Err(OlangError::dynamic_library_op(path, "open", msg));
    }
    Ok(olang_types::RawDynlibHandle::new(
        u64::try_from(handle.expose_provenance()).unwrap_or(0),
    ))
}

/// Resolves `symbol` inside POSIX `dlopen` handle `raw_handle` via `libc::dlsym`.
///
/// # Arguments
/// * `raw_handle` - Non-zero handle returned by [`host_raw_open`].
/// * `symbol` - Unmangled symbol name.
///
/// # Returns
/// Non-zero symbol virtual address.
///
/// # Errors
/// Returns [`OlangError::DynamicLibraryOp`] if `symbol` contains NUL or is undefined in `raw_handle`.
#[cfg(unix)]
fn host_raw_symbol(raw_handle: olang_types::RawDynlibHandle, symbol: &str) -> OlangResult<u64> {
    let c_sym = CString::new(symbol.as_bytes()).map_err(|_| {
        OlangError::dynamic_library_op("<handle>", "symbol", "symbol name contains NUL byte")
    })?;
    let h_ptr =
        ptr::with_exposed_provenance_mut::<c_void>(usize::try_from(raw_handle.raw()).unwrap_or(0));
    // SAFETY: `h_ptr` is an active `dlopen` handle managed by `HostDynamicLibraryAdapter`.
    let sym = unsafe { libc::dlsym(h_ptr, c_sym.as_ptr()) };
    if sym.is_null() {
        return Err(OlangError::dynamic_library_op(
            "<handle>",
            "symbol",
            format!("undefined symbol '{symbol}'"),
        ));
    }
    Ok(u64::try_from(sym.expose_provenance()).unwrap_or(0))
}

/// Resolves the mapped `.text` [`LoadedSectionRange`] enclosing a non-zero plugin symbol address `probe_u`.
///
/// # Arguments
/// * `probe_u` - Non-zero runtime symbol address (`0` or unmapped addresses return an empty range).
///
/// # Returns
/// [`LoadedSectionRange`] covering the enclosing Mach-O / ELF `.text` segment when resolvable.
#[cfg(unix)]
#[must_use]
pub fn resolve_symbol_text_range(probe_u: usize) -> LoadedSectionRange {
    if probe_u != 0 {
        let (_, range_opt) = crate::frametable::query_host_image_slide_for_addr(probe_u);
        let (lo, hi) = range_opt.unwrap_or((0, 0));
        return LoadedSectionRange {
            virtual_addr: lo,
            byte_len: usize::try_from(hi.saturating_sub(lo)).unwrap_or(0),
        };
    }
    LoadedSectionRange {
        virtual_addr: 0,
        byte_len: 0,
    }
}

/// Queries loaded section bounds for POSIX `dlopen` handle `raw_handle`.
///
/// # Arguments
/// * `raw_handle` - Non-zero handle returned by [`host_raw_open`].
///
/// # Returns
/// [`PluginLoadedSections`] derived from the plugin's text segment when discoverable.
///
/// # Errors
/// Returns [`OlangError::DynamicLibraryOp`] if `raw_handle` is null.
#[cfg(unix)]
fn host_raw_sections(
    raw_handle: olang_types::RawDynlibHandle,
) -> OlangResult<PluginLoadedSections> {
    if raw_handle.is_null() {
        return Err(OlangError::dynamic_library_op(
            "<null>",
            "sections",
            "Dynlink: null dynamic library handle",
        ));
    }
    let probe_sym = host_raw_symbol(raw_handle, PLUGIN_DESCRIPTOR_SYMBOL)
        .or_else(|_| host_raw_symbol(raw_handle, PLUGIN_INIT_SYMBOL_V2))
        .or_else(|_| host_raw_symbol(raw_handle, PLUGIN_INIT_SYMBOL_LEGACY))
        .unwrap_or(0);
    let probe_u = usize::try_from(probe_sym).unwrap_or(0);
    Ok(PluginLoadedSections {
        text: resolve_symbol_text_range(probe_u),
        stackmaps: None,
        eh_frame: None,
    })
}

/// Translates a POSIX `dlclose` status word (`0` = success) into [`OlangResult`].
///
/// # Arguments
/// * `rc` - Raw `libc::dlclose` status code.
///
/// # Errors
/// Returns [`OlangError::DynamicLibraryOp`] when `rc != 0`.
pub fn check_dlclose_status(rc: i32) -> OlangResult<()> {
    if rc != 0 {
        Err(OlangError::dynamic_library_op(
            "<handle>",
            "close",
            format!("dlclose failed with status {rc}"),
        ))
    } else {
        Ok(())
    }
}

/// Closes POSIX `dlopen` handle `raw_handle` via `libc::dlclose`.
///
/// # Arguments
/// * `raw_handle` - Non-zero handle returned by [`host_raw_open`].
///
/// # Errors
/// Returns [`OlangError::DynamicLibraryOp`] when `dlclose` reports a non-zero status.
#[cfg(unix)]
fn host_raw_close(raw_handle: olang_types::RawDynlibHandle) -> OlangResult<()> {
    let h_ptr =
        ptr::with_exposed_provenance_mut::<c_void>(usize::try_from(raw_handle.raw()).unwrap_or(0));
    // SAFETY: `h_ptr` is an active `dlopen` handle removed from `HostDynamicLibraryAdapter::open_paths`.
    let rc = unsafe { libc::dlclose(h_ptr) };
    check_dlclose_status(rc)
}

/// Opens a native DLL on Windows via `LoadLibraryW`.
///
/// # Arguments
/// * `path` - Filesystem path to the `.dll` / `.cmxs` library.
/// * `_visibility` - [`DynlibSymbolVisibility`].
///
/// # Returns
/// Non-zero [`olang_types::RawDynlibHandle`] `HMODULE` handle.
///
/// # Errors
/// Returns [`OlangError::DynamicLibraryOp`] if `path` contains NUL or `LoadLibraryW` fails.
#[cfg(windows)]
fn host_raw_open(
    path: &Path,
    _visibility: DynlibSymbolVisibility,
) -> OlangResult<olang_types::RawDynlibHandle> {
    use std::os::windows::ffi::OsStrExt as _;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        /// Win32 `LoadLibraryW` loader entrypoint.
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        /// Win32 `GetLastError` diagnostic code accessor.
        fn GetLastError() -> u32;
    }
    if path.as_os_str().to_string_lossy().contains('\0') {
        return Err(OlangError::dynamic_library_op(
            path,
            "open",
            "Dynlink: plugin path contains NUL byte",
        ));
    }
    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    wide.push(0);
    // SAFETY: `wide` is NUL-terminated UTF-16 passed to Win32 `LoadLibraryW`.
    let h = unsafe { LoadLibraryW(wide.as_ptr()) };
    if h.is_null() {
        // SAFETY: `GetLastError` reads thread-local Win32 error code.
        let code = unsafe { GetLastError() };
        return Err(OlangError::dynamic_library_op(
            path,
            "open",
            format!("LoadLibraryW failed (Win32 error {code})"),
        ));
    }
    Ok(olang_types::RawDynlibHandle::new(
        u64::try_from(h.expose_provenance()).unwrap_or(0),
    ))
}

/// Resolves `symbol` inside a Windows `HMODULE` via `GetProcAddress`.
///
/// # Arguments
/// * `raw_handle` - Active `HMODULE` word.
/// * `symbol` - Unmangled exported symbol name.
///
/// # Returns
/// Non-zero virtual address of `symbol`.
///
/// # Errors
/// Returns [`OlangError::DynamicLibraryOp`] if `symbol` contains NUL or is absent.
#[cfg(windows)]
fn host_raw_symbol(raw_handle: olang_types::RawDynlibHandle, symbol: &str) -> OlangResult<u64> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        /// Win32 `GetProcAddress` symbol resolver.
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const i8) -> *mut c_void;
    }
    let c_sym = CString::new(symbol.as_bytes()).map_err(|_| {
        OlangError::dynamic_library_op("<handle>", "symbol", "symbol name contains NUL byte")
    })?;
    let h_ptr =
        ptr::with_exposed_provenance_mut::<c_void>(usize::try_from(raw_handle.raw()).unwrap_or(0));
    // SAFETY: `h_ptr` is an active `HMODULE` and `c_sym` is NUL-terminated ASCII.
    let proc_ptr = unsafe { GetProcAddress(h_ptr, c_sym.as_ptr().cast::<i8>()) };
    if proc_ptr.is_null() {
        return Err(OlangError::dynamic_library_op(
            "<handle>",
            "symbol",
            format!("undefined symbol '{symbol}'"),
        ));
    }
    Ok(u64::try_from(proc_ptr.expose_provenance()).unwrap_or(0))
}

/// Queries loaded sections for a Windows `HMODULE`.
///
/// # Arguments
/// * `raw_handle` - Active `HMODULE` word.
///
/// # Returns
/// [`PluginLoadedSections`](olang_ports::dynlib::PluginLoadedSections).
///
/// # Errors
/// Returns [`OlangError::DynamicLibraryOp`] if `raw_handle` is null.
#[cfg(windows)]
fn host_raw_sections(
    raw_handle: olang_types::RawDynlibHandle,
) -> OlangResult<PluginLoadedSections> {
    if raw_handle.is_null() {
        Err(OlangError::dynamic_library_op(
            "<null>",
            "sections",
            "Dynlink: null plugin handle",
        ))
    } else {
        Ok(EMPTY_LOADED_SECTIONS)
    }
}

/// Closes a Windows `HMODULE` via `FreeLibrary`.
///
/// # Arguments
/// * `raw_handle` - Active `HMODULE` word.
///
/// # Errors
/// Returns [`OlangError::DynamicLibraryOp`] if `FreeLibrary` returns `0`.
#[cfg(windows)]
fn host_raw_close(raw_handle: olang_types::RawDynlibHandle) -> OlangResult<()> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        /// Win32 `FreeLibrary` unloader.
        fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
    }
    let h_ptr =
        ptr::with_exposed_provenance_mut::<c_void>(usize::try_from(raw_handle.raw()).unwrap_or(0));
    // SAFETY: `h_ptr` is an active `HMODULE` removed from `HostDynamicLibraryAdapter::open_paths`.
    let ok = unsafe { FreeLibrary(h_ptr) };
    if ok == 0 {
        return Err(OlangError::dynamic_library_op(
            "<handle>",
            "close",
            "FreeLibrary failed",
        ));
    }
    Ok(())
}

/// Fallback stub [`HostDynlibOps::raw_open`] on non-Unix, non-Windows targets (e.g. WebAssembly).
///
/// # Arguments
/// * `path` - Requested library path.
/// * `_visibility` - [`DynlibSymbolVisibility`].
///
/// # Returns
/// Never succeeds on targets without an OS dynamic linker.
///
/// # Errors
/// Always returns [`OlangError::DynamicLibraryOp`].
#[cfg(not(any(unix, windows)))]
fn host_raw_open(
    path: &Path,
    _visibility: DynlibSymbolVisibility,
) -> OlangResult<olang_types::RawDynlibHandle> {
    Err(OlangError::dynamic_library_op(
        path,
        "open",
        "Dynlink: native dlopen unsupported on this target",
    ))
}

/// Fallback stub [`HostDynlibOps::raw_symbol`] on non-Unix, non-Windows targets.
///
/// # Arguments
/// * `_raw_handle` - Unused handle word.
/// * `symbol` - Requested symbol name.
///
/// # Returns
/// Never succeeds on targets without an OS dynamic linker.
///
/// # Errors
/// Always returns [`OlangError::DynamicLibraryOp`].
#[cfg(not(any(unix, windows)))]
fn host_raw_symbol(_raw_handle: olang_types::RawDynlibHandle, symbol: &str) -> OlangResult<u64> {
    Err(OlangError::dynamic_library_op(
        "<handle>",
        "symbol",
        format!("undefined symbol '{symbol}'"),
    ))
}

/// Fallback stub [`HostDynlibOps::raw_sections`] on non-Unix, non-Windows targets.
///
/// # Arguments
/// * `raw_handle` - Handle word (`0` rejected).
///
/// # Returns
/// Empty [`PluginLoadedSections`](olang_ports::dynlib::PluginLoadedSections).
///
/// # Errors
/// Returns [`OlangError::DynamicLibraryOp`] when `raw_handle` is null.
#[cfg(not(any(unix, windows)))]
fn host_raw_sections(
    raw_handle: olang_types::RawDynlibHandle,
) -> OlangResult<PluginLoadedSections> {
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    if raw_handle.is_null() {
        Err(OlangError::dynamic_library_op(
            "<null>",
            "sections",
            "Dynlink: null plugin handle",
        ))
    } else {
        Ok(EMPTY_LOADED_SECTIONS)
    }
}

/// Fallback stub [`HostDynlibOps::raw_close`] on non-Unix, non-Windows targets.
///
/// # Arguments
/// * `raw_handle` - Handle word (`0` rejected).
///
/// # Errors
/// Returns [`OlangError::DynamicLibraryOp`] when `raw_handle` is null.
#[cfg(not(any(unix, windows)))]
fn host_raw_close(raw_handle: olang_types::RawDynlibHandle) -> OlangResult<()> {
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    if raw_handle.is_null() {
        Err(OlangError::dynamic_library_op(
            "<null>",
            "close",
            "Dynlink: null plugin handle",
        ))
    } else {
        Ok(())
    }
}

/// Returns the platform [`HostDynlibOps`] dispatch table (`dlopen` on Unix, `LoadLibraryW` on Windows).
///
/// # Returns
/// [`HostDynlibOps`] wired to the host OS dynamic loader.
#[must_use]
pub fn host_dynamic_library_ops() -> HostDynlibOps {
    HostDynlibOps {
        raw_open: host_raw_open,
        raw_symbol: host_raw_symbol,
        raw_sections: host_raw_sections,
        raw_close: host_raw_close,
    }
}

/// Returns the process-wide [`HostDynamicLibraryAdapter`].
///
/// # Returns
/// Static [`HostDynamicLibraryAdapter`] backed by [`host_dynamic_library_ops`].
#[must_use]
pub fn global_host_dynlib_adapter() -> &'static HostDynamicLibraryAdapter {
    static ADAPTER: OnceLock<HostDynamicLibraryAdapter> = OnceLock::new();
    ADAPTER.get_or_init(|| HostDynamicLibraryAdapter::with_ops(host_dynamic_library_ops()))
}

/// Executes the full 4-stage typestate `Dynlink` pipeline over `port` and `registry`.
///
/// # Arguments
/// * `port` - [`DynamicLibraryPort`] (`global_host_dynlib_adapter()` or `InMemoryDynlinkDouble`).
/// * `registry` - [`DynlinkRegistry`] manifest.
/// * `path` - Target plugin path.
/// * `visibility` - [`DynlibSymbolVisibility`].
///
/// # Returns
/// Stage 4 [`InitializedPlugin`] on verification and initialization success.
///
/// # Errors
/// Returns [`OlangError::DynlinkError`] if any stage fails.
pub fn load_verified_plugin<'a>(
    port: &'a dyn DynamicLibraryPort,
    registry: &DynlinkRegistry,
    path: &Path,
    visibility: DynlibSymbolVisibility,
) -> OlangResult<InitializedPlugin<'a>> {
    RawPluginPath::new(port, path, visibility)
        .open_and_verify_with_registry(registry)?
        .register_sections()
        .run_initializers_with_registry(registry)
}

/// Extracts [`DynlinkErrorKind`] from `err` (mapping unexpected errors into `CannotOpenDynamicLibrary`).
///
/// # Arguments
/// * `err` - Borrowed [`OlangError`].
///
/// # Returns
/// Extracted [`DynlinkErrorKind`].
#[must_use]
pub fn extract_dynlink_error_kind(err: &OlangError) -> DynlinkErrorKind {
    if let OlangError::DynlinkError { kind, .. } = err {
        kind.clone()
    } else {
        DynlinkErrorKind::CannotOpenDynamicLibrary(err.to_string())
    }
}

/// Dispatches `caml_dynlink_*` runtime primitives against `port` and `registry`.
///
/// # Arguments
/// * `prim` - Runtime primitive symbol name.
/// * `params` - Raw signed `i64` OCaml argument slice.
/// * `port` - [`DynamicLibraryPort`].
/// * `registry` - [`DynlinkRegistry`].
///
/// # Returns
/// `Some(result_bits)` when `prim` is a `Dynlink` primitive, or `None`.
pub fn dispatch_dynlink_prim_with_port(
    prim: &str,
    params: &[i64],
    port: &dyn DynamicLibraryPort,
    registry: &DynlinkRegistry,
) -> Option<i64> {
    match prim {
        "caml_dynlink_is_native" => Some(
            RuntimeValue::from_bool(!cfg!(target_family = "wasm"))
                .raw()
                .cast_signed(),
        ),
        "caml_dynlink_load_shared" => {
            let raw_bytes = ustr_vec(params, 0);
            if raw_bytes.contains(&0) {
                raise_dynlink_error(&DynlinkErrorKind::CannotOpenDynamicLibrary(String::from(
                    "Dynlink: plugin path contains NUL byte",
                )));
            }
            let path = PathBuf::from(String::from_utf8_lossy(&raw_bytes).into_owned());
            let vis = if urv(params, 1) == RuntimeValue::FALSE {
                DynlibSymbolVisibility::GlobalPublic
            } else {
                DynlibSymbolVisibility::LocalPrivate
            };
            let loaded = load_verified_plugin(port, registry, &path, vis)
                .unwrap_or_else(|err| raise_dynlink_error(&extract_dynlink_error_kind(&err)));
            Some(loaded.to_ocaml_unit_list_bits())
        }
        "caml_dynlink_get_main_units" => Some(encode_string_list_bits(&registry.main_units())),
        "caml_dynlink_public_dynamically_loaded_units" => {
            Some(encode_string_list_bits(&registry.public_loaded_units()))
        }
        _ => dispatch_dynlink_policy_prim(prim, params, registry),
    }
}

/// Dispatches `caml_dynlink_*` policy and unit-manifest mutation primitives against `registry`.
///
/// # Arguments
/// * `prim` - Runtime primitive symbol name.
/// * `params` - Raw signed `i64` OCaml argument slice.
/// * `registry` - Target [`DynlinkRegistry`].
///
/// # Returns
/// `Some(result_bits)` when matched, or `None`.
fn dispatch_dynlink_policy_prim(
    prim: &str,
    params: &[i64],
    registry: &DynlinkRegistry,
) -> Option<i64> {
    match prim {
        "caml_dynlink_allow_unsafe_modules" => {
            let allow = urv(params, 0) != RuntimeValue::FALSE;
            let mut pol = registry.policy();
            pol.safety_policy = DynlinkSafetyPolicy::from_bool_allow(allow);
            registry.set_policy(pol);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_dynlink_default_available_units" => {
            let mut pol = registry.policy();
            pol.allowed_units = DynlinkAllowedUnitsPolicy::DefaultAvailable;
            registry.set_policy(pol);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_dynlink_set_allowed_units" => {
            let units: BTreeSet<String> =
                decode_string_list_rv(urv(params, 0)).into_iter().collect();
            let mut pol = registry.policy();
            pol.allowed_units = DynlinkAllowedUnitsPolicy::AllowOnly(units);
            registry.set_policy(pol);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_dynlink_prohibit_units" => {
            let units: BTreeSet<String> =
                decode_string_list_rv(urv(params, 0)).into_iter().collect();
            let mut pol = registry.policy();
            pol.allowed_units = DynlinkAllowedUnitsPolicy::Prohibit(units);
            registry.set_policy(pol);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_dynlink_register_main_unit" => {
            let unit_name = String::from_utf8_lossy(&ustr_vec(params, 0)).into_owned();
            let digest_raw = ustr_vec(params, 1);
            let sha = digest_raw.get(..32).map_or_else(
                || compute_interface_sha256_tag(&unit_name, &digest_raw),
                |exact32| {
                    let mut buf = [0_u8; 32];
                    buf.copy_from_slice(exact32);
                    buf
                },
            );
            registry.register_main_unit(&unit_name, sha);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => None,
    }
}

/// Dispatches `caml_dynlink_*` runtime primitives on the running host using [`global_host_dynlib_adapter`]
/// and [`global_dynlink_registry`].
///
/// # Arguments
/// * `prim` - Runtime primitive symbol name.
/// * `params` - Raw signed `i64` OCaml argument slice.
///
/// # Returns
/// `Some(result_bits)` when `prim` is handled, or `None`.
#[must_use]
pub fn dispatch_dynlink_prim(prim: &str, params: &[i64]) -> Option<i64> {
    dispatch_dynlink_prim_with_port(
        prim,
        params,
        global_host_dynlib_adapter(),
        global_dynlink_registry(),
    )
}
