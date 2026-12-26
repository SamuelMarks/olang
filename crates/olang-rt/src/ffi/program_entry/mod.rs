// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Program entry (`@olang_rt_run_main`), `HostOsType`, `Sys.argv` bootstrap, and PE/ELF/Mach-O stackmap registration.

use super::runtime_ops::olang_rt_apply1;
use super::{
    c_str_bytes, catch_caml_exception, ensure_thread_domain_ptr, from_c_val, with_global_inner,
};
use crate::arch::ArchCatchOutcome;
use crate::domain::{AbiPtr64, CamlDomainState, CamlRootsBlock};
use crate::frametable::{ShadowStackRootMode, StackMapArch, StackMapSectionParser};
use crate::gc_minor::FrametableDescriptor;
use crate::value::RuntimeValue;
use olang_types::ocaml_abi::BlockTag;
use std::ffi::c_char;
use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::OnceLock;

/// Buffered `in_channel` / `out_channel` descriptors (`RuntimeChannel`) and channel-backed `Marshal` I/O.
mod channels_io;
pub(in crate::ffi) use channels_io::{ChannelLifecycle, RuntimeChannel};
pub use channels_io::{ChannelTranslationMode, set_channel_translation_mode};
pub(in crate::ffi) use channels_io::{
    marshal_input_value_from_channel, marshal_output_value_to_channel,
};
/// Scalar `%int` / `%cmp`, boxed integer, string/bytes, numeric formatting, and channel attribute primitives.
mod scalar_and_format_prims;
/// Optional subsystem hooks, `Sys.*` environment/command primitives, `@olang_rt_stdlib_prim`, and `Wasm32PtrAperture`.
mod sys_and_wasm_aperture;
pub(in crate::ffi) use sys_and_wasm_aperture::invoke_stdlib_prim_by_name;
pub use sys_and_wasm_aperture::{
    decode_wasm32_ptr_for_host, encode_wasm32_ptr_for_host, olang_rt_enable_all_subsystems,
    olang_rt_enable_bigarray_subsys, olang_rt_enable_dynlink_subsys,
    olang_rt_enable_marshal_subsys, olang_rt_enable_mod_oo_subsys,
    olang_rt_enable_runtime_events_subsys, olang_rt_enable_unix_subsys, olang_rt_hashtbl_ctl,
    olang_rt_io_flush, olang_rt_io_format_int, olang_rt_io_open_desc_out, olang_rt_io_output,
    olang_rt_io_output_char, olang_rt_io_string_len, olang_rt_make_vect,
    olang_rt_reset_optional_subsystems, olang_rt_stdlib_prim, olang_wasm_alloc,
    olang_wasm_alloc_ocaml_string, olang_wasm_free, olang_wasm_ocaml_string_len,
    olang_wasm_ocaml_string_ptr,
};
pub(in crate::ffi) use sys_and_wasm_aperture::{
    try_dispatch_optional_bigarray_prim, try_dispatch_optional_marshal_prim,
    try_dispatch_optional_runtime_events_prim, try_dispatch_optional_systhread_prim,
};

use channels_io::{flush_channel_by_id, open_output_channel_ids};

/// Host operating-system family reported by OCaml `Sys.os_type`, `Sys.unix`, `Sys.win32`, and `Sys.cygwin`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HostOsType {
    /// POSIX / Unix-like host (`"Unix"`).
    Unix,
    /// Native Windows / MSVC host (`"Win32"`).
    Win32,
    /// Cygwin POSIX compatibility environment (`"Cygwin"`).
    Cygwin,
}

impl HostOsType {
    /// Returns the [`HostOsType`] of the compiled runtime binary.
    ///
    /// # Returns
    /// [`Self::Win32`] on `#[cfg(windows)]` targets, or [`Self::Unix`] on POSIX and WebAssembly/WASI targets.
    #[must_use]
    pub const fn current_host() -> Self {
        #[cfg(windows)]
        {
            Self::Win32
        }
        #[cfg(not(windows))]
        {
            Self::Unix
        }
    }

    /// Returns the canonical `Sys.os_type` byte string (`"Unix"`, `"Win32"`, or `"Cygwin"`).
    ///
    /// # Returns
    /// Static UTF-8 byte slice for `caml_sys_get_config`.
    #[must_use]
    pub const fn config_os_type_bytes(self) -> &'static [u8] {
        match self {
            Self::Unix => b"Unix",
            Self::Win32 => b"Win32",
            Self::Cygwin => b"Cygwin",
        }
    }

    /// Tests whether `self` represents [`Self::Unix`].
    ///
    /// # Returns
    /// `true` for [`Self::Unix`].
    #[must_use]
    pub const fn is_unix(self) -> bool {
        matches!(self, Self::Unix)
    }

    /// Tests whether `self` represents [`Self::Win32`].
    ///
    /// # Returns
    /// `true` for [`Self::Win32`].
    #[must_use]
    pub const fn is_win32(self) -> bool {
        matches!(self, Self::Win32)
    }

    /// Tests whether `self` represents [`Self::Cygwin`].
    ///
    /// # Returns
    /// `true` for [`Self::Cygwin`].
    #[must_use]
    pub const fn is_cygwin(self) -> bool {
        matches!(self, Self::Cygwin)
    }

    /// Returns the default text-mode [`ChannelTranslationMode`] for channels opened on `self`.
    ///
    /// # Returns
    /// [`ChannelTranslationMode::TextCrLf`] on [`Self::Win32`], or [`ChannelTranslationMode::Binary`] on `Unix`/`Cygwin`.
    #[must_use]
    pub const fn default_channel_translation(self) -> ChannelTranslationMode {
        match self {
            Self::Win32 => ChannelTranslationMode::TextCrLf,
            Self::Unix | Self::Cygwin => ChannelTranslationMode::Binary,
        }
    }
}

/// Raw `argc` recorded by [`olang_rt_init_argv`] without touching `GlobalFfiRuntime`.
static RAW_STARTUP_ARGC: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// Raw `argv` pointer recorded by [`olang_rt_init_argv`] without touching `GlobalFfiRuntime`.
static RAW_STARTUP_ARGV: std::sync::atomic::AtomicPtr<*const c_char> =
    std::sync::atomic::AtomicPtr::new(core::ptr::null_mut());

/// Synchronization callback signature installed in [`HOOK_SYNC_ARGV`].
type SyncArgvHookFn = fn();

/// Lock-free hook installed once `GlobalFfiRuntime` is live so subsequent [`olang_rt_init_argv`] calls sync immediately.
static HOOK_SYNC_ARGV: std::sync::atomic::AtomicPtr<()> =
    std::sync::atomic::AtomicPtr::new(core::ptr::null_mut());

/// Decodes `(RAW_STARTUP_ARGC, RAW_STARTUP_ARGV)` into an owned `Sys.argv` vector (defaulting to `["olang"]`).
///
/// # Returns
/// Decoded command-line argument vector.
pub(super) fn read_bootstrap_argv_strings() -> Vec<String> {
    let arg_count = RAW_STARTUP_ARGC.load(std::sync::atomic::Ordering::Acquire);
    let arg_ptrs = RAW_STARTUP_ARGV
        .load(std::sync::atomic::Ordering::Acquire)
        .cast_const();
    let mut parsed = Vec::new();
    if let Ok(cnt) = usize::try_from(arg_count)
        && cnt > 0
        && !arg_ptrs.is_null()
    {
        for idx in 0..cnt {
            // SAFETY: `idx < cnt` within the caller-supplied `arg_ptrs` array passed to `olang_rt_init_argv`.
            let c_ptr = unsafe { *arg_ptrs.add(idx) };
            // SAFETY: `c_ptr` is `NULL` or a NUL-terminated C string.
            let text = String::from_utf8_lossy(unsafe { c_str_bytes(c_ptr) }).into_owned();
            parsed.push(text);
        }
    }
    if parsed.is_empty() {
        parsed.push(String::from("olang"));
    }
    parsed
}

/// Synchronizes `(RAW_STARTUP_ARGC, RAW_STARTUP_ARGV)` into an already-initialized `GlobalFfiRuntime`.
fn sync_bootstrap_argv_into_runtime() {
    let parsed = read_bootstrap_argv_strings();
    with_global_inner(|inner| {
        inner.argv_strings = parsed;
    });
}

/// Installs [`HOOK_SYNC_ARGV`] once `GlobalFfiRuntime` has initialized.
pub(super) fn install_argv_sync_hook() {
    let hook_fn: SyncArgvHookFn = sync_bootstrap_argv_into_runtime;
    // SAFETY: `SyncArgvHookFn` and `*mut ()` share identical pointer width and alignment.
    let hook_ptr: *mut () = unsafe { core::ptr::from_ref(&hook_fn).cast::<*mut ()>().read() };
    HOOK_SYNC_ARGV.store(hook_ptr, std::sync::atomic::Ordering::Release);
}

/// Records `(arg_count, arg_ptrs)` for `Sys.argv` without initializing `GlobalFfiRuntime` on minimal binaries.
///
/// # Arguments
/// * `arg_count` - C `argc` parameter count.
/// * `arg_ptrs` - Pointer to `arg_count` NUL-terminated C argument strings.
///
/// # Safety
/// Caller must ensure `arg_ptrs` is either `NULL` (when `arg_count <= 0`) or points to `arg_count` valid C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_init_argv(arg_count: i32, arg_ptrs: *const *const c_char) {
    RAW_STARTUP_ARGV.store(arg_ptrs.cast_mut(), std::sync::atomic::Ordering::Release);
    RAW_STARTUP_ARGC.store(arg_count, std::sync::atomic::Ordering::Release);
    let hook_ptr =
        core::hint::black_box(&HOOK_SYNC_ARGV).load(std::sync::atomic::Ordering::Acquire);
    if !hook_ptr.is_null() {
        // SAFETY: Non-null `hook_ptr` was stored exclusively from `sync_bootstrap_argv_into_runtime`.
        let hook: SyncArgvHookFn = unsafe {
            core::ptr::from_ref(&hook_ptr)
                .cast::<SyncArgvHookFn>()
                .read()
        };
        hook();
    }
}

/// Replaces `Sys.argv` in the global runtime with `args` (defaulting to `["olang"]` when empty).
///
/// # Arguments
/// * `args` - Collected command-line argument strings.
pub fn populate_argv_from_vec(mut args: Vec<String>) {
    if args.is_empty() {
        args.push(String::from("olang"));
    }
    with_global_inner(|inner| {
        inner.argv_strings = args;
    });
}

/// Populates `Sys.argv` from WASI / host environment arguments when `_start` runs without `crt1-command.o`.
#[unsafe(no_mangle)]
pub extern "C" fn olang_rt_wasi_populate_argv() {
    let collected: Vec<String> = std::env::args_os()
        .map(|os| os.to_string_lossy().into_owned())
        .collect();
    populate_argv_from_vec(collected);
}

/// Enables [`ShadowStackRootMode::ExactShadowStackActive`] on the process-wide [`crate::gc_minor::FrametableRegistry`].
#[unsafe(no_mangle)]
pub extern "C" fn olang_rt_enable_exact_shadow_stack_gc() {
    super::with_frametables_write(|ft| ft.enable_exact_shadow_stack_mode());
}

/// Updates the process-wide [`ShadowStackRootMode`] on [`crate::gc_minor::FrametableRegistry`].
///
/// # Arguments
/// * `mode` - Desired [`ShadowStackRootMode`].
pub fn olang_rt_set_shadow_stack_root_mode(mode: ShadowStackRootMode) {
    super::with_frametables_write(|ft| ft.set_shadow_stack_root_mode(mode));
}

/// Registers a dense `@olang_frametable_<unit>` word array (`[count, loc, slots, bitmap_words..., ...]`).
///
/// Each site encodes `max(1, (slots + 63) / 64)` little-endian 64-bit bitmap words so functions
/// with `>= 65` live stack root slots preserve all root slots without truncation.
///
/// # Arguments
/// * `unit_id` - Unique compilation unit ordinal mixed into synthetic safepoint keys.
/// * `table_ptr` - Pointer to the unit's static `i64` frametable array.
///
/// # Safety
/// Caller must pass `NULL` or a valid pointer to `[count, (loc, slots, bitmap_w0..wK) * count]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_register_unit_frametable(unit_id: i64, table_ptr: *const i64) {
    if table_ptr.is_null() {
        return;
    }
    // SAFETY: Word 0 of `@olang_frametable_<unit>` stores the non-negative site count.
    let count_raw = unsafe { *table_ptr };
    let Ok(count) = usize::try_from(count_raw) else {
        return;
    };
    let unit_prefix = unit_id.cast_unsigned() << 48;
    super::with_frametables_write(|frametables| {
        let mut cursor: usize = 1;
        for _ in 0..count {
            // SAFETY: Static frametable holds `(loc, slots, bitmap_words...)` per site.
            let packed_loc = unsafe { *table_ptr.add(cursor) }.cast_unsigned();
            // SAFETY: `cursor + 1` stores `num_slots`.
            let num_slots =
                u32::try_from(unsafe { *table_ptr.add(cursor.saturating_add(1)) }.max(0))
                    .unwrap_or(0);
            let bitmap_words =
                (usize::try_from(num_slots).unwrap_or(0).saturating_add(63) / 64).max(1);
            let bitmap_base = cursor.saturating_add(2);
            let mut offsets = Vec::new();
            for w_idx in 0..bitmap_words {
                // SAFETY: `bitmap_base + w_idx` lies within this site's bitmap word slice.
                let word =
                    unsafe { *table_ptr.add(bitmap_base.saturating_add(w_idx)) }.cast_unsigned();
                let slot_base = u32::try_from(w_idx).unwrap_or(0).saturating_mul(64);
                for bit in 0..64_u32 {
                    let slot = slot_base.saturating_add(bit);
                    if slot < num_slots && ((word >> bit) & 1) == 1 {
                        offsets.push(i32::try_from(slot.saturating_mul(8)).unwrap_or(0));
                    }
                }
            }
            cursor = bitmap_base.saturating_add(bitmap_words);
            frametables.register_descriptor(FrametableDescriptor {
                return_pc: unit_prefix ^ packed_loc,
                frame_size_bytes: num_slots.saturating_mul(8),
                live_root_byte_offsets: offsets,
            });
        }
    });
}

// Fallback weak 16-byte LLVM StackMap v3 header (`version=3`, `0` functions/constants/records)
// satisfying `_LLVM_StackMaps` / `__LLVM_StackMaps` references in compilation units with zero GC safepoints,
// plus section boundary sentinels spanning all linked `.llvm_stackmaps` / `__llvm_stackmaps` modules.
#[cfg(target_vendor = "apple")]
core::arch::global_asm!(
    ".section __TEXT,__const",
    ".globl __LLVM_StackMaps",
    ".weak_definition __LLVM_StackMaps",
    ".p2align 3",
    "__LLVM_StackMaps:",
    ".byte 3, 0, 0, 0",
    ".long 0, 0, 0",
);

/// Sentinel 16-byte `0`-record `StackMap` v3 header guaranteeing `__LLVM_STACKMAPS,__llvm_stackmaps`
/// exists in every linked Mach-O binary so `section$start$` / `section$end$` always resolve cleanly.
#[cfg(target_vendor = "apple")]
#[used]
#[unsafe(link_section = "__LLVM_STACKMAPS,__llvm_stackmaps")]
static OLANG_MACHO_STACKMAP_SENTINEL: [u64; 2] = [3, 0];

#[cfg(target_vendor = "apple")]
unsafe extern "C" {
    /// Mach-O linker-synthesized start of the merged `__LLVM_STACKMAPS,__llvm_stackmaps` section.
    #[link_name = "\x01section$start$__LLVM_STACKMAPS$__llvm_stackmaps"]
    static MACHO_STACKMAP_SECTION_START: u8;
    /// Mach-O linker-synthesized end of the merged `__LLVM_STACKMAPS,__llvm_stackmaps` section.
    #[link_name = "\x01section$end$__LLVM_STACKMAPS$__llvm_stackmaps"]
    static MACHO_STACKMAP_SECTION_END: u8;
}

// Fallback weak 16-byte LLVM StackMap v3 header and `.llvm_stackmaps` end sentinel on ELF targets.
#[cfg(all(unix, not(target_vendor = "apple")))]
core::arch::global_asm!(
    ".section .rodata",
    ".weak __LLVM_StackMaps",
    ".p2align 3",
    "__LLVM_StackMaps:",
    ".byte 3, 0, 0, 0",
    ".long 0, 0, 0",
    ".section .llvm_stackmaps,\"a\",@progbits",
    ".p2align 3",
    ".weak __olang_stackmaps_start",
    "__olang_stackmaps_start:",
    ".globl __olang_stackmaps_end",
    "__olang_stackmaps_end:",
    ".byte 3, 0, 0, 0",
    ".long 0, 0, 0",
);

#[cfg(all(unix, not(target_vendor = "apple")))]
unsafe extern "C" {
    /// Start of the merged ELF `.llvm_stackmaps` section (`olang_startup.o` or weak fallback).
    static __olang_stackmaps_start: u8;
    /// Trailing 16-byte sentinel header at the end of the merged ELF `.llvm_stackmaps` section.
    static __olang_stackmaps_end: u8;
}

/// Sentinel 16-byte `0`-record `StackMap` v3 header guaranteeing `.llvm_stackmaps` exists in every
/// linked `PE/COFF` binary (anchored via `/INCLUDE:OLANG_COFF_STACKMAP_SENTINEL` under `/OPT:REF`).
#[cfg(windows)]
#[used]
#[unsafe(no_mangle)]
#[unsafe(link_section = ".llvm_stackmaps")]
pub static OLANG_COFF_STACKMAP_SENTINEL: [u64; 2] = [3, 0];

#[cfg(windows)]
unsafe extern "C" {
    /// MSVC / `lld-link` pseudo-symbol located at byte offset `0` (`IMAGE_DOS_HEADER`) of the loaded PE module.
    static __ImageBase: u8;
}

/// Registers a single [`FrametableDescriptor`] in the global frametable registry with ASLR `vm_slide`.
///
/// # Arguments
/// * `desc` - Safepoint [`FrametableDescriptor`].
/// * `vm_slide` - Signed ASLR virtual-memory slide offset in bytes.
pub fn register_frametable_with_slide(desc: FrametableDescriptor, vm_slide: i64) {
    super::with_frametables_write(|frametables| {
        frametables.register_frametable_with_slide(desc, vm_slide);
    });
}

/// Registers a contiguous `[start_ptr .. end_ptr)` range of linker-concatenated LLVM `StackMap` v3
/// tables with an explicit ASLR `vm_slide` (`@olang_rt_register_llvm_stackmap_range_with_slide`).
///
/// # Arguments
/// * `start_ptr` - Start byte address of the merged `.llvm_stackmaps` / `__llvm_stackmaps` section.
/// * `end_ptr` - One-past-end byte address of the merged section.
/// * `vm_slide` - Signed ASLR virtual-memory slide offset in bytes.
///
/// # Safety
/// Caller must pass `NULL` pointers or a valid static `[start_ptr .. end_ptr)` byte range.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_register_llvm_stackmap_range_with_slide(
    start_ptr: *const u8,
    end_ptr: *const u8,
    vm_slide: i64,
) {
    let start_addr = start_ptr.addr();
    let end_addr = end_ptr.addr();
    if start_ptr.is_null() || end_ptr.is_null() || end_addr <= start_addr {
        return;
    }
    let byte_len = end_addr.saturating_sub(start_addr);
    // SAFETY: Caller guarantees `[start_ptr .. start_ptr + byte_len)` is a valid static section slice.
    let bytes = unsafe { core::slice::from_raw_parts(start_ptr, byte_len) };
    let arch = StackMapArch::current_host();
    super::with_frametables_write(|frametables| {
        let _ =
            frametables.register_llvm_stackmap_bytes_with_slide(start_addr, bytes, arch, vm_slide);
    });
}

/// Computes the effective ASLR `vm_slide` needed for a mapped `.llvm_stackmaps` `bytes` slice at `section_addr`.
///
/// # Arguments
/// * `section_addr` - Runtime address of the `.llvm_stackmaps` section.
/// * `bytes` - Raw `.llvm_stackmaps` byte slice.
///
/// # Returns
/// Signed `vm_slide` (`0` when already relocated or unslid).
fn auto_detect_section_vm_slide(section_addr: usize, bytes: &[u8]) -> i64 {
    let Some(first_fn) = crate::frametable::peek_first_stackmap_function_addr(bytes) else {
        return 0;
    };
    let (candidate_slide, text_bounds) =
        crate::frametable::query_host_image_slide_for_addr(section_addr);
    crate::frametable::detect_needed_stackmap_slide(first_fn, candidate_slide, text_bounds)
}

/// Registers a contiguous `[start_ptr .. end_ptr)` range of linker-concatenated LLVM `StackMap` v3
/// tables (`@olang_rt_register_llvm_stackmap_range`), automatically applying any PIE ASLR VM slide.
///
/// # Arguments
/// * `start_ptr` - Start byte address of the merged `.llvm_stackmaps` / `__llvm_stackmaps` section.
/// * `end_ptr` - One-past-end byte address of the merged section.
///
/// # Safety
/// Caller must pass `NULL` pointers or a valid static `[start_ptr .. end_ptr)` byte range.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_register_llvm_stackmap_range(
    start_ptr: *const u8,
    end_ptr: *const u8,
) {
    let start_addr = start_ptr.addr();
    let end_addr = end_ptr.addr();
    if start_ptr.is_null() || end_ptr.is_null() || end_addr <= start_addr {
        return;
    }
    let byte_len = end_addr.saturating_sub(start_addr);
    // SAFETY: Caller guarantees `[start_ptr .. start_ptr + byte_len)` is a valid static section slice.
    let bytes = unsafe { core::slice::from_raw_parts(start_ptr, byte_len) };
    let slide = auto_detect_section_vm_slide(start_addr, bytes);
    // SAFETY: Forwarding validated `[start_ptr .. end_ptr)` and `slide`.
    unsafe { olang_rt_register_llvm_stackmap_range_with_slide(start_ptr, end_ptr, slide) };
}

/// Guards lazy one-time registration of the running executable's `.llvm_stackmaps` section.
static EXECUTABLE_STACKMAPS_REGISTERED: OnceLock<()> = OnceLock::new();

/// Lazily registers all linker-concatenated `.llvm_stackmaps` / `__llvm_stackmaps` tables present
/// in the running executable image on the first GC or stack-root walk.
pub(crate) fn ensure_linked_executable_stackmaps_registered() {
    let () = *EXECUTABLE_STACKMAPS_REGISTERED.get_or_init(register_linked_executable_stackmaps);
}

/// Scans a mapped `PE32+` image rooted at `base_ptr` (whose first `4096` bytes are readable) and
/// registers its `.llvm_stackmaps` / `.llvm_st` section when present.
///
/// # Arguments
/// * `base_ptr` - Base byte pointer of a mapped `PE32+` image (`>= 4096` readable bytes).
///
/// # Safety
/// Caller must ensure `[base_ptr .. base_ptr + 4096)` is readable and, when
/// [`crate::frametable::pe_mapped_size_of_image`] returns `Ok(img_size)` with `img_size >= 4096`,
/// `[base_ptr .. base_ptr + img_size)` is readable.
pub unsafe fn register_pe_image_stackmaps_from_base(base_ptr: *const u8) {
    // SAFETY: Caller guarantees the first `4096`-byte page at `base_ptr` is readable.
    let hdr_page = unsafe { core::slice::from_raw_parts(base_ptr, 4096) };
    if let Ok(img_size) = crate::frametable::pe_mapped_size_of_image(hdr_page)
        && img_size >= 4096
    {
        // SAFETY: Caller guarantees `[base_ptr .. base_ptr + img_size)` is mapped and readable.
        let image_bytes = unsafe { core::slice::from_raw_parts(base_ptr, img_size) };
        if let Ok(Some((va, vsize))) = crate::frametable::find_pe_stackmap_section(image_bytes)
            && vsize > 0
        {
            // SAFETY: `find_pe_stackmap_section` verified `va + vsize <= img_size`.
            unsafe {
                olang_rt_register_llvm_stackmap_range(
                    base_ptr.add(va),
                    base_ptr.add(va.saturating_add(vsize)),
                );
            }
        }
    }
}

/// No-op executable `StackMap` registration on `WebAssembly` (uses `WasmLinearShadowStack`).
#[cfg(target_family = "wasm")]
const fn register_linked_executable_stackmaps() {}

/// Registers all linker-concatenated `.llvm_stackmaps` / `__llvm_stackmaps` tables present in the
/// running native executable image.
#[cfg(not(target_family = "wasm"))]
fn register_linked_executable_stackmaps() {
    #[cfg(target_vendor = "apple")]
    {
        // SAFETY: `OLANG_MACHO_STACKMAP_SENTINEL` ensures `__LLVM_STACKMAPS,__llvm_stackmaps` exists.
        unsafe {
            olang_rt_register_llvm_stackmap_range(
                &raw const MACHO_STACKMAP_SECTION_START,
                &raw const MACHO_STACKMAP_SECTION_END,
            );
        }
    }
    #[cfg(all(unix, not(target_vendor = "apple")))]
    {
        // SAFETY: `[__olang_stackmaps_start .. __olang_stackmaps_end + 16)` spans the ELF section.
        unsafe {
            let start = &raw const __olang_stackmaps_start;
            let end = (&raw const __olang_stackmaps_end).add(16);
            olang_rt_register_llvm_stackmap_range(start, end);
        }
    }
    #[cfg(windows)]
    {
        let _ = core::hint::black_box(&raw const OLANG_COFF_STACKMAP_SENTINEL);
        // SAFETY: `__ImageBase` points to the mapped `PE32+` image of the running executable.
        unsafe {
            register_pe_image_stackmaps_from_base(&raw const __ImageBase);
        }
    }
}

/// Registers an LLVM 23 `.llvm_stackmaps` / `__llvm_stackmaps` v3 section (`@olang_rt_register_llvm_stackmaps`).
///
/// # Arguments
/// * `section_ptr` - Pointer to `&__LLVM_StackMaps` (macOS Mach-O) or `&__llvm_stackmaps` (Linux ELF).
///
/// # Safety
/// Caller must pass `NULL` or a pointer to a valid static LLVM `StackMap` v3 header.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_register_llvm_stackmaps(section_ptr: *const u8) {
    if section_ptr.is_null() {
        return;
    }
    // SAFETY: Caller guarantees non-null `section_ptr` begins with a valid LLVM StackMap v3 header.
    let Ok(byte_len) = (unsafe { StackMapSectionParser::measure_section_byte_len(section_ptr) })
    else {
        return;
    };
    // SAFETY: `measure_section_byte_len` computed the exact self-delimited byte length of this static table.
    let bytes = unsafe { core::slice::from_raw_parts(section_ptr, byte_len) };
    let sec_id = section_ptr.addr();
    let slide = auto_detect_section_vm_slide(sec_id, bytes);
    let arch = StackMapArch::current_host();
    super::with_frametables_write(|frametables| {
        let _ = frametables.register_llvm_stackmap_bytes_with_slide(sec_id, bytes, arch, slide);
    });
}

/// Executes `body ()` inside a hardware exception trap, invoking `handler exn` if an exception is raised.
///
/// # Arguments
/// * `body` - Unit-to-value OCaml closure `RuntimeValue`.
/// * `handler` - Exception-to-value OCaml closure `RuntimeValue`.
///
/// # Returns
/// Result of `body ()` or `handler exn`.
///
/// # Safety
/// Caller must pass valid live `Closure_tag` blocks `body` and `handler`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_try_region(body: i64, handler: i64) -> i64 {
    let ds = ensure_thread_domain_ptr();
    let unit_bits = RuntimeValue::UNIT.raw().cast_signed();
    let mut handler_slot: u64 = handler.cast_unsigned();
    // SAFETY: `ds` is the executing thread's valid `CamlDomainState`; `root_frame` is popped before returning.
    let prev_roots = unsafe { (*ds).local_roots };
    let mut root_frame = CamlRootsBlock {
        next: prev_roots,
        ntables: 1,
        nitems: 1,
        tables: [
            AbiPtr64::from_mut_ptr(&raw mut handler_slot),
            AbiPtr64::null(),
            AbiPtr64::null(),
            AbiPtr64::null(),
            AbiPtr64::null(),
        ],
    };
    // SAFETY: Linking `handler_slot` into `local_roots` across `body ()` execution.
    unsafe { (*ds).local_roots = AbiPtr64::from_mut_ptr(&raw mut root_frame) };
    let outcome = catch_caml_exception(|| {
        // SAFETY: `body` is a live unary closure receiving `()`.
        let out = unsafe { olang_rt_apply1(ds, body, unit_bits) };
        RuntimeValue::from_raw(out.cast_unsigned())
    });
    // SAFETY: Unlinking `root_frame` on both normal return and caught exception paths.
    unsafe { (*ds).local_roots = prev_roots };
    match outcome {
        ArchCatchOutcome::Returned(bits) => bits.cast_signed(),
        ArchCatchOutcome::Raised(exn_bits) => {
            // SAFETY: `handler_slot` was rooted across `body ()` and receives the caught exception packet.
            unsafe { olang_rt_apply1(ds, handler_slot.cast_signed(), exn_bits.cast_signed()) }
        }
    }
}

/// Escapes an OCaml string payload for `Fatal error: exception ...` formatting.
///
/// # Arguments
/// * `bytes` - Raw string byte slice.
///
/// # Returns
/// Double-quoted OCaml-escaped string literal.
fn escape_exn_string(bytes: &[u8]) -> String {
    let mut out = String::from("\"");
    for &b in bytes {
        match b {
            b'\\' => out.push_str("\\\\"),
            b'"' => out.push_str("\\\""),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            0x20..=0x7E => out.push(char::from(b)),
            other => {
                let _ = write!(out, "\\{other:03}");
            }
        }
    }
    out.push('"');
    out
}

/// Formats a single exception constructor argument for uncaught exception reporting.
///
/// # Arguments
/// * `arg` - Exception payload [`RuntimeValue`].
///
/// # Returns
/// Formatted argument representation (`42`, `"msg"`, or `"_"`).
fn format_exn_arg(arg: RuntimeValue) -> String {
    if let Ok(i) = arg.to_int63() {
        return i.raw().to_string();
    }
    // SAFETY: `string_bytes()` checks block alignment, non-nullness, and `BlockTag::String`.
    if let Ok(bytes) = unsafe { arg.string_bytes() } {
        return escape_exn_string(bytes);
    }
    String::from("_")
}

/// Extracts `(ctor_name, arg_start_idx, block_wosize)` from a standard OCaml exception packet
/// (either a nullary `Object_tag (248)` `[name_str, oo_id]` slot or a tag-`0` `[slot, arg_1, ..., arg_k]` block).
///
/// # Arguments
/// * `bucket` - Candidate exception [`RuntimeValue`].
///
/// # Returns
/// `Some((name_str, arg_start, wosize))` when `bucket` is a valid exception packet, else `None`.
fn extract_exn_slot_and_args(bucket: RuntimeValue) -> Option<(String, usize, usize)> {
    // SAFETY: `read_header` validates `bucket` is a non-null word-aligned block before reading `ptr[-1]`.
    let hdr = unsafe { bucket.read_header().ok()? };
    let wosize = usize::try_from(hdr.wosize_words).unwrap_or(0);
    if wosize == 0 {
        return None;
    }
    let (slot_rv, arg_start) = if hdr.tag == BlockTag::Object {
        (bucket, wosize)
    } else if hdr.tag == BlockTag::Structured(0) {
        // SAFETY: `wosize >= 1` verified above.
        let s = unsafe { bucket.read_field(0).ok()? };
        // SAFETY: `read_header` rejects immediates before reading `s` header.
        let sh = unsafe { s.read_header().ok()? };
        if sh.tag != BlockTag::Object || sh.wosize_words == 0 {
            return None;
        }
        (s, 1)
    } else {
        return None;
    };
    // SAFETY: `slot_rv` is a verified `Object_tag` block with `wosize >= 1`.
    let name_str = unsafe { slot_rv.read_field(0) }
        .ok()
        // SAFETY: `string_bytes` verifies `String_tag` before reading bytes.
        .and_then(|nv| unsafe { nv.string_bytes().ok() })
        .map_or_else(
            || String::from("Exn"),
            |b| String::from_utf8_lossy(b).into_owned(),
        );
    Some((name_str, arg_start, wosize))
}

/// Formats an uncaught OCaml exception packet identically to OCaml 5.5.2 (`OCAMLRUNPARAM="b=0"`).
///
/// # Arguments
/// * `bucket` - Caught exception [`RuntimeValue`].
///
/// # Returns
/// `"Fatal error: exception <Name>...\n"` diagnostic line.
#[must_use]
pub fn format_uncaught_exception(bucket: RuntimeValue) -> String {
    let Some((name_str, arg_start, wosize)) = extract_exn_slot_and_args(bucket) else {
        return String::from("Fatal error: exception Out_of_memory\n");
    };
    if arg_start >= wosize {
        return format!("Fatal error: exception {name_str}\n");
    }
    let mut parts = Vec::with_capacity(wosize.saturating_sub(arg_start));
    for idx in arg_start..wosize {
        // SAFETY: `idx < wosize` on `bucket`.
        let pv = unsafe { bucket.read_field(idx) }.unwrap_or(RuntimeValue::UNIT);
        parts.push(format_exn_arg(pv));
    }
    format!("Fatal error: exception {name_str}({})\n", parts.join(", "))
}

/// Function-pointer signature of the optional `Stdlib.do_at_exit` closure applier.
type OptionalAtExitApplyFn = unsafe extern "C" fn(*mut CamlDomainState, i64, i64) -> i64;

/// Lock-free hook populated only when `"__olang_do_at_exit"` is registered via `Callback.register`.
static HOOK_AT_EXIT_APPLY1: std::sync::atomic::AtomicPtr<()> =
    std::sync::atomic::AtomicPtr::new(core::ptr::null_mut());

/// Installs [`olang_rt_apply1`] into [`HOOK_AT_EXIT_APPLY1`] when `Stdlib` registers `"__olang_do_at_exit"`.
pub(super) fn register_at_exit_apply_hook() {
    let apply_fn: OptionalAtExitApplyFn = olang_rt_apply1;
    // SAFETY: `OptionalAtExitApplyFn` and `*mut ()` share identical pointer width and alignment.
    let apply_ptr: *mut () = unsafe { core::ptr::from_ref(&apply_fn).cast::<*mut ()>().read() };
    HOOK_AT_EXIT_APPLY1.store(apply_ptr, std::sync::atomic::Ordering::Release);
}

/// Executes one root-domain quantum (`@olang_program_entry` + `Stdlib.do_at_exit`) under an exception trap.
///
/// # Arguments
/// * `entry` - Validated `@olang_program_entry` function pointer.
/// * `ds` - Main domain `*mut CamlDomainState`.
///
/// # Returns
/// [`ArchCatchOutcome`] of the root domain execution.
///
/// # Safety
/// Caller must pass a valid compiled `@olang_program_entry` pointer and main-domain `ds`.
#[inline(never)]
unsafe fn run_root_main_quantum(
    entry: unsafe extern "C" fn(*mut CamlDomainState) -> i64,
    ds: *mut CamlDomainState,
) -> ArchCatchOutcome {
    catch_caml_exception(|| {
        // SAFETY: Invoking compiled `@olang_program_entry` with valid main-domain pointer `ds`.
        let res = unsafe { entry(ds) };
        let apply_ptr =
            core::hint::black_box(&HOOK_AT_EXIT_APPLY1).load(std::sync::atomic::Ordering::Acquire);
        if !apply_ptr.is_null() {
            let at_exit_opt = super::global_runtime()
                .named_values
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get("__olang_do_at_exit")
                .map(|b| from_c_val(**b));
            if let Some(at_exit_fn) = at_exit_opt {
                // SAFETY: Non-null `apply_ptr` was stored exclusively from `olang_rt_apply1`.
                let apply_fn: OptionalAtExitApplyFn = unsafe {
                    core::ptr::from_ref(&apply_ptr)
                        .cast::<OptionalAtExitApplyFn>()
                        .read()
                };
                let unit_bits = RuntimeValue::UNIT.raw().cast_signed();
                // SAFETY: `at_exit_fn` is a promoted `unit -> unit` closure registered by `Stdlib`.
                let _ = unsafe { apply_fn(ds, at_exit_fn.raw().cast_signed(), unit_bits) };
            }
        }
        RuntimeValue::from_raw(res.cast_unsigned())
    })
}

/// Fetches the active domain's `HostFiberArchPort` pointer and root [`crate::ports::StackContextId`].
///
/// Marked `#[inline(never)]` so `drive_wasm_main_with_asyncify` contains zero closure calls.
///
/// # Returns
/// Pair `(arch_ptr, root_ctx)` for the current domain.
#[cfg(target_family = "wasm")]
#[inline(never)]
pub(super) fn wasm_current_arch_and_root_ctx() -> (
    *const crate::arch::HostFiberArchPort,
    crate::ports::StackContextId,
) {
    super::with_thread_domain(|tctx| tctx.hw_fibers.wasm_arch_and_root_ctx())
}

/// Drives `@olang_program_entry` across `Binaryen` `Asyncify` fiber switches on `WebAssembly`.
///
/// Marked `#[inline(never)]` so LLVM never merges `asyncify_stop_unwind` / `asyncify_start_rewind`
/// into `olang_rt_run_main` (which contains `call_indirect` formatting/flushing paths).
///
/// # Arguments
/// * `entry` - Validated `@olang_program_entry` function pointer.
/// * `ds` - Main domain `*mut CamlDomainState`.
///
/// # Returns
/// Final [`ArchCatchOutcome`] once the root fiber and all resumed child fibers settle.
///
/// # Safety
/// Caller must pass a valid compiled `@olang_program_entry` pointer and main-domain `ds`.
#[cfg(target_family = "wasm")]
#[inline(never)]
unsafe fn drive_wasm_main_with_asyncify(
    entry: unsafe extern "C" fn(*mut CamlDomainState) -> i64,
    ds: *mut CamlDomainState,
) -> ArchCatchOutcome {
    use crate::arch::wasm_fiber::WasmDirectTrampolineStep;
    let initial_sp = crate::arch::wasm_get_shadow_sp();
    let (arch_ptr, mut active_ctx) = wasm_current_arch_and_root_ctx();
    // SAFETY: Running initial root domain quantum on main domain `ds`.
    let mut outcome = unsafe { run_root_main_quantum(entry, ds) };
    loop {
        // SAFETY: Direct top-level call to `asyncify_get_state`/`asyncify_stop_unwind` MUST run
        // immediately after an unwinding quantum returns, before invoking any helper function,
        // so Binaryen `--asyncify` exits unwinding state (`1` -> `0`) prior to stack/mutex queries.
        let unwound_sp = if unsafe { crate::arch::wasm_fiber::asyncify_get_state() } == 1 {
            unsafe { crate::arch::wasm_fiber::asyncify_stop_unwind() };
            Some(crate::arch::wasm_get_shadow_sp())
        } else {
            None
        };
        // SAFETY: `arch_ptr` borrows the main domain's `HostFiberArchPort` for the lifetime of main.
        if !unsafe { (*arch_ptr).wasm_has_vtable() } {
            break;
        }
        // SAFETY: Updating `active_ctx` and reading target stack/header on `arch_ptr`.
        let Some((target_sp, rewind_hdr, step)) =
            (unsafe { (*arch_ptr).wasm_prepare_next_step(&mut active_ctx, unwound_sp) })
        else {
            break;
        };
        // SAFETY: Switching linear shadow stack to `target`'s saved `__stack_pointer` before rewind/start.
        unsafe { crate::arch::wasm_set_shadow_sp(target_sp) };
        if let Some(hdr_addr) = rewind_hdr {
            let hdr_ptr = core::ptr::with_exposed_provenance_mut(hdr_addr);
            // SAFETY: Direct top-level call to `asyncify_start_rewind` right before re-entering target.
            unsafe { crate::arch::wasm_fiber::asyncify_start_rewind(hdr_ptr) };
        }
        match step {
            WasmDirectTrampolineStep::Idle => break,
            WasmDirectTrampolineStep::DriveRoot => {
                // SAFETY: Rewinding suspended root domain context back to its active yield site.
                outcome = unsafe { run_root_main_quantum(entry, ds) };
            }
            WasmDirectTrampolineStep::DriveChild { fid_usize } => {
                unsafe extern "C" {
                    fn __olang_wasm_drive_child_fiber(fid_usize: usize);
                }
                // SAFETY: Direct call into `olang_startup.o`'s `@__olang_wasm_drive_child_fiber` bridge.
                unsafe { __olang_wasm_drive_child_fiber(fid_usize) };
            }
        }
    }
    // SAFETY: Restoring main domain's frame base pointer before LLVM's epilogue pops this frame.
    unsafe { crate::arch::wasm_set_shadow_sp(initial_sp) };
    let _ = core::hint::black_box(&active_ctx);
    outcome
}

/// Static 8-byte-aligned zeroed domain-state buffer (`>= size_of::<CamlDomainState>()`) for runtime-free leaf binaries.
#[repr(C)]
struct StaticLeafBootstrapDomain(core::cell::UnsafeCell<[u64; 64]>);

// SAFETY: `LEAF_BOOTSTRAP_DOMAIN` is passed only to proven runtime-free `LeafBootstrap` entrypoints
// that emit zero allocations, zero safepoints, zero traps, and zero `Domain.spawn` calls.

unsafe impl Sync for StaticLeafBootstrapDomain {}

/// Zero-initialized `.bss` bootstrap domain state backing [`olang_rt_run_leaf_main`].
static LEAF_BOOTSTRAP_DOMAIN: StaticLeafBootstrapDomain =
    StaticLeafBootstrapDomain(core::cell::UnsafeCell::new([0_u64; 64]));

/// Executes `@olang_program_entry` for proven runtime-free leaf binaries without pulling in
/// `GlobalFfiRuntime`, heap allocators, channels, or Rust `std` backtrace symbolizers.
///
/// # Arguments
/// * `entry_fn` - Generated `@olang_program_entry(%domain) -> i64` entrypoint.
///
/// # Returns
/// `0` on normal return, or `2` when `entry_fn` is `None`.
///
/// # Safety
/// Caller must pass `None` or a valid runtime-free `@olang_program_entry` function pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_run_leaf_main(
    entry_fn: Option<unsafe extern "C" fn(*mut CamlDomainState) -> i64>,
) -> i32 {
    const _: () = assert!(size_of::<CamlDomainState>() <= 64 * size_of::<u64>());
    let Some(entry) = entry_fn else {
        return 2;
    };
    let ds = LEAF_BOOTSTRAP_DOMAIN.0.get().cast::<CamlDomainState>();
    // SAFETY: `ds` points to an 8-byte-aligned static buffer >= `size_of::<CamlDomainState>()`,
    // and `entry` is a valid compiled runtime-free `@olang_program_entry`.
    let _ = unsafe { entry(ds) };
    0
}

/// Runs the synthesized `@olang_program_entry` function on the main domain, catching uncaught OCaml
/// exceptions (`stderr` + exit code `2`) and returning `0` on normal completion.
///
/// # Arguments
/// * `entry_fn` - Generated `@olang_program_entry(%domain) -> i64` entrypoint.
///
/// # Returns
/// Process exit status code (`0` on normal return, `2` on uncaught exception or null entrypoint).
///
/// # Safety
/// Caller must pass `None` or a valid compiled `@olang_program_entry` function pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_run_main(
    entry_fn: Option<unsafe extern "C" fn(*mut CamlDomainState) -> i64>,
) -> i32 {
    let Some(entry) = entry_fn else {
        return 2;
    };
    let _fiber_sizing_guard = super::fiber_engine::CompiledMainFiberSizingGuard::enter();
    let main_anchor: u64 = 0;
    let main_top = (&raw const main_anchor).addr();
    super::with_thread_domain(|tctx| tctx.hw_fibers.update_root_stack_top(main_top));
    let ds = ensure_thread_domain_ptr();
    #[cfg(target_family = "wasm")]
    // SAFETY: Driving `entry(ds)` under the WebAssembly Asyncify fiber trampoline loop.
    let outcome = unsafe { drive_wasm_main_with_asyncify(entry, ds) };
    #[cfg(not(target_family = "wasm"))]
    // SAFETY: Executing `entry(ds)` on the native main-domain stack.
    let outcome = unsafe { run_root_main_quantum(entry, ds) };
    match outcome {
        ArchCatchOutcome::Returned(_) => {
            for ch_id in open_output_channel_ids() {
                let _ = flush_channel_by_id(ch_id);
            }
            let _ = std::io::stdout().flush();
            let _ = std::io::stderr().flush();
            #[cfg(unix)]
            // SAFETY: `fflush(NULL)` flushes any open C stdio streams without initializing Rust `LineWriter`s.
            unsafe {
                let _ = libc::fflush(core::ptr::null_mut());
            }
            0
        }
        ArchCatchOutcome::Raised(bits) => {
            let bucket = RuntimeValue::from_raw(bits);
            if let Some(exit_code) = extract_sys_exit_code(bucket) {
                let _ = std::io::stdout().flush();
                let _ = std::io::stderr().flush();
                return exit_code;
            }
            let mut msg = format_uncaught_exception(bucket);
            let bt_trace = super::with_thread_domain(|tctx| {
                if tctx.backtrace_enabled {
                    super::backtrace::format_raw_backtrace_lines(&tctx.last_raw_backtrace)
                } else {
                    String::new()
                }
            });
            msg.push_str(&bt_trace);
            if let Some(host_io) = crate::ports::active_wasm_host_io_port() {
                let _ = host_io.write_stream(2, msg.as_bytes());
            } else {
                let _ = std::io::stderr().write_all(msg.as_bytes());
                let _ = std::io::stderr().flush();
            }
            2
        }
    }
}

/// Checks whether `bucket` is a synthetic `__olang_sys_exit` termination packet from `caml_sys_exit`.
///
/// # Arguments
/// * `bucket` - Caught [`RuntimeValue`].
///
/// # Returns
/// `Some(exit_code)` when `bucket` carries `"__olang_sys_exit"`, else `None`.
fn extract_sys_exit_code(bucket: RuntimeValue) -> Option<i32> {
    let (name_str, arg_start, wosize) = extract_exn_slot_and_args(bucket)?;
    if name_str != "__olang_sys_exit" || wosize != arg_start.saturating_add(1) {
        return None;
    }
    // SAFETY: `arg_start < wosize` verified above.
    let code_rv = unsafe { bucket.read_field(arg_start).ok()? };
    let raw = code_rv.to_int63().ok()?.raw();
    Some(i32::try_from(raw).unwrap_or(1))
}
