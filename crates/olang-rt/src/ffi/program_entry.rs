// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Program startup, `Sys.argv`/frametable registration, catch regions, and `Stdlib` primitives.

use std::ffi::c_char;
use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::sync::{Arc, Mutex, OnceLock};

use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::{BlockTag, OcamlInt63};

use crate::arch::ArchCatchOutcome;
use crate::compare::{FloatNanPolicy, StructuralOrdering, compare_values};
use crate::domain::{AbiPtr64, CamlDomainState, CamlRootsBlock};
use crate::frametable::{ShadowStackRootMode, StackMapArch, StackMapSectionParser};
use crate::gc_minor::FrametableDescriptor;
use crate::marshal::{alloc_boxed_int32, alloc_boxed_int64, alloc_boxed_nativeint};
use crate::value::{EXN_PACKET_TAG_BYTE, FORWARD_TAG_BYTE, RuntimeValue};

use super::{
    AllocTarget, alloc_block_internal, alloc_exn_packet_named, c_str_bytes, catch_caml_exception,
    ensure_thread_domain_ptr, from_c_val, or_raise_invalid_arg, raise_named_with_rust_str,
    raise_raw_bucket_noreturn, runtime_ops::olang_rt_apply1, to_c_val, with_channel_mut,
    with_channels_read, with_channels_write, with_global_inner, write_block_words_unchecked,
};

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

/// End-of-line `CRLF <-> LF` byte translation discipline on an I/O `RuntimeChannel`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ChannelTranslationMode {
    /// Raw 8-bit passthrough (`Open_binary` on all hosts, and `Open_text` on `Unix`/`Cygwin`).
    #[default]
    Binary,
    /// Windows text mode translating `\n` -> `\r\n` on output and `\r\n` -> `\n` on input.
    TextCrLf,
}

impl ChannelTranslationMode {
    /// Resolves the [`ChannelTranslationMode`] for `is_binary` on `os`.
    ///
    /// # Arguments
    /// * `os` - Target [`HostOsType`].
    /// * `is_binary` - `true` for binary passthrough, `false` for OS-default text mode.
    ///
    /// # Returns
    /// Selected [`ChannelTranslationMode`].
    #[must_use]
    pub const fn from_binary_flag_on(os: HostOsType, is_binary: bool) -> Self {
        if is_binary {
            Self::Binary
        } else {
            os.default_channel_translation()
        }
    }

    /// Appends a single logical output `byte` into `out_buf`, expanding `\n` to `\r\n` under [`Self::TextCrLf`].
    ///
    /// # Arguments
    /// * `byte` - Logical output byte.
    /// * `out_buf` - Destination raw write buffer.
    pub fn encode_output_byte(self, byte: u8, out_buf: &mut Vec<u8>) {
        if self == Self::TextCrLf && byte == b'\n' {
            out_buf.extend_from_slice(b"\r\n");
        } else {
            out_buf.push(byte);
        }
    }

    /// Appends `data` into `out_buf`, expanding every `\n` to `\r\n` under [`Self::TextCrLf`].
    ///
    /// # Arguments
    /// * `data` - Logical output byte slice.
    /// * `out_buf` - Destination raw write buffer.
    pub fn encode_output_slice(self, data: &[u8], out_buf: &mut Vec<u8>) {
        match self {
            Self::Binary => out_buf.extend_from_slice(data),
            Self::TextCrLf => {
                for &b in data {
                    self.encode_output_byte(b, out_buf);
                }
            }
        }
    }

    /// Encodes a logical output byte slice into a newly allocated raw byte vector.
    ///
    /// # Arguments
    /// * `data` - Logical output byte slice.
    ///
    /// # Returns
    /// Encoded raw byte vector.
    #[must_use]
    pub fn encode_output_bytes(self, data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(data.len());
        self.encode_output_slice(data, &mut out);
        out
    }

    /// Decodes a raw input byte slice, collapsing `\r\n` pairs to `\n` under [`Self::TextCrLf`].
    ///
    /// # Arguments
    /// * `raw_bytes` - Raw bytes read from an input source.
    ///
    /// # Returns
    /// Logical byte vector with `\r\n` normalized to `\n` when [`Self::TextCrLf`] is active.
    #[must_use]
    pub fn decode_input_bytes(self, raw_bytes: &[u8]) -> Vec<u8> {
        match self {
            Self::Binary => raw_bytes.to_vec(),
            Self::TextCrLf => {
                let mut out = Vec::with_capacity(raw_bytes.len());
                let mut idx = 0_usize;
                while let Some(&b) = raw_bytes.get(idx) {
                    if b == b'\r' && raw_bytes.get(idx.saturating_add(1)) == Some(&b'\n') {
                        out.push(b'\n');
                        idx = idx.saturating_add(2);
                    } else {
                        out.push(b);
                        idx = idx.saturating_add(1);
                    }
                }
                out
            }
        }
    }

    /// Reads one logical byte from `reader`, collapsing split `\r\n` sequences under [`Self::TextCrLf`].
    ///
    /// # Arguments
    /// * `reader` - Underlying byte reader.
    /// * `stashed` - Single-byte lookahead slot preserving a non-`\n` byte inspected after `\r`.
    ///
    /// # Returns
    /// `Some(byte)` on read hit, or `None` on EOF.
    pub fn read_translated_byte<R: std::io::Read>(
        self,
        reader: &mut R,
        stashed: &mut Option<u8>,
    ) -> Option<u8> {
        let first = if let Some(prev) = stashed.take() {
            prev
        } else {
            let mut one = [0_u8; 1];
            let got = reader.read(&mut one).unwrap_or(0);
            if got == 0 {
                return None;
            }
            let [b] = one;
            b
        };
        if self == Self::TextCrLf && first == b'\r' {
            let mut next = [0_u8; 1];
            let got = reader.read(&mut next).unwrap_or(0);
            if got > 0 {
                let [nb] = next;
                if nb == b'\n' {
                    return Some(b'\n');
                }
                *stashed = Some(nb);
            }
        }
        Some(first)
    }

    /// Reads up to `dst.len()` logical bytes from `reader` into `dst`.
    ///
    /// # Arguments
    /// * `reader` - Underlying byte reader.
    /// * `stashed` - Single-byte lookahead slot.
    /// * `dst` - Destination buffer.
    ///
    /// # Returns
    /// Number of logical bytes written to `dst`.
    pub fn read_translated_into<R: std::io::Read>(
        self,
        reader: &mut R,
        stashed: &mut Option<u8>,
        dst: &mut [u8],
    ) -> usize {
        if self == Self::Binary && stashed.is_none() {
            return reader.read(dst).unwrap_or(0);
        }
        let mut count = 0_usize;
        while let Some(slot) = dst.get_mut(count) {
            let Some(byte) = self.read_translated_byte(reader, stashed) else {
                break;
            };
            *slot = byte;
            count = count.saturating_add(1);
        }
        count
    }
}

/// Channel direction and buffering state managed by `GlobalFfiRuntime::channels`.
#[derive(Debug)]
pub(crate) struct RuntimeChannel {
    /// Underlying OS descriptor number (`0` = stdin, `1` = stdout, `2` = stderr, `>= 3` = file).
    pub(crate) fd: i64,
    /// Optional owned [`File`] handle for descriptors opened via `caml_sys_open`.
    pub(crate) file: Option<File>,
    /// Pending buffered output bytes flushed by `caml_ml_flush` / `Stdlib.do_at_exit`.
    pub(crate) write_buf: Vec<u8>,
    /// Whether this channel is registered in `caml_ml_out_channels_list`.
    pub(crate) is_output: ChannelKind,
    /// Whether this channel remains open.
    pub(crate) state: ChannelLifecycle,
    /// Binary vs Windows `CRLF` text translation discipline.
    pub(crate) translation: ChannelTranslationMode,
    /// Lookahead byte buffered when a standalone `\r` was not followed by `\n` in [`ChannelTranslationMode::TextCrLf`].
    pub(crate) stashed_byte: Option<u8>,
}

/// Direction tag distinguishing input and output channels without boolean flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChannelKind {
    /// Input descriptor (`in_channel`).
    Input,
    /// Output descriptor (`out_channel`).
    Output,
}

/// Open/closed lifecycle state of a [`RuntimeChannel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChannelLifecycle {
    /// Descriptor is active.
    Open,
    /// Descriptor has been closed via `caml_ml_close_channel`.
    Closed,
}

/// Records process `arg_count` / `arg_ptrs` in the global runtime state prior to `Stdlib` startup.
///
/// # Arguments
/// * `arg_count` - Argument count passed to C `main`.
/// * `arg_ptrs` - Pointer to `arg_count` NUL-terminated C argument strings.
///
/// # Safety
/// Caller must ensure `arg_ptrs` is either `NULL` (when `arg_count <= 0`) or points to `arg_count` valid C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_init_argv(arg_count: i32, arg_ptrs: *const *const c_char) {
    let mut parsed = Vec::new();
    if let Ok(cnt) = usize::try_from(arg_count)
        && cnt > 0
        && !arg_ptrs.is_null()
    {
        for idx in 0..cnt {
            // SAFETY: `idx < cnt` within caller-supplied `arg_ptrs` array.
            let c_ptr = unsafe { *arg_ptrs.add(idx) };
            // SAFETY: `c_ptr` is `NULL` or a NUL-terminated C string.
            let text = String::from_utf8_lossy(unsafe { c_str_bytes(c_ptr) }).into_owned();
            parsed.push(text);
        }
    }
    if parsed.is_empty() {
        parsed.push(String::from("olang"));
    }
    with_global_inner(|inner| {
        inner.argv_strings = parsed;
    });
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

/// Registers a dense `@olang_frametable_<unit>` word array (`[count, loc, slots, bitmap, ...]`).
///
/// # Arguments
/// * `unit_id` - Unique compilation unit ordinal mixed into synthetic safepoint keys.
/// * `table_ptr` - Pointer to the unit's static `i64` frametable array.
///
/// # Safety
/// Caller must pass `NULL` or a valid pointer to `[count, (loc, slots, bitmap) * count]`.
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
        for idx in 0..count {
            let base = idx.saturating_mul(3).saturating_add(1);
            // SAFETY: Static frametable has `1 + 3 * count` `i64` words.
            let packed_loc = unsafe { *table_ptr.add(base) }.cast_unsigned();
            // SAFETY: `base + 1 < 1 + 3 * count`.
            let num_slots = u32::try_from(unsafe { *table_ptr.add(base.saturating_add(1)) }.max(0))
                .unwrap_or(0);
            // SAFETY: `base + 2 < 1 + 3 * count`.
            let bitmap = unsafe { *table_ptr.add(base.saturating_add(2)) }.cast_unsigned();
            let mut offsets = Vec::new();
            for bit in 0..64_u32 {
                if ((bitmap >> bit) & 1) == 1 {
                    offsets.push(i32::try_from(bit.saturating_mul(8)).unwrap_or(0));
                }
            }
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

/// Registers a contiguous `[start_ptr .. end_ptr)` range of linker-concatenated LLVM `StackMap` v3
/// tables (`@olang_rt_register_llvm_stackmap_range`).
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
    let arch = StackMapArch::current_host();
    super::with_frametables_write(|frametables| {
        let _ = frametables.register_llvm_stackmap_bytes(start_addr, bytes, arch);
    });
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
    let arch = StackMapArch::current_host();
    super::with_frametables_write(|frametables| {
        let _ = frametables.register_llvm_stackmap_bytes(sec_id, bytes, arch);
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

/// Formats an uncaught OCaml exception packet identically to OCaml 5.5.2 (`OCAMLRUNPARAM="b=0"`).
///
/// # Arguments
/// * `bucket` - Caught exception [`RuntimeValue`].
///
/// # Returns
/// `"Fatal error: exception <Name>...\n"` diagnostic line.
#[must_use]
pub fn format_uncaught_exception(bucket: RuntimeValue) -> String {
    // SAFETY: Inspecting live exception packet `bucket` when it is a heap block.
    if let Ok(hdr) = unsafe { bucket.read_header() }
        && hdr.tag == BlockTag::Structured(EXN_PACKET_TAG_BYTE)
    {
        let wosize = usize::try_from(hdr.wosize_words).unwrap_or(0);
        if wosize >= 2 {
            let name_idx = wosize.saturating_sub(1);
            let arity = wosize.saturating_sub(2);
            // SAFETY: `name_idx < wosize`.
            let name_str = unsafe { bucket.read_field(name_idx) }
                .ok()
                // SAFETY: `name_rv` in an `EXN_PACKET_TAG_BYTE` packet is a `String_tag` block.
                .and_then(|nv| unsafe { nv.string_bytes().ok() })
                .map_or_else(
                    || String::from("Exn"),
                    |b| String::from_utf8_lossy(b).into_owned(),
                );
            if arity == 0 {
                return format!("Fatal error: exception {name_str}\n");
            }
            let mut parts = Vec::with_capacity(arity);
            for idx in 0..arity {
                // SAFETY: `idx < arity < wosize`.
                let pv = unsafe { bucket.read_field(idx) }.unwrap_or(RuntimeValue::UNIT);
                parts.push(format_exn_arg(pv));
            }
            return format!("Fatal error: exception {name_str}({})\n", parts.join(", "));
        }
    }
    String::from("Fatal error: exception Out_of_memory\n")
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
        let at_exit_opt = super::global_runtime()
            .named_values
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get("__olang_do_at_exit")
            .map(|b| from_c_val(**b));
        if let Some(at_exit_fn) = at_exit_opt {
            let unit_bits = RuntimeValue::UNIT.raw().cast_signed();
            // SAFETY: `at_exit_fn` is a promoted `unit -> unit` closure registered by `Stdlib`.
            let _ = unsafe { olang_rt_apply1(ds, at_exit_fn.raw().cast_signed(), unit_bits) };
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
        // SAFETY: `arch_ptr` borrows the main domain's `HostFiberArchPort` for the lifetime of main.
        if !unsafe { (*arch_ptr).wasm_has_vtable() } {
            break;
        }
        // SAFETY: Direct top-level call to `asyncify_get_state`/`asyncify_stop_unwind` so Binaryen
        // `--asyncify` unconditionally treats this function as the root coroutine driver.
        let unwound_sp = if unsafe { crate::arch::wasm_fiber::asyncify_get_state() } == 1 {
            unsafe { crate::arch::wasm_fiber::asyncify_stop_unwind() };
            Some(crate::arch::wasm_get_shadow_sp())
        } else {
            None
        };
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
    // SAFETY: Restoring main domain's initial linear shadow-stack pointer before process exit.
    unsafe { crate::arch::wasm_set_shadow_sp(initial_sp) };
    outcome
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
            let msg = format_uncaught_exception(bucket);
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
    // SAFETY: Inspecting live `EXN_PACKET_TAG_BYTE` packet.
    let hdr = unsafe { bucket.read_header().ok()? };
    if (hdr.tag, hdr.wosize_words) != (BlockTag::Structured(EXN_PACKET_TAG_BYTE), 3) {
        return None;
    }
    // SAFETY: `wosize_words == 3` verified above.
    let name_rv = unsafe { bucket.read_field(2).ok()? };
    // SAFETY: Field 2 of `EXN_PACKET_TAG_BYTE` packet is a `String_tag` block.
    let name_bytes = unsafe { name_rv.string_bytes().ok()? };
    if name_bytes != b"__olang_sys_exit" {
        return None;
    }
    // SAFETY: Field 0 holds the tagged exit code.
    let code_rv = unsafe { bucket.read_field(0).ok()? };
    let raw = code_rv.to_int63().ok()?.raw();
    Some(i32::try_from(raw).unwrap_or(1))
}

/// Extracts argument `idx` from `params`, returning `RuntimeValue::UNIT` if out of bounds.
///
/// # Arguments
/// * `params` - Raw `i64` parameter slice.
/// * `idx` - 0-based parameter index.
///
/// # Returns
/// Decoded [`RuntimeValue`].
fn arg_rv(params: &[i64], idx: usize) -> RuntimeValue {
    RuntimeValue::from_raw(params.get(idx).copied().unwrap_or(1).cast_unsigned())
}

/// Reads an untagged `i64` from `params[idx]`.
///
/// # Arguments
/// * `params` - Raw `i64` parameter slice.
/// * `idx` - 0-based parameter index.
///
/// # Returns
/// Untagged 63-bit integer widened to `i64`.
fn arg_i64(params: &[i64], idx: usize) -> i64 {
    arg_rv(params, idx).to_int63().map_or(0, OcamlInt63::raw)
}

/// Reads an unboxed `f64` from boxed `Double_tag` `params[idx]`.
///
/// # Arguments
/// * `params` - Raw `i64` parameter slice.
/// * `idx` - 0-based parameter index.
///
/// # Returns
/// Unboxed `f64`.
fn arg_f64(params: &[i64], idx: usize) -> f64 {
    let rv = arg_rv(params, idx);
    // SAFETY: Caller passes a live `Double_tag` block for float primitives.
    or_raise_invalid_arg(unsafe { rv.read_double() })
}

/// Boxes an `f64` on the heap as `Double_tag` (`253`).
///
/// # Arguments
/// * `val` - Unboxed `f64`.
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits.
fn box_f64(val: f64) -> i64 {
    // SAFETY: Delegating to `caml_copy_double`.
    from_c_val(unsafe { super::caml_copy_double(val) })
        .raw()
        .cast_signed()
}

/// Allocates an OCaml `String_tag` block on the non-moving major heap initialized from `bytes`.
///
/// # Arguments
/// * `bytes` - Source byte slice.
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits.
fn alloc_str_bits(bytes: &[u8]) -> i64 {
    let rv = or_raise_invalid_arg(with_global_inner(|inner| {
        inner.major_heap.alloc_string(bytes)
    }));
    rv.raw().cast_signed()
}

/// Allocates an OCaml `String_tag` block in the young nursery (falling back to major heap for large strings).
///
/// # Arguments
/// * `bytes` - Source byte slice.
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits.
fn alloc_young_str_bits(bytes: &[u8]) -> i64 {
    let wosize_words = (bytes.len() / 8).saturating_add(1);
    let rv = or_raise_invalid_arg(alloc_block_internal(
        wosize_words,
        BlockTag::String.to_byte(),
        AllocTarget::YoungPreferred,
    ));
    // SAFETY: `rv` was freshly allocated with `wosize_words` words and `BlockTag::String`.
    or_raise_invalid_arg(unsafe { rv.init_string_bytes(bytes) });
    rv.raw().cast_signed()
}

/// Reads the raw `i64` payload from a 2-word `Custom_tag` (`int64` / `nativeint`) block.
///
/// # Arguments
/// * `rv` - Boxed custom integer [`RuntimeValue`].
///
/// # Returns
/// Payload `i64`.
fn read_custom_i64(rv: RuntimeValue) -> i64 {
    let ptr = or_raise_invalid_arg(rv.as_block_ptr());
    // SAFETY: Word 1 of 2-word `Custom_tag` block stores the 64-bit integer payload.
    unsafe { ptr.add(1).read().cast_signed() }
}

/// Reads the raw `i32` payload from a 2-word `Custom_tag` (`int32`) block.
///
/// # Arguments
/// * `rv` - Boxed `int32` [`RuntimeValue`].
///
/// # Returns
/// Payload `i32`.
fn read_custom_i32(rv: RuntimeValue) -> i32 {
    let ptr = or_raise_invalid_arg(rv.as_block_ptr());
    // SAFETY: Word 1 of 2-word `Custom_tag` block stores the 32-bit integer payload.
    unsafe { ptr.add(1).cast::<i32>().read_unaligned() }
}

/// Boxes an `i64` into an OCaml `int64` `Custom_tag` block.
///
/// # Arguments
/// * `v` - Raw `i64`.
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits.
fn box_i64(v: i64) -> i64 {
    let rv = or_raise_invalid_arg(with_global_inner(|inner| {
        alloc_boxed_int64(&mut inner.major_heap, v)
    }));
    rv.raw().cast_signed()
}

/// Boxes an `i32` into an OCaml `int32` `Custom_tag` block.
///
/// # Arguments
/// * `v` - Raw `i32`.
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits.
fn box_i32(v: i32) -> i64 {
    let rv = or_raise_invalid_arg(with_global_inner(|inner| {
        alloc_boxed_int32(&mut inner.major_heap, v)
    }));
    rv.raw().cast_signed()
}

/// Boxes an `i64` into an OCaml `nativeint` `Custom_tag` block.
///
/// # Arguments
/// * `v` - Raw `i64`.
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits.
fn box_nativeint(v: i64) -> i64 {
    let rv = or_raise_invalid_arg(with_global_inner(|inner| {
        alloc_boxed_nativeint(&mut inner.major_heap, v)
    }));
    rv.raw().cast_signed()
}

/// Flushes buffered bytes on channel `ch_id` (`1` -> stdout, `2` -> stderr, or owned `File`).
///
/// # Arguments
/// * `ch_id` - Channel handle integer.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on underlying OS file write/flush error.
fn flush_channel_by_id(ch_id: i64) -> OlangResult<()> {
    let Some(res) = with_channel_mut(ch_id, |ch| -> OlangResult<Option<(i64, Vec<u8>)>> {
        if ch.write_buf.is_empty() {
            return Ok(None);
        }
        let data = core::mem::take(&mut ch.write_buf);
        if let Some(ref mut f) = ch.file {
            f.write_all(&data)
                .and_then(|()| f.flush())
                .map_err(|e| OlangError::RuntimeFault {
                    subsystem: "io",
                    reason: e.to_string(),
                })?;
            return Ok(None);
        }
        Ok(Some((ch.fd, data)))
    }) else {
        return Ok(());
    };
    let pending = res?;
    if let Some((fd, data)) = pending {
        if let Some(host_io) = crate::ports::active_wasm_host_io_port() {
            let host_fd = if fd == 2 { 2 } else { 1 };
            host_io.write_stream(host_fd, &data)?;
        } else if fd == 2 {
            let _ = std::io::stderr()
                .write_all(&data)
                .and_then(|()| std::io::stderr().flush());
        } else {
            let _ = std::io::stdout()
                .write_all(&data)
                .and_then(|()| std::io::stdout().flush());
        }
    }
    Ok(())
}

/// Dispatches comparison and 63-bit integer `%...` intrinsics.
///
/// # Arguments
/// * `prim` - Intrinsic name starting with `'%'`.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
fn dispatch_percent_int_and_cmp(prim: &str, params: &[i64]) -> Option<i64> {
    let out: RuntimeValue = match prim {
        "%identity" | "%opaque" | "%obj_magic" => arg_rv(params, 0),
        "%ignore" => RuntimeValue::UNIT,
        "%boolnot" => RuntimeValue::from_bool(arg_i64(params, 0) == 0),
        "%eq" => RuntimeValue::from_bool(arg_rv(params, 0) == arg_rv(params, 1)),
        "%noteq" => RuntimeValue::from_bool(arg_rv(params, 0) != arg_rv(params, 1)),
        "%equal" | "%notequal" | "%lessthan" | "%lessequal" | "%greaterthan" | "%greaterequal"
        | "%compare" => eval_structural_cmp_intrinsic(prim, params),
        "%negint" => RuntimeValue::from_i64_wrapping(0_i64.wrapping_sub(arg_i64(params, 0))),
        "%addint" => {
            RuntimeValue::from_i64_wrapping(arg_i64(params, 0).wrapping_add(arg_i64(params, 1)))
        }
        "%subint" => {
            RuntimeValue::from_i64_wrapping(arg_i64(params, 0).wrapping_sub(arg_i64(params, 1)))
        }
        "%mulint" => {
            RuntimeValue::from_i64_wrapping(arg_i64(params, 0).wrapping_mul(arg_i64(params, 1)))
        }
        "%divint" | "%modint" => eval_div_mod_intrinsic(prim, params),
        "%andint" => RuntimeValue::from_i64_wrapping(arg_i64(params, 0) & arg_i64(params, 1)),
        "%orint" => RuntimeValue::from_i64_wrapping(arg_i64(params, 0) | arg_i64(params, 1)),
        "%xorint" => RuntimeValue::from_i64_wrapping(arg_i64(params, 0) ^ arg_i64(params, 1)),
        "%lslint" | "%lsrint" | "%asrint" => eval_shift_int_intrinsic(prim, params),
        _ => return dispatch_percent_mem_and_numeric(prim, params),
    };
    Some(out.raw().cast_signed())
}

/// Evaluates structural comparison `%...` intrinsics.
///
/// # Arguments
/// * `prim` - Comparison intrinsic name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// Tagged boolean or ordering [`RuntimeValue`].
fn eval_structural_cmp_intrinsic(prim: &str, params: &[i64]) -> RuntimeValue {
    let policy = if prim == "%compare" {
        FloatNanPolicy::TotalOrder
    } else {
        FloatNanPolicy::Ieee754
    };
    // SAFETY: Both operands are live OCaml values.
    let ord = or_raise_invalid_arg(unsafe {
        compare_values(arg_rv(params, 0), arg_rv(params, 1), policy)
    });
    match prim {
        "%compare" => RuntimeValue::from_i64_wrapping(ord.to_total_i64()),
        "%equal" => RuntimeValue::from_bool(ord == StructuralOrdering::Equal),
        "%notequal" => RuntimeValue::from_bool(ord != StructuralOrdering::Equal),
        "%lessthan" => RuntimeValue::from_bool(ord == StructuralOrdering::Less),
        "%lessequal" => RuntimeValue::from_bool(matches!(
            ord,
            StructuralOrdering::Less | StructuralOrdering::Equal
        )),
        "%greaterthan" => RuntimeValue::from_bool(ord == StructuralOrdering::Greater),
        _ => RuntimeValue::from_bool(matches!(
            ord,
            StructuralOrdering::Greater | StructuralOrdering::Equal
        )),
    }
}

/// Evaluates `%divint` and `%modint`, raising `Division_by_zero` on zero divisor.
///
/// # Arguments
/// * `prim` - `"%divint"` or `"%modint"`.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// Tagged quotient or remainder [`RuntimeValue`].
fn eval_div_mod_intrinsic(prim: &str, params: &[i64]) -> RuntimeValue {
    let b = arg_i64(params, 1);
    if b == 0 {
        let pkt = alloc_exn_packet_named("Division_by_zero", &[]);
        // SAFETY: Unwinding `Division_by_zero` across active trap.
        unsafe { raise_raw_bucket_noreturn(pkt.raw()) };
    }
    let a = arg_i64(params, 0);
    let r = if prim == "%divint" {
        a.checked_div(b).unwrap_or(a)
    } else {
        a.checked_rem(b).unwrap_or(0)
    };
    RuntimeValue::from_i64_wrapping(r)
}

/// Evaluates `%lslint`, `%lsrint`, and `%asrint` on 63-bit signed integers.
///
/// # Arguments
/// * `prim` - Shift intrinsic name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// Tagged shifted [`RuntimeValue`].
fn eval_shift_int_intrinsic(prim: &str, params: &[i64]) -> RuntimeValue {
    let sh = u32::try_from(arg_i64(params, 1) & 63).unwrap_or(0);
    match prim {
        "%lslint" => RuntimeValue::from_i64_wrapping(arg_i64(params, 0).wrapping_shl(sh)),
        "%lsrint" => {
            let u = (arg_i64(params, 0).cast_unsigned() & ((1_u64 << 63) - 1)) >> sh;
            RuntimeValue::from_i64_wrapping(u.cast_signed())
        }
        _ => RuntimeValue::from_i64_wrapping(arg_i64(params, 0).wrapping_shr(sh)),
    }
}

/// Dispatches block field, exception raise, float, and boxed-int `%...` intrinsics.
///
/// # Arguments
/// * `prim` - Intrinsic name starting with `'%'`.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
fn dispatch_percent_mem_and_numeric(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "%field0" | "%obj_field" => {
            let idx = if prim == "%field0" {
                0
            } else {
                usize::try_from(arg_i64(params, 1).max(0)).unwrap_or(0)
            };
            // SAFETY: Reading live structured block field.
            let rv = or_raise_invalid_arg(unsafe { arg_rv(params, 0).read_field(idx) });
            Some(rv.raw().cast_signed())
        }
        "%field1" => {
            // SAFETY: Reading field 1 of live pair block.
            let rv = or_raise_invalid_arg(unsafe { arg_rv(params, 0).read_field(1) });
            Some(rv.raw().cast_signed())
        }
        "%setfield0" | "%obj_set_field" => {
            let (idx, val) = if prim == "%setfield0" {
                (0_usize, arg_rv(params, 1))
            } else {
                (
                    usize::try_from(arg_i64(params, 1).max(0)).unwrap_or(0),
                    arg_rv(params, 2),
                )
            };
            let ptr = or_raise_invalid_arg(arg_rv(params, 0).as_block_ptr());
            // SAFETY: Generational write barrier on mutable field `idx`.
            unsafe { super::caml_modify(ptr.add(idx).cast::<super::CamlValue>(), to_c_val(val)) };
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "%makemutable" => {
            let blk = or_raise_invalid_arg(alloc_block_internal(1, 0, AllocTarget::YoungPreferred));
            // SAFETY: 1-word reference block.
            unsafe { write_block_words_unchecked(blk, &[arg_rv(params, 0).raw()]) };
            Some(blk.raw().cast_signed())
        }
        "%raise" | "%raise_notrace" | "%reraise" => {
            // SAFETY: Raising OCaml exception packet across active trap.
            unsafe { raise_raw_bucket_noreturn(arg_rv(params, 0).raw()) }
        }
        "%negfloat" => Some(box_f64(-arg_f64(params, 0))),
        "%absfloat" => Some(box_f64(arg_f64(params, 0).abs())),
        "%addfloat" => Some(box_f64(arg_f64(params, 0) + arg_f64(params, 1))),
        "%subfloat" => Some(box_f64(arg_f64(params, 0) - arg_f64(params, 1))),
        "%mulfloat" => Some(box_f64(arg_f64(params, 0) * arg_f64(params, 1))),
        "%divfloat" => Some(box_f64(arg_f64(params, 0) / arg_f64(params, 1))),
        "%floatofint" => {
            let f = arg_i64(params, 0).to_string().parse::<f64>().unwrap_or(0.0);
            Some(box_f64(f))
        }
        "%intoffloat" => {
            let n = format!("{:.0}", arg_f64(params, 0).trunc())
                .parse::<i64>()
                .unwrap_or(0);
            Some(RuntimeValue::from_i64_wrapping(n).raw().cast_signed())
        }
        _ => dispatch_percent_boxed_int_and_len(prim, params),
    }
}

/// Dispatches boxed integer (`int64`/`int32`/`nativeint`) and length `%...` intrinsics.
///
/// # Arguments
/// * `prim` - Intrinsic name starting with `'%'`.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
fn dispatch_percent_boxed_int_and_len(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "%int64_neg" | "%nativeint_neg" => {
            let v = 0_i64.wrapping_sub(read_custom_i64(arg_rv(params, 0)));
            Some(if prim == "%int64_neg" {
                box_i64(v)
            } else {
                box_nativeint(v)
            })
        }
        "%int64_add" | "%int64_sub" | "%int64_mul" | "%int64_and" | "%int64_or" | "%int64_xor" => {
            let a = read_custom_i64(arg_rv(params, 0));
            let b = read_custom_i64(arg_rv(params, 1));
            let r = match prim {
                "%int64_add" => a.wrapping_add(b),
                "%int64_sub" => a.wrapping_sub(b),
                "%int64_mul" => a.wrapping_mul(b),
                "%int64_and" => a & b,
                "%int64_or" => a | b,
                _ => a ^ b,
            };
            Some(box_i64(r))
        }
        "%int64_div" | "%int64_mod" => {
            let b = read_custom_i64(arg_rv(params, 1));
            if b == 0 {
                let pkt = alloc_exn_packet_named("Division_by_zero", &[]);
                // SAFETY: Raising `Division_by_zero` across active trap.
                unsafe { raise_raw_bucket_noreturn(pkt.raw()) };
            }
            let a = read_custom_i64(arg_rv(params, 0));
            let r = if prim == "%int64_div" {
                a.checked_div(b).unwrap_or(a)
            } else {
                a.checked_rem(b).unwrap_or(0)
            };
            Some(box_i64(r))
        }
        "%int64_lsl" | "%int64_lsr" | "%int64_asr" => {
            let a = read_custom_i64(arg_rv(params, 0));
            let sh = u32::try_from(arg_i64(params, 1) & 63).unwrap_or(0);
            let r = match prim {
                "%int64_lsl" => a.wrapping_shl(sh),
                "%int64_lsr" => (a.cast_unsigned().wrapping_shr(sh)).cast_signed(),
                _ => a.wrapping_shr(sh),
            };
            Some(box_i64(r))
        }
        "%int64_of_int" => Some(box_i64(arg_i64(params, 0))),
        "%int64_to_int" | "%nativeint_to_int" => Some(
            RuntimeValue::from_i64_wrapping(read_custom_i64(arg_rv(params, 0)))
                .raw()
                .cast_signed(),
        ),
        "%int32_of_int" => Some(box_i32(i32::try_from(arg_i64(params, 0)).unwrap_or(0))),
        "%int32_to_int" => Some(
            RuntimeValue::from_i64_wrapping(i64::from(read_custom_i32(arg_rv(params, 0))))
                .raw()
                .cast_signed(),
        ),
        "%nativeint_of_int" => Some(box_nativeint(arg_i64(params, 0))),
        "%string_length" | "%bytes_length" => {
            // SAFETY: Reading byte length of `String_tag` block.
            let len = or_raise_invalid_arg(unsafe { arg_rv(params, 0).string_len() });
            Some(
                RuntimeValue::from_i64_wrapping(i64::try_from(len).unwrap_or(0))
                    .raw()
                    .cast_signed(),
            )
        }
        "%array_length" | "%obj_size" => {
            // SAFETY: Reading `wosize` of live block.
            let hdr = or_raise_invalid_arg(unsafe { arg_rv(params, 0).read_header() });
            Some(
                RuntimeValue::from_i64_wrapping(i64::try_from(hdr.wosize_words).unwrap_or(0))
                    .raw()
                    .cast_signed(),
            )
        }
        _ => None,
    }
}

/// Dispatches `String` and `Bytes` `caml_*` buffer primitives.
///
/// # Arguments
/// * `prim` - C primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
fn dispatch_bytes_and_string_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_ml_string_length" | "caml_ml_bytes_length" => {
            // SAFETY: `params[0]` is a live `String_tag` block.
            let len = or_raise_invalid_arg(unsafe { arg_rv(params, 0).string_len() });
            Some(
                RuntimeValue::from_i64_wrapping(i64::try_from(len).unwrap_or(0))
                    .raw()
                    .cast_signed(),
            )
        }
        "caml_create_bytes" | "caml_create_local_bytes" => {
            let len = usize::try_from(arg_i64(params, 0)).unwrap_or_else(|_| {
                raise_named_with_rust_str("Invalid_argument", "Bytes.create");
            });
            Some(alloc_str_bits(&vec![0_u8; len]))
        }
        "caml_string_of_bytes" | "caml_bytes_of_string" => {
            Some(arg_rv(params, 0).raw().cast_signed())
        }
        "caml_fill_bytes" => {
            let b_rv = arg_rv(params, 0);
            let ofs = usize::try_from(arg_i64(params, 1).max(0)).unwrap_or(0);
            let len = usize::try_from(arg_i64(params, 2).max(0)).unwrap_or(0);
            let [fill_byte, ..] = arg_i64(params, 3).to_le_bytes();
            // SAFETY: `b_rv` is a mutable `String_tag` block.
            let slen = or_raise_invalid_arg(unsafe { b_rv.string_len() });
            let ptr = or_raise_invalid_arg(b_rv.as_block_ptr()).cast::<u8>();
            // SAFETY: `ptr` has `slen` payload bytes.
            let dst = unsafe { core::slice::from_raw_parts_mut(ptr, slen) };
            if let Some(sub) = dst.get_mut(ofs..ofs.saturating_add(len)) {
                sub.fill(fill_byte);
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_blit_string" | "caml_blit_bytes" => {
            blit_bytes_slice(params);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_string_unsafe_get"
        | "caml_bytes_unsafe_get"
        | "caml_string_get"
        | "caml_bytes_get" => {
            let rv = arg_rv(params, 0);
            let idx_i64 = arg_i64(params, 1);
            // SAFETY: `rv` is a live `String_tag` block.
            let bytes = or_raise_invalid_arg(unsafe { rv.string_bytes() });
            let Some(&b) = usize::try_from(idx_i64).ok().and_then(|u| bytes.get(u)) else {
                raise_named_with_rust_str("Invalid_argument", "index out of bounds");
            };
            Some(
                RuntimeValue::from_i64_wrapping(i64::from(b))
                    .raw()
                    .cast_signed(),
            )
        }
        "caml_bytes_unsafe_set" | "caml_bytes_set" => {
            let rv = arg_rv(params, 0);
            let idx_i64 = arg_i64(params, 1);
            let [byte_val, ..] = arg_i64(params, 2).to_le_bytes();
            // SAFETY: `rv` is a mutable `String_tag` block.
            let slen = or_raise_invalid_arg(unsafe { rv.string_len() });
            let ptr = or_raise_invalid_arg(rv.as_block_ptr()).cast::<u8>();
            // SAFETY: `ptr` has `slen` payload bytes.
            let slice = unsafe { core::slice::from_raw_parts_mut(ptr, slen) };
            let Some(slot) = usize::try_from(idx_i64).ok().and_then(|u| slice.get_mut(u)) else {
                raise_named_with_rust_str("Invalid_argument", "index out of bounds");
            };
            *slot = byte_val;
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => dispatch_format_and_parse_prim(prim, params),
    }
}

/// Copies `len` bytes from `params[0][params[1]..]` into `params[2][params[3]..]`.
///
/// # Arguments
/// * `params` - `[src, src_pos, dst, dst_pos, len]`.
fn blit_bytes_slice(params: &[i64]) {
    let src_rv = arg_rv(params, 0);
    let src_pos = usize::try_from(arg_i64(params, 1).max(0)).unwrap_or(0);
    let dst_rv = arg_rv(params, 2);
    let dst_pos = usize::try_from(arg_i64(params, 3).max(0)).unwrap_or(0);
    let len = usize::try_from(arg_i64(params, 4).max(0)).unwrap_or(0);
    // SAFETY: Copying `src` slice to a temporary buffer to support overlapping `Bytes.blit`.
    let src_vec = or_raise_invalid_arg(unsafe { src_rv.string_bytes() })
        .get(src_pos..src_pos.saturating_add(len))
        .unwrap_or_default()
        .to_vec();
    // SAFETY: `dst_rv` is a mutable `String_tag` block.
    let dlen = or_raise_invalid_arg(unsafe { dst_rv.string_len() });
    let dptr = or_raise_invalid_arg(dst_rv.as_block_ptr()).cast::<u8>();
    // SAFETY: `dptr` has `dlen` payload bytes.
    let dst = unsafe { core::slice::from_raw_parts_mut(dptr, dlen) };
    if let Some(target) = dst.get_mut(dst_pos..dst_pos.saturating_add(src_vec.len())) {
        target.copy_from_slice(&src_vec);
    }
}

/// Dispatches integer/float formatting and string-parsing `caml_*` primitives.
///
/// # Arguments
/// * `prim` - C primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
fn dispatch_format_and_parse_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_format_int" | "caml_int64_format" | "caml_int32_format" | "caml_nativeint_format" => {
            // SAFETY: `params[0]` is format string `"%d"` / `"%x"` / `"%X"` / `"%o"` / `"%u"`.
            let fmt_bytes = or_raise_invalid_arg(unsafe { arg_rv(params, 0).string_bytes() });
            let fmt_s = String::from_utf8_lossy(fmt_bytes);
            let n = match prim {
                "caml_format_int" => arg_i64(params, 1),
                "caml_int32_format" => i64::from(read_custom_i32(arg_rv(params, 1))),
                _ => read_custom_i64(arg_rv(params, 1)),
            };
            let formatted = if fmt_s.ends_with('x') {
                format!("{n:x}")
            } else if fmt_s.ends_with('X') {
                format!("{n:X}")
            } else if fmt_s.ends_with('o') {
                format!("{n:o}")
            } else if fmt_s.ends_with('u') {
                format!("{}", n.cast_unsigned())
            } else {
                format!("{n}")
            };
            Some(alloc_young_str_bits(formatted.as_bytes()))
        }
        "caml_int_of_string"
        | "caml_int64_of_string"
        | "caml_int32_of_string"
        | "caml_nativeint_of_string" => {
            // SAFETY: `params[0]` is a live `String_tag` block.
            let s_bytes = or_raise_invalid_arg(unsafe { arg_rv(params, 0).string_bytes() });
            let cleaned: String = String::from_utf8_lossy(s_bytes)
                .trim()
                .chars()
                .filter(|&c| c != '_')
                .collect();
            let parsed = parse_signed_ocaml_int_str(&cleaned).unwrap_or_else(|| {
                raise_named_with_rust_str("Failure", "int_of_string");
            });
            match prim {
                "caml_int_of_string" => {
                    Some(RuntimeValue::from_i64_wrapping(parsed).raw().cast_signed())
                }
                "caml_int32_of_string" => {
                    let v32 = i32::try_from(parsed).unwrap_or_else(|_| {
                        raise_named_with_rust_str("Failure", "Int32.of_string");
                    });
                    Some(box_i32(v32))
                }
                "caml_int64_of_string" => Some(box_i64(parsed)),
                _ => Some(box_nativeint(parsed)),
            }
        }
        "caml_format_float" => {
            let s = format_g12_float(arg_f64(params, 1));
            Some(alloc_young_str_bits(s.as_bytes()))
        }
        "caml_float_of_string" => {
            // SAFETY: `params[0]` is a live `String_tag` block.
            let s_bytes = or_raise_invalid_arg(unsafe { arg_rv(params, 0).string_bytes() });
            let cleaned: String = String::from_utf8_lossy(s_bytes)
                .trim()
                .chars()
                .filter(|&c| c != '_')
                .collect();
            let Ok(v) = cleaned.parse::<f64>() else {
                raise_named_with_rust_str("Failure", "float_of_string");
            };
            Some(box_f64(v))
        }
        _ => None,
    }
}

/// Parses an OCaml decimal/hex/octal/binary integer string into `i64`.
///
/// # Arguments
/// * `cleaned` - Whitespace-trimmed, `_`-stripped string.
///
/// # Returns
/// `Some(i64)` on valid syntax, else `None`.
fn parse_signed_ocaml_int_str(cleaned: &str) -> Option<i64> {
    let (neg, rest) = cleaned
        .strip_prefix('-')
        .map_or((false, cleaned), |r| (true, r));
    let body = rest.strip_prefix('+').unwrap_or(rest);
    let (radix, digits) = match (body.get(..2), body.get(2..)) {
        (Some("0x" | "0X"), Some(d)) => (16, d),
        (Some("0o" | "0O"), Some(d)) => (8, d),
        (Some("0b" | "0B"), Some(d)) => (2, d),
        _ => (10, body),
    };
    let mag = u64::from_str_radix(digits, radix).ok()?;
    Some(if neg {
        0_i64.wrapping_sub(mag.cast_signed())
    } else {
        mag.cast_signed()
    })
}

/// Formats a finite `f64` with `%.12g`-compatible significant digits.
///
/// # Arguments
/// * `x` - Finite IEEE-754 `f64`.
///
/// # Returns
/// Compact decimal or scientific string.
fn format_g12_float(x: f64) -> String {
    if x == 0.0 {
        return if x.is_sign_negative() {
            String::from("-0")
        } else {
            String::from("0")
        };
    }
    let abs = x.abs();
    if (1e-4..1e12).contains(&abs) {
        let s = format!("{x:.12}");
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    } else {
        format!("{x:e}")
    }
}

/// Dispatches IEEE-754 transcendental/bitcast float primitives (`caml_*_float`, `caml_int64_*_float`).
///
/// # Arguments
/// * `prim` - C primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
fn dispatch_float_math_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_int64_float_of_bits" => {
            let bits = read_custom_i64(arg_rv(params, 0)).cast_unsigned();
            Some(box_f64(f64::from_bits(bits)))
        }
        "caml_int64_bits_of_float" => Some(box_i64(arg_f64(params, 0).to_bits().cast_signed())),
        "caml_sqrt_float" => Some(box_f64(arg_f64(params, 0).sqrt())),
        "caml_exp_float" => Some(box_f64(arg_f64(params, 0).exp())),
        "caml_log_float" => Some(box_f64(arg_f64(params, 0).ln())),
        "caml_log10_float" => Some(box_f64(arg_f64(params, 0).log10())),
        "caml_expm1_float" => Some(box_f64(arg_f64(params, 0).exp_m1())),
        "caml_log1p_float" => Some(box_f64(arg_f64(params, 0).ln_1p())),
        "caml_cos_float" => Some(box_f64(arg_f64(params, 0).cos())),
        "caml_sin_float" => Some(box_f64(arg_f64(params, 0).sin())),
        "caml_tan_float" => Some(box_f64(arg_f64(params, 0).tan())),
        "caml_acos_float" => Some(box_f64(arg_f64(params, 0).acos())),
        "caml_asin_float" => Some(box_f64(arg_f64(params, 0).asin())),
        "caml_atan_float" => Some(box_f64(arg_f64(params, 0).atan())),
        "caml_cosh_float" => Some(box_f64(arg_f64(params, 0).cosh())),
        "caml_sinh_float" => Some(box_f64(arg_f64(params, 0).sinh())),
        "caml_tanh_float" => Some(box_f64(arg_f64(params, 0).tanh())),
        "caml_acosh_float" => Some(box_f64(arg_f64(params, 0).acosh())),
        "caml_asinh_float" => Some(box_f64(arg_f64(params, 0).asinh())),
        "caml_atanh_float" => Some(box_f64(arg_f64(params, 0).atanh())),
        "caml_ceil_float" => Some(box_f64(arg_f64(params, 0).ceil())),
        "caml_floor_float" => Some(box_f64(arg_f64(params, 0).floor())),
        "caml_round_float" => Some(box_f64(arg_f64(params, 0).round())),
        "caml_trunc_float" => Some(box_f64(arg_f64(params, 0).trunc())),
        "caml_cbrt_float" => Some(box_f64(arg_f64(params, 0).cbrt())),
        "caml_exp2_float" => Some(box_f64(arg_f64(params, 0).exp2())),
        "caml_log2_float" => Some(box_f64(arg_f64(params, 0).log2())),
        "caml_fma_float" => Some(box_f64(
            arg_f64(params, 0).mul_add(arg_f64(params, 1), arg_f64(params, 2)),
        )),
        "caml_power_float" => Some(box_f64(arg_f64(params, 0).powf(arg_f64(params, 1)))),
        "caml_atan2_float" => Some(box_f64(arg_f64(params, 0).atan2(arg_f64(params, 1)))),
        "caml_hypot_float" => Some(box_f64(arg_f64(params, 0).hypot(arg_f64(params, 1)))),
        "caml_copysign_float" => Some(box_f64(arg_f64(params, 0).copysign(arg_f64(params, 1)))),
        "caml_fmod_float" => Some(box_f64(arg_f64(params, 0) % arg_f64(params, 1))),
        "caml_ldexp_float" => {
            let exp = i32::try_from(arg_i64(params, 1)).unwrap_or(0);
            Some(box_f64(arg_f64(params, 0) * 2.0_f64.powi(exp)))
        }
        "caml_modf_float" => {
            let x = arg_f64(params, 0);
            let f_part = box_f64(x.fract()).cast_unsigned();
            let i_part = box_f64(x.trunc()).cast_unsigned();
            let pair =
                or_raise_invalid_arg(alloc_block_internal(2, 0, AllocTarget::YoungPreferred));
            // SAFETY: 2-word tuple `(fract, trunc)`.
            unsafe { write_block_words_unchecked(pair, &[f_part, i_part]) };
            Some(pair.raw().cast_signed())
        }
        _ => None,
    }
}

#[cfg(windows)]
unsafe extern "C" {
    /// Updates the UCRT text/binary translation mode on standard C file descriptor `fd`.
    fn _setmode(fd: i32, mode: i32) -> i32;
}

/// Flushes `ch_id` and updates its [`ChannelTranslationMode`] (and UCRT `_setmode` on Windows `fd 0..=2`).
///
/// # Arguments
/// * `ch_id` - Target channel handle.
/// * `is_binary` - `true` for [`ChannelTranslationMode::Binary`], `false` for host default text mode.
fn set_channel_binary_mode(ch_id: i64, is_binary: bool) {
    let _ = flush_channel_by_id(ch_id);
    let mode = ChannelTranslationMode::from_binary_flag_on(HostOsType::current_host(), is_binary);
    let _ = with_channel_mut(ch_id, |ch| {
        ch.translation = mode;
    });
    #[cfg(windows)]
    if (0..=2).contains(&ch_id) {
        let ucrt_flag = if is_binary { 0x8000 } else { 0x4000 };
        let fd_i32 = i32::try_from(ch_id).unwrap_or(0);
        // SAFETY: `fd_i32` is a standard CRT descriptor `0..=2` and `ucrt_flag` is `_O_BINARY` or `_O_TEXT`.
        let _ = unsafe { _setmode(fd_i32, ucrt_flag) };
    }
}

/// Dispatches buffered output channel (`caml_ml_*`) primitives.
///
/// # Arguments
/// * `prim` - C primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
fn dispatch_channel_out_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_ml_open_descriptor_in" | "caml_ml_open_descriptor_out" => {
            let fd = arg_i64(params, 0);
            let is_output = if prim == "caml_ml_open_descriptor_out" {
                ChannelKind::Output
            } else {
                ChannelKind::Input
            };
            let handle = with_channels_write(|channels| {
                channels.entry(fd).or_insert_with(|| {
                    Arc::new(Mutex::new(RuntimeChannel {
                        fd,
                        file: None,
                        write_buf: Vec::new(),
                        is_output,
                        state: ChannelLifecycle::Open,
                        translation: HostOsType::current_host().default_channel_translation(),
                        stashed_byte: None,
                    }))
                });
                fd
            });
            Some(RuntimeValue::from_i64_wrapping(handle).raw().cast_signed())
        }
        "caml_ml_out_channels_list" => Some(build_open_out_channels_list()),
        "caml_ml_flush" => {
            if let Err(err) = flush_channel_by_id(arg_i64(params, 0)) {
                raise_named_with_rust_str("Sys_error", &err.to_string());
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_ml_output_char" => {
            let ch_id = arg_i64(params, 0);
            let [byte_val, ..] = arg_i64(params, 1).to_le_bytes();
            let _ = with_channel_mut(ch_id, |ch| {
                ch.translation
                    .encode_output_byte(byte_val, &mut ch.write_buf);
            });
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_ml_output" | "caml_ml_output_bytes" => {
            let ch_id = arg_i64(params, 0);
            let pos = usize::try_from(arg_i64(params, 2).max(0)).unwrap_or(0);
            let len = usize::try_from(arg_i64(params, 3).max(0)).unwrap_or(0);
            // SAFETY: `params[1]` is a live `String_tag` block.
            let data = or_raise_invalid_arg(unsafe { arg_rv(params, 1).string_bytes() })
                .get(pos..pos.saturating_add(len))
                .unwrap_or_default()
                .to_vec();
            let _ = with_channel_mut(ch_id, |ch| {
                ch.translation.encode_output_slice(&data, &mut ch.write_buf);
            });
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_ml_close_channel" => {
            let ch_id = arg_i64(params, 0);
            let _ = flush_channel_by_id(ch_id);
            let _ = with_channel_mut(ch_id, |ch| {
                ch.file = None;
                ch.state = ChannelLifecycle::Closed;
            });
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_ml_set_binary_mode" => {
            set_channel_binary_mode(arg_i64(params, 0), arg_i64(params, 1) != 0);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_sys_open" => Some(sys_open_file_channel(params)),
        "caml_ml_input" | "caml_ml_input_char" | "caml_ml_input_scan_line_full" => {
            Some(dispatch_file_read_prim(prim, params))
        }
        "caml_ml_pos_in"
        | "caml_ml_pos_out"
        | "caml_ml_seek_in"
        | "caml_ml_seek_out"
        | "caml_ml_channel_size" => Some(dispatch_file_seek_prim(prim, params)),
        "caml_sys_exit" => {
            let code_rv = RuntimeValue::from_i64_wrapping(arg_i64(params, 0));
            let pkt = alloc_exn_packet_named("__olang_sys_exit", &[code_rv.raw()]);
            // SAFETY: Unwinding synthetic process-exit packet to `olang_rt_run_main`.
            unsafe { raise_raw_bucket_noreturn(pkt.raw()) }
        }
        _ => dispatch_sys_env_prim(prim, params),
    }
}

/// Collects all open output channel handle IDs currently registered in `channels`.
///
/// # Returns
/// Ordered `Vec<i64>` of open output channel handles.
fn open_output_channel_ids() -> Vec<i64> {
    with_channels_read(|channels| {
        channels
            .iter()
            .filter(|(_, ch_mtx)| {
                let ch = ch_mtx
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                ch.is_output == ChannelKind::Output && ch.state == ChannelLifecycle::Open
            })
            .map(|(&id, _)| id)
            .collect()
    })
}

/// Constructs an OCaml cons-list of all open output channel handles.
///
/// # Returns
/// Raw `i64` list head word.
fn build_open_out_channels_list() -> i64 {
    let ids = open_output_channel_ids();
    let mut list = RuntimeValue::from_i64_wrapping(0);
    for id in ids.into_iter().rev() {
        let cell = or_raise_invalid_arg(alloc_block_internal(2, 0, AllocTarget::YoungPreferred));
        let hd = RuntimeValue::from_i64_wrapping(id);
        // SAFETY: 2-word cons cell `[hd, list]`.
        unsafe { write_block_words_unchecked(cell, &[hd.raw(), list.raw()]) };
        list = cell;
    }
    list.raw().cast_signed()
}

/// Opens a host file according to OCaml `open_flag list` (`caml_sys_open`).
///
/// # Arguments
/// * `params` - `[path_str, flag_list, perm]`.
///
/// # Returns
/// Tagged synthetic descriptor ID (`>= 100`).
fn sys_open_file_channel(params: &[i64]) -> i64 {
    // SAFETY: `params[0]` is a live `String_tag` path.
    let path_bytes = or_raise_invalid_arg(unsafe { arg_rv(params, 0).string_bytes() });
    let path_str = String::from_utf8_lossy(path_bytes).into_owned();
    let mut flags = arg_rv(params, 1);
    let mut opts = OpenOptions::new();
    let mut is_out = ChannelKind::Input;
    let mut translation = HostOsType::current_host().default_channel_translation();
    while flags.is_block() {
        // SAFETY: Cons cell `[hd, tl]`.
        let ord = unsafe { flags.read_field(0) }
            .ok()
            .and_then(|v| v.to_int63().ok())
            .map_or(0, OcamlInt63::raw);
        // SAFETY: Cons cell `[hd, tl]`.
        flags = unsafe { flags.read_field(1) }.unwrap_or(RuntimeValue::UNIT);
        match ord {
            0 => {
                opts.read(true);
            }
            1 => {
                opts.write(true);
                is_out = ChannelKind::Output;
            }
            2 => {
                opts.append(true);
                is_out = ChannelKind::Output;
            }
            3 => {
                opts.create(true);
            }
            4 => {
                opts.truncate(true);
            }
            5 => {
                opts.create_new(true);
            }
            6 => {
                translation = ChannelTranslationMode::Binary;
            }
            7 => {
                translation = HostOsType::current_host().default_channel_translation();
            }
            _ => {}
        }
    }
    let Ok(file) = opts.open(&path_str) else {
        raise_named_with_rust_str("Sys_error", &format!("{path_str}: open failed"));
    };
    let id = with_channels_write(|channels| {
        let next_id = channels
            .keys()
            .next_back()
            .copied()
            .unwrap_or(99)
            .max(99)
            .saturating_add(1);
        channels.insert(
            next_id,
            Arc::new(Mutex::new(RuntimeChannel {
                fd: next_id,
                file: Some(file),
                write_buf: Vec::new(),
                is_output: is_out,
                state: ChannelLifecycle::Open,
                translation,
                stashed_byte: None,
            })),
        );
        next_id
    });
    RuntimeValue::from_i64_wrapping(id).raw().cast_signed()
}

/// Executes byte, char, and line reads on a [`RuntimeChannel`].
///
/// # Arguments
/// * `prim` - Input primitive name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// Tagged result word.
fn dispatch_file_read_prim(prim: &str, params: &[i64]) -> i64 {
    let ch_id = arg_i64(params, 0);
    match prim {
        "caml_ml_input" => {
            let dst_rv = arg_rv(params, 1);
            let pos = usize::try_from(arg_i64(params, 2).max(0)).unwrap_or(0);
            let len = usize::try_from(arg_i64(params, 3).max(0)).unwrap_or(0);
            let mut tmp = vec![0_u8; len];
            let got = with_channel_mut(ch_id, |c| {
                let mode = c.translation;
                let stashed = &mut c.stashed_byte;
                c.file
                    .as_mut()
                    .map_or(0, |f| mode.read_translated_into(f, stashed, &mut tmp))
            })
            .unwrap_or(0);
            // SAFETY: `dst_rv` is a mutable `String_tag` block.
            let dlen = or_raise_invalid_arg(unsafe { dst_rv.string_len() });
            let dptr = or_raise_invalid_arg(dst_rv.as_block_ptr()).cast::<u8>();
            // SAFETY: `dptr` has `dlen` payload bytes.
            let dst = unsafe { core::slice::from_raw_parts_mut(dptr, dlen) };
            if let (Some(src), Some(tgt)) =
                (tmp.get(..got), dst.get_mut(pos..pos.saturating_add(got)))
            {
                tgt.copy_from_slice(src);
            }
            RuntimeValue::from_i64_wrapping(i64::try_from(got).unwrap_or(0))
                .raw()
                .cast_signed()
        }
        "caml_ml_input_char" => {
            let byte_opt = with_channel_mut(ch_id, |c| {
                let mode = c.translation;
                let stashed = &mut c.stashed_byte;
                c.file
                    .as_mut()
                    .and_then(|f| mode.read_translated_byte(f, stashed))
            })
            .flatten();
            let Some(ch_byte) = byte_opt else {
                let pkt = alloc_exn_packet_named("End_of_file", &[]);
                // SAFETY: Raising `End_of_file` across active trap.
                unsafe { raise_raw_bucket_noreturn(pkt.raw()) };
            };
            RuntimeValue::from_i64_wrapping(i64::from(ch_byte))
                .raw()
                .cast_signed()
        }
        _ => read_channel_line(ch_id),
    }
}

/// Reads a single LF/CRLF-terminated line from `ch_id` (`caml_ml_input_scan_line_full`).
///
/// # Arguments
/// * `ch_id` - Input channel handle.
///
/// # Returns
/// Allocated `String_tag` line word.
fn read_channel_line(ch_id: i64) -> i64 {
    let mut line = Vec::new();
    let mut one = [0_u8; 1];
    let mut any = false;
    loop {
        let got = with_channel_mut(ch_id, |c| {
            c.file
                .as_mut()
                .and_then(|f| f.read(&mut one).ok())
                .unwrap_or(0)
        })
        .unwrap_or(0);
        if got == 0 {
            break;
        }
        any = true;
        if one[0] == b'\n' {
            break;
        }
        if one[0] != b'\r' {
            line.push(one[0]);
        }
    }
    if !any {
        let pkt = alloc_exn_packet_named("End_of_file", &[]);
        // SAFETY: Raising `End_of_file` across active trap.
        unsafe { raise_raw_bucket_noreturn(pkt.raw()) };
    }
    alloc_str_bits(&line)
}

/// Executes seek, stream position, and file size operations on a [`RuntimeChannel`].
///
/// # Arguments
/// * `prim` - Channel position primitive name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// Tagged result word.
fn dispatch_file_seek_prim(prim: &str, params: &[i64]) -> i64 {
    let ch_id = arg_i64(params, 0);
    let _ = flush_channel_by_id(ch_id);
    match prim {
        "caml_ml_seek_in" | "caml_ml_seek_out" => {
            let pos = u64::try_from(arg_i64(params, 1).max(0)).unwrap_or(0);
            let _ = with_channel_mut(ch_id, |c| {
                c.stashed_byte = None;
                c.file
                    .as_mut()
                    .and_then(|f| f.seek(SeekFrom::Start(pos)).ok())
            });
            RuntimeValue::UNIT.raw().cast_signed()
        }
        "caml_ml_pos_in" | "caml_ml_pos_out" => {
            let pos = with_channel_mut(ch_id, |c| {
                c.file
                    .as_mut()
                    .and_then(|f| f.stream_position().ok())
                    .unwrap_or(0)
            })
            .unwrap_or(0);
            RuntimeValue::from_i64_wrapping(i64::try_from(pos).unwrap_or(0))
                .raw()
                .cast_signed()
        }
        _ => {
            let sz = with_channel_mut(ch_id, |c| {
                c.file
                    .as_ref()
                    .and_then(|f| f.metadata().ok())
                    .map_or(0, |m| m.len())
            })
            .unwrap_or(0);
            RuntimeValue::from_i64_wrapping(i64::try_from(sz).unwrap_or(0))
                .raw()
                .cast_signed()
        }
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
fn dispatch_sys_env_prim(prim: &str, params: &[i64]) -> Option<i64> {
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
            let cwd = std::env::current_dir().unwrap_or_default();
            Some(alloc_str_bits(cwd.to_string_lossy().as_bytes()))
        }
        _ => dispatch_gc_obj_domain_prim(prim, params),
    }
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
        "caml_record_backtrace" => Some(RuntimeValue::UNIT.raw().cast_signed()),
        "caml_backtrace_status" => Some(RuntimeValue::FALSE.raw().cast_signed()),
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
    let sp_anchor: u64 = 0;
    let caller_sp = (&raw const sp_anchor).addr();
    // SAFETY: Delegating to non-inlined implementation with `caller_sp` anchored at the OCaml boundary.
    unsafe { olang_rt_stdlib_prim_inner(prim_str_bits, num_args, arg_ptr, caller_sp) }
}

/// Non-inlined body of [`olang_rt_stdlib_prim`] so Rust locals and callee-saved register spills
/// reside strictly below `caller_sp` during conservative stack GC scans.
///
/// # Arguments
/// * `prim_str_bits` - `String_tag` block naming the primitive.
/// * `num_args` - Number of `i64` words at `arg_ptr`.
/// * `arg_ptr` - Argument array pointer.
/// * `caller_sp` - Stack pointer captured at the OCaml-to-Rust entry boundary.
///
/// # Returns
/// Resulting OCaml `RuntimeValue` bits.
///
/// # Safety
/// Caller must pass a valid `String_tag` block and `num_args` readable `i64` words at `arg_ptr`.
#[inline(never)]
unsafe fn olang_rt_stdlib_prim_inner(
    prim_str_bits: i64,
    num_args: i64,
    arg_ptr: *const i64,
    caller_sp: usize,
) -> i64 {
    let name_rv = RuntimeValue::from_raw(prim_str_bits.cast_unsigned());
    // SAFETY: `name_rv` is a static or heap `String_tag` block naming the primitive.
    let prim_bytes = or_raise_invalid_arg(unsafe { name_rv.string_bytes() });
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
            super::concurrency_and_gc::dispatch_concurrency_gc_sys_prim(&prim, params, caller_sp)
        })
    {
        return res;
    }
    raise_named_with_rust_str(
        "Failure",
        &format!("unsupported runtime primitive '{prim}'"),
    )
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
    super::concurrency_and_gc::make_vect_from_raw(len_bits, init_bits, (&raw const anchor).addr())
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
    super::bigarray::alloc_bigarray_buffer(len).map_or(0, |(p, _)| {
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
        unsafe { super::bigarray::free_bigarray_buffer(raw.cast::<core::ffi::c_void>(), len) };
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
