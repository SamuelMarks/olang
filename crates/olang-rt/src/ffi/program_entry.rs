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
use crate::value::{FORWARD_TAG_BYTE, RuntimeValue};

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
    /// Optional owned [`File`] handle for descriptors opened via `caml_sys_open` or POSIX `fd >= 3`.
    pub(crate) file: Option<File>,
    /// Buffered raw input bytes pre-fetched from `file` in `8 KiB` chunks.
    pub(crate) read_buf: Vec<u8>,
    /// Next unread byte index inside `read_buf` (`0 <= read_pos <= read_buf.len()`).
    pub(crate) read_pos: usize,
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
    /// Whether output writes buffer in `write_buf` (`true`) or flush immediately (`false`).
    pub(crate) buffered: bool,
}

/// Default input read-ahead buffer chunk size (`8192` bytes) for [`BufferedChannelReader`].
const CHANNEL_READ_BUF_BYTES: usize = 8192;

/// Borrowed `8 KiB`-buffered [`std::io::Read`] adapter over a [`RuntimeChannel`]'s `(file, read_buf, read_pos)`.
struct BufferedChannelReader<'a> {
    /// Underlying open [`File`].
    file: &'a mut File,
    /// Channel read-ahead byte buffer.
    buf: &'a mut Vec<u8>,
    /// Read cursor inside `buf`.
    pos: &'a mut usize,
}

impl std::io::Read for BufferedChannelReader<'_> {
    fn read(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
        if *self.pos >= self.buf.len() {
            self.buf.clear();
            *self.pos = 0;
            if dst.len() >= CHANNEL_READ_BUF_BYTES {
                return self.file.read(dst);
            }
            let mut chunk = [0_u8; CHANNEL_READ_BUF_BYTES];
            let got = self.file.read(&mut chunk)?;
            self.buf
                .extend_from_slice(chunk.get(..got).unwrap_or_default());
            if got == 0 {
                return Ok(0);
            }
        }
        let avail = self.buf.len().saturating_sub(*self.pos).min(dst.len());
        for (slot, &byte) in dst
            .iter_mut()
            .zip(self.buf.iter().skip(*self.pos))
            .take(avail)
        {
            *slot = byte;
        }
        *self.pos = self.pos.saturating_add(avail);
        Ok(avail)
    }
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
    // SAFETY: Restoring main domain's initial linear shadow-stack pointer before process exit.
    unsafe { crate::arch::wasm_set_shadow_sp(initial_sp) };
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
        "%floatofint" => Some(box_f64(super::numeric_prims::i64_to_f64(arg_i64(
            params, 0,
        )))),
        "%intoffloat" => {
            let n = super::numeric_prims::f64_trunc_to_i64(arg_f64(params, 0));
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
        _ => super::numeric_prims::dispatch_percent_int32_and_nativeint(prim, params),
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
            // SAFETY: `params[0]` is a live `String_tag` format specification.
            let fmt_bytes = or_raise_invalid_arg(unsafe { arg_rv(params, 0).string_bytes() });
            let fmt_s = String::from_utf8_lossy(fmt_bytes);
            let (n, bit_width) = match prim {
                "caml_format_int" => (arg_i64(params, 1), 63_u32),
                "caml_int32_format" => (i64::from(read_custom_i32(arg_rv(params, 1))), 32_u32),
                _ => (read_custom_i64(arg_rv(params, 1)), 64_u32),
            };
            let formatted = super::unix_ops::format_ocaml_int_spec(&fmt_s, n, bit_width);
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
            // SAFETY: `params[0]` is a live `String_tag` float format specification.
            let fmt_bytes = or_raise_invalid_arg(unsafe { arg_rv(params, 0).string_bytes() });
            let fmt_s = String::from_utf8_lossy(fmt_bytes);
            let s = super::unix_ops::format_ocaml_float_spec(&fmt_s, arg_f64(params, 1));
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
        _ => super::numeric_prims::dispatch_extended_float_and_boxed_int_prim(prim, params),
    }
}

#[cfg(windows)]
unsafe extern "C" {
    /// Updates the UCRT text/binary translation mode on standard C file descriptor `fd`.
    fn _setmode(fd: i32, mode: i32) -> i32;
}

/// Overrides the [`ChannelTranslationMode`] of open channel `ch_id` directly (used by cross-OS CRLF tests).
///
/// # Arguments
/// * `ch_id` - Target channel handle ID.
/// * `mode` - Desired [`ChannelTranslationMode`].
pub fn set_channel_translation_mode(ch_id: i64, mode: ChannelTranslationMode) {
    let _ = with_channel_mut(ch_id, |ch| {
        ch.translation = mode;
    });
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
/// Appends raw or CRLF-translated output bytes to `ch_id`, flushing immediately if unbuffered.
///
/// # Arguments
/// * `ch_id` - Output channel handle ID.
/// * `raw_mode` - `true` to append `bytes` verbatim (`output_int`), `false` to apply channel CRLF translation.
/// * `bytes` - Payload bytes to write.
///
/// # Returns
/// `Val_unit` encoded as `i64`.
fn append_channel_output_bytes(ch_id: i64, raw_mode: bool, bytes: &[u8]) -> i64 {
    let unbuf = with_channel_mut(ch_id, |ch| {
        if raw_mode {
            ch.write_buf.extend_from_slice(bytes);
        } else {
            ch.translation.encode_output_slice(bytes, &mut ch.write_buf);
        }
        !ch.buffered
    })
    .unwrap_or(false);
    if unbuf && let Err(err) = flush_channel_by_id(ch_id) {
        raise_named_with_rust_str("Sys_error", &err.to_string());
    }
    RuntimeValue::UNIT.raw().cast_signed()
}

/// Dispatches channel I/O and `Sys.exit` primitives (`caml_ml_*`, `caml_sys_open`, `caml_sys_exit`).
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
            let handle = open_descriptor_channel(fd, is_output);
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
            let [byte_val, ..] = arg_i64(params, 1).to_le_bytes();
            Some(append_channel_output_bytes(
                arg_i64(params, 0),
                false,
                &[byte_val],
            ))
        }
        "caml_ml_output" | "caml_ml_output_bytes" => {
            let pos = usize::try_from(arg_i64(params, 2).max(0)).unwrap_or(0);
            let len = usize::try_from(arg_i64(params, 3).max(0)).unwrap_or(0);
            // SAFETY: `params[1]` is a live `String_tag` block.
            let data = or_raise_invalid_arg(unsafe { arg_rv(params, 1).string_bytes() })
                .get(pos..pos.saturating_add(len))
                .unwrap_or_default()
                .to_vec();
            Some(append_channel_output_bytes(
                arg_i64(params, 0),
                false,
                &data,
            ))
        }
        "caml_ml_output_int" => {
            let [b0, b1, b2, b3, ..] = arg_i64(params, 1).to_le_bytes();
            let be = i32::from_le_bytes([b0, b1, b2, b3]).to_be_bytes();
            Some(append_channel_output_bytes(arg_i64(params, 0), true, &be))
        }
        "caml_ml_close_channel" => {
            let ch_id = arg_i64(params, 0);
            let _ = flush_channel_by_id(ch_id);
            let _ = with_channel_mut(ch_id, |ch| {
                ch.file = None;
                ch.read_buf.clear();
                ch.read_pos = 0;
                ch.state = ChannelLifecycle::Closed;
            });
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_ml_set_binary_mode" => {
            set_channel_binary_mode(arg_i64(params, 0), arg_i64(params, 1) != 0);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_sys_open" => Some(sys_open_file_channel(params)),
        "caml_ml_input"
        | "caml_ml_input_char"
        | "caml_ml_input_int"
        | "caml_ml_input_scan_line_full" => Some(dispatch_file_read_prim(prim, params)),
        "caml_ml_pos_in"
        | "caml_ml_pos_out"
        | "caml_ml_seek_in"
        | "caml_ml_seek_out"
        | "caml_ml_channel_size"
        | "caml_ml_pos_in_64"
        | "caml_ml_pos_out_64"
        | "caml_ml_seek_in_64"
        | "caml_ml_seek_out_64"
        | "caml_ml_channel_size_64" => Some(dispatch_file_seek_prim(prim, params)),
        "caml_sys_exit" => {
            let code_rv = RuntimeValue::from_i64_wrapping(arg_i64(params, 0));
            let pkt = alloc_exn_packet_named("__olang_sys_exit", &[code_rv.raw()]);
            // SAFETY: Unwinding synthetic process-exit packet to `olang_rt_run_main`.
            unsafe { raise_raw_bucket_noreturn(pkt.raw()) }
        }
        _ => dispatch_channel_attr_and_marshal_prim(prim, params)
            .or_else(|| dispatch_sys_env_prim(prim, params)),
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

/// Opens or wraps a descriptor `fd` into a [`RuntimeChannel`] (`caml_ml_open_descriptor_{in,out}`).
///
/// # Arguments
/// * `fd` - Raw OS or synthetic descriptor integer.
/// * `is_output` - Channel direction ([`ChannelKind::Input`] or [`ChannelKind::Output`]).
///
/// # Returns
/// Channel handle key registered in `GlobalFfiRuntime::channels`.
fn open_descriptor_channel(fd: i64, is_output: ChannelKind) -> i64 {
    with_channels_write(|channels| {
        #[cfg(unix)]
        if let Ok(fd_i32) = i32::try_from(fd)
            && (3..10_000).contains(&fd_i32)
            // SAFETY: `libc::fcntl(fd_i32, F_GETFD)` safely probes whether `fd_i32` is a live kernel descriptor.
            && unsafe { libc::fcntl(fd_i32, libc::F_GETFD) } != -1
        {
            use std::os::fd::{AsRawFd as _, FromRawFd as _};
            let already_owned = channels.values().any(|mtx| {
                let g = mtx
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                g.state == ChannelLifecycle::Open
                    && g.file.as_ref().is_some_and(|f| f.as_raw_fd() == fd_i32)
            });
            let adopt_fd = if already_owned {
                // SAFETY: Duplicating live OS descriptor so bidirectional `ic` + `oc` never double-close `fd_i32`.
                unsafe { libc::dup(fd_i32) }
            } else {
                fd_i32
            };
            // SAFETY: `adopt_fd >= 0` is uniquely owned by this new `File`.
            let wrapped = (adopt_fd >= 0).then(|| unsafe { File::from_raw_fd(adopt_fd) });
            let next_id = channels
                .keys()
                .next_back()
                .copied()
                .unwrap_or(9_999)
                .max(9_999)
                .saturating_add(1);
            channels.insert(
                next_id,
                Arc::new(Mutex::new(RuntimeChannel {
                    fd,
                    file: wrapped,
                    read_buf: Vec::new(),
                    read_pos: 0,
                    write_buf: Vec::new(),
                    is_output,
                    state: ChannelLifecycle::Open,
                    translation: HostOsType::current_host().default_channel_translation(),
                    stashed_byte: None,
                    buffered: true,
                })),
            );
            return next_id;
        }
        let entry = channels.entry(fd).or_insert_with(|| {
            Arc::new(Mutex::new(RuntimeChannel {
                fd,
                file: None,
                read_buf: Vec::new(),
                read_pos: 0,
                write_buf: Vec::new(),
                is_output,
                state: ChannelLifecycle::Open,
                translation: HostOsType::current_host().default_channel_translation(),
                stashed_byte: None,
                buffered: true,
            }))
        });
        entry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .state = ChannelLifecycle::Open;
        fd
    })
}

/// Opens a host file according to OCaml `open_flag list` (`caml_sys_open`).
///
/// # Arguments
/// * `params` - `[path_str, flag_list, perm]`.
///
/// # Returns
/// Tagged synthetic descriptor ID (`>= 10_000`).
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
            .unwrap_or(9_999)
            .max(9_999)
            .saturating_add(1);
        #[cfg(unix)]
        let raw_fd = {
            use std::os::fd::AsRawFd as _;
            i64::from(file.as_raw_fd())
        };
        #[cfg(not(unix))]
        let raw_fd = next_id;
        channels.insert(
            next_id,
            Arc::new(Mutex::new(RuntimeChannel {
                fd: raw_fd,
                file: Some(file),
                read_buf: Vec::new(),
                read_pos: 0,
                write_buf: Vec::new(),
                is_output: is_out,
                state: ChannelLifecycle::Open,
                translation,
                stashed_byte: None,
                buffered: true,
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
                let RuntimeChannel {
                    file,
                    read_buf,
                    read_pos,
                    translation,
                    stashed_byte,
                    ..
                } = c;
                file.as_mut().map_or(0, |f| {
                    let mut rdr = BufferedChannelReader {
                        file: f,
                        buf: read_buf,
                        pos: read_pos,
                    };
                    translation.read_translated_into(&mut rdr, stashed_byte, &mut tmp)
                })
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
                let RuntimeChannel {
                    file,
                    read_buf,
                    read_pos,
                    translation,
                    stashed_byte,
                    ..
                } = c;
                file.as_mut().and_then(|f| {
                    let mut rdr = BufferedChannelReader {
                        file: f,
                        buf: read_buf,
                        pos: read_pos,
                    };
                    translation.read_translated_byte(&mut rdr, stashed_byte)
                })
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
        "caml_ml_input_int" => {
            let mut buf4 = [0_u8; 4];
            let ok = with_channel_mut(ch_id, |c| {
                let RuntimeChannel {
                    file,
                    read_buf,
                    read_pos,
                    ..
                } = c;
                file.as_mut().is_some_and(|f| {
                    let mut rdr = BufferedChannelReader {
                        file: f,
                        buf: read_buf,
                        pos: read_pos,
                    };
                    rdr.read_exact(&mut buf4).is_ok()
                })
            })
            .unwrap_or(false);
            if !ok {
                let pkt = alloc_exn_packet_named("End_of_file", &[]);
                // SAFETY: Raising `End_of_file` across active trap.
                unsafe { raise_raw_bucket_noreturn(pkt.raw()) };
            }
            let val = i64::from(i32::from_be_bytes(buf4));
            RuntimeValue::from_i64_wrapping(val).raw().cast_signed()
        }
        _ => read_channel_line(ch_id),
    }
}

/// Reads a single LF/CRLF-terminated line from `ch_id` using its `8 KiB` buffered reader (`caml_ml_input_scan_line_full`).
///
/// # Arguments
/// * `ch_id` - Input channel handle.
///
/// # Returns
/// Allocated `String_tag` line word.
fn read_channel_line(ch_id: i64) -> i64 {
    let mut line = Vec::new();
    let any = with_channel_mut(ch_id, |c| {
        let Some(ref mut f) = c.file else {
            return false;
        };
        let mut saw_any = false;
        if let Some(stashed) = c.stashed_byte.take() {
            saw_any = true;
            if stashed != b'\r' {
                line.push(stashed);
            }
        }
        loop {
            if c.read_pos >= c.read_buf.len() {
                c.read_buf.clear();
                c.read_pos = 0;
                let mut chunk = [0_u8; CHANNEL_READ_BUF_BYTES];
                let got = f.read(&mut chunk).unwrap_or(0);
                c.read_buf
                    .extend_from_slice(chunk.get(..got).unwrap_or_default());
                if got == 0 {
                    break;
                }
            }
            let avail = c.read_buf.get(c.read_pos..).unwrap_or_default();
            saw_any = true;
            if let Some(nl_rel) = avail.iter().position(|&b| b == b'\n') {
                let seg = avail.get(..nl_rel).unwrap_or_default();
                line.extend(seg.iter().copied().filter(|&b| b != b'\r'));
                c.read_pos = c.read_pos.saturating_add(nl_rel).saturating_add(1);
                break;
            }
            line.extend(avail.iter().copied().filter(|&b| b != b'\r'));
            c.read_pos = c.read_buf.len();
        }
        saw_any
    })
    .unwrap_or(false);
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
        "caml_ml_seek_in" | "caml_ml_seek_out" | "caml_ml_seek_in_64" | "caml_ml_seek_out_64" => {
            let raw_pos = if prim.ends_with("_64") {
                read_custom_i64(arg_rv(params, 1))
            } else {
                arg_i64(params, 1)
            };
            let Ok(pos) = u64::try_from(raw_pos) else {
                raise_named_with_rust_str("Sys_error", "Invalid argument: negative seek offset");
            };
            let ok = with_channel_mut(ch_id, |c| {
                c.stashed_byte = None;
                c.read_buf.clear();
                c.read_pos = 0;
                c.file
                    .as_mut()
                    .is_none_or(|f| f.seek(SeekFrom::Start(pos)).is_ok())
            })
            .unwrap_or(true);
            if !ok {
                raise_named_with_rust_str("Sys_error", "seek failed");
            }
            RuntimeValue::UNIT.raw().cast_signed()
        }
        "caml_ml_pos_in" | "caml_ml_pos_out" | "caml_ml_pos_in_64" | "caml_ml_pos_out_64" => {
            let pos = with_channel_mut(ch_id, |c| {
                let base = c
                    .file
                    .as_mut()
                    .and_then(|f| f.stream_position().ok())
                    .unwrap_or(0);
                if prim.contains("pos_in") {
                    let unread =
                        u64::try_from(c.read_buf.len().saturating_sub(c.read_pos)).unwrap_or(0);
                    base.saturating_sub(unread)
                        .saturating_sub(u64::from(c.stashed_byte.is_some()))
                } else {
                    base.saturating_add(u64::try_from(c.write_buf.len()).unwrap_or(0))
                }
            })
            .unwrap_or(0);
            if prim.ends_with("_64") {
                box_i64(pos.cast_signed())
            } else {
                RuntimeValue::from_i64_wrapping(i64::try_from(pos).unwrap_or(0))
                    .raw()
                    .cast_signed()
            }
        }
        _ => {
            let sz = with_channel_mut(ch_id, |c| {
                c.file
                    .as_ref()
                    .and_then(|f| f.metadata().ok())
                    .map_or(0, |m| m.len())
            })
            .unwrap_or(0);
            if prim.ends_with("_64") {
                box_i64(sz.cast_signed())
            } else {
                RuntimeValue::from_i64_wrapping(i64::try_from(sz).unwrap_or(0))
                    .raw()
                    .cast_signed()
            }
        }
    }
}

/// Extracts `Ok(val)` from an I/O result or raises OCaml `Sys_error` across the active trap.
///
/// # Arguments
/// * `res` - Host I/O result.
///
/// # Returns
/// Unwrapped `T`.
fn unwrap_io_or_sys_error<T>(res: std::io::Result<T>) -> T {
    match res {
        Ok(val) => val,
        Err(err) => raise_named_with_rust_str("Sys_error", &err.to_string()),
    }
}

/// Extracts `Ok(val)` from an [`OlangResult`] or raises OCaml `Failure` across the active trap.
///
/// # Arguments
/// * `res` - Runtime result.
///
/// # Returns
/// Unwrapped `T`.
fn unwrap_or_raise_failure<T>(res: OlangResult<T>) -> T {
    match res {
        Ok(val) => val,
        Err(err) => raise_named_with_rust_str("Failure", &err.to_string()),
    }
}

/// Serializes `val_c` to output channel `chan_c` with `flags_c` (`caml_output_value`).
///
/// # Arguments
/// * `chan_c` - Tagged output channel handle.
/// * `val_c` - Root `CamlValue` to serialize.
/// * `flags_c` - OCaml `extern_flags list`.
///
/// # Returns
/// `Val_unit`.
pub(super) fn marshal_output_value_to_channel(
    chan_c: super::CamlValue,
    val_c: super::CamlValue,
    flags_c: super::CamlValue,
) -> super::CamlValue {
    let ch_id = super::untag_c_int(chan_c);
    // SAFETY: `flags_c` is a live OCaml `extern_flags list`.
    let opts = or_raise_invalid_arg(unsafe {
        super::runtime_ops::parse_marshal_flag_list(from_c_val(flags_c))
    });
    // SAFETY: `val_c` is a live OCaml value.
    let bytes =
        or_raise_invalid_arg(unsafe { crate::marshal::marshal_to_vec(from_c_val(val_c), opts) });
    let Some(unbuf) = with_channel_mut(ch_id, |ch| {
        if ch.state == ChannelLifecycle::Closed {
            return None;
        }
        ch.write_buf.extend_from_slice(&bytes);
        Some(!ch.buffered)
    })
    .flatten() else {
        raise_named_with_rust_str("Sys_error", "output_value: closed or unknown channel");
    };
    if unbuf && let Err(err) = flush_channel_by_id(ch_id) {
        raise_named_with_rust_str("Sys_error", &err.to_string());
    }
    to_c_val(RuntimeValue::UNIT)
}

/// Deserializes one `Marshal` frame from input channel `chan_c` (`caml_input_value`, **`OSEC-2026-23`**).
///
/// # Arguments
/// * `chan_c` - Tagged input channel handle.
///
/// # Returns
/// Reconstructed `CamlValue`.
pub(super) fn marshal_input_value_from_channel(chan_c: super::CamlValue) -> super::CamlValue {
    let ch_id = super::untag_c_int(chan_c);
    let mut hdr_bytes = [0_u8; crate::marshal::MARSHAL_HEADER_BYTES];
    let hdr_ok = with_channel_mut(ch_id, |ch| {
        let RuntimeChannel {
            file,
            read_buf,
            read_pos,
            stashed_byte,
            ..
        } = ch;
        file.as_mut().is_some_and(|f| {
            let mut rdr = BufferedChannelReader {
                file: f,
                buf: read_buf,
                pos: read_pos,
            };
            ChannelTranslationMode::Binary.read_translated_into(
                &mut rdr,
                stashed_byte,
                &mut hdr_bytes,
            ) == crate::marshal::MARSHAL_HEADER_BYTES
        })
    })
    .unwrap_or(false);
    if !hdr_ok {
        let pkt = alloc_exn_packet_named("End_of_file", &[]);
        // SAFETY: Raising `End_of_file` across active trap.
        unsafe { raise_raw_bucket_noreturn(pkt.raw()) };
    }
    let parsed = unwrap_or_raise_failure(crate::marshal::parse_header(&hdr_bytes, 0));
    let mut body = vec![0_u8; parsed.data_len];
    let body_ok = with_channel_mut(ch_id, |ch| {
        let RuntimeChannel {
            file,
            read_buf,
            read_pos,
            ..
        } = ch;
        file.as_mut().is_some_and(|f| {
            let mut rdr = BufferedChannelReader {
                file: f,
                buf: read_buf,
                pos: read_pos,
            };
            rdr.read_exact(&mut body).is_ok()
        })
    })
    .unwrap_or(false);
    if !body_ok {
        drop(body);
        let pkt = alloc_exn_packet_named("End_of_file", &[]);
        // SAFETY: Raising `End_of_file` across active trap.
        unsafe { raise_raw_bucket_noreturn(pkt.raw()) };
    }
    let total_len = crate::marshal::MARSHAL_HEADER_BYTES.saturating_add(parsed.data_len);
    let mut frame = Vec::with_capacity(total_len);
    frame.extend_from_slice(&hdr_bytes);
    frame.extend_from_slice(&body);
    drop(body);
    let decoded = unwrap_or_raise_failure(with_global_inner(|inner| {
        crate::marshal::unmarshal_from_slice(&frame, 0, &mut inner.major_heap)
    }));
    // SAFETY: `decoded` is either immediate (`read_header` returns `Err` -> `0`) or a valid `MajorHeap` block.
    let words = unsafe { decoded.read_header() }.map_or(0, |hdr| hdr.wosize_words);
    super::memprof::maybe_sample_allocation(
        decoded,
        words,
        super::memprof::MemprofAllocGeneration::SharedMajor,
        super::memprof::MemprofAllocSource::Marshal,
    );
    to_c_val(decoded)
}

/// Queries whether descriptor or channel `ch_id` is attached to an interactive terminal (`isatty`).
///
/// # Arguments
/// * `ch_id` - Channel or file descriptor number.
///
/// # Returns
/// `true` if `ch_id` refers to a TTY.
#[must_use]
fn query_channel_isatty(ch_id: i64) -> bool {
    use std::io::IsTerminal as _;
    if let Some(Some(file_tty)) =
        with_channel_mut(ch_id, |ch| ch.file.as_ref().map(File::is_terminal))
    {
        return file_tty;
    }
    match ch_id {
        0 => std::io::stdin().is_terminal(),
        1 => std::io::stdout().is_terminal(),
        2 => std::io::stderr().is_terminal(),
        _ => {
            #[cfg(unix)]
            {
                i32::try_from(ch_id)
                    .ok()
                    .filter(|&fd_i32| (0..100).contains(&fd_i32))
                    // SAFETY: `libc::isatty` is thread-safe for any integer file descriptor.
                    .is_some_and(|fd_i32| unsafe { libc::isatty(fd_i32) } == 1)
            }
            #[cfg(not(unix))]
            {
                false
            }
        }
    }
}

/// Dispatches channel mode/buffering/isatty queries and `Marshal` primitives (`stdlib/{in_channel,out_channel,marshal}.ml`).
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
fn dispatch_channel_attr_and_marshal_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_channel_descriptor" => {
            let arg_fd = arg_i64(params, 0);
            let raw_fd = with_channel_mut(arg_fd, |ch| ch.fd).unwrap_or(arg_fd);
            Some(RuntimeValue::from_i64_wrapping(raw_fd).raw().cast_signed())
        }
        "caml_ml_is_binary_mode" | "caml_ml_binary_mode" => {
            let is_bin = with_channel_mut(arg_i64(params, 0), |ch| {
                ch.translation == ChannelTranslationMode::Binary
            })
            .unwrap_or(true);
            Some(RuntimeValue::from_bool(is_bin).raw().cast_signed())
        }
        "caml_ml_set_buffered" => {
            let ch_id = arg_i64(params, 0);
            let want_buf = arg_i64(params, 1) != 0;
            if !want_buf && let Err(err) = flush_channel_by_id(ch_id) {
                raise_named_with_rust_str("Sys_error", &err.to_string());
            }
            let _ = with_channel_mut(ch_id, |ch| {
                ch.buffered = want_buf;
            });
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_ml_is_buffered" => {
            let is_buf = with_channel_mut(arg_i64(params, 0), |ch| ch.buffered).unwrap_or(true);
            Some(RuntimeValue::from_bool(is_buf).raw().cast_signed())
        }
        "caml_ml_isatty" | "caml_sys_isatty" => {
            let tty = query_channel_isatty(arg_i64(params, 0));
            Some(RuntimeValue::from_bool(tty).raw().cast_signed())
        }
        _ => try_dispatch_optional_marshal_prim(prim, params),
    }
}

/// Dispatches `Marshal` primitives (`stdlib/marshal.ml`) when the `Marshal` subsystem is enabled.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
fn dispatch_marshal_only_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_output_value" => Some(marshal_output_value_to_channel(
            arg_rv(params, 0).raw().cast_signed(),
            arg_rv(params, 1).raw().cast_signed(),
            arg_rv(params, 2).raw().cast_signed(),
        )),
        "caml_input_value" => Some(marshal_input_value_from_channel(
            arg_rv(params, 0).raw().cast_signed(),
        )),
        "caml_output_value_to_bytes" | "caml_output_value_to_string" => {
            // SAFETY: Forwarding live OCaml `value` and `flags` list.
            Some(unsafe {
                super::runtime_ops::caml_output_value_to_bytes(
                    arg_rv(params, 0).raw().cast_signed(),
                    arg_rv(params, 1).raw().cast_signed(),
                )
            })
        }
        "caml_output_value_to_buffer" => {
            // SAFETY: Forwarding live `Bytes` slice and `value`/`flags`.
            Some(unsafe {
                super::runtime_ops::caml_output_value_to_buffer(
                    arg_rv(params, 0).raw().cast_signed(),
                    arg_rv(params, 1).raw().cast_signed(),
                    arg_rv(params, 2).raw().cast_signed(),
                    arg_rv(params, 3).raw().cast_signed(),
                    arg_rv(params, 4).raw().cast_signed(),
                )
            })
        }
        "caml_input_value_from_bytes" | "caml_input_value_from_string" => {
            // SAFETY: Forwarding live `String_tag` buffer and tagged offset.
            Some(unsafe {
                super::runtime_ops::caml_input_value_from_bytes(
                    arg_rv(params, 0).raw().cast_signed(),
                    arg_rv(params, 1).raw().cast_signed(),
                )
            })
        }
        "caml_marshal_data_size" | "caml_marshal_string_data_size" => {
            // SAFETY: Forwarding live `String_tag` buffer and tagged offset.
            Some(unsafe {
                super::runtime_ops::caml_marshal_data_size(
                    arg_rv(params, 0).raw().cast_signed(),
                    arg_rv(params, 1).raw().cast_signed(),
                )
            })
        }
        _ => None,
    }
}

/// Dispatches `caml_eventlog_pause` / `caml_eventlog_resume` when `Runtime_events` is enabled.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `_params` - Unused parameter slice.
///
/// # Returns
/// `Some(Val_unit)` when handled, or `None`.
fn dispatch_runtime_events_ctl_prim(prim: &str, _params: &[i64]) -> Option<i64> {
    match prim {
        "caml_eventlog_pause" => {
            // SAFETY: Safe on any attached mutator domain.
            let _ = unsafe { super::runtime_ops::caml_runtime_events_pause() };
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_eventlog_resume" => {
            // SAFETY: Safe on any attached mutator domain.
            let _ = unsafe { super::runtime_ops::caml_runtime_events_resume() };
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => None,
    }
}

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
pub(super) fn try_dispatch_optional_bigarray_prim(prim: &str, params: &[i64]) -> Option<i64> {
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
pub(super) fn try_dispatch_optional_marshal_prim(prim: &str, params: &[i64]) -> Option<i64> {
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
pub(super) fn try_dispatch_optional_runtime_events_prim(prim: &str, params: &[i64]) -> Option<i64> {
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
pub(super) fn try_dispatch_optional_systhread_prim(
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
    store_prim_hook(&HOOK_UNIX_PRIM, super::unix_ops::dispatch_unix_only_prim);
    let sp_fn: OptionalSpPrimHookFn = super::systhreads::dispatch_systhread_prim;
    // SAFETY: `OptionalSpPrimHookFn` and `*mut ()` share identical pointer width/alignment.
    let sp_ptr: *mut () = unsafe { core::ptr::from_ref(&sp_fn).cast::<*mut ()>().read() };
    HOOK_SYSTHREAD_PRIM.store(sp_ptr, std::sync::atomic::Ordering::Release);
}

/// Enables the optional `Dynlink` FFI dispatcher at program startup.
#[unsafe(no_mangle)]
pub extern "C" fn olang_rt_enable_dynlink_subsys() {
    store_prim_hook(
        &HOOK_DYNLINK_PRIM,
        super::unix_ops::dispatch_dynlink_only_prim,
    );
}

/// Enables the optional `CamlinternalMod` and `CamlinternalOO` FFI dispatchers at program startup.
#[unsafe(no_mangle)]
pub extern "C" fn olang_rt_enable_mod_oo_subsys() {
    store_prim_hook(
        &HOOK_MOD_OO_PRIM,
        super::unix_ops::dispatch_mod_oo_only_prim,
    );
}

/// Enables the optional `Bigarray` FFI dispatcher at program startup.
#[unsafe(no_mangle)]
pub extern "C" fn olang_rt_enable_bigarray_subsys() {
    super::ensure_bigarray_custom_ops_registered();
    store_prim_hook(
        &HOOK_BIGARRAY_PRIM,
        super::bigarray::dispatch_bigarray_stdlib_prim,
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
    super::ensure_runtime_events_mmap_configured();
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
    unsafe { super::caml_release_runtime_system() };
    let status_res = configured.status();
    unsafe { super::caml_acquire_runtime_system() };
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
    let fiber_tag = super::fiber_engine::run_on_domain_c_stack(|| {
        let name_rv = RuntimeValue::from_raw(prim_str_bits.cast_unsigned());
        // SAFETY: `name_rv` is validated on `c_stack`.
        let bytes = or_raise_invalid_arg(unsafe { name_rv.string_bytes() });
        let tag = super::fiber_engine::classify_fiber_stack_prim_tag(bytes);
        if tag != 0 {
            return tag;
        }
        // SAFETY: Executing non-fiber primitive on `c_stack` and writing result to `out_res`.
        unsafe {
            let res = olang_rt_stdlib_prim_inner(bytes, num_args, arg_ptr, out_addr);
            core::ptr::with_exposed_provenance_mut::<i64>(out_addr).write(res);
        }
        0
    });
    if fiber_tag == 0 {
        return out_res;
    }
    // SAFETY: `fiber_tag` is `1..=5` and `arg_ptr` has `num_args` readable words.
    unsafe { super::fiber_engine::dispatch_fiber_stack_prim_by_tag(fiber_tag, num_args, arg_ptr) }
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
    let _mutator = super::ScopedMutatorEntry::enter(caller_sp);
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
pub(crate) fn invoke_stdlib_prim_by_name(prim_name: &str, params: &[i64]) -> i64 {
    olang_rt_enable_all_subsystems();
    super::fiber_engine::run_on_domain_c_stack(|| {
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
