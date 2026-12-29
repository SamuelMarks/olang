// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `ChannelTranslationMode`, `RuntimeChannel`, `BufferedChannelReader`, and buffered channel / `Marshal` I/O.

use crate::ffi::{
    AllocTarget, alloc_block_internal, alloc_exn_packet_named, from_c_val, or_raise_invalid_arg,
    raise_named_with_rust_str, raise_raw_bucket_noreturn, to_c_val, with_channel_mut,
    with_channels_read, with_channels_write, with_global_inner, write_block_words_unchecked,
};
use crate::value::RuntimeValue;
use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::OcamlInt63;
use std::fs::{File, OpenOptions};
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::sync::{Arc, Mutex};

use super::HostOsType;
use super::scalar_and_format_prims::{
    alloc_str_bits, arg_i64, arg_rv, box_i64, dispatch_channel_attr_and_marshal_prim,
    read_custom_i64,
};
use super::sys_and_wasm_aperture::dispatch_sys_env_prim;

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
pub(in crate::ffi) struct RuntimeChannel {
    /// Underlying OS descriptor number (`0` = stdin, `1` = stdout, `2` = stderr, `>= 3` = file).
    pub(in crate::ffi) fd: i64,
    /// Optional owned [`File`] handle for descriptors opened via `caml_sys_open` or POSIX `fd >= 3`.
    pub(in crate::ffi) file: Option<File>,
    /// Buffered raw input bytes pre-fetched from `file` in `8 KiB` chunks.
    pub(in crate::ffi) read_buf: Vec<u8>,
    /// Next unread byte index inside `read_buf` (`0 <= read_pos <= read_buf.len()`).
    pub(in crate::ffi) read_pos: usize,
    /// Pending buffered output bytes flushed by `caml_ml_flush` / `Stdlib.do_at_exit`.
    pub(in crate::ffi) write_buf: Vec<u8>,
    /// Whether this channel is registered in `caml_ml_out_channels_list`.
    pub(in crate::ffi) is_output: ChannelKind,
    /// Whether this channel remains open.
    pub(in crate::ffi) state: ChannelLifecycle,
    /// Binary vs Windows `CRLF` text translation discipline.
    pub(in crate::ffi) translation: ChannelTranslationMode,
    /// Lookahead byte buffered when a standalone `\r` was not followed by `\n` in [`ChannelTranslationMode::TextCrLf`].
    pub(in crate::ffi) stashed_byte: Option<u8>,
    /// Whether output writes buffer in `write_buf` (`true`) or flush immediately (`false`).
    pub(in crate::ffi) buffered: bool,
}

/// Default input read-ahead buffer chunk size (`8192` bytes) for [`BufferedChannelReader`].
const CHANNEL_READ_BUF_BYTES: usize = 8192;

/// Backing byte source for [`BufferedChannelReader`] and [`read_channel_line`].
enum ChannelReadSource<'a> {
    /// Host OS [`File`] handle (`caml_sys_open` or POSIX raw file descriptor).
    HostFile(&'a mut File),
    /// Active virtual file or pipe [`OsDescriptor`](olang_ports::unix_sys::OsDescriptor) in [`Win32UnixBridge`](crate::ffi::unix_ops::unix_ext::Win32UnixBridge).
    Win32BridgeFd(olang_ports::unix_sys::OsDescriptor),
}

impl ChannelReadSource<'_> {
    /// Reads up to `dst.len()` raw bytes from the underlying [`File`] or [`Win32UnixBridge`](crate::ffi::unix_ops::unix_ext::Win32UnixBridge) descriptor.
    ///
    /// # Arguments
    /// * `dst` - Destination byte buffer.
    ///
    /// # Returns
    /// Count of bytes read (`0` at EOF).
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if the underlying read fails.
    fn read_raw(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::HostFile(file) => file.read(dst),
            Self::Win32BridgeFd(desc) => crate::ffi::unix_ops::unix_ext::global_win32_unix_bridge()
                .read_fd(*desc, dst)
                .map_err(std::io::Error::other),
        }
    }
}

impl RuntimeChannel {
    /// Constructs a borrowed [`BufferedChannelReader`] alongside `(translation, stashed_byte)` when `self`
    /// is backed by an open host [`File`] or [`Win32UnixBridge`](crate::ffi::unix_ops::unix_ext::Win32UnixBridge) file/pipe descriptor.
    ///
    /// # Returns
    /// `Some((reader, translation, stashed_byte))` when readable, or `None` when unbacked.
    fn buffered_reader(
        &mut self,
    ) -> Option<(
        BufferedChannelReader<'_>,
        ChannelTranslationMode,
        &mut Option<u8>,
    )> {
        if let Some(ref mut f) = self.file {
            return Some((
                BufferedChannelReader {
                    source: ChannelReadSource::HostFile(f),
                    buf: &mut self.read_buf,
                    pos: &mut self.read_pos,
                },
                self.translation,
                &mut self.stashed_byte,
            ));
        }
        let desc = olang_ports::unix_sys::OsDescriptor::new(self.fd);
        crate::ffi::unix_ops::unix_ext::global_win32_unix_bridge()
            .has_open_io_fd(desc)
            .then_some((
                BufferedChannelReader {
                    source: ChannelReadSource::Win32BridgeFd(desc),
                    buf: &mut self.read_buf,
                    pos: &mut self.read_pos,
                },
                self.translation,
                &mut self.stashed_byte,
            ))
    }
}

/// Borrowed `8 KiB`-buffered [`std::io::Read`] adapter over a [`RuntimeChannel`]'s `(source, read_buf, read_pos)`.
struct BufferedChannelReader<'a> {
    /// Underlying [`ChannelReadSource`].
    source: ChannelReadSource<'a>,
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
                return self.source.read_raw(dst);
            }
            let mut chunk = [0_u8; CHANNEL_READ_BUF_BYTES];
            let got = self.source.read_raw(&mut chunk)?;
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
pub(in crate::ffi) enum ChannelKind {
    /// Input descriptor (`in_channel`).
    Input,
    /// Output descriptor (`out_channel`).
    Output,
}

/// Open/closed lifecycle state of a [`RuntimeChannel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::ffi) enum ChannelLifecycle {
    /// Descriptor is active.
    Open,
    /// Descriptor has been closed via `caml_ml_close_channel`.
    Closed,
}

/// Flushes buffered bytes on channel `ch_id` (`1` -> stdout, `2` -> stderr, or owned `File`).
///
/// # Arguments
/// * `ch_id` - Channel handle integer.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on underlying OS file write/flush error.
pub(super) fn flush_channel_by_id(ch_id: i64) -> OlangResult<()> {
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
        let bridge = crate::ffi::unix_ops::unix_ext::global_win32_unix_bridge();
        let desc = olang_ports::unix_sys::OsDescriptor::new(fd);
        if bridge.has_open_io_fd(desc) {
            let _ = bridge
                .write_fd(desc, &data)
                .map_err(|e| OlangError::RuntimeFault {
                    subsystem: "io",
                    reason: e.to_string(),
                })?;
        } else if let Some(host_io) = crate::ports::active_wasm_host_io_port() {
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

#[cfg(windows)]
unsafe extern "C" {
    /// Updates the UCRT text/binary translation mode on standard C file descriptor `fd`.
    fn _setmode(fd: i32, mode: i32) -> i32;
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    /// Queries the Win32 device type (`FILE_TYPE_DISK = 1`, `FILE_TYPE_CHAR = 2`, `FILE_TYPE_PIPE = 3`) of `h_file`.
    fn GetFileType(h_file: *mut core::ffi::c_void) -> u32;
}

/// Seeks a host [`File`] to absolute byte offset `pos`, rejecting non-disk Win32 handles
/// (`FILE_TYPE_PIPE` / `FILE_TYPE_CHAR`) with `ESPIPE` parity matching UCRT `_lseeki64` and OCaml 5.5.
///
/// # Arguments
/// * `file` - Mutable host [`File`] handle.
/// * `pos` - Non-negative byte offset from start of file.
///
/// # Returns
/// `true` when `file` is a seekable disk file and `SeekFrom::Start(pos)` succeeded, else `false`.
fn seek_host_file_to_start(file: &mut File, pos: u64) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle as _;
        /// Win32 `GetFileType` return constant for seekable disk files (`FILE_TYPE_DISK`).
        const WIN32_FILE_TYPE_DISK: u32 = 0x0001;
        // SAFETY: `file.as_raw_handle()` is a live owned Win32 handle for the duration of `&mut File`.
        if unsafe { GetFileType(file.as_raw_handle()) } != WIN32_FILE_TYPE_DISK {
            return false;
        }
    }
    file.seek(SeekFrom::Start(pos)).is_ok()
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
pub(super) fn dispatch_channel_out_prim(prim: &str, params: &[i64]) -> Option<i64> {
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
pub(super) fn open_output_channel_ids() -> Vec<i64> {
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
        let desc = olang_ports::unix_sys::OsDescriptor::new(fd);
        if crate::ffi::unix_ops::unix_ext::global_win32_unix_bridge().has_open_io_fd(desc) {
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
                    file: None,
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
                c.buffered_reader()
                    .map_or(0, |(mut rdr, translation, stashed_byte)| {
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
                c.buffered_reader()
                    .and_then(|(mut rdr, translation, stashed_byte)| {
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
                c.buffered_reader()
                    .is_some_and(|(mut rdr, _, _)| rdr.read_exact(&mut buf4).is_ok())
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
        let Some((mut rdr, _, stashed_byte)) = c.buffered_reader() else {
            return false;
        };
        let mut saw_any = false;
        if let Some(stashed) = stashed_byte.take() {
            saw_any = true;
            if stashed != b'\r' {
                line.push(stashed);
            }
        }
        loop {
            if *rdr.pos >= rdr.buf.len() {
                rdr.buf.clear();
                *rdr.pos = 0;
                let mut chunk = [0_u8; CHANNEL_READ_BUF_BYTES];
                let got = rdr.source.read_raw(&mut chunk).unwrap_or(0);
                rdr.buf
                    .extend_from_slice(chunk.get(..got).unwrap_or_default());
                if got == 0 {
                    break;
                }
            }
            let avail = rdr.buf.get(*rdr.pos..).unwrap_or_default();
            saw_any = true;
            if let Some(nl_rel) = avail.iter().position(|&b| b == b'\n') {
                let seg = avail.get(..nl_rel).unwrap_or_default();
                line.extend(seg.iter().copied().filter(|&b| b != b'\r'));
                *rdr.pos = rdr.pos.saturating_add(nl_rel).saturating_add(1);
                break;
            }
            line.extend(avail.iter().copied().filter(|&b| b != b'\r'));
            *rdr.pos = rdr.buf.len();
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
                    .is_none_or(|f| seek_host_file_to_start(f, pos))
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
pub(super) fn unwrap_io_or_sys_error<T>(res: std::io::Result<T>) -> T {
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
pub(in crate::ffi) fn marshal_output_value_to_channel(
    chan_c: crate::ffi::CamlValue,
    val_c: crate::ffi::CamlValue,
    flags_c: crate::ffi::CamlValue,
) -> crate::ffi::CamlValue {
    let ch_id = crate::ffi::untag_c_int(chan_c);
    // SAFETY: `flags_c` is a live OCaml `extern_flags list`.
    let opts = or_raise_invalid_arg(unsafe {
        crate::ffi::runtime_ops::parse_marshal_flag_list(from_c_val(flags_c))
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
pub(in crate::ffi) fn marshal_input_value_from_channel(
    chan_c: crate::ffi::CamlValue,
) -> crate::ffi::CamlValue {
    let ch_id = crate::ffi::untag_c_int(chan_c);
    let mut hdr_bytes = [0_u8; crate::marshal::MARSHAL_HEADER_BYTES];
    let hdr_ok = with_channel_mut(ch_id, |ch| {
        ch.buffered_reader()
            .is_some_and(|(mut rdr, _, stashed_byte)| {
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
        ch.buffered_reader()
            .is_some_and(|(mut rdr, _, _)| rdr.read_exact(&mut body).is_ok())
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
    crate::ffi::memprof::maybe_sample_allocation(
        decoded,
        words,
        crate::ffi::memprof::MemprofAllocGeneration::SharedMajor,
        crate::ffi::memprof::MemprofAllocSource::Marshal,
    );
    to_c_val(decoded)
}
