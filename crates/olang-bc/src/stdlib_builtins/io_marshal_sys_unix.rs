// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Buffered channels, `Filename`, `Marshal` wire codec, `Sys`, `Unix`, `Domain`, `Str`, and `Dynlink` builtins.

use std::collections::BTreeMap;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use std::path::{Path, PathBuf};

use olang_error::OlangResult;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use olang_rt::marshal::encode_small_header;
use olang_rt::marshal::marshal_data_size;
use sha2::{Digest as _, Sha256};

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use crate::{
    bytecode::BytecodeArtifact,
    vm::{VmInChannel, VmOutChannel, extract_char},
};
use crate::{
    bytecode::bc_err,
    gc::{
        collect_frame_heap_refs, collect_handler_heap_refs, collect_post_return_hooks_heap_refs,
        collect_value_heap_refs, seeded_structural_hash,
    },
    vm::{
        HeapCell, HeapId, PostReturnHook, Vm, VmValue, extract_int, extract_str, make_nullary_exn,
        make_unary_exn,
    },
};

use super::{make_none, make_some, slice_to_ocaml_list};

/// Magic prefix of portable bytecode `Marshal.to_string` envelopes following the 20-byte `olang-rt` header.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
const BC_MARSHAL_TAG: &[u8; 4] = b"OBCM";

impl Vm {
    /// Executes `In_channel`, `Out_channel`, `read_line`, `Format.*`, and `Printf.fprintf`/`bprintf`.
    ///
    /// # Arguments
    /// * `name` - Builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on I/O or channel handle error.
    pub(super) fn invoke_channel_and_format_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        if name.starts_with("Format.") || name.starts_with("Printf.") {
            return self.invoke_format_and_fprintf_builtin(name, args, hooks);
        }
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        {
            match name {
                "read_line" => self.invoke_channel_input_line(0, true, hooks),
                "Stdlib.input_line" => {
                    let fd = extract_int(args.first())?;
                    self.invoke_channel_input_line(fd, true, hooks)
                }
                "In_channel.input_line" => {
                    let fd = extract_int(args.first())?;
                    self.invoke_channel_input_line(fd, false, hooks)
                }
                "In_channel.open_text" | "In_channel.open_bin" => {
                    let path_str = extract_str(args.first())?;
                    let data = match self.read_fs_bytes(Path::new(&path_str)) {
                        Ok(bytes) => bytes,
                        Err(err) => {
                            return self.raise_exception(make_unary_exn(
                                "Sys_error",
                                VmValue::String(err.to_string()),
                            ));
                        }
                    };
                    let fd = self.state.next_channel_fd;
                    self.state.next_channel_fd = self.state.next_channel_fd.saturating_add(1);
                    self.state.in_channels.insert(
                        fd,
                        VmInChannel {
                            data,
                            cursor: 0,
                            closed: false,
                        },
                    );
                    self.process_post_return_hooks(VmValue::Int(i64::from(fd)), hooks)
                }
                "In_channel.input_all" => {
                    let fd = extract_int(args.first())?;
                    let txt = self.read_all_from_in_channel(fd);
                    self.process_post_return_hooks(VmValue::String(txt), hooks)
                }
                "In_channel.close" => {
                    let fd = u32::try_from(extract_int(args.first())?).unwrap_or(0);
                    if let Some(ch) = self.state.in_channels.get_mut(&fd) {
                        ch.closed = true;
                    }
                    self.process_post_return_hooks(VmValue::Unit, hooks)
                }
                _ => self.invoke_out_channel_builtin(name, args, hooks),
            }
        }
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        {
            Err(bc_err(
                "olangrun",
                format!("channel op '{name}' unsupported on freestanding WASM"),
            ))
        }
    }

    /// Executes `Out_channel.*` and `In_channel.with_open_*` / `Out_channel.with_open_*`.
    ///
    /// # Arguments
    /// * `name` - Builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on I/O failure.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn invoke_out_channel_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        match name {
            "Out_channel.open_text" | "Out_channel.open_bin" => {
                let path_str = extract_str(args.first())?;
                let fd = self.state.next_channel_fd;
                self.state.next_channel_fd = self.state.next_channel_fd.saturating_add(1);
                self.state.out_channels.insert(
                    fd,
                    VmOutChannel {
                        path: PathBuf::from(&path_str),
                        buffer: Vec::new(),
                        closed: false,
                    },
                );
                let _ = self.write_fs_bytes(Path::new(&path_str), &[]);
                self.process_post_return_hooks(VmValue::Int(i64::from(fd)), hooks)
            }
            "Out_channel.output_string" => {
                let fd = extract_int(args.first())?;
                let s = extract_str(args.get(1))?;
                self.write_to_out_channel(fd, s.as_bytes());
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
            "Out_channel.output_bytes" => {
                let fd = extract_int(args.first())?;
                let Some(&VmValue::Bytes(bhid)) = args.get(1) else {
                    return Err(bc_err("olangrun", "output_bytes expected bytes"));
                };
                let bs = self.heap_bytes(bhid).unwrap_or(&[]).to_vec();
                self.write_to_out_channel(fd, &bs);
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
            "Out_channel.output_char" => {
                let fd = extract_int(args.first())?;
                let ch = extract_char(args.get(1))?;
                self.write_to_out_channel(fd, &[ch]);
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
            "Out_channel.flush" | "Out_channel.close" => {
                let fd = extract_int(args.first())?;
                if self.flush_out_channel(fd, name == "Out_channel.close")? {
                    self.process_post_return_hooks(VmValue::Unit, hooks)?;
                }
                Ok(())
            }
            "In_channel.with_open_text" => {
                let path_str = extract_str(args.first())?;
                let fn_val = args.get(1).cloned().unwrap_or(VmValue::Unit);
                let Ok(data) = self.read_fs_bytes(Path::new(&path_str)) else {
                    return self
                        .raise_exception(make_unary_exn("Sys_error", VmValue::String(path_str)));
                };
                let fd = self.state.next_channel_fd;
                self.state.next_channel_fd = self.state.next_channel_fd.saturating_add(1);
                self.state.in_channels.insert(
                    fd,
                    VmInChannel {
                        data,
                        cursor: 0,
                        closed: false,
                    },
                );
                self.apply_callable_with_hooks(
                    fn_val,
                    vec![VmValue::Int(i64::from(fd))],
                    hooks.to_vec(),
                )
            }
            "Out_channel.with_open_text" => {
                let path_str = extract_str(args.first())?;
                let fn_val = args.get(1).cloned().unwrap_or(VmValue::Unit);
                let fd = self.state.next_channel_fd;
                self.state.next_channel_fd = self.state.next_channel_fd.saturating_add(1);
                self.state.out_channels.insert(
                    fd,
                    VmOutChannel {
                        path: PathBuf::from(path_str),
                        buffer: Vec::new(),
                        closed: false,
                    },
                );
                self.apply_callable_with_hooks(
                    fn_val,
                    vec![VmValue::Int(i64::from(fd))],
                    hooks.to_vec(),
                )
            }
            _ => Err(bc_err("olangrun", format!("unknown channel op '{name}'"))),
        }
    }

    /// Reads one line from channel `fd` (`0` = `stdin`), either raising `End_of_file` (`raise_eof == true`)
    /// or returning `'a option` (`raise_eof == false`).
    ///
    /// # Arguments
    /// * `fd` - Channel descriptor (`0` for `stdin`, `>= 3` for file channels).
    /// * `raise_eof` - `true` for `Stdlib.input_line`/`read_line`, `false` for `In_channel.input_line`.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on dispatch error.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn invoke_channel_input_line(
        &mut self,
        fd: i64,
        raise_eof: bool,
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let line_opt = if fd == 0 {
            read_next_line_from_bytes(
                self.state.stdin_buffer.as_bytes(),
                &mut self.state.stdin_cursor,
            )
        } else {
            let ufd = u32::try_from(fd).unwrap_or(0);
            self.state
                .in_channels
                .get_mut(&ufd)
                .and_then(|ch| read_next_line_from_bytes(&ch.data, &mut ch.cursor))
        };
        match (line_opt, raise_eof) {
            (Some(s), true) => self.process_post_return_hooks(VmValue::String(s), hooks),
            (None, true) => self.raise_exception(make_nullary_exn("End_of_file")),
            (Some(s), false) => {
                self.process_post_return_hooks(make_some(VmValue::String(s)), hooks)
            }
            (None, false) => self.process_post_return_hooks(make_none(), hooks),
        }
    }

    /// Executes `Filename.*` portable path manipulation builtins.
    ///
    /// # Arguments
    /// * `name` - `Filename.*` builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arguments.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    pub(super) fn invoke_filename_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let s = extract_str(args.first())?;
        let res = match name {
            "Filename.is_relative" => VmValue::Bool(!matches!(
                Path::new(&s).components().next(),
                Some(std::path::Component::RootDir | std::path::Component::Prefix(_))
            )),
            "Filename.check_suffix" => {
                let suf = extract_str(args.get(1))?;
                VmValue::Bool(s.ends_with(&suf))
            }
            "Filename.chop_suffix" => {
                let suf = extract_str(args.get(1))?;
                let Some(stripped) = s.strip_suffix(&suf) else {
                    return self.raise_invalid_arg("Filename.chop_suffix");
                };
                VmValue::String(stripped.to_owned())
            }
            "Filename.chop_suffix_opt" => {
                // `chop_suffix_opt ~suffix filename` -> args = [suffix, filename]
                let suf = s;
                let fname = extract_str(args.get(1))?;
                fname
                    .strip_suffix(&suf)
                    .map_or_else(make_none, |st| make_some(VmValue::String(st.to_owned())))
            }
            "Filename.extension" => {
                let ext = Path::new(&s)
                    .extension()
                    .and_then(|e| e.to_str())
                    .map_or_else(String::new, |e| format!(".{e}"));
                VmValue::String(ext)
            }
            "Filename.remove_extension" | "Filename.chop_extension" => {
                if let Some((base, _)) = s.rsplit_once('.')
                    && !base.ends_with('/')
                {
                    VmValue::String(base.to_owned())
                } else if name == "Filename.chop_extension" {
                    return self.raise_invalid_arg("Filename.chop_extension");
                } else {
                    VmValue::String(s)
                }
            }
            "Filename.basename" => {
                let b = Path::new(&s)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(".");
                VmValue::String(b.to_owned())
            }
            "Filename.dirname" => {
                let d = Path::new(&s)
                    .parent()
                    .and_then(|p| p.to_str())
                    .filter(|p| !p.is_empty())
                    .unwrap_or(".");
                VmValue::String(d.to_owned())
            }
            "Filename.concat" => {
                let rhs = extract_str(args.get(1))?;
                VmValue::String(Path::new(&s).join(rhs).to_string_lossy().into_owned())
            }
            "Filename.quote" => {
                let escaped = s.replace('\'', "'\\''");
                VmValue::String(format!("'{escaped}'"))
            }
            _ => return Err(bc_err("olangrun", format!("unknown Filename op '{name}'"))),
        };
        self.process_post_return_hooks(res, hooks)
    }

    /// Executes `Marshal.{to_string, to_bytes, from_string, from_bytes}` framed with `olang-rt` headers.
    ///
    /// # Arguments
    /// * `name` - `Marshal.*` builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on functional serialization or corrupt envelope.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    pub(super) fn invoke_marshal_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        match name {
            "Marshal.to_string" | "Marshal.to_bytes" => {
                let v = args.first().unwrap_or(&VmValue::Unit);
                let mut body = Vec::from(BC_MARSHAL_TAG.as_slice());
                if self.encode_marshal_value(v, &mut body).is_err() {
                    return self.raise_invalid_arg("output_value: functional value");
                }
                let len32 = u32::try_from(body.len()).unwrap_or(0);
                let hdr = encode_small_header(len32, 1, len32, len32);
                let mut full = Vec::with_capacity(hdr.len().saturating_add(body.len()));
                full.extend_from_slice(&hdr);
                full.extend_from_slice(&body);
                if name == "Marshal.to_bytes" {
                    let hid = self.alloc_heap(HeapCell::Bytes(full));
                    self.process_post_return_hooks(VmValue::Bytes(hid), hooks)
                } else {
                    // Preserve raw binary bytes 1:1 via ISO-8859-1 char mapping so non-UTF8 header bytes roundtrip losslessly in String!
                    let iso: String = full.iter().map(|&b| char::from(b)).collect();
                    self.process_post_return_hooks(VmValue::String(iso), hooks)
                }
            }
            "Marshal.from_string" | "Marshal.from_bytes" => {
                let raw: Vec<u8> = if name == "Marshal.from_bytes" {
                    let Some(&VmValue::Bytes(bhid)) = args.first() else {
                        return Err(bc_err("olangrun", "Marshal.from_bytes expected bytes"));
                    };
                    self.heap_bytes(bhid).unwrap_or(&[]).to_vec()
                } else {
                    let s = extract_str(args.first())?;
                    s.chars()
                        .map(|c| u8::try_from(u32::from(c)).unwrap_or(0))
                        .collect()
                };
                let Ok(ofs) = usize::try_from(extract_int(args.get(1))?) else {
                    return self.raise_invalid_arg("Marshal.from_string");
                };
                let Ok(dsize) = marshal_data_size(&raw, ofs) else {
                    return self.raise_exception(make_unary_exn(
                        "Failure",
                        VmValue::String(String::from("Marshal.from_string")),
                    ));
                };
                let start = ofs.saturating_add(20);
                let end = start.saturating_add(dsize);
                let Some(payload) = raw.get(start..end) else {
                    return self.raise_exception(make_unary_exn(
                        "Failure",
                        VmValue::String(String::from("Marshal.from_string")),
                    ));
                };
                if payload.get(..4) != Some(BC_MARSHAL_TAG.as_slice()) {
                    return self.raise_exception(make_unary_exn(
                        "Failure",
                        VmValue::String(String::from("Marshal.from_string")),
                    ));
                }
                let mut cur: usize = 4;
                let Some(val) = self.decode_marshal_value(payload, &mut cur) else {
                    return self.raise_exception(make_unary_exn(
                        "Failure",
                        VmValue::String(String::from("Marshal.from_string")),
                    ));
                };
                self.process_post_return_hooks(val, hooks)
            }
            _ => Err(bc_err("olangrun", format!("unknown Marshal op '{name}'"))),
        }
    }

    /// Serializes a non-functional [`VmValue`] into `out` for `Marshal.to_string`.
    ///
    /// # Arguments
    /// * `val` - Value to encode.
    /// * `out` - Destination byte vector.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::VmFunctionalCompare`] if `val` contains a closure or continuation.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn encode_marshal_value(&self, val: &VmValue, out: &mut Vec<u8>) -> OlangResult<()> {
        const FUNC_MARSHAL_ERR: olang_error::OlangError =
            olang_error::OlangError::VmFunctionalCompare {
                detail: "output_value: functional value",
            };
        let put_len = |b: &mut Vec<u8>, n: usize| {
            b.extend_from_slice(&u32::try_from(n).unwrap_or(0).to_le_bytes());
        };
        match val {
            VmValue::Unit => out.push(0),
            VmValue::Bool(b) => {
                out.push(1);
                out.push(u8::from(*b));
            }
            VmValue::Int(n) => {
                out.push(2);
                out.extend_from_slice(&n.to_le_bytes());
            }
            VmValue::Int32(n) => {
                out.push(3);
                out.extend_from_slice(&n.to_le_bytes());
            }
            VmValue::Int64(n) => {
                out.push(4);
                out.extend_from_slice(&n.to_le_bytes());
            }
            VmValue::Nativeint(n) => {
                out.push(5);
                out.extend_from_slice(&n.to_le_bytes());
            }
            VmValue::Float(f) => {
                out.push(6);
                out.extend_from_slice(&f.to_bits().to_le_bytes());
            }
            VmValue::Char(c) => {
                out.push(7);
                out.push(*c);
            }
            VmValue::String(s) => {
                out.push(8);
                put_len(out, s.len());
                out.extend_from_slice(s.as_bytes());
            }
            VmValue::Tuple(items) => {
                out.push(9);
                put_len(out, items.len());
                for it in items {
                    self.encode_marshal_value(it, out)?;
                }
            }
            VmValue::Variant { tag, payload } => {
                out.push(10);
                put_len(out, tag.len());
                out.extend_from_slice(tag.as_bytes());
                if let Some(p) = payload {
                    out.push(1);
                    self.encode_marshal_value(p, out)?;
                } else {
                    out.push(0);
                }
            }
            VmValue::Record(hid) => {
                let m = self.heap_record(*hid).ok_or(FUNC_MARSHAL_ERR)?;
                out.push(11);
                put_len(out, m.len());
                for (k, fv) in m {
                    put_len(out, k.len());
                    out.extend_from_slice(k.as_bytes());
                    self.encode_marshal_value(fv, out)?;
                }
            }
            VmValue::Array(hid) => {
                let elems = self.heap_array(*hid).ok_or(FUNC_MARSHAL_ERR)?;
                out.push(12);
                put_len(out, elems.len());
                for e in elems {
                    self.encode_marshal_value(e, out)?;
                }
            }
            VmValue::Bytes(hid) => {
                let bs = self.heap_bytes(*hid).ok_or(FUNC_MARSHAL_ERR)?;
                out.push(13);
                put_len(out, bs.len());
                out.extend_from_slice(bs);
            }
            VmValue::ExtCtor { .. }
            | VmValue::ExtVariant { .. }
            | VmValue::Lazy(_)
            | VmValue::Object { .. }
            | VmValue::Continuation(_)
            | VmValue::ShallowCont(_)
            | VmValue::Closure { .. }
            | VmValue::Builtin { .. }
            | VmValue::PrintfAccum { .. }
            | VmValue::Module(_) => return Err(FUNC_MARSHAL_ERR),
        }
        Ok(())
    }

    /// Deserializes a [`VmValue`] from `buf` at `*cur` for `Marshal.from_string`.
    ///
    /// # Arguments
    /// * `buf` - Payload byte slice.
    /// * `cur` - Mutable byte offset cursor.
    ///
    /// # Returns
    /// `Some(VmValue)` on valid payload, `None` on truncation/invalid tag.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn decode_marshal_value(&mut self, buf: &[u8], cur: &mut usize) -> Option<VmValue> {
        let tag = *buf.get(*cur)?;
        *cur = cur.saturating_add(1);
        match tag {
            0 => Some(VmValue::Unit),
            1 => {
                let b = *buf.get(*cur)?;
                *cur = cur.saturating_add(1);
                Some(VmValue::Bool(b != 0))
            }
            2 | 4 | 5 => {
                let arr: [u8; 8] = buf.get(*cur..cur.saturating_add(8))?.try_into().ok()?;
                *cur = cur.saturating_add(8);
                let n = i64::from_le_bytes(arr);
                Some(match tag {
                    4 => VmValue::Int64(n),
                    5 => VmValue::Nativeint(n),
                    _ => VmValue::Int(n),
                })
            }
            3 => {
                let arr: [u8; 4] = buf.get(*cur..cur.saturating_add(4))?.try_into().ok()?;
                *cur = cur.saturating_add(4);
                Some(VmValue::Int32(i32::from_le_bytes(arr)))
            }
            6 => {
                let arr: [u8; 8] = buf.get(*cur..cur.saturating_add(8))?.try_into().ok()?;
                *cur = cur.saturating_add(8);
                Some(VmValue::Float(f64::from_bits(u64::from_le_bytes(arr))))
            }
            7 => {
                let c = *buf.get(*cur)?;
                *cur = cur.saturating_add(1);
                Some(VmValue::Char(c))
            }
            8 => Some(VmValue::String(read_marshal_str(buf, cur)?)),
            9 => {
                let n = read_marshal_len(buf, cur)?;
                let mut items = Vec::with_capacity(n.min(256));
                for _ in 0..n {
                    items.push(self.decode_marshal_value(buf, cur)?);
                }
                Some(VmValue::Tuple(items))
            }
            10 => {
                let vtag = read_marshal_str(buf, cur)?;
                let has = *buf.get(*cur)?;
                *cur = cur.saturating_add(1);
                let payload = if has == 0 {
                    None
                } else {
                    Some(Box::new(self.decode_marshal_value(buf, cur)?))
                };
                Some(VmValue::Variant { tag: vtag, payload })
            }
            11 => {
                let n = read_marshal_len(buf, cur)?;
                let mut m = BTreeMap::new();
                for _ in 0..n {
                    let k = read_marshal_str(buf, cur)?;
                    let fv = self.decode_marshal_value(buf, cur)?;
                    m.insert(k, fv);
                }
                Some(VmValue::Record(self.alloc_heap(HeapCell::Record(m))))
            }
            12 => {
                let n = read_marshal_len(buf, cur)?;
                let mut elems = Vec::with_capacity(n.min(256));
                for _ in 0..n {
                    elems.push(self.decode_marshal_value(buf, cur)?);
                }
                Some(VmValue::Array(self.alloc_heap(HeapCell::Array(elems))))
            }
            13 => {
                let n = read_marshal_len(buf, cur)?;
                let bs = buf.get(*cur..cur.saturating_add(n))?.to_vec();
                *cur = cur.saturating_add(n);
                Some(VmValue::Bytes(self.alloc_heap(HeapCell::Bytes(bs))))
            }
            _ => None,
        }
    }

    /// Executes `Sys.*`, `Unix.*`, `Domain.*`, `Digest.*`, `Printexc.*`, `Str.*`, `Dynlink.*`, and `caml_rt_*` builtins.
    ///
    /// # Arguments
    /// * `name` - Builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on unknown builtin or runtime error.
    pub(super) fn invoke_sys_unix_domain_misc_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        match name {
            "Int.neg" => {
                let v = VmValue::Int(extract_int(args.first())?.wrapping_neg());
                self.process_post_return_hooks(v, hooks)
            }
            "Unit.to_string" => {
                self.process_post_return_hooks(VmValue::String(String::from("()")), hooks)
            }
            "Bool.to_int" => {
                let n = i64::from(matches!(args.first(), Some(VmValue::Bool(true))));
                self.process_post_return_hooks(VmValue::Int(n), hooks)
            }
            "Uchar.is_valid" => {
                let cp = extract_int(args.first())?;
                let ok = (0..=0xD7FF).contains(&cp) || (0xE000..=0x10_FFFF).contains(&cp);
                self.process_post_return_hooks(VmValue::Bool(ok), hooks)
            }
            "Uchar.of_int" => {
                let cp = extract_int(args.first())?;
                if (0..=0xD7FF).contains(&cp) || (0xE000..=0x10_FFFF).contains(&cp) {
                    self.process_post_return_hooks(VmValue::Int(cp), hooks)
                } else {
                    self.raise_invalid_arg("Uchar.of_int")
                }
            }
            "prerr_int" => {
                let n = extract_int(args.first())?;
                self.state.stderr.push_str(&n.to_string());
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
            "prerr_newline" => {
                self.state.stderr.push('\n');
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
            "float_of_string" => {
                let s = extract_str(args.first())?;
                let Ok(f) = s.trim().replace('_', "").parse::<f64>() else {
                    return self.raise_exception(make_unary_exn(
                        "Failure",
                        VmValue::String(String::from("float_of_string")),
                    ));
                };
                self.process_post_return_hooks(VmValue::Float(f), hooks)
            }
            "float_of_string_opt" => {
                let out = extract_str(args.first())?
                    .trim()
                    .replace('_', "")
                    .parse::<f64>()
                    .map_or_else(|_| make_none(), |f| make_some(VmValue::Float(f)));
                self.process_post_return_hooks(out, hooks)
            }
            "bool_of_string_opt" => {
                let out = match extract_str(args.first())?.trim() {
                    "true" => make_some(VmValue::Bool(true)),
                    "false" => make_some(VmValue::Bool(false)),
                    _ => make_none(),
                };
                self.process_post_return_hooks(out, hooks)
            }
            "exit" => self.raise_exception(make_nullary_exn("Exit")),
            _ => {
                #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
                {
                    self.invoke_sys_unix_domain_part2(name, args, hooks)
                }
                #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
                {
                    self.invoke_domain_digest_str_rt_part3(name, args, hooks)
                }
            }
        }
    }

    /// Second half of `Sys`, `Unix`, `Domain`, `Digest`, `Printexc`, `Str`, `Dynlink`, and `olang-rt` builtins.
    ///
    /// # Arguments
    /// * `name` - Builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on unknown builtin.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn invoke_sys_unix_domain_part2(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        match name {
            "Sys.file_exists" => {
                let p = extract_str(args.first())?;
                let ex = self.check_fs_exists(Path::new(&p));
                self.process_post_return_hooks(VmValue::Bool(ex), hooks)
            }
            "Sys.is_directory" => {
                let p = extract_str(args.first())?;
                let is_d = self.check_fs_is_dir(Path::new(&p));
                self.process_post_return_hooks(VmValue::Bool(is_d), hooks)
            }
            "Sys.remove" => {
                let p = extract_str(args.first())?;
                if let Err(err) = self.remove_fs_file(Path::new(&p)) {
                    return self.raise_exception(make_unary_exn(
                        "Sys_error",
                        VmValue::String(err.to_string()),
                    ));
                }
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
            "Sys.getenv" => {
                let k = extract_str(args.first())?;
                let Some(v) = self.io_config.env_vars.get(&k).cloned() else {
                    return self.raise_exception(make_nullary_exn("Not_found"));
                };
                self.process_post_return_hooks(VmValue::String(v), hooks)
            }
            "Sys.getenv_opt" => {
                let k = extract_str(args.first())?;
                let out = self
                    .io_config
                    .env_vars
                    .get(&k)
                    .cloned()
                    .map_or_else(make_none, |v| make_some(VmValue::String(v)));
                self.process_post_return_hooks(out, hooks)
            }
            "Sys.getcwd" => self.process_post_return_hooks(
                VmValue::String(self.io_config.cwd.display().to_string()),
                hooks,
            ),
            "Unix.gettimeofday" => self.process_post_return_hooks(VmValue::Float(0.0), hooks),
            "Unix.getpid" => {
                let pid = i64::from(olang_ports::fs::current_process_nonce());
                self.process_post_return_hooks(VmValue::Int(pid), hooks)
            }
            "Unix.putenv" => {
                let k = extract_str(args.first())?;
                let v = extract_str(args.get(1))?;
                self.io_config.env_vars.insert(k, v);
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
            "Unix.openfile" => {
                let p = extract_str(args.first())?;
                let fd = self.state.next_channel_fd;
                self.state.next_channel_fd = self.state.next_channel_fd.saturating_add(1);
                let data = self.read_fs_bytes(Path::new(&p)).unwrap_or_default();
                self.state.in_channels.insert(
                    fd,
                    VmInChannel {
                        data,
                        cursor: 0,
                        closed: false,
                    },
                );
                self.process_post_return_hooks(VmValue::Int(i64::from(fd)), hooks)
            }
            _ => self.invoke_domain_digest_str_rt_part3(name, args, hooks),
        }
    }

    /// Executes `Domain.*`, `Digest.*`, `Printexc.*`, `Str.*`, `Dynlink.*`, and `caml_rt_*` builtins.
    ///
    /// # Arguments
    /// * `name` - Builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on unknown builtin.
    fn invoke_domain_digest_str_rt_part3(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        match name {
            "Domain.spawn" | "Domain.DLS.new_key" => {
                let thunk = if name == "Domain.DLS.new_key" {
                    args.get(1).cloned().unwrap_or(VmValue::Unit)
                } else {
                    args.first().cloned().unwrap_or(VmValue::Unit)
                };
                let mut cell_map = BTreeMap::new();
                cell_map.insert(String::from("contents"), VmValue::Unit);
                let hid = self.alloc_heap(HeapCell::Record(cell_map));
                self.spawn_inline_domain_cell(thunk, hid, hooks)
            }
            "Domain.self_index" => self.process_post_return_hooks(VmValue::Int(0), hooks),
            "Domain.count" => self.process_post_return_hooks(VmValue::Int(1), hooks),
            "Digest.string" => {
                let s = extract_str(args.first())?;
                let d: [u8; 32] = Sha256::digest(s.as_bytes()).into();
                let iso: String = d.iter().take(16).map(|&b| char::from(b)).collect();
                self.process_post_return_hooks(VmValue::String(iso), hooks)
            }
            "Digest.bytes" => {
                let Some(&VmValue::Bytes(bhid)) = args.first() else {
                    return Err(bc_err("olangrun", "Digest.bytes expected bytes"));
                };
                let bs = self.heap_bytes(bhid).unwrap_or(&[]);
                let d: [u8; 32] = Sha256::digest(bs).into();
                let iso: String = d.iter().take(16).map(|&b| char::from(b)).collect();
                self.process_post_return_hooks(VmValue::String(iso), hooks)
            }
            "Digest.to_hex" => {
                let s = extract_str(args.first())?;
                let mut hex = String::with_capacity(s.len().saturating_mul(2));
                for c in s.chars() {
                    let b = u8::try_from(u32::from(c)).unwrap_or(0);
                    let _ = std::fmt::Write::write_fmt(&mut hex, format_args!("{b:02x}"));
                }
                self.process_post_return_hooks(VmValue::String(hex), hooks)
            }
            _ => self.invoke_printexc_str_dynlink_rt_part4(name, args, hooks),
        }
    }

    /// Executes `Printexc.*`, `Str.*`, `Dynlink.*`, and `caml_rt_*` runtime primitives.
    ///
    /// # Arguments
    /// * `name` - Builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on unknown builtin.
    fn invoke_printexc_str_dynlink_rt_part4(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        match name {
            "Printexc.to_string" => {
                let formatted = self.format_value(args.first().unwrap_or(&VmValue::Unit));
                self.process_post_return_hooks(VmValue::String(formatted), hooks)
            }
            "Printexc.backtrace_status" => {
                self.process_post_return_hooks(VmValue::Bool(true), hooks)
            }
            "Printexc.get_backtrace" => {
                self.process_post_return_hooks(VmValue::String(String::new()), hooks)
            }
            "Str.string_match" => {
                let pat = extract_str(args.first())?;
                let s = extract_str(args.get(1))?;
                let pos = usize::try_from(extract_int(args.get(2))?).unwrap_or(usize::MAX);
                let hit = s.get(pos..).is_some_and(|tail| tail.starts_with(&pat));
                self.process_post_return_hooks(VmValue::Bool(hit), hooks)
            }
            "Str.global_replace" => {
                let pat = extract_str(args.first())?;
                let repl = extract_str(args.get(1))?;
                let s = extract_str(args.get(2))?;
                self.process_post_return_hooks(VmValue::String(s.replace(&pat, &repl)), hooks)
            }
            "Str.split" => {
                let sep = extract_str(args.first())?;
                let s = extract_str(args.get(1))?;
                let parts: Vec<VmValue> = s
                    .split(&sep)
                    .filter(|p| !p.is_empty())
                    .map(|p| VmValue::String(p.to_owned()))
                    .collect();
                self.process_post_return_hooks(slice_to_ocaml_list(&parts), hooks)
            }
            "Dynlink.loadfile" => {
                let p = extract_str(args.first())?;
                #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
                {
                    let Ok(bytes) = self.read_fs_bytes(Path::new(&p)) else {
                        return self.raise_exception(make_unary_exn("Error", VmValue::String(p)));
                    };
                    let art = BytecodeArtifact::decode_bytes(Path::new(&p), &bytes)?;
                    let _ = self.eval_units(art.into_units())?;
                    self.process_post_return_hooks(VmValue::Unit, hooks)
                }
                #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
                {
                    let _ = hooks;
                    self.raise_exception(make_unary_exn("Error", VmValue::String(p)))
                }
            }
            "caml_rt_hash" => {
                let seed = u32::try_from(extract_int(args.get(2))? & 0xFFFF_FFFF).unwrap_or(0);
                let v = args
                    .get(3)
                    .or_else(|| args.first())
                    .unwrap_or(&VmValue::Unit);
                let h = seeded_structural_hash(seed, v, &self.state.heap);
                self.process_post_return_hooks(VmValue::Int(h), hooks)
            }
            "caml_rt_fresh_oo_id" => {
                let _ = olang_rt::marshal::intext::fresh_oo_id();
                let oid = i64::try_from(self.fresh_object_id()).unwrap_or(0);
                self.process_post_return_hooks(VmValue::Int(oid), hooks)
            }
            "caml_rt_marshal_data_size" => {
                let bs: Vec<u8> = if let Some(&VmValue::Bytes(bhid)) = args.first() {
                    self.heap_bytes(bhid).unwrap_or(&[]).to_vec()
                } else if let Some(VmValue::String(s)) = args.first() {
                    s.chars()
                        .map(|c| u8::try_from(u32::from(c)).unwrap_or(0))
                        .collect()
                } else {
                    Vec::new()
                };
                let ofs = usize::try_from(extract_int(args.get(1))?).unwrap_or(0);
                let Ok(sz) = marshal_data_size(&bs, ofs) else {
                    return self.raise_exception(make_unary_exn(
                        "Failure",
                        VmValue::String(String::from("Marshal.data_size")),
                    ));
                };
                self.process_post_return_hooks(VmValue::Int(i64::try_from(sz).unwrap_or(0)), hooks)
            }
            _ => Err(bc_err("olangrun", format!("unknown builtin '{name}'"))),
        }
    }

    /// Evaluates `thunk ()` and boxes its result in `VmValue::Record(hid)` (`{ contents = res }`) for `Domain.spawn`.
    ///
    /// # Arguments
    /// * `thunk` - Zero-arg `(unit -> 'a)` closure.
    /// * `hid` - Destination `{ contents }` [`HeapId`].
    /// * `hooks` - Outer post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `thunk` is non-callable or faults.
    fn spawn_inline_domain_cell(
        &mut self,
        thunk: VmValue,
        hid: HeapId,
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let saved_frames = std::mem::take(&mut self.state.frames);
        let saved_stack = std::mem::take(&mut self.state.stack);
        let saved_handlers = std::mem::take(&mut self.state.handlers);
        let saved_status = std::mem::replace(&mut self.state.status, crate::vm::VmStatus::Running);
        let base_roots = self.transient_gc_roots.len();
        self.transient_gc_roots.push(hid);
        for f in &saved_frames {
            collect_frame_heap_refs(f, &mut self.transient_gc_roots);
        }
        for v in &saved_stack {
            collect_value_heap_refs(v, &mut self.transient_gc_roots);
        }
        for h in &saved_handlers {
            collect_handler_heap_refs(h, &mut self.transient_gc_roots);
        }
        collect_post_return_hooks_heap_refs(hooks, &mut self.transient_gc_roots);
        let run_res = self
            .apply_callable(thunk, vec![VmValue::Unit])
            .and_then(|()| self.run_until_halt());
        self.state.frames = saved_frames;
        self.state.stack = saved_stack;
        self.state.handlers = saved_handlers;
        self.state.status = saved_status;
        self.transient_gc_roots.truncate(base_roots);
        let res = run_res?;
        let _ = self
            .heap_record_mut(hid)
            .map(|m| m.insert(String::from("contents"), res));
        self.process_post_return_hooks(VmValue::Record(hid), hooks)
    }

    /// Flushes (and optionally marks closed) file output channel `fd` onto the active [`olang_ports::fs::FsPort`].
    ///
    /// # Arguments
    /// * `fd` - Output channel descriptor.
    /// * `close_after` - Whether to mark the channel closed after flushing.
    ///
    /// # Returns
    /// `Ok(true)` if flushed cleanly, or `Ok(false)` if a `Sys_error` exception was raised.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on internal exception unwind error.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn flush_out_channel(&mut self, fd: i64, close_after: bool) -> OlangResult<bool> {
        if fd <= 2 {
            return Ok(true);
        }
        let ufd = u32::try_from(fd).unwrap_or(0);
        let pending = self.state.out_channels.get_mut(&ufd).and_then(|ch| {
            if ch.closed {
                None
            } else {
                if close_after {
                    ch.closed = true;
                }
                Some((ch.path.clone(), ch.buffer.clone()))
            }
        });
        if let Some((path, buf)) = pending
            && let Err(err) = self.write_fs_bytes(&path, &buf)
        {
            self.raise_exception(make_unary_exn(
                "Sys_error",
                VmValue::String(err.to_string()),
            ))?;
            return Ok(false);
        }
        Ok(true)
    }
}

/// Reads one `\n`-terminated line from `data` starting at `*cursor`, stripping trailing `\r`/`\n`.
///
/// # Arguments
/// * `data` - Channel byte buffer.
/// * `cursor` - Mutable byte offset.
///
/// # Returns
/// `Some(line)` if bytes remain, or `None` at EOF.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn read_next_line_from_bytes(data: &[u8], cursor: &mut usize) -> Option<String> {
    let rem = data.get(*cursor..)?;
    if rem.is_empty() {
        return None;
    }
    if let Some(nl) = rem.iter().position(|&b| b == b'\n') {
        let slice = rem.get(..nl).unwrap_or(&[]);
        *cursor = cursor.saturating_add(nl).saturating_add(1);
        let stripped = slice.strip_suffix(b"\r").unwrap_or(slice);
        Some(String::from_utf8_lossy(stripped).into_owned())
    } else {
        *cursor = data.len();
        let stripped = rem.strip_suffix(b"\r").unwrap_or(rem);
        Some(String::from_utf8_lossy(stripped).into_owned())
    }
}

/// Reads a `u32` little-endian length prefix from `buf` at `*cur`.
///
/// # Arguments
/// * `buf` - Marshaled payload slice.
/// * `cur` - Mutable offset cursor.
///
/// # Returns
/// Decoded `usize` length.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn read_marshal_len(buf: &[u8], cur: &mut usize) -> Option<usize> {
    let arr: [u8; 4] = buf.get(*cur..cur.saturating_add(4))?.try_into().ok()?;
    *cur = cur.saturating_add(4);
    usize::try_from(u32::from_le_bytes(arr)).ok()
}

/// Reads a `u32`-prefixed UTF-8 string from `buf` at `*cur`.
///
/// # Arguments
/// * `buf` - Marshaled payload slice.
/// * `cur` - Mutable offset cursor.
///
/// # Returns
/// Decoded `String`.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn read_marshal_str(buf: &[u8], cur: &mut usize) -> Option<String> {
    let n = read_marshal_len(buf, cur)?;
    let slice = buf.get(*cur..cur.saturating_add(n))?;
    *cur = cur.saturating_add(n);
    std::str::from_utf8(slice).ok().map(str::to_owned)
}
