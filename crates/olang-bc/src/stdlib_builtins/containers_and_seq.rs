// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `Bigarray`, `Hashtbl`, `Queue`, `Stack`, `Dynarray`, `Buffer`, `Weak`, `Format`, `Lexing`, and `Seq` builtins.

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use std::collections::BTreeMap;

use olang_error::OlangResult;

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use crate::vm::BigarrayCell;
use crate::{
    bytecode::bc_err,
    gc::seeded_structural_hash,
    vm::{
        HeapCell, HeapId, PostReturnHook, PrintfDest, Vm, VmValue, extract_char, extract_float,
        extract_int, extract_str, format_ocaml_float, make_nullary_exn, parse_printf_format,
    },
};

use super::{make_none, make_some, slice_to_ocaml_list, try_invoke_extra_array_bytes_builtin};

impl Vm {
    /// Executes `Bigarray.{Array0, Array1, Array2, Array3, Genarray}` multi-dimensional builtins.
    ///
    /// # Arguments
    /// * `name` - `Bigarray.*` builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid handle or dimension type.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    pub(super) fn invoke_bigarray_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let default_elem = |kind_arg: Option<&VmValue>| {
            if kind_arg == Some(&VmValue::Int(0)) {
                VmValue::Float(0.0)
            } else if kind_arg == Some(&VmValue::Int(2)) {
                VmValue::Char(0)
            } else {
                VmValue::Int(0)
            }
        };
        let is_fortran = |layout_arg: Option<&VmValue>| layout_arg == Some(&VmValue::Int(1));

        match name {
            "Bigarray.Array0.create" => {
                let cell = BigarrayCell {
                    dims: Vec::new(),
                    fortran_layout: is_fortran(args.get(1)),
                    data: vec![default_elem(args.first())],
                };
                let hid = self.alloc_heap(HeapCell::Bigarray(cell));
                self.process_post_return_hooks(VmValue::Array(hid), hooks)
            }
            "Bigarray.Array1.create" => {
                let Ok(d1) = usize::try_from(extract_int(args.get(2))?) else {
                    return self.raise_invalid_arg("Bigarray.create: negative dimension");
                };
                let cell = BigarrayCell {
                    dims: vec![d1],
                    fortran_layout: is_fortran(args.get(1)),
                    data: vec![default_elem(args.first()); d1],
                };
                let hid = self.alloc_heap(HeapCell::Bigarray(cell));
                self.process_post_return_hooks(VmValue::Array(hid), hooks)
            }
            "Bigarray.Array2.create" => {
                let (Ok(d1), Ok(d2)) = (
                    usize::try_from(extract_int(args.get(2))?),
                    usize::try_from(extract_int(args.get(3))?),
                ) else {
                    return self.raise_invalid_arg("Bigarray.create: negative dimension");
                };
                let total = d1.saturating_mul(d2);
                let cell = BigarrayCell {
                    dims: vec![d1, d2],
                    fortran_layout: is_fortran(args.get(1)),
                    data: vec![default_elem(args.first()); total],
                };
                let hid = self.alloc_heap(HeapCell::Bigarray(cell));
                self.process_post_return_hooks(VmValue::Array(hid), hooks)
            }
            "Bigarray.Array3.create" => {
                let (Ok(d1), Ok(d2), Ok(d3)) = (
                    usize::try_from(extract_int(args.get(2))?),
                    usize::try_from(extract_int(args.get(3))?),
                    usize::try_from(extract_int(args.get(4))?),
                ) else {
                    return self.raise_invalid_arg("Bigarray.create: negative dimension");
                };
                let total = d1.saturating_mul(d2).saturating_mul(d3);
                let cell = BigarrayCell {
                    dims: vec![d1, d2, d3],
                    fortran_layout: is_fortran(args.get(1)),
                    data: vec![default_elem(args.first()); total],
                };
                let hid = self.alloc_heap(HeapCell::Bigarray(cell));
                self.process_post_return_hooks(VmValue::Array(hid), hooks)
            }
            "Bigarray.Genarray.create" => {
                let Some(&VmValue::Array(dhid)) = args.get(2) else {
                    return Err(bc_err("olangrun", "Genarray.create expected int array"));
                };
                let raw_dims = self.heap_array(dhid).unwrap_or(&[]).to_vec();
                let mut dims = Vec::with_capacity(raw_dims.len());
                let mut total: usize = 1;
                for dv in &raw_dims {
                    let Ok(d) = usize::try_from(extract_int(Some(dv))?) else {
                        return self.raise_invalid_arg("Bigarray.create: negative dimension");
                    };
                    dims.push(d);
                    total = total.saturating_mul(d);
                }
                let cell = BigarrayCell {
                    dims,
                    fortran_layout: is_fortran(args.get(1)),
                    data: vec![default_elem(args.first()); total],
                };
                let hid = self.alloc_heap(HeapCell::Bigarray(cell));
                self.process_post_return_hooks(VmValue::Array(hid), hooks)
            }
            _ => self.invoke_bigarray_access_builtin(name, args, hooks),
        }
    }

    /// Executes `Bigarray` dimension queries, `fill`, `get`, and `set` with C/Fortran bounds checking.
    ///
    /// # Arguments
    /// * `name` - `Bigarray.*` builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid handle.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn invoke_bigarray_access_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let Some(&VmValue::Array(hid)) = args.first() else {
            return Err(bc_err("olangrun", "Bigarray expected handle"));
        };
        let Some(HeapCell::Bigarray(ba_snap)) = self.get_heap(hid).cloned() else {
            return Err(bc_err("olangrun", "expected Bigarray heap cell"));
        };
        if name == "Bigarray.fill" {
            let val = args.get(1).cloned().unwrap_or(VmValue::Unit);
            let _ = self.heap_array_mut(hid).map(|data| data.fill(val));
            return self.process_post_return_hooks(VmValue::Unit, hooks);
        }
        match name {
            "Bigarray.Genarray.num_dims" => {
                let n = i64::try_from(ba_snap.dims.len()).unwrap_or(0);
                self.process_post_return_hooks(VmValue::Int(n), hooks)
            }
            "Bigarray.Genarray.dims" => {
                let dvec: Vec<VmValue> = ba_snap
                    .dims
                    .iter()
                    .map(|&d| VmValue::Int(i64::try_from(d).unwrap_or(0)))
                    .collect();
                let dhid = self.alloc_heap(HeapCell::Array(dvec));
                self.process_post_return_hooks(VmValue::Array(dhid), hooks)
            }
            "Bigarray.Genarray.nth_dim" => {
                let Ok(k) = usize::try_from(extract_int(args.get(1))?) else {
                    return self.raise_invalid_arg("Bigarray.nth_dim");
                };
                let Some(&d) = ba_snap.dims.get(k) else {
                    return self.raise_invalid_arg("Bigarray.nth_dim");
                };
                self.process_post_return_hooks(VmValue::Int(i64::try_from(d).unwrap_or(0)), hooks)
            }
            "Bigarray.Array1.dim" | "Bigarray.Array2.dim1" => {
                let d = ba_snap.dims.first().copied().unwrap_or(0);
                self.process_post_return_hooks(VmValue::Int(i64::try_from(d).unwrap_or(0)), hooks)
            }
            "Bigarray.Array2.dim2" => {
                let d = ba_snap.dims.get(1).copied().unwrap_or(0);
                self.process_post_return_hooks(VmValue::Int(i64::try_from(d).unwrap_or(0)), hooks)
            }
            "Bigarray.Array3.dim3" => {
                let d = ba_snap.dims.get(2).copied().unwrap_or(0);
                self.process_post_return_hooks(VmValue::Int(i64::try_from(d).unwrap_or(0)), hooks)
            }
            _ => self.invoke_bigarray_get_set(name, hid, &ba_snap, args, hooks),
        }
    }

    /// Computes linear offset into `ba` and performs `get` or `set` across 0D..ND `Bigarray`s.
    ///
    /// # Arguments
    /// * `name` - `Bigarray.*.get` or `Bigarray.*.set`.
    /// * `hid` - [`HeapId`] of `ba`.
    /// * `ba` - Cloned [`BigarrayCell`] metadata.
    /// * `args` - Arguments (`[ba, coords..., (val)]`).
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid coordinate types.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn invoke_bigarray_get_set(
        &mut self,
        name: &str,
        hid: HeapId,
        ba: &BigarrayCell,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let is_set = name.rsplit_once('.').is_some_and(|(_, op)| op == "set");
        let coords: Vec<i64> = if name.starts_with("Bigarray.Genarray.") {
            let Some(&VmValue::Array(chid)) = args.get(1) else {
                return Err(bc_err("olangrun", "Genarray expected int array coords"));
            };
            let slice = self.heap_array(chid).unwrap_or(&[]).to_vec();
            let mut v = Vec::with_capacity(slice.len());
            for c in &slice {
                v.push(extract_int(Some(c))?);
            }
            v
        } else if name.starts_with("Bigarray.Array0.") {
            Vec::new()
        } else {
            let end = if is_set {
                args.len().saturating_sub(1)
            } else {
                args.len()
            };
            let mut v = Vec::new();
            for c in args.get(1..end).unwrap_or(&[]) {
                v.push(extract_int(Some(c))?);
            }
            v
        };
        if coords.len() != ba.dims.len() {
            return self.raise_invalid_arg("Bigarray: wrong number of indices");
        }
        let mut flat: usize = 0;
        for (&raw_c, &dim) in coords.iter().zip(ba.dims.iter()) {
            let adj = if ba.fortran_layout {
                raw_c.checked_sub(1).unwrap_or(-1)
            } else {
                raw_c
            };
            let Ok(u_idx) = usize::try_from(adj) else {
                return self.raise_invalid_arg("index out of bounds");
            };
            if u_idx >= dim {
                return self.raise_invalid_arg("index out of bounds");
            }
            flat = flat.saturating_mul(dim).saturating_add(u_idx);
        }
        if is_set {
            let rhs = args.last().cloned().unwrap_or(VmValue::Unit);
            let _ = self
                .heap_array_mut(hid)
                .and_then(|data| data.get_mut(flat))
                .map(|slot| *slot = rhs);
            self.process_post_return_hooks(VmValue::Unit, hooks)
        } else {
            let val = ba.data.get(flat).cloned().unwrap_or(VmValue::Unit);
            self.process_post_return_hooks(val, hooks)
        }
    }

    /// Executes polymorphic `Hashtbl.*` builtins (backed by an association-list array cell + `olang-rt` Murmur3 hash).
    ///
    /// # Arguments
    /// * `name` - `Hashtbl.*` builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid table handle.
    pub(super) fn invoke_hashtbl_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        match name {
            "Hashtbl.hash" => {
                let v = args.first().unwrap_or(&VmValue::Unit);
                let h = seeded_structural_hash(0, v, &self.state.heap);
                self.process_post_return_hooks(VmValue::Int(h), hooks)
            }
            "Hashtbl.seeded_hash" => {
                let seed = u32::try_from(extract_int(args.first())? & 0xFFFF_FFFF).unwrap_or(0);
                let v = args.get(1).unwrap_or(&VmValue::Unit);
                let h = seeded_structural_hash(seed, v, &self.state.heap);
                self.process_post_return_hooks(VmValue::Int(h), hooks)
            }
            "Hashtbl.create" => {
                let hid = self.alloc_heap(HeapCell::Array(Vec::new()));
                self.process_post_return_hooks(VmValue::Array(hid), hooks)
            }
            _ => self.invoke_hashtbl_table_op(name, args, hooks),
        }
    }

    /// Executes `Hashtbl.{clear, add, replace, find, find_opt, find_all, mem, remove, length, to_seq_keys}`.
    ///
    /// # Arguments
    /// * `name` - `Hashtbl.*` operation.
    /// * `args` - `[tbl, ...]`.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid handle or functional key comparison.
    fn invoke_hashtbl_table_op(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let Some(&VmValue::Array(hid)) = args.first() else {
            return Err(bc_err("olangrun", "Hashtbl expected table handle"));
        };
        let Some(entries) = self.heap_array(hid).map(<[VmValue]>::to_vec) else {
            return Err(bc_err("olangrun", "Hashtbl expected array cell"));
        };
        let key = args.get(1).cloned().unwrap_or(VmValue::Unit);
        match name {
            "Hashtbl.clear" => {
                let _ = self.heap_array_mut(hid).map(Vec::clear);
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
            "Hashtbl.length" => {
                let n = i64::try_from(entries.len()).unwrap_or(0);
                self.process_post_return_hooks(VmValue::Int(n), hooks)
            }
            "Hashtbl.add" => {
                let val = args.get(2).cloned().unwrap_or(VmValue::Unit);
                let _ = self
                    .heap_array_mut(hid)
                    .map(|v| v.push(VmValue::Tuple(vec![key, val])));
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
            "Hashtbl.replace" => {
                let val = args.get(2).cloned().unwrap_or(VmValue::Unit);
                let hit = self.find_last_matching_key(&entries, &key)?;
                let pair = VmValue::Tuple(vec![key, val]);
                let _ = self.heap_array_mut(hid).map(|v| {
                    if let Some(slot) = hit.and_then(|(idx, _)| v.get_mut(idx)) {
                        *slot = pair;
                    } else {
                        v.push(pair);
                    }
                });
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
            "Hashtbl.remove" => {
                if let Some((idx, _)) = self.find_last_matching_key(&entries, &key)? {
                    let _ = self.heap_array_mut(hid).map(|v| v.remove(idx));
                }
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
            "Hashtbl.mem" => {
                let hit = self.find_last_matching_key(&entries, &key)?.is_some();
                self.process_post_return_hooks(VmValue::Bool(hit), hooks)
            }
            "Hashtbl.find" => {
                let Some((_, val)) = self.find_last_matching_key(&entries, &key)? else {
                    return self.raise_exception(make_nullary_exn("Not_found"));
                };
                self.process_post_return_hooks(val, hooks)
            }
            "Hashtbl.find_opt" => {
                let out = self
                    .find_last_matching_key(&entries, &key)?
                    .map_or_else(make_none, |(_, val)| make_some(val));
                self.process_post_return_hooks(out, hooks)
            }
            "Hashtbl.find_all" => {
                let mut vals = Vec::new();
                for entry in entries.iter().rev() {
                    if let Some((k, v)) = extract_kv_pair(entry)
                        && self.values_ieee_equal(k, &key)?
                    {
                        vals.push(v.clone());
                    }
                }
                self.process_post_return_hooks(slice_to_ocaml_list(&vals), hooks)
            }
            "Hashtbl.to_seq_keys" => {
                let keys: Vec<VmValue> = entries
                    .iter()
                    .filter_map(|e| extract_kv_pair(e).map(|(k, _)| k.clone()))
                    .collect();
                self.process_post_return_hooks(slice_to_ocaml_list(&keys), hooks)
            }
            _ => Err(bc_err(
                "olangrun",
                format!("unknown Hashtbl builtin '{name}'"),
            )),
        }
    }

    /// Finds the most-recently-inserted matching `(index, value)` in `entries` using OCaml structural equality.
    ///
    /// # Arguments
    /// * `entries` - `(key, val)` tuple slice.
    /// * `key` - Lookup key.
    ///
    /// # Returns
    /// `Ok(Some((index, val)))` on hit, `Ok(None)` on miss.
    ///
    /// # Errors
    /// Propagates functional comparison faults.
    fn find_last_matching_key(
        &self,
        entries: &[VmValue],
        key: &VmValue,
    ) -> OlangResult<Option<(usize, VmValue)>> {
        for rev_off in 0..entries.len() {
            let idx = entries.len().saturating_sub(1).saturating_sub(rev_off);
            if let Some((k, v)) = entries.get(idx).and_then(extract_kv_pair)
                && self.values_ieee_equal(k, key)?
            {
                return Ok(Some((idx, v.clone())));
            }
        }
        Ok(None)
    }

    /// Executes `Buffer.*`, `Dynarray.*`, `Queue.*`, `Stack.*`, and `Weak.*` mutable container builtins.
    ///
    /// # Arguments
    /// * `name` - Builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid container handle.
    pub(super) fn invoke_mutable_container_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        if name.starts_with("Buffer.") {
            return self.invoke_buffer_builtin(name, args, hooks);
        }
        if name.starts_with("Weak.") {
            #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
            {
                return self.invoke_weak_builtin(name, args, hooks);
            }
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            {
                return Err(bc_err(
                    "olangrun",
                    format!("Weak op '{name}' unsupported on freestanding WASM"),
                ));
            }
        }
        if name == "Dynarray.create" {
            let hid = self.alloc_heap(HeapCell::Array(Vec::new()));
            return self.process_post_return_hooks(VmValue::Array(hid), hooks);
        }
        if name == "Queue.add" || name == "Stack.push" {
            // Queue.add / Stack.push take `(elem, container)`!
            let elem = args.first().cloned().unwrap_or(VmValue::Unit);
            let Some(&VmValue::Array(hid)) = args.get(1) else {
                return Err(bc_err("olangrun", "Queue/Stack expected container"));
            };
            let _ = self.heap_array_mut(hid).map(|v| v.push(elem));
            return self.process_post_return_hooks(VmValue::Unit, hooks);
        }
        let Some(&VmValue::Array(hid)) = args.first() else {
            return Err(bc_err(
                "olangrun",
                "container builtin expected array handle",
            ));
        };
        self.invoke_dynarray_queue_stack_op(name, hid, args, hooks)
    }

    /// Executes `Dynarray`, `Queue.take`/`peek`, and `Stack.top` operations on `hid`.
    ///
    /// # Arguments
    /// * `name` - Builtin key.
    /// * `hid` - Backing [`HeapId`].
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on unknown operation.
    fn invoke_dynarray_queue_stack_op(
        &mut self,
        name: &str,
        hid: HeapId,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let res = match name {
            "Dynarray.is_empty" => {
                VmValue::Bool(self.heap_array(hid).is_none_or(<[VmValue]>::is_empty))
            }
            "Dynarray.clear" => {
                let _ = self.heap_array_mut(hid).map(Vec::clear);
                VmValue::Unit
            }
            "Dynarray.add_last" => {
                let elem = args.get(1).cloned().unwrap_or(VmValue::Unit);
                let _ = self.heap_array_mut(hid).map(|v| v.push(elem));
                VmValue::Unit
            }
            "Dynarray.pop_last" => {
                let popped = self.heap_array_mut(hid).and_then(Vec::pop);
                let Some(v) = popped else {
                    return self.raise_exception(make_nullary_exn("Empty"));
                };
                v
            }
            "Dynarray.pop_last_opt" => self
                .heap_array_mut(hid)
                .and_then(Vec::pop)
                .map_or_else(make_none, make_some),
            "Stack.top" => {
                let Some(v) = self.heap_array(hid).and_then(|s| s.last().cloned()) else {
                    return self.raise_exception(make_nullary_exn("Empty"));
                };
                v
            }
            "Stack.top_opt" => self
                .heap_array(hid)
                .and_then(|s| s.last().cloned())
                .map_or_else(make_none, make_some),
            "Queue.take" => {
                let Some(v) = self.heap_array_mut(hid).and_then(pop_front_vec) else {
                    return self.raise_exception(make_nullary_exn("Empty"));
                };
                v
            }
            "Queue.take_opt" => self
                .heap_array_mut(hid)
                .and_then(pop_front_vec)
                .map_or_else(make_none, make_some),
            "Queue.peek" => {
                let Some(v) = self.heap_array(hid).and_then(|s| s.first().cloned()) else {
                    return self.raise_exception(make_nullary_exn("Empty"));
                };
                v
            }
            "Queue.peek_opt" => self
                .heap_array(hid)
                .and_then(|s| s.first().cloned())
                .map_or_else(make_none, make_some),
            _ => return Err(bc_err("olangrun", format!("unknown container op '{name}'"))),
        };
        self.process_post_return_hooks(res, hooks)
    }

    /// Executes `Buffer.*` builtins backed by [`HeapCell::Bytes`].
    ///
    /// # Arguments
    /// * `name` - `Buffer.*` builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid handle.
    fn invoke_buffer_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        if name == "Buffer.create" {
            let cap = usize::try_from(extract_int(args.first())?.max(0)).unwrap_or(16);
            let hid = self.alloc_heap(HeapCell::Bytes(Vec::with_capacity(cap.min(4096))));
            return self.process_post_return_hooks(VmValue::Bytes(hid), hooks);
        }
        let Some(&VmValue::Bytes(hid)) = args.first() else {
            return Err(bc_err("olangrun", "Buffer expected buffer handle"));
        };
        let res = match name {
            "Buffer.contents" => {
                let s = self
                    .heap_bytes(hid)
                    .map_or_else(String::new, |b| String::from_utf8_lossy(b).into_owned());
                VmValue::String(s)
            }
            "Buffer.to_bytes" => {
                let cloned = self.heap_bytes(hid).unwrap_or(&[]).to_vec();
                VmValue::Bytes(self.alloc_heap(HeapCell::Bytes(cloned)))
            }
            "Buffer.clear" => {
                let _ = self.heap_bytes_mut(hid).map(Vec::clear);
                VmValue::Unit
            }
            "Buffer.add_char" => {
                let ch = extract_char(args.get(1))?;
                let _ = self.heap_bytes_mut(hid).map(|b| b.push(ch));
                VmValue::Unit
            }
            "Buffer.add_string" => {
                let s = extract_str(args.get(1))?;
                let _ = self
                    .heap_bytes_mut(hid)
                    .map(|b| b.extend_from_slice(s.as_bytes()));
                VmValue::Unit
            }
            "Buffer.add_bytes" | "Buffer.add_buffer" => {
                let Some(&VmValue::Bytes(src_hid)) = args.get(1) else {
                    return Err(bc_err("olangrun", "Buffer.add_bytes expected bytes"));
                };
                let chunk = self.heap_bytes(src_hid).unwrap_or(&[]).to_vec();
                let _ = self
                    .heap_bytes_mut(hid)
                    .map(|b| b.extend_from_slice(&chunk));
                VmValue::Unit
            }
            _ => return Err(bc_err("olangrun", format!("unknown Buffer op '{name}'"))),
        };
        self.process_post_return_hooks(res, hooks)
    }

    /// Executes `Weak.*` weak pointer array builtins (cleared automatically by GC sweep when unreachable!).
    ///
    /// # Arguments
    /// * `name` - `Weak.*` builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid handle.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn invoke_weak_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        if name == "Weak.create" {
            let Ok(n) = usize::try_from(extract_int(args.first())?) else {
                return self.raise_invalid_arg("Weak.create");
            };
            let hid = self.alloc_heap(HeapCell::WeakArray(vec![None; n]));
            return self.process_post_return_hooks(VmValue::Array(hid), hooks);
        }
        let Some(&VmValue::Array(hid)) = args.first() else {
            return Err(bc_err("olangrun", "Weak expected weak array"));
        };
        let Some(HeapCell::WeakArray(snap)) = self.get_heap(hid).cloned() else {
            return Err(bc_err("olangrun", "Weak expected WeakArray cell"));
        };
        match name {
            "Weak.length" => {
                let n = i64::try_from(snap.len()).unwrap_or(0);
                self.process_post_return_hooks(VmValue::Int(n), hooks)
            }
            "Weak.set" => {
                let Ok(idx) = usize::try_from(extract_int(args.get(1))?) else {
                    return self.raise_invalid_arg("Weak.set");
                };
                if idx >= snap.len() {
                    return self.raise_invalid_arg("Weak.set");
                }
                let opt_val = if let Some(VmValue::Variant {
                    tag,
                    payload: Some(inner),
                }) = args.get(2)
                    && tag == "Some"
                {
                    Some((**inner).clone())
                } else {
                    None
                };
                let heap_idx = usize::try_from(hid.0).unwrap_or(usize::MAX);
                let _ = self
                    .state
                    .heap
                    .weak_array_mut(heap_idx)
                    .and_then(|slots| slots.get_mut(idx))
                    .map(|slot| *slot = opt_val);
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
            "Weak.get" => {
                let Ok(idx) = usize::try_from(extract_int(args.get(1))?) else {
                    return self.raise_invalid_arg("Weak.get");
                };
                let Some(entry) = snap.get(idx) else {
                    return self.raise_invalid_arg("Weak.get");
                };
                let out = entry.clone().map_or_else(make_none, make_some);
                self.process_post_return_hooks(out, hooks)
            }
            "Weak.check" => {
                let Ok(idx) = usize::try_from(extract_int(args.get(1))?) else {
                    return self.raise_invalid_arg("Weak.check");
                };
                let Some(entry) = snap.get(idx) else {
                    return self.raise_invalid_arg("Weak.check");
                };
                self.process_post_return_hooks(VmValue::Bool(entry.is_some()), hooks)
            }
            _ => Err(bc_err("olangrun", format!("unknown Weak op '{name}'"))),
        }
    }

    /// Executes `Format.pp_print_*`, `Format.flush_str_formatter`, `Printf.fprintf`, and `Printf.bprintf`.
    ///
    /// # Arguments
    /// * `name` - Builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arguments.
    pub(super) fn invoke_format_and_fprintf_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        match name {
            "Format.flush_str_formatter" => {
                let out = std::mem::take(&mut self.state.str_formatter_buf);
                self.process_post_return_hooks(VmValue::String(out), hooks)
            }
            "Printf.fprintf" => {
                let fd = extract_int(args.first())?;
                let fmt = extract_str(args.get(1))?;
                let dest = match fd {
                    1 => PrintfDest::WriteStdout,
                    2 => PrintfDest::WriteStderr,
                    _ => PrintfDest::WriteOutChannel(u32::try_from(fd).unwrap_or(1)),
                };
                let segs = parse_printf_format(&fmt);
                self.advance_printf(dest, &segs, String::new(), &[], hooks)
            }
            "Printf.bprintf" => {
                let Some(&VmValue::Bytes(bhid)) = args.first() else {
                    return Err(bc_err("olangrun", "bprintf expected Buffer.t"));
                };
                let fmt = extract_str(args.get(1))?;
                let segs = parse_printf_format(&fmt);
                self.advance_printf(
                    PrintfDest::WriteBuffer(bhid),
                    &segs,
                    String::new(),
                    &[],
                    hooks,
                )
            }
            "Format.fprintf" => {
                let fmt_target = args.first();
                let fmt = extract_str(args.get(1))?;
                let dest = if fmt_target == Some(&VmValue::Int(-2)) {
                    PrintfDest::WriteStderr
                } else if fmt_target == Some(&VmValue::Int(-3)) {
                    PrintfDest::WriteStrFormatter
                } else if let Some(&VmValue::Bytes(bhid)) = fmt_target {
                    PrintfDest::WriteBuffer(bhid)
                } else {
                    PrintfDest::WriteStdout
                };
                let segs = parse_printf_format(&fmt);
                self.advance_printf(dest, &segs, String::new(), &[], hooks)
            }
            _ => {
                let piece = match name {
                    "Format.pp_print_string" => extract_str(args.get(1))?,
                    "Format.pp_print_int" => extract_int(args.get(1))?.to_string(),
                    "Format.pp_print_float" => format_ocaml_float(extract_float(args.get(1))?),
                    "Format.pp_print_char" => char::from(extract_char(args.get(1))?).to_string(),
                    "Format.pp_print_bool" => {
                        matches!(args.get(1), Some(VmValue::Bool(true))).to_string()
                    }
                    "Format.pp_print_newline" => String::from("\n"),
                    "Format.pp_print_space" => String::from(" "),
                    "Format.pp_print_cut" => String::new(),
                    _ => return Err(bc_err("olangrun", format!("unknown Format op '{name}'"))),
                };
                self.write_to_formatter(args.first(), &piece);
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
        }
    }

    /// Appends `text` to a `Format.formatter` (`std_formatter`, `err_formatter`, `str_formatter`, or `Buffer.t`).
    ///
    /// # Arguments
    /// * `fmt_val` - Formatter handle value.
    /// * `text` - Rendered text piece.
    pub(crate) fn write_to_formatter(&mut self, fmt_val: Option<&VmValue>, text: &str) {
        if fmt_val == Some(&VmValue::Int(-2)) {
            self.state.stderr.push_str(text);
        } else if fmt_val == Some(&VmValue::Int(-3)) {
            self.state.str_formatter_buf.push_str(text);
        } else if let Some(&VmValue::Bytes(bhid)) = fmt_val {
            let _ = self
                .heap_bytes_mut(bhid)
                .map(|b| b.extend_from_slice(text.as_bytes()));
        } else {
            self.state.stdout.push_str(text);
        }
    }

    /// Executes `Lexing.{from_string, lexeme, lexeme_char, lexeme_start, lexeme_end, new_line}`.
    ///
    /// # Arguments
    /// * `name` - `Lexing.*` builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid `lexbuf` record.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    pub(super) fn invoke_lexing_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        if name == "Lexing.from_string" {
            let s = extract_str(args.first())?;
            let rec = self.build_lexbuf_from_string(s);
            return self.process_post_return_hooks(rec, hooks);
        }
        let Some(&VmValue::Record(hid)) = args.first() else {
            return Err(bc_err("olangrun", "Lexing expected lexbuf"));
        };
        let m = self.heap_record(hid).cloned().unwrap_or_default();
        let get_i = |k: &str| {
            if let Some(VmValue::Int(n)) = m.get(k) {
                *n
            } else {
                0
            }
        };
        let start = get_i("lex_start_pos");
        let curr = get_i("lex_curr_pos");
        let abs = get_i("lex_abs_pos");
        let res = match name {
            "Lexing.lexeme_start" => VmValue::Int(abs.wrapping_add(start)),
            "Lexing.lexeme_end" => VmValue::Int(abs.wrapping_add(curr)),
            "Lexing.lexeme" => {
                let s = if let Some(&VmValue::Bytes(bhid)) = m.get("lex_buffer")
                    && let (Ok(st), Ok(en)) = (usize::try_from(start), usize::try_from(curr))
                {
                    self.heap_bytes(bhid)
                        .and_then(|b| b.get(st..en))
                        .map_or_else(String::new, |sl| String::from_utf8_lossy(sl).into_owned())
                } else {
                    String::new()
                };
                VmValue::String(s)
            }
            "Lexing.lexeme_char" => {
                let off = extract_int(args.get(1))?;
                let idx = usize::try_from(start.wrapping_add(off)).unwrap_or(usize::MAX);
                let Some(&VmValue::Bytes(bhid)) = m.get("lex_buffer") else {
                    return self.raise_invalid_arg("Lexing.lexeme_char");
                };
                let Some(&ch) = self.heap_bytes(bhid).and_then(|b| b.get(idx)) else {
                    return self.raise_invalid_arg("Lexing.lexeme_char");
                };
                VmValue::Char(ch)
            }
            "Lexing.new_line" => {
                if let Some(&VmValue::Record(cp_hid)) = m.get("lex_curr_p") {
                    let prev = self.heap_record(cp_hid).cloned().unwrap_or_default();
                    let lnum = if let Some(VmValue::Int(n)) = prev.get("pos_lnum") {
                        n.wrapping_add(1)
                    } else {
                        2
                    };
                    let cnum = if let Some(VmValue::Int(n)) = prev.get("pos_cnum") {
                        *n
                    } else {
                        curr
                    };
                    let mut next_p = prev;
                    next_p.insert(String::from("pos_lnum"), VmValue::Int(lnum));
                    next_p.insert(String::from("pos_bol"), VmValue::Int(cnum));
                    let new_hid = self.alloc_heap(HeapCell::Record(next_p));
                    let _ = self.heap_record_mut(hid).map(|lbm| {
                        lbm.insert(String::from("lex_curr_p"), VmValue::Record(new_hid))
                    });
                }
                VmValue::Unit
            }
            _ => return Err(bc_err("olangrun", format!("unknown Lexing op '{name}'"))),
        };
        self.process_post_return_hooks(res, hooks)
    }

    /// Allocates an initial `Lexing.lexbuf` record populated with `s`.
    ///
    /// # Arguments
    /// * `s` - Source string buffer.
    ///
    /// # Returns
    /// Allocated `VmValue::Record` representing `Lexing.lexbuf`.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn build_lexbuf_from_string(&mut self, s: String) -> VmValue {
        let len = i64::try_from(s.len()).unwrap_or(0);
        let bhid = self.alloc_heap(HeapCell::Bytes(s.into_bytes()));
        let mk_pos = |vm: &mut Self| {
            let mut p = BTreeMap::new();
            p.insert(String::from("pos_fname"), VmValue::String(String::new()));
            p.insert(String::from("pos_lnum"), VmValue::Int(1));
            p.insert(String::from("pos_bol"), VmValue::Int(0));
            p.insert(String::from("pos_cnum"), VmValue::Int(0));
            VmValue::Record(vm.alloc_heap(HeapCell::Record(p)))
        };
        let sp = mk_pos(self);
        let cp = mk_pos(self);
        let mut lb = BTreeMap::new();
        lb.insert(String::from("lex_buffer"), VmValue::Bytes(bhid));
        lb.insert(String::from("lex_buffer_len"), VmValue::Int(len));
        lb.insert(String::from("lex_abs_pos"), VmValue::Int(0));
        lb.insert(String::from("lex_start_pos"), VmValue::Int(0));
        lb.insert(String::from("lex_curr_pos"), VmValue::Int(len));
        lb.insert(String::from("lex_last_pos"), VmValue::Int(0));
        lb.insert(String::from("lex_last_action"), VmValue::Int(0));
        lb.insert(String::from("lex_eof_reached"), VmValue::Bool(true));
        lb.insert(String::from("lex_start_p"), sp);
        lb.insert(String::from("lex_curr_p"), cp);
        VmValue::Record(self.alloc_heap(HeapCell::Record(lb)))
    }

    /// Appends all remaining unread bytes from input channel `fd` (`0` = `stdin`).
    ///
    /// # Arguments
    /// * `fd` - Channel descriptor.
    ///
    /// # Returns
    /// Remaining UTF-8 channel contents.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    pub(super) fn read_all_from_in_channel(&mut self, fd: i64) -> String {
        if fd == 0 {
            let out = self
                .state
                .stdin_buffer
                .get(self.state.stdin_cursor..)
                .unwrap_or("")
                .to_owned();
            self.state.stdin_cursor = self.state.stdin_buffer.len();
            return out;
        }
        let ufd = u32::try_from(fd).unwrap_or(0);
        self.state
            .in_channels
            .get_mut(&ufd)
            .map_or_else(String::new, |ch| {
                let tail = ch.data.get(ch.cursor..).unwrap_or(&[]);
                let s = String::from_utf8_lossy(tail).into_owned();
                ch.cursor = ch.data.len();
                s
            })
    }

    /// Appends `bytes` to output channel `fd` (`1` = `stdout`, `2` = `stderr`, `>= 3` = file channel).
    ///
    /// # Arguments
    /// * `fd` - Output channel descriptor.
    /// * `bytes` - Bytes to write.
    pub(crate) fn write_to_out_channel(&mut self, fd: i64, bytes: &[u8]) {
        if fd == 1 {
            self.state.stdout.push_str(&String::from_utf8_lossy(bytes));
        } else if fd == 2 {
            self.state.stderr.push_str(&String::from_utf8_lossy(bytes));
        } else {
            let ufd = u32::try_from(fd).unwrap_or(0);
            if let Some(ch) = self.state.out_channels.get_mut(&ufd)
                && !ch.closed
            {
                ch.buffer.extend_from_slice(bytes);
            }
        }
    }
}

/// Pops the front element of `v` for `Queue.take` / `Queue.take_opt`.
///
/// # Arguments
/// * `v` - Backing queue vector.
///
/// # Returns
/// `Some(front)` if non-empty, else `None`.
fn pop_front_vec(v: &mut Vec<VmValue>) -> Option<VmValue> {
    if v.is_empty() {
        None
    } else {
        Some(v.remove(0))
    }
}

/// Extracts `(key, val)` from a 2-tuple [`VmValue::Tuple`].
///
/// # Arguments
/// * `entry` - Candidate `(key, val)` tuple.
///
/// # Returns
/// Borrowed `(key, val)` pair or `None`.
fn extract_kv_pair(entry: &VmValue) -> Option<(&VmValue, &VmValue)> {
    if let VmValue::Tuple(p) = entry {
        p.first().zip(p.get(1))
    } else {
        None
    }
}

impl Vm {
    /// Extends `String.*` and `Array.*` / `Bytes.*` operations invoked via `Vm::invoke_array_bytes_builtin`.
    ///
    /// # Arguments
    /// * `name` - Builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Returns
    /// `Ok(true)` if `name` matched and executed an extra `String`/`Array`/`Bytes` helper, else `Ok(false)`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] when the matched builtin encounters a type or bounds error.
    pub(crate) fn try_invoke_extra_seq_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<bool> {
        match name {
            "String.contains" => {
                let s = extract_str(args.first())?;
                let ch = char::from(extract_char(args.get(1))?);
                self.process_post_return_hooks(VmValue::Bool(s.contains(ch)), hooks)?;
                Ok(true)
            }
            "String.index_opt" => {
                let s = extract_str(args.first())?;
                let ch = extract_char(args.get(1))?;
                let out = s
                    .as_bytes()
                    .iter()
                    .position(|&b| b == ch)
                    .map_or_else(make_none, |i| {
                        make_some(VmValue::Int(i64::try_from(i).unwrap_or(0)))
                    });
                self.process_post_return_hooks(out, hooks)?;
                Ok(true)
            }
            "String.split_on_char" => {
                let ch = char::from(extract_char(args.first())?);
                let s = extract_str(args.get(1))?;
                let parts: Vec<VmValue> =
                    s.split(ch).map(|p| VmValue::String(p.to_owned())).collect();
                self.process_post_return_hooks(slice_to_ocaml_list(&parts), hooks)?;
                Ok(true)
            }
            "String.starts_with" => {
                let pfx = extract_str(args.first())?;
                let s = extract_str(args.get(1))?;
                self.process_post_return_hooks(VmValue::Bool(s.starts_with(&pfx)), hooks)?;
                Ok(true)
            }
            "String.ends_with" => {
                let sfx = extract_str(args.first())?;
                let s = extract_str(args.get(1))?;
                self.process_post_return_hooks(VmValue::Bool(s.ends_with(&sfx)), hooks)?;
                Ok(true)
            }
            "String.capitalize_ascii" => {
                let s = extract_str(args.first())?;
                let mut chars = s.chars();
                let out = chars.next().map_or_else(String::new, |first| {
                    let mut r = first.to_ascii_uppercase().to_string();
                    r.push_str(chars.as_str());
                    r
                });
                self.process_post_return_hooks(VmValue::String(out), hooks)?;
                Ok(true)
            }
            _ => try_invoke_extra_array_bytes_builtin(self, name, args, hooks),
        }
    }
}
