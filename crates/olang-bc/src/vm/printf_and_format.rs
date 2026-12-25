// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `Printf` / `Format` runtime formatting engine, value pretty-printer, and heap/unit mounting helpers.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use olang_error::OlangResult;
use olang_ports::fs::{FsPort, InMemoryFs};

use crate::bytecode::BytecodeUnit;

use super::{
    CallFrame, HeapCell, HeapId, LazyState, PostReturnHook, Vm, VmStatus, VmValue,
    pattern_and_builtins::{collect_list_elements, extract_str},
};

/// Runtime `Printf` / `Format` destination mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrintfDest {
    /// Return formatted `string` (`Printf.sprintf` / `Format.sprintf`).
    ReturnString,
    /// Append to VM `stdout` and return `()` (`Printf.printf` / `Format.printf`).
    WriteStdout,
    /// Append to VM `stderr` and return `()` (`Printf.eprintf` / `Format.eprintf`).
    WriteStderr,
    /// Append to open output channel descriptor `fd` and return `()` (`Printf.fprintf`).
    WriteOutChannel(u32),
    /// Append to heap `Buffer.t` (`Bytes`) cell and return `()` (`Printf.bprintf` / `Format.fprintf`).
    WriteBuffer(HeapId),
    /// Append to `Format.str_formatter` buffer and return `()`.
    WriteStrFormatter,
}

/// Parsed conversion token inside a `Printf` format string.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FmtSegment {
    /// Literal text chunk.
    Literal(String),
    /// Value conversion specifier (`%d`, `%04x`, `%.2f`, `%s`, `%S`, `%c`, `%B`).
    Spec {
        /// Conversion character (`'d'`, `'i'`, `'x'`, `'X'`, `'o'`, `'u'`, `'s'`, `'S'`, `'c'`, `'C'`, `'f'`, `'F'`, `'g'`, `'B'`, `'b'`).
        conv: char,
        /// Optional minimum field width.
        width: usize,
        /// Whether zero-padding (`'0'`) was requested.
        zero_pad: bool,
        /// Optional fractional precision after `.`.
        precision: Option<usize>,
    },
}

impl Vm {
    /// Loads `unit` and prepares its `"__init"` frame (`func_id == 0`) without executing steps yet.
    ///
    /// Used by [`crate::debugger::TimeTravelDebugger`] to start paused at step `0` before stepping.
    ///
    /// # Arguments
    /// * `unit` - Verified [`BytecodeUnit`] to mount.
    ///
    /// # Returns
    /// Assigned `unit_idx`.
    pub fn mount_unit_for_execution(&mut self, unit: BytecodeUnit) -> usize {
        let unit_idx = self.units.len();
        self.units.push(unit);
        self.state.unit_globals.push(BTreeMap::new());
        self.state.frames.clear();
        self.state.stack.clear();
        self.state.handlers.clear();
        self.state.active_root_unit = Some(unit_idx);
        self.state.pending_unit_queue.clear();
        self.state.frames.push(CallFrame {
            unit_idx,
            func_id: 0,
            pc: 0,
            stack_base: 0,
            locals: Vec::new(),
            captures: Vec::new(),
            post_return: Vec::new(),
        });
        self.state.status = VmStatus::Running;
        unit_idx
    }

    /// Mounts an ordered sequence of `0..N` linked [`BytecodeUnit`]s starting paused at step `0` of unit `0`.
    ///
    /// As each unit's `"__init"` returns, `publish_completed_unit` exports its module into
    /// `shared_globals` and transitions directly to the next unit's `"__init"` frame so the
    /// time-travel debugger traces every dependency module initializer from step `0`.
    ///
    /// # Arguments
    /// * `units` - Ordered [`BytecodeUnit`]s in link order.
    ///
    /// # Returns
    /// Assigned `unit_idx` slice range `(first_unit_idx, count)`.
    pub fn mount_units_for_execution(&mut self, units: Vec<BytecodeUnit>) -> (usize, usize) {
        let first_idx = self.units.len();
        let count = units.len();
        let mut indices = Vec::with_capacity(count);
        for u in units {
            let idx = self.units.len();
            self.units.push(u);
            self.state.unit_globals.push(BTreeMap::new());
            indices.push(idx);
        }
        self.state.frames.clear();
        self.state.stack.clear();
        self.state.handlers.clear();
        self.state.pending_unit_queue.clear();
        if let Some(&u0) = indices.first() {
            for &rest in indices.get(1..).unwrap_or(&[]).iter().rev() {
                self.state.pending_unit_queue.push(rest);
            }
            self.state.active_root_unit = Some(u0);
            self.state.frames.push(CallFrame {
                unit_idx: u0,
                func_id: 0,
                pc: 0,
                stack_base: 0,
                locals: Vec::new(),
                captures: Vec::new(),
                post_return: Vec::new(),
            });
            self.state.status = VmStatus::Running;
        } else {
            self.state.active_root_unit = None;
            self.state.status = VmStatus::Halted(VmValue::Unit);
        }
        (first_idx, count)
    }

    /// Publishes a completed top-level unit's `unit_globals` into `shared_globals`.
    ///
    /// Preserves pre-registered rich native stdlib companion bindings on lightweight wrapper units
    /// and merges `Stdlib` higher-order submodules cleanly into `shared_globals`.
    ///
    /// # Arguments
    /// * `unit_idx` - Completed `unit_idx`.
    pub(super) fn publish_completed_unit(&mut self, unit_idx: usize) {
        if self.mirror_globals_to_shared {
            return;
        }
        let unit_name = self
            .units
            .get(unit_idx)
            .map_or_default(|u| u.unit_name.clone());
        let is_stdlib_src = self
            .units
            .get(unit_idx)
            .is_some_and(|u| u.source_file.starts_with("stdlib/"));
        let ug = self
            .state
            .unit_globals
            .get(unit_idx)
            .cloned()
            .unwrap_or_default();
        if is_stdlib_src && unit_name == "Stdlib" {
            for (k, v) in &ug {
                if let (Some(new_m), Some(existing_m)) = (
                    v.as_module(),
                    self.state
                        .shared_globals
                        .get_mut(k)
                        .and_then(VmValue::as_module_mut),
                ) {
                    existing_m.extend(new_m.clone());
                } else {
                    self.state.shared_globals.insert(k.clone(), v.clone());
                }
            }
            let mut stdlib_mod = self.state.shared_globals.clone();
            stdlib_mod.extend(ug);
            self.state
                .shared_globals
                .insert(String::from("Stdlib"), VmValue::Module(stdlib_mod));
            return;
        }
        if is_stdlib_src {
            let _ = self
                .state
                .shared_globals
                .get_mut(&unit_name)
                .and_then(VmValue::as_module_mut)
                .map(|existing_m| existing_m.extend(ug));
            return;
        }
        self.state
            .shared_globals
            .insert(unit_name, VmValue::Module(ug));
    }

    /// Loads `unit`, runs its `"__init"` to completion, and publishes `<UnitName>` into `shared_globals`.
    ///
    /// # Arguments
    /// * `unit` - Verified [`BytecodeUnit`] to execute.
    ///
    /// # Returns
    /// Final [`VmValue`] returned by `unit`'s `"__init"`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::BytecodeExecution`] on fuel exhaustion, uncaught exception, or fault.
    pub fn eval_unit(&mut self, unit: BytecodeUnit) -> OlangResult<VmValue> {
        let _ = self.mount_unit_for_execution(unit);
        self.run_until_halt()
    }

    /// Executes loaded units sequentially, publishing each module and returning the last value.
    ///
    /// # Arguments
    /// * `units` - Ordered [`BytecodeUnit`]s to execute.
    ///
    /// # Returns
    /// Final [`VmValue`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on execution error.
    pub fn eval_units(&mut self, units: Vec<BytecodeUnit>) -> OlangResult<VmValue> {
        let _ = self.mount_units_for_execution(units);
        self.run_until_halt()
    }

    /// Executes a single [`BytecodeUnit`] routed against a borrowed hexagonal [`FsPort`].
    ///
    /// # Arguments
    /// * `unit` - Verified [`BytecodeUnit`] to execute.
    /// * `fs` - Borrowed [`FsPort`] servicing file I/O during execution.
    ///
    /// # Returns
    /// Final [`VmValue`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on runtime fault or I/O flush failure.
    pub fn eval_unit_with_fs(
        &mut self,
        unit: BytecodeUnit,
        fs: &dyn FsPort,
    ) -> OlangResult<VmValue> {
        self.eval_units_with_fs(vec![unit], fs)
    }

    /// Executes ordered [`BytecodeUnit`]s routed against a borrowed hexagonal [`FsPort`].
    ///
    /// # Arguments
    /// * `units` - Ordered [`BytecodeUnit`]s to execute.
    /// * `fs` - Borrowed [`FsPort`] servicing file I/O during execution.
    ///
    /// # Returns
    /// Final [`VmValue`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on runtime fault or I/O flush failure.
    pub fn eval_units_with_fs(
        &mut self,
        units: Vec<BytecodeUnit>,
        fs: &dyn FsPort,
    ) -> OlangResult<VmValue> {
        let had_custom_port = self.fs_port.is_some();
        let use_virtual_mirror =
            if !had_custom_port && let Ok(rel_files) = fs.list_files_recursive(Path::new("")) {
                let mirror = InMemoryFs::new();
                for p in rel_files {
                    if let Ok(bytes) = fs.read_bytes(&p) {
                        let _ = mirror.write_bytes(&p, &bytes);
                    }
                }
                self.fs_port = Some(Arc::new(mirror));
                self.scoped_fs_journal = Some(BTreeMap::new());
                true
            } else {
                false
            };
        let run_res = self.eval_units(units);
        if use_virtual_mirror {
            self.fs_port = None;
            for (path, entry) in self.scoped_fs_journal.take().unwrap_or_default() {
                match entry {
                    Some(bytes) => fs.write_bytes(&path, &bytes)?,
                    None => {
                        if fs.exists(&path) {
                            let _ = fs.remove_file(&path);
                        }
                    }
                }
            }
        }
        run_res
    }

    /// Formats a live [`VmValue`] in canonical OCaml 5.5 toplevel syntax (dereferencing heap cells).
    ///
    /// # Arguments
    /// * `val` - Runtime value to render.
    ///
    /// # Returns
    /// Human-readable OCaml representation (`42`, `[1; 2]`, `{contents = 7}`, `<fun>`).
    #[must_use]
    pub fn format_value(&self, val: &VmValue) -> String {
        self.format_value_bounded(val, 0)
    }

    /// Formats `val` with recursion depth bounding (`<= 16`).
    ///
    /// # Arguments
    /// * `val` - Value to render.
    /// * `depth` - Current nesting depth.
    ///
    /// # Returns
    /// Formatted string.
    fn format_value_bounded(&self, val: &VmValue, depth: usize) -> String {
        if depth > 16 {
            return String::from("...");
        }
        let next_d = depth.saturating_add(1);
        match val {
            VmValue::Unit => String::from("()"),
            VmValue::Bool(b) => b.to_string(),
            VmValue::Int(n) => n.to_string(),
            VmValue::Int32(n) => format!("{n}l"),
            VmValue::Int64(n) => format!("{n}L"),
            VmValue::Nativeint(n) => format!("{n}n"),
            VmValue::Float(f) => format_ocaml_float(*f),
            VmValue::Char(c) => format!("'{}'", escape_ocaml_char(*c)),
            VmValue::String(s) => format!("\"{}\"", escape_ocaml_str(s)),
            VmValue::Tuple(items) => {
                let parts: Vec<String> = items
                    .iter()
                    .map(|x| self.format_value_bounded(x, next_d))
                    .collect();
                format!("({})", parts.join(", "))
            }
            VmValue::Variant { tag, payload } | VmValue::ExtVariant { tag, payload, .. } => {
                self.format_variant(tag, payload.as_deref(), next_d)
            }
            VmValue::ExtCtor { tag, .. } => tag.clone(),
            VmValue::Record(hid) => self.format_record(*hid, next_d),
            VmValue::Array(hid) => self.format_array(*hid, next_d),
            VmValue::Bytes(hid) => self.heap_bytes(*hid).map_or_else(
                || String::from("\"<bytes>\""),
                |b| format!("\"{}\"", escape_ocaml_str(&String::from_utf8_lossy(b))),
            ),
            VmValue::Lazy(hid) => {
                if let Some(HeapCell::Lazy(LazyState::Evaluated(v))) = self.get_heap(*hid) {
                    self.format_value_bounded(v, next_d)
                } else {
                    String::from("<lazy>")
                }
            }
            VmValue::Object { .. } => String::from("<obj>"),
            VmValue::Continuation(_) | VmValue::ShallowCont(_) => String::from("<continuation>"),
            VmValue::Closure { .. } | VmValue::Builtin { .. } | VmValue::PrintfAccum { .. } => {
                String::from("<fun>")
            }
            VmValue::Module(_) => String::from("<module>"),
        }
    }

    /// Formats variant and list (`[]` / `::`) values cleanly.
    ///
    /// # Arguments
    /// * `tag` - Constructor name.
    /// * `payload` - Optional payload.
    /// * `depth` - Recursion depth.
    ///
    /// # Returns
    /// Canonical OCaml list or constructor string.
    fn format_variant(&self, tag: &str, payload: Option<&VmValue>, depth: usize) -> String {
        if tag == "[]" && payload.is_none() {
            return String::from("[]");
        }
        if tag == "::"
            && let Some(p) = payload
            && let Some(elems) = collect_list_elements(p)
        {
            let rendered: Vec<String> = elems
                .iter()
                .map(|e| self.format_value_bounded(e, depth))
                .collect();
            return format!("[{}]", rendered.join("; "));
        }
        payload.map_or_else(
            || tag.to_owned(),
            |p| {
                let ps = self.format_value_bounded(p, depth);
                if matches!(
                    p,
                    VmValue::Variant {
                        payload: Some(_),
                        ..
                    } | VmValue::ExtVariant {
                        payload: Some(_),
                        ..
                    }
                ) && !ps.starts_with('[')
                {
                    format!("{tag} ({ps})")
                } else {
                    format!("{tag} {ps}")
                }
            },
        )
    }

    /// Formats a heap record `{ f1 = v1; f2 = v2 }`.
    ///
    /// # Arguments
    /// * `hid` - Record [`HeapId`].
    /// * `depth` - Recursion depth.
    ///
    /// # Returns
    /// Canonical OCaml record string.
    fn format_record(&self, hid: HeapId, depth: usize) -> String {
        self.heap_record(hid).map_or_else(
            || String::from("{<record>}"),
            |fields| {
                let parts: Vec<String> = fields
                    .iter()
                    .map(|(k, v)| format!("{k} = {}", self.format_value_bounded(v, depth)))
                    .collect();
                format!("{{{}}}", parts.join("; "))
            },
        )
    }

    /// Formats a heap array `[| e1; e2 |]`.
    ///
    /// # Arguments
    /// * `hid` - Array [`HeapId`].
    /// * `depth` - Recursion depth.
    ///
    /// # Returns
    /// Canonical OCaml array string.
    fn format_array(&self, hid: HeapId, depth: usize) -> String {
        self.heap_array(hid).map_or_else(
            || String::from("[||]"),
            |elems| {
                let parts: Vec<String> = elems
                    .iter()
                    .map(|v| self.format_value_bounded(v, depth))
                    .collect();
                format!("[|{}|]", parts.join("; "))
            },
        )
    }

    /// Allocates `cell` on `self.state.heap` (recycling free-list slots when available) and returns its [`HeapId`].
    ///
    /// # Arguments
    /// * `cell` - [`HeapCell`] to store.
    ///
    /// # Returns
    /// Fresh or recycled [`HeapId`].
    pub(crate) fn alloc_heap(&mut self, cell: HeapCell) -> HeapId {
        self.state.heap.alloc(cell)
    }

    /// Looks up a shared [`HeapCell`] by [`HeapId`].
    ///
    /// # Arguments
    /// * `id` - Target [`HeapId`].
    ///
    /// # Returns
    /// `Some(&HeapCell)` if valid.
    pub(crate) fn get_heap(&self, id: HeapId) -> Option<&HeapCell> {
        let idx = usize::try_from(id.0).unwrap_or(usize::MAX);
        self.state.heap.get(idx)
    }

    /// Looks up a mutable [`HeapCell`] by [`HeapId`].
    ///
    /// # Arguments
    /// * `id` - Target [`HeapId`].
    ///
    /// # Returns
    /// `Some(&mut HeapCell)` if valid.
    pub(crate) fn get_heap_mut(&mut self, id: HeapId) -> Option<&mut HeapCell> {
        let idx = usize::try_from(id.0).unwrap_or(usize::MAX);
        self.state.heap.get_mut(idx)
    }

    /// Looks up a shared record field map on `self.state.heap`.
    ///
    /// # Arguments
    /// * `id` - Record [`HeapId`].
    ///
    /// # Returns
    /// `Some(&BTreeMap)` when `id` names a [`HeapCell::Record`].
    pub(crate) fn heap_record(&self, id: HeapId) -> Option<&BTreeMap<String, VmValue>> {
        match self.get_heap(id)? {
            HeapCell::Record(m) => Some(m),
            HeapCell::Array(_)
            | HeapCell::Bytes(_)
            | HeapCell::Lazy(_)
            | HeapCell::Continuation(_)
            | HeapCell::ShallowContinuation(_)
            | HeapCell::Bigarray(_)
            | HeapCell::WeakArray(_) => None,
        }
    }

    /// Looks up a mutable record field map on `self.state.heap`.
    ///
    /// # Arguments
    /// * `id` - Record [`HeapId`].
    ///
    /// # Returns
    /// `Some(&mut BTreeMap)` when `id` names a [`HeapCell::Record`].
    pub(crate) fn heap_record_mut(&mut self, id: HeapId) -> Option<&mut BTreeMap<String, VmValue>> {
        match self.get_heap_mut(id)? {
            HeapCell::Record(m) => Some(m),
            HeapCell::Array(_)
            | HeapCell::Bytes(_)
            | HeapCell::Lazy(_)
            | HeapCell::Continuation(_)
            | HeapCell::ShallowContinuation(_)
            | HeapCell::Bigarray(_)
            | HeapCell::WeakArray(_) => None,
        }
    }

    /// Looks up a shared array slice on `self.state.heap`.
    ///
    /// # Arguments
    /// * `id` - Array [`HeapId`].
    ///
    /// # Returns
    /// `Some(&[VmValue])` when `id` names a [`HeapCell::Array`].
    pub(crate) fn heap_array(&self, id: HeapId) -> Option<&[VmValue]> {
        match self.get_heap(id)? {
            HeapCell::Array(v) => Some(v.as_slice()),
            HeapCell::Bigarray(ba) => Some(ba.data.as_slice()),
            HeapCell::Record(_)
            | HeapCell::Bytes(_)
            | HeapCell::Lazy(_)
            | HeapCell::Continuation(_)
            | HeapCell::ShallowContinuation(_)
            | HeapCell::WeakArray(_) => None,
        }
    }

    /// Looks up a mutable array vector on `self.state.heap`.
    ///
    /// # Arguments
    /// * `id` - Array [`HeapId`].
    ///
    /// # Returns
    /// `Some(&mut Vec<VmValue>)` when `id` names a [`HeapCell::Array`].
    pub(crate) fn heap_array_mut(&mut self, id: HeapId) -> Option<&mut Vec<VmValue>> {
        match self.get_heap_mut(id)? {
            HeapCell::Array(v) => Some(v),
            HeapCell::Bigarray(ba) => Some(&mut ba.data),
            HeapCell::Record(_)
            | HeapCell::Bytes(_)
            | HeapCell::Lazy(_)
            | HeapCell::Continuation(_)
            | HeapCell::ShallowContinuation(_)
            | HeapCell::WeakArray(_) => None,
        }
    }

    /// Looks up a shared byte buffer slice on `self.state.heap`.
    ///
    /// # Arguments
    /// * `id` - Bytes [`HeapId`].
    ///
    /// # Returns
    /// `Some(&[u8])` when `id` names a [`HeapCell::Bytes`].
    pub(crate) fn heap_bytes(&self, id: HeapId) -> Option<&[u8]> {
        match self.get_heap(id)? {
            HeapCell::Bytes(b) => Some(b.as_slice()),
            HeapCell::Record(_)
            | HeapCell::Array(_)
            | HeapCell::Lazy(_)
            | HeapCell::Continuation(_)
            | HeapCell::ShallowContinuation(_)
            | HeapCell::Bigarray(_)
            | HeapCell::WeakArray(_) => None,
        }
    }

    /// Looks up a mutable byte buffer on `self.state.heap`.
    ///
    /// # Arguments
    /// * `id` - Bytes [`HeapId`].
    ///
    /// # Returns
    /// `Some(&mut Vec<u8>)` when `id` names a [`HeapCell::Bytes`].
    pub(crate) fn heap_bytes_mut(&mut self, id: HeapId) -> Option<&mut Vec<u8>> {
        match self.get_heap_mut(id)? {
            HeapCell::Bytes(b) => Some(b),
            HeapCell::Record(_)
            | HeapCell::Array(_)
            | HeapCell::Lazy(_)
            | HeapCell::Continuation(_)
            | HeapCell::ShallowContinuation(_)
            | HeapCell::Bigarray(_)
            | HeapCell::WeakArray(_) => None,
        }
    }

    /// Advances a curried [`VmValue::PrintfAccum`] over `args`.
    ///
    /// # Arguments
    /// * `dest` - [`PrintfDest`].
    /// * `remaining` - Remaining [`FmtSegment`]s.
    /// * `rendered` - Accumulated output string so far.
    /// * `args` - Newly supplied arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on argument mismatch.
    pub(crate) fn advance_printf(
        &mut self,
        dest: PrintfDest,
        remaining: &[FmtSegment],
        mut rendered: String,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let mut seg_idx: usize = 0;
        let mut arg_idx: usize = 0;
        while let Some(seg) = remaining.get(seg_idx) {
            match seg {
                FmtSegment::Literal(lit) => {
                    rendered.push_str(lit);
                    seg_idx = seg_idx.saturating_add(1);
                }
                FmtSegment::Spec {
                    conv,
                    width,
                    zero_pad,
                    precision,
                } => {
                    let Some(arg) = args.get(arg_idx) else {
                        let accum = VmValue::PrintfAccum {
                            dest,
                            remaining: remaining.get(seg_idx..).unwrap_or(&[]).to_vec(),
                            rendered,
                        };
                        return self.process_post_return_hooks(accum, hooks);
                    };
                    rendered.push_str(&format_printf_arg(
                        *conv, *width, *zero_pad, *precision, arg,
                    ));
                    seg_idx = seg_idx.saturating_add(1);
                    arg_idx = arg_idx.saturating_add(1);
                }
            }
        }
        let final_val = match dest {
            PrintfDest::ReturnString => VmValue::String(rendered),
            PrintfDest::WriteStdout => {
                self.state.stdout.push_str(&rendered);
                VmValue::Unit
            }
            PrintfDest::WriteStderr => {
                self.state.stderr.push_str(&rendered);
                VmValue::Unit
            }
            PrintfDest::WriteOutChannel(fd) => {
                self.write_to_out_channel(i64::from(fd), rendered.as_bytes());
                VmValue::Unit
            }
            PrintfDest::WriteBuffer(bhid) => {
                let _ = self
                    .heap_bytes_mut(bhid)
                    .map(|buf| buf.extend_from_slice(rendered.as_bytes()));
                VmValue::Unit
            }
            PrintfDest::WriteStrFormatter => {
                self.state.str_formatter_buf.push_str(&rendered);
                VmValue::Unit
            }
        };
        let extra = args.get(arg_idx..).unwrap_or(&[]).to_vec();
        let mut all_hooks = Vec::new();
        if !extra.is_empty() {
            all_hooks.push(PostReturnHook::ApplyRemaining(extra));
        }
        all_hooks.extend_from_slice(hooks);
        self.process_post_return_hooks(final_val, &all_hooks)
    }

    /// Initializes `Printf.sprintf` / `printf` / `eprintf` from a format string argument.
    ///
    /// # Arguments
    /// * `dest` - [`PrintfDest`].
    /// * `args` - `[format_string]`.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if format argument is not a string.
    pub(super) fn start_printf(
        &mut self,
        dest: PrintfDest,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let fmt = extract_str(args.first())?;
        let segments = parse_printf_format(&fmt);
        self.advance_printf(dest, &segments, String::new(), &[], hooks)
    }
}

/// Parses an OCaml `Printf` format string into [`FmtSegment`]s.
///
/// # Arguments
/// * `fmt` - Format string text.
///
/// # Returns
/// Ordered [`FmtSegment`] vector.
#[must_use]
pub fn parse_printf_format(fmt: &str) -> Vec<FmtSegment> {
    let mut out = Vec::new();
    let mut lit = String::new();
    let mut chars = fmt.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch != '%' {
            lit.push(ch);
            continue;
        }
        match chars.peek().copied() {
            Some('%') => {
                let _ = chars.next();
                lit.push('%');
            }
            Some('!') => {
                let _ = chars.next();
            }
            None => lit.push('%'),
            Some(_) => {
                if !lit.is_empty() {
                    out.push(FmtSegment::Literal(std::mem::take(&mut lit)));
                }
                let mut zero_pad = false;
                while let Some(&flag) = chars.peek()
                    && matches!(flag, '0' | '-' | '+' | ' ')
                {
                    if flag == '0' {
                        zero_pad = true;
                    }
                    let _ = chars.next();
                }
                let mut width: usize = 0;
                while let Some(&d) = chars.peek()
                    && d.is_ascii_digit()
                {
                    let _ = chars.next();
                    width = width.saturating_mul(10).saturating_add(
                        usize::try_from(u32::from(d).saturating_sub(48)).unwrap_or(0),
                    );
                }
                let precision = if chars.peek() == Some(&'.') {
                    let _ = chars.next();
                    let mut p: usize = 0;
                    while let Some(&d) = chars.peek()
                        && d.is_ascii_digit()
                    {
                        let _ = chars.next();
                        p = p.saturating_mul(10).saturating_add(
                            usize::try_from(u32::from(d).saturating_sub(48)).unwrap_or(0),
                        );
                    }
                    Some(p)
                } else {
                    None
                };
                if matches!(chars.peek(), Some('l' | 'L' | 'n')) {
                    let _ = chars.next();
                }
                let conv = chars.next().unwrap_or('s');
                out.push(FmtSegment::Spec {
                    conv,
                    width,
                    zero_pad,
                    precision,
                });
            }
        }
    }
    if !lit.is_empty() {
        out.push(FmtSegment::Literal(lit));
    }
    out
}

/// Formats one [`VmValue`] argument according to a `Printf` conversion specifier.
///
/// # Arguments
/// * `conv` - Conversion character.
/// * `width` - Minimum field width.
/// * `zero_pad` - Zero-pad flag.
/// * `precision` - Optional float precision.
/// * `val` - Supplied [`VmValue`].
///
/// # Returns
/// Rendered argument substring.
fn format_printf_arg(
    conv: char,
    width: usize,
    zero_pad: bool,
    precision: Option<usize>,
    val: &VmValue,
) -> String {
    let raw = match (conv, val) {
        ('d' | 'i' | 'u', VmValue::Int(n) | VmValue::Int64(n) | VmValue::Nativeint(n)) => {
            n.to_string()
        }
        ('d' | 'i' | 'u', VmValue::Int32(n)) => n.to_string(),
        ('x', VmValue::Int(n) | VmValue::Int64(n) | VmValue::Nativeint(n)) => format!("{n:x}"),
        ('x', VmValue::Int32(n)) => format!("{n:x}"),
        ('X', VmValue::Int(n) | VmValue::Int64(n) | VmValue::Nativeint(n)) => format!("{n:X}"),
        ('X', VmValue::Int32(n)) => format!("{n:X}"),
        ('o', VmValue::Int(n) | VmValue::Int64(n) | VmValue::Nativeint(n)) => format!("{n:o}"),
        ('o', VmValue::Int32(n)) => format!("{n:o}"),
        ('s', VmValue::String(s)) => s.clone(),
        ('S', VmValue::String(s)) => format!("\"{}\"", escape_ocaml_str(s)),
        ('c', VmValue::Char(c)) => char::from(*c).to_string(),
        ('C', VmValue::Char(c)) => format!("'{}'", escape_ocaml_char(*c)),
        ('B' | 'b', VmValue::Bool(b)) => b.to_string(),
        ('f' | 'F' | 'g', VmValue::Float(f)) => precision.map_or_else(
            || {
                if conv == 'F' {
                    format_ocaml_float(*f)
                } else {
                    format!("{f:.6}")
                }
            },
            |prec| format!("{f:.prec$}"),
        ),
        _ => String::from("?"),
    };
    if raw.len() >= width {
        return raw;
    }
    let pad_ch = if zero_pad { '0' } else { ' ' };
    let pad_n = width.saturating_sub(raw.len());
    let mut padded: String = std::iter::repeat_n(pad_ch, pad_n).collect();
    padded.push_str(&raw);
    padded
}

/// Formats an `f64` ensuring a trailing `.` on whole numbers matching OCaml (`3.` / `3.5`).
///
/// # Arguments
/// * `f` - Float value.
///
/// # Returns
/// OCaml-formatted float string.
#[must_use]
pub fn format_ocaml_float(f: f64) -> String {
    if f.is_nan() {
        return String::from("nan");
    }
    if f.is_infinite() {
        return if f.is_sign_negative() {
            String::from("-infinity")
        } else {
            String::from("infinity")
        };
    }
    let s = f.to_string();
    if s.contains('.') { s } else { format!("{s}.") }
}

/// Escapes an 8-bit OCaml character literal body.
///
/// # Arguments
/// * `b` - Raw byte.
///
/// # Returns
/// Escaped character text.
fn escape_ocaml_char(b: u8) -> String {
    match b {
        b'\\' => String::from("\\\\"),
        b'\'' => String::from("\\'"),
        b'\n' => String::from("\\n"),
        b'\r' => String::from("\\r"),
        b'\t' => String::from("\\t"),
        0x20..=0x7E => char::from(b).to_string(),
        _ => format!("\\{b:03}"),
    }
}

/// Escapes an OCaml double-quoted string literal body.
///
/// # Arguments
/// * `s` - Raw string slice.
///
/// # Returns
/// Escaped string text.
fn escape_ocaml_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(ch),
        }
    }
    out
}
