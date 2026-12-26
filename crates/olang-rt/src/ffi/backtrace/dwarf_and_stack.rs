// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! DWARF v4/v5 `.debug_line` decoder, `Printexc` slot formatting, and hardware frame-pointer walker.

use std::fmt::Write as _;

use crate::eh_frame::{read_sleb128, read_uleb128};
use crate::ports::{DwarfLineSectionPayload, DwarfReadPort};

use super::{BacktraceDebugEntry, register_backtrace_debug_range, resolve_backtrace_debug_entry};

/// Reads a NUL-terminated UTF-8 string from `bytes` starting at `*cur`, advancing `*cur` past the NUL byte.
///
/// # Arguments
/// * `bytes` - Source byte slice.
/// * `cur` - Mutable byte offset.
///
/// # Returns
/// `Some(String)` on NUL-terminated string, or `None` on truncation.
fn read_cstr_string(bytes: &[u8], cur: &mut usize) -> Option<String> {
    let tail = bytes.get(*cur..)?;
    let nul = tail.iter().position(|&b| b == 0)?;
    let text = String::from_utf8_lossy(tail.get(..nul)?).into_owned();
    *cur = cur.saturating_add(nul).saturating_add(1);
    Some(text)
}

/// Joins an optional directory and basename into a normalized source path.
///
/// # Arguments
/// * `dir` - Directory prefix (empty or `"."` yields `name` verbatim).
/// * `name` - File basename or relative path.
///
/// # Returns
/// Combined source file path.
fn join_dwarf_dir_and_file(dir: &str, name: &str) -> String {
    if dir.is_empty() || dir == "." || name.starts_with('/') {
        name.to_owned()
    } else {
        format!("{}/{name}", dir.trim_end_matches('/'))
    }
}

/// Decodes DWARF v4 directory and file-name tables from `unit[*cur..hdr_end]`.
///
/// # Arguments
/// * `unit` - `.debug_line` unit byte slice.
/// * `cur` - Mutable cursor positioned at `include_directories`.
///
/// # Returns
/// `Some((dirs, files))` where `files` is 1-based (`files[0]` = `""`).
fn parse_dwarf_v4_file_tables(unit: &[u8], cur: &mut usize) -> Option<(Vec<String>, Vec<String>)> {
    let mut dirs = vec![String::new()];
    loop {
        let s = read_cstr_string(unit, cur)?;
        if s.is_empty() {
            break;
        }
        dirs.push(s);
    }
    let mut files = vec![String::new()];
    loop {
        let name = read_cstr_string(unit, cur)?;
        if name.is_empty() {
            break;
        }
        let dir_idx = usize::try_from(read_uleb128(unit, cur)?).unwrap_or(0);
        let _ = read_uleb128(unit, cur)?;
        let _ = read_uleb128(unit, cur)?;
        let dir = dirs.get(dir_idx).map_or("", String::as_str);
        files.push(join_dwarf_dir_and_file(dir, &name));
    }
    Some((dirs, files))
}

/// Byte-order encoding of a DWARF v4/v5 `.debug_line` compilation unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DwarfEndian {
    /// Little-endian DWARF unit (`x86_64`, `aarch64`, `riscv64`, `powerpc64le`, `wasm32`).
    Little,
    /// Big-endian DWARF unit (`s390x`).
    Big,
}

impl DwarfEndian {
    /// Decodes a 2-byte `u16` in `self`'s byte order.
    ///
    /// # Arguments
    /// * `b` - 2-byte array.
    ///
    /// # Returns
    /// Decoded `u16`.
    const fn read_u16(self, b: [u8; 2]) -> u16 {
        match self {
            Self::Little => u16::from_le_bytes(b),
            Self::Big => u16::from_be_bytes(b),
        }
    }

    /// Decodes a 4-byte `u32` in `self`'s byte order.
    ///
    /// # Arguments
    /// * `b` - 4-byte array.
    ///
    /// # Returns
    /// Decoded `u32`.
    const fn read_u32(self, b: [u8; 4]) -> u32 {
        match self {
            Self::Little => u32::from_le_bytes(b),
            Self::Big => u32::from_be_bytes(b),
        }
    }

    /// Decodes an 8-byte `u64` in `self`'s byte order.
    ///
    /// # Arguments
    /// * `b` - 8-byte array.
    ///
    /// # Returns
    /// Decoded `u64`.
    const fn read_u64(self, b: [u8; 8]) -> u64 {
        match self {
            Self::Little => u64::from_le_bytes(b),
            Self::Big => u64::from_be_bytes(b),
        }
    }
}

/// Reads one DWARF v5 attribute value encoded with `form` from `unit[*cur..]`.
///
/// # Arguments
/// * `form` - `DW_FORM_*` code (`0x08` string, `0x1f` `line_strp`, `0x0b` data1, `0x05` data2, `0x0f` udata).
/// * `unit` - `.debug_line` unit byte slice.
/// * `cur` - Mutable byte offset.
/// * `line_str` - `.debug_line_str` string-table slice.
/// * `endian` - Unit [`DwarfEndian`].
///
/// # Returns
/// `Some((string_val, uint_val))` on supported form, or `None`.
fn read_dwarf_v5_form_val(
    form: u64,
    unit: &[u8],
    cur: &mut usize,
    line_str: &[u8],
    endian: DwarfEndian,
) -> Option<(String, usize)> {
    match form {
        0x08 => read_cstr_string(unit, cur).map(|s| (s, 0)),
        0x1f => {
            let off_bytes = unit
                .get(*cur..cur.saturating_add(4))
                .and_then(<[u8]>::first_chunk::<4>)?;
            *cur = cur.saturating_add(4);
            let mut str_cur = usize::try_from(endian.read_u32(*off_bytes)).unwrap_or(0);
            read_cstr_string(line_str, &mut str_cur).map(|s| (s, 0))
        }
        0x0b => {
            let &b = unit.get(*cur)?;
            *cur = cur.saturating_add(1);
            Some((String::new(), usize::from(b)))
        }
        0x05 => {
            let b2 = unit
                .get(*cur..cur.saturating_add(2))
                .and_then(<[u8]>::first_chunk::<2>)?;
            *cur = cur.saturating_add(2);
            Some((String::new(), usize::from(endian.read_u16(*b2))))
        }
        0x0f => {
            let v = usize::try_from(read_uleb128(unit, cur)?).unwrap_or(0);
            Some((String::new(), v))
        }
        _ => None,
    }
}

/// Decodes a DWARF v5 format-described directory or file table (`0`-based indexing).
///
/// # Arguments
/// * `unit` - `.debug_line` unit byte slice.
/// * `cur` - Mutable byte offset.
/// * `line_str` - `.debug_line_str` string-table slice.
/// * `dirs_opt` - `None` when reading `directories`, `Some(&dirs)` when reading `file_names`.
/// * `endian` - Unit [`DwarfEndian`].
///
/// # Returns
/// `Some(Vec<String>)` decoded path table, or `None` on malformed forms.
fn parse_dwarf_v5_path_list(
    unit: &[u8],
    cur: &mut usize,
    line_str: &[u8],
    dirs_opt: Option<&[String]>,
    endian: DwarfEndian,
) -> Option<Vec<String>> {
    let &fmt_cnt = unit.get(*cur)?;
    *cur = cur.saturating_add(1);
    let mut fmts = Vec::with_capacity(usize::from(fmt_cnt));
    for _ in 0..fmt_cnt {
        let ctype = read_uleb128(unit, cur)?;
        let form = read_uleb128(unit, cur)?;
        fmts.push((ctype, form));
    }
    let entry_cnt = usize::try_from(read_uleb128(unit, cur)?).unwrap_or(0);
    let mut out = Vec::with_capacity(entry_cnt);
    for _ in 0..entry_cnt {
        let mut path = String::new();
        let mut dir_idx = 0_usize;
        for &(ctype, form) in &fmts {
            let (s_val, u_val) = read_dwarf_v5_form_val(form, unit, cur, line_str, endian)?;
            if ctype == 1 {
                path = s_val;
            } else if ctype == 2 {
                dir_idx = u_val;
            }
        }
        let full = match dirs_opt {
            Some(dirs) => {
                join_dwarf_dir_and_file(dirs.get(dir_idx).map_or("", String::as_str), &path)
            }
            None => path,
        };
        out.push(full);
    }
    Some(out)
}

/// Parsed DWARF `.debug_line` v4/v5 unit header parameters.
struct DwarfLineHeader {
    /// Unit byte order (`Little` or `Big`).
    endian: DwarfEndian,
    /// DWARF version (`4` or `5`).
    version: u16,
    /// Minimum instruction byte length (`minimum_instruction_length`).
    min_inst_len: u8,
    /// Maximum operations per VLIW bundle (`>= 1`).
    max_ops_per_inst: u8,
    /// Signed `line_base` parameter for special opcodes.
    line_base: i8,
    /// Unsigned `line_range` parameter (`>= 1`) for special opcodes.
    line_range: u8,
    /// First special opcode (`opcode_base >= 1`).
    opcode_base: u8,
    /// Operand counts for standard opcodes `1..opcode_base`.
    std_op_lens: Vec<u8>,
    /// Decoded directory table.
    dirs: Vec<String>,
    /// Decoded file table (`1`-based in v4, `0`-based in v5).
    files: Vec<String>,
    /// Byte offset inside `unit` where the line-number bytecode program begins.
    prog_start: usize,
}

/// Parses one DWARF v4 or v5 `.debug_line` unit header from `unit`.
///
/// # Arguments
/// * `unit` - Slice of a single `.debug_line` unit (`after` 4-byte `unit_length`).
/// * `line_str` - Optional `.debug_line_str` bytes for DWARF v5 `DW_FORM_line_strp`.
/// * `endian` - Detected [`DwarfEndian`] for this unit.
///
/// # Returns
/// `Some(DwarfLineHeader)` when valid v4 or v5, else `None`.
fn parse_dwarf_line_unit_header(
    unit: &[u8],
    line_str: &[u8],
    endian: DwarfEndian,
) -> Option<DwarfLineHeader> {
    let ver = endian.read_u16(*unit.first_chunk::<2>()?);
    if ver != 4 && ver != 5 {
        return None;
    }
    let mut cur = if ver == 5 {
        let &addr_sz = unit.get(2)?;
        if addr_sz != 8 && addr_sz != 4 {
            return None;
        }
        4_usize
    } else {
        2_usize
    };
    let hdr_bytes = unit
        .get(cur..cur.saturating_add(4))
        .and_then(<[u8]>::first_chunk::<4>)?;
    let hdr_len = usize::try_from(endian.read_u32(*hdr_bytes)).unwrap_or(0);
    cur = cur.saturating_add(4);
    let prog_start = cur.saturating_add(hdr_len);
    if prog_start > unit.len() {
        return None;
    }
    let &[min_inst, max_ops, _def_stmt, lbase_u8, lrange, op_base] = unit
        .get(cur..cur.saturating_add(6))
        .and_then(<[u8]>::first_chunk::<6>)?;
    if min_inst == 0 || max_ops == 0 || lrange == 0 || op_base == 0 {
        return None;
    }
    cur = cur.saturating_add(6);
    let std_cnt = usize::from(op_base.saturating_sub(1));
    let std_op_lens = unit.get(cur..cur.saturating_add(std_cnt))?.to_vec();
    cur = cur.saturating_add(std_cnt);
    let (dirs, files) = if ver == 4 {
        parse_dwarf_v4_file_tables(unit, &mut cur)?
    } else {
        let d = parse_dwarf_v5_path_list(unit, &mut cur, line_str, None, endian)?;
        let f = parse_dwarf_v5_path_list(unit, &mut cur, line_str, Some(&d), endian)?;
        (d, f)
    };
    Some(DwarfLineHeader {
        endian,
        version: ver,
        min_inst_len: min_inst,
        max_ops_per_inst: max_ops,
        line_base: lbase_u8.cast_signed(),
        line_range: lrange,
        opcode_base: op_base,
        std_op_lens,
        dirs,
        files,
        prog_start,
    })
}

/// Emits `[prev_pc, next_pc)` into `out` when `prev_row` exists and `next_pc > prev_pc`.
///
/// # Arguments
/// * `prev_row` - Active `(slid_pc, file_idx, line, col)` row snapshot.
/// * `next_slid_pc` - Exclusive upper slid PC bound.
/// * `hdr` - [`DwarfLineHeader`] owning `files`.
/// * `out` - Output `(pc_start, pc_end, BacktraceDebugEntry)` accumulator.
fn flush_dwarf_line_row(
    prev_row: Option<(u64, usize, i64, i64)>,
    next_slid_pc: u64,
    hdr: &DwarfLineHeader,
    out: &mut Vec<(u64, u64, BacktraceDebugEntry)>,
) {
    let Some((start_pc, f_idx, line, col)) = prev_row else {
        return;
    };
    if next_slid_pc > start_pc && start_pc != 0 {
        let fname = hdr.files.get(f_idx).cloned().unwrap_or_default();
        if !fname.is_empty() {
            out.push((
                start_pc,
                next_slid_pc,
                BacktraceDebugEntry {
                    is_raise: false,
                    is_inline: false,
                    filename: fname,
                    line,
                    start_char: col,
                    end_char: col,
                    defname: String::new(),
                },
            ));
        }
    }
}

/// Steps one extended (`0x00`) DWARF `.debug_line` opcode (`DW_LNE_end_sequence`, `DW_LNE_set_address`, `DW_LNE_define_file`).
///
/// # Arguments
/// * `ext_slice` - Extended instruction payload bytes (`after` ULEB128 length).
/// * `hdr` - Mutable [`DwarfLineHeader`] (`files` extended on `DW_LNE_define_file`).
/// * `vm_slide` - Signed ASLR VM slide.
/// * `regs` - Mutable `(address, op_index, file_idx, line, col)` state registers.
/// * `prev_row` - Mutable pending matrix row.
/// * `out` - Output interval vector.
fn step_dwarf_extended_line_op(
    ext_slice: &[u8],
    hdr: &mut DwarfLineHeader,
    vm_slide: i64,
    regs: &mut (u64, u64, usize, i64, i64),
    prev_row: &mut Option<(u64, usize, i64, i64)>,
    out: &mut Vec<(u64, u64, BacktraceDebugEntry)>,
) {
    let Some((&sub_op, payload)) = ext_slice.split_first() else {
        return;
    };
    match sub_op {
        1 => {
            if let Some(end_slid) = regs.0.checked_add_signed(vm_slide) {
                flush_dwarf_line_row(*prev_row, end_slid, hdr, out);
            }
            *prev_row = None;
            *regs = (0, 0, 1, 1, 0);
        }
        2 => {
            if let Some(a8) = payload.first_chunk::<8>() {
                regs.0 = hdr.endian.read_u64(*a8);
                regs.1 = 0;
            } else if let Some(a4) = payload.first_chunk::<4>() {
                regs.0 = u64::from(hdr.endian.read_u32(*a4));
                regs.1 = 0;
            }
        }
        3 => {
            let mut c = 0_usize;
            if let Some(name) = read_cstr_string(payload, &mut c)
                && !name.is_empty()
            {
                let d_idx = read_uleb128(payload, &mut c)
                    .and_then(|v| usize::try_from(v).ok())
                    .unwrap_or(0);
                let dir = hdr.dirs.get(d_idx).map_or("", String::as_str);
                hdr.files.push(join_dwarf_dir_and_file(dir, &name));
            }
        }
        _ => {}
    }
}

/// Advances `(address, op_index)` by `op_advance` bundles under `hdr`'s VLIW parameters.
///
/// # Arguments
/// * `addr` - Mutable PC register.
/// * `op_idx` - Mutable VLIW operation index.
/// * `op_advance` - Operation advance count.
/// * `hdr` - [`DwarfLineHeader`] carrying `min_inst_len` and `max_ops_per_inst`.
fn advance_dwarf_pc(addr: &mut u64, op_idx: &mut u64, op_advance: u64, hdr: &DwarfLineHeader) {
    let max_ops = u64::from(hdr.max_ops_per_inst);
    let min_len = u64::from(hdr.min_inst_len);
    let total_ops = op_idx.saturating_add(op_advance);
    *addr = addr.saturating_add(
        total_ops
            .checked_div(max_ops)
            .unwrap_or(0)
            .saturating_mul(min_len),
    );
    *op_idx = total_ops.checked_rem(max_ops).unwrap_or(0);
}

/// Mutable execution state of the DWARF `.debug_line` bytecode evaluator.
struct DwarfLineVm<'a> {
    /// Unit header owning directory/file tables and line-program constants.
    hdr: &'a mut DwarfLineHeader,
    /// Signed ASLR VM slide added to emitted instruction addresses.
    vm_slide: i64,
    /// Precomputed `DW_LNS_const_add_pc` operation advance.
    const_op_adv: u64,
    /// `(address, op_index, file_idx, line, col)` state registers.
    regs: (u64, u64, usize, i64, i64),
    /// Pending matrix row awaiting the next address transition.
    prev_row: Option<(u64, usize, i64, i64)>,
    /// Output `(pc_start, pc_end, BacktraceDebugEntry)` accumulator.
    out: &'a mut Vec<(u64, u64, BacktraceDebugEntry)>,
}

/// Steps one standard (`1..opcode_base`) DWARF `.debug_line` opcode, returning `false` on truncated stream.
///
/// # Arguments
/// * `op` - Standard opcode byte (`1 <= op < vm.hdr.opcode_base`).
/// * `prog` - Line-program bytecode slice.
/// * `cur` - Mutable bytecode cursor.
/// * `vm` - Mutable [`DwarfLineVm`] state.
///
/// # Returns
/// `true` to continue decoding, `false` if an operand was truncated.
fn step_dwarf_standard_line_op(
    op: u8,
    prog: &[u8],
    cur: &mut usize,
    vm: &mut DwarfLineVm<'_>,
) -> bool {
    match op {
        1 => {
            if let Some(slid) = vm.regs.0.checked_add_signed(vm.vm_slide) {
                flush_dwarf_line_row(vm.prev_row, slid, vm.hdr, vm.out);
                vm.prev_row = Some((slid, vm.regs.2, vm.regs.3, vm.regs.4));
            }
        }
        2 => {
            let Some(adv) = read_uleb128(prog, cur) else {
                return false;
            };
            advance_dwarf_pc(&mut vm.regs.0, &mut vm.regs.1, adv, vm.hdr);
        }
        3 => {
            let Some(dl) = read_sleb128(prog, cur) else {
                return false;
            };
            vm.regs.3 = vm.regs.3.saturating_add(dl);
        }
        4 => {
            let Some(f) = read_uleb128(prog, cur) else {
                return false;
            };
            vm.regs.2 = usize::try_from(f).unwrap_or(0);
        }
        5 => {
            let Some(c) = read_uleb128(prog, cur) else {
                return false;
            };
            vm.regs.4 = i64::try_from(c).unwrap_or(0);
        }
        8 => advance_dwarf_pc(&mut vm.regs.0, &mut vm.regs.1, vm.const_op_adv, vm.hdr),
        9 => {
            let Some(b2) = prog
                .get(*cur..cur.saturating_add(2))
                .and_then(<[u8]>::first_chunk::<2>)
            else {
                return false;
            };
            *cur = cur.saturating_add(2);
            vm.regs.0 = vm
                .regs
                .0
                .saturating_add(u64::from(vm.hdr.endian.read_u16(*b2)));
            vm.regs.1 = 0;
        }
        _ => {
            let n_args = vm
                .hdr
                .std_op_lens
                .get(usize::from(op).saturating_sub(1))
                .copied()
                .unwrap_or(0);
            for _ in 0..n_args {
                let _ = read_uleb128(prog, cur);
            }
        }
    }
    true
}

/// Executes the line-number state machine for a single parsed [`DwarfLineHeader`] unit.
///
/// # Arguments
/// * `prog` - Raw line-program bytecode slice (`unit[hdr.prog_start..]`).
/// * `hdr` - Mutable [`DwarfLineHeader`].
/// * `vm_slide` - Signed ASLR VM slide.
/// * `out` - Output `(pc_start, pc_end, BacktraceDebugEntry)` accumulator.
fn run_dwarf_line_program(
    prog: &[u8],
    hdr: &mut DwarfLineHeader,
    vm_slide: i64,
    out: &mut Vec<(u64, u64, BacktraceDebugEntry)>,
) {
    let mut cur = 0_usize;
    let init_file = usize::from(hdr.version == 4);
    let const_op_adv = u64::from(255_u8.saturating_sub(hdr.opcode_base))
        .checked_div(u64::from(hdr.line_range))
        .unwrap_or(0);
    let mut vm = DwarfLineVm {
        hdr,
        vm_slide,
        const_op_adv,
        regs: (0, 0, init_file, 1, 0),
        prev_row: None,
        out,
    };

    while let Some(&op) = prog.get(cur) {
        cur = cur.saturating_add(1);
        if op == 0 {
            let Some(ext_len_u64) = read_uleb128(prog, &mut cur) else {
                break;
            };
            let ext_len = usize::try_from(ext_len_u64).unwrap_or(0);
            let Some(ext_slice) = prog.get(cur..cur.saturating_add(ext_len)) else {
                break;
            };
            cur = cur.saturating_add(ext_len);
            step_dwarf_extended_line_op(
                ext_slice,
                vm.hdr,
                vm.vm_slide,
                &mut vm.regs,
                &mut vm.prev_row,
                vm.out,
            );
        } else if op >= vm.hdr.opcode_base {
            let adj = op.saturating_sub(vm.hdr.opcode_base);
            let op_adv = u64::from(adj.checked_div(vm.hdr.line_range).unwrap_or(0));
            let line_inc = i64::from(vm.hdr.line_base)
                .saturating_add(i64::from(adj.checked_rem(vm.hdr.line_range).unwrap_or(0)));
            advance_dwarf_pc(&mut vm.regs.0, &mut vm.regs.1, op_adv, vm.hdr);
            vm.regs.3 = vm.regs.3.saturating_add(line_inc);
            if let Some(slid) = vm.regs.0.checked_add_signed(vm.vm_slide) {
                flush_dwarf_line_row(vm.prev_row, slid, vm.hdr, vm.out);
                vm.prev_row = Some((slid, vm.regs.2, vm.regs.3, vm.regs.4));
            }
        } else if !step_dwarf_standard_line_op(op, prog, &mut cur, &mut vm) {
            break;
        }
    }
}

/// Decodes all DWARF v4/v5 `.debug_line` compilation units (little- or big-endian) or MSF v7.00
/// `.pdb` `CodeView` C13 line tables inside `payload` into `(pc_start, pc_end, BacktraceDebugEntry)` intervals.
///
/// # Arguments
/// * `payload` - [`DwarfLineSectionPayload`] containing `.debug_line` (or `.pdb`), optional `.debug_line_str`, and `vm_slide`.
///
/// # Returns
/// Decoded half-open PC intervals with `.ml` source filename, line, and column metadata.
#[must_use]
pub fn parse_dwarf_debug_line_entries(
    payload: &DwarfLineSectionPayload,
) -> Vec<(u64, u64, BacktraceDebugEntry)> {
    let bytes = payload.debug_line.as_slice();
    if bytes.starts_with(crate::ports::MSF7_PDB_MAGIC) {
        return super::pdb_codeview::parse_pdb_debug_line_entries(bytes, payload.vm_slide);
    }
    let mut out = Vec::new();
    let mut off = 0_usize;
    while let Some(len_chunk) = bytes
        .get(off..off.saturating_add(4))
        .and_then(<[u8]>::first_chunk::<4>)
    {
        let endian = match bytes.get(off.saturating_add(4)..off.saturating_add(6)) {
            Some(&[0, v1]) if v1 != 0 => DwarfEndian::Big,
            _ => DwarfEndian::Little,
        };
        let unit_len = usize::try_from(endian.read_u32(*len_chunk)).unwrap_or(0);
        off = off.saturating_add(4);
        if unit_len == 0 || unit_len >= 0xFFFF_FFF0 {
            break;
        }
        let Some(unit) = bytes.get(off..off.saturating_add(unit_len)) else {
            break;
        };
        off = off.saturating_add(unit_len);
        if let Some(mut hdr) = parse_dwarf_line_unit_header(unit, &payload.debug_line_str, endian) {
            let prog = unit.get(hdr.prog_start..).unwrap_or(&[]);
            run_dwarf_line_program(prog, &mut hdr, payload.vm_slide, &mut out);
        }
    }
    out
}

/// Reads all `.debug_line` sections from `port` and registers their `[pc_start, pc_end)` rows into
/// the backtrace symbolization range table.
///
/// # Arguments
/// * `port` - [`DwarfReadPort`] supplying `.debug_line` section payloads.
///
/// # Returns
/// Total number of PC-range rows registered.
pub fn ingest_dwarf_debug_lines_from_port(port: &dyn DwarfReadPort) -> usize {
    let mut count = 0_usize;
    for payload in port.read_debug_line_sections() {
        for (lo, hi, entry) in parse_dwarf_debug_line_entries(&payload) {
            register_backtrace_debug_range(lo, hi, 0, entry);
            count = count.saturating_add(1);
        }
    }
    count
}

/// Formats a single resolved `(pos, BacktraceDebugEntry)` line identically to `Printexc.Slot.format`.
///
/// # Arguments
/// * `pos` - Zero-based emitted slot index (`0` = `"Raised at"`, `>= 1` = `"Called from"` / `"Re-raised at"`).
/// * `entry` - Resolved [`BacktraceDebugEntry`].
///
/// # Returns
/// `Some(formatted_line_with_newline)` when either `filename` or `defname` is non-empty, else `None`.
#[must_use]
pub fn format_backtrace_slot_line(pos: usize, entry: &BacktraceDebugEntry) -> Option<String> {
    if entry.filename.is_empty() && entry.defname.is_empty() {
        return None;
    }
    let action = match (entry.is_raise, pos == 0) {
        (true, true) => "Raised at",
        (true, false) => "Re-raised at",
        (false, true) => "Raised by primitive operation at",
        (false, false) => "Called from",
    };
    let inline_suffix = if entry.is_inline { " (inlined)" } else { "" };
    if entry.filename.is_empty() {
        return Some(format!("{action} {}{inline_suffix}\n", entry.defname));
    }
    let quoted_file = quote_backtrace_filename(&entry.filename);
    let prefix = if entry.defname.is_empty() {
        format!("{action} file ")
    } else {
        format!("{action} {} in file ", entry.defname)
    };
    Some(format!(
        "{prefix}{quoted_file}, line {}, characters {}-{}{inline_suffix}\n",
        entry.line, entry.start_char, entry.end_char
    ))
}

/// Escapes backslashes, quotes, and control bytes in `filename` matching `Printexc.quote_ocaml_string`.
///
/// # Arguments
/// * `filename` - Raw filename string.
///
/// # Returns
/// Double-quoted OCaml string literal.
fn quote_backtrace_filename(filename: &str) -> String {
    let mut out = String::with_capacity(filename.len().saturating_add(2));
    out.push('"');
    for &b in filename.as_bytes() {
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

/// Formats a raw return-PC slice (expanding all inlined frames `inline_depth = 0..`) into multi-line
/// OCaml `Printexc` backtrace text for `OCAMLRUNPARAM=b=1`.
///
/// # Arguments
/// * `pcs` - Captured untagged 63-bit return-PC words.
///
/// # Returns
/// Multi-line backtrace string (`""` if no PCs resolve to debug metadata).
#[must_use]
pub fn format_raw_backtrace_lines(pcs: &[u64]) -> String {
    let mut out = String::new();
    let mut emitted_pos = 0_usize;
    for &pc in pcs {
        let mut depth = 0_i64;
        while let Some(entry) = resolve_backtrace_debug_entry(pc, depth) {
            if let Some(line) = format_backtrace_slot_line(emitted_pos, &entry) {
                out.push_str(&line);
                emitted_pos = emitted_pos.saturating_add(1);
            }
            depth = depth.saturating_add(1);
            if depth > 64 {
                break;
            }
        }
    }
    out
}

/// Reads the current hardware frame pointer (`x29` on `aarch64`, `rbp` on `x86_64`, `s0` on `riscv64`,
/// `%r11` on `s390x`, `r31` on `powerpc64`).
///
/// # Returns
/// Active frame-pointer address.
#[inline(never)]
#[must_use]
pub(in crate::ffi) fn current_frame_pointer() -> usize {
    #[cfg(target_arch = "aarch64")]
    {
        let fp: usize;
        // SAFETY: Reading `x29` has no side effects and does not clobber any register or memory.
        unsafe {
            core::arch::asm!("mov {0}, x29", out(reg) fp, options(nomem, nostack, preserves_flags));
        }
        fp
    }
    #[cfg(target_arch = "x86_64")]
    {
        let fp: usize;
        // SAFETY: Reading `rbp` has no side effects and does not clobber any register or memory.
        unsafe {
            core::arch::asm!("mov {0}, rbp", out(reg) fp, options(nomem, nostack, preserves_flags));
        }
        fp
    }
    #[cfg(target_arch = "riscv64")]
    {
        let fp: usize;
        // SAFETY: Reading `s0` has no side effects and does not clobber any register or memory.
        unsafe {
            core::arch::asm!("mv {0}, s0", out(reg) fp, options(nomem, nostack, preserves_flags));
        }
        fp
    }
    #[cfg(target_arch = "s390x")]
    {
        let fp: usize;
        // SAFETY: Reading `%r11` has no side effects and does not clobber any register or memory.
        unsafe {
            core::arch::asm!("lgr {0}, %r11", out(reg) fp, options(nomem, nostack, preserves_flags));
        }
        fp
    }
    #[cfg(target_arch = "powerpc64")]
    {
        let fp: usize;
        // SAFETY: Reading `r31` has no side effects and does not clobber any register or memory.
        unsafe {
            core::arch::asm!("mr {0}, 31", out(reg) fp, options(nomem, nostack, preserves_flags));
        }
        fp
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_arch = "powerpc64",
    )))]
    {
        let anchor: usize = 0;
        (&raw const anchor).addr()
    }
}

/// Appends `(low_addr, high_addr)` to `ranges` iff `0 < low_addr < high_addr`.
///
/// # Arguments
/// * `ranges` - Destination `(low_addr, high_addr)` interval buffer.
/// * `low_addr` - Lower stack boundary.
/// * `high_addr` - Upper stack boundary.
pub fn push_validated_stack_bounds(
    ranges: &mut Vec<(usize, usize)>,
    low_addr: usize,
    high_addr: usize,
) {
    if low_addr > 0 && low_addr < high_addr {
        ranges.push((low_addr, high_addr));
    }
}

/// Appends the calling OS thread's stack bounds `(low_addr, high_addr)` onto `ranges` across
/// macOS, Linux/Android, FreeBSD/NetBSD/DragonFly, OpenBSD, and Windows.
///
/// # Arguments
/// * `ranges` - Destination `(low_addr, high_addr)` interval buffer.
pub(in crate::ffi) fn append_os_thread_stack_bounds(ranges: &mut Vec<(usize, usize)>) {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: `pthread_self`, `pthread_get_stackaddr_np`, and `pthread_get_stacksize_np`
        // are thread-safe Darwin `libSystem` queries on the calling thread.
        unsafe {
            let self_thr = libc::pthread_self();
            let top = libc::pthread_get_stackaddr_np(self_thr).addr();
            let sz = libc::pthread_get_stacksize_np(self_thr);
            push_validated_stack_bounds(ranges, top.saturating_sub(sz), top);
        }
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        // SAFETY: `pthread_getattr_np` + `pthread_attr_getstack` + `pthread_attr_destroy` query
        // the calling thread's mapped stack bounds without mutating thread state.
        unsafe {
            let mut attr: libc::pthread_attr_t = core::mem::zeroed();
            let mut stack_addr: *mut libc::c_void = core::ptr::null_mut();
            let mut stack_size: libc::size_t = 0;
            let _ = libc::pthread_getattr_np(libc::pthread_self(), &raw mut attr);
            let _ = libc::pthread_attr_getstack(
                &raw const attr,
                &raw mut stack_addr,
                &raw mut stack_size,
            );
            let _ = libc::pthread_attr_destroy(&raw mut attr);
            let base = stack_addr.addr();
            push_validated_stack_bounds(ranges, base, base.saturating_add(stack_size));
        }
    }
    #[cfg(any(target_os = "freebsd", target_os = "netbsd", target_os = "dragonfly",))]
    {
        // SAFETY: `pthread_attr_init` + `pthread_attr_get_np` + `pthread_attr_getstack` query BSD thread bounds.
        unsafe {
            let mut attr: libc::pthread_attr_t = core::mem::zeroed();
            if libc::pthread_attr_init(&raw mut attr) == 0 {
                if libc::pthread_attr_get_np(libc::pthread_self(), &raw mut attr) == 0 {
                    let mut stack_addr: *mut libc::c_void = core::ptr::null_mut();
                    let mut stack_size: libc::size_t = 0;
                    if libc::pthread_attr_getstack(
                        &raw const attr,
                        &raw mut stack_addr,
                        &raw mut stack_size,
                    ) == 0
                        && !stack_addr.is_null()
                    {
                        let base = stack_addr.addr();
                        push_validated_stack_bounds(ranges, base, base.saturating_add(stack_size));
                    }
                }
                let _ = libc::pthread_attr_destroy(&raw mut attr);
            }
        }
    }
    #[cfg(target_os = "openbsd")]
    {
        // SAFETY: `pthread_stackseg_np` reports `ss_sp` (stack top) and `ss_size` on OpenBSD.
        unsafe {
            let mut sinfo: libc::stack_t = core::mem::zeroed();
            if libc::pthread_stackseg_np(libc::pthread_self(), &raw mut sinfo) == 0
                && !sinfo.ss_sp.is_null()
            {
                let top = sinfo.ss_sp.addr();
                push_validated_stack_bounds(ranges, top.saturating_sub(sinfo.ss_size), top);
            }
        }
    }
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn GetCurrentThreadStackLimits(low_limit: *mut usize, high_limit: *mut usize);
        }
        let mut low: usize = 0;
        let mut high: usize = 0;
        // SAFETY: `GetCurrentThreadStackLimits` reads `TEB` `DeallocationStack` and `StackBase`.
        unsafe { GetCurrentThreadStackLimits(&raw mut low, &raw mut high) };
        push_validated_stack_bounds(ranges, low, high);
    }
    #[cfg(not(any(
        target_os = "macos",
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        windows,
    )))]
    {
        ranges.reserve(0);
    }
}

/// Walks a linked frame-pointer chain `[prev_fp, return_pc]` starting at `start_fp` within
/// validated mapped stack intervals `valid_ranges`, collecting up to `max_frames` return PCs.
///
/// # Arguments
/// * `start_fp` - Initial frame pointer (`x29` / `rbp` / `s0` / `%r11` / `r31`).
/// * `valid_ranges` - Sorted or unsorted `(low_addr, high_addr)` mapped stack intervals.
/// * `max_frames` - Maximum number of return-address entries to record.
///
/// # Returns
/// Vector of non-zero 63-bit-safe return-PC words.
#[must_use]
pub fn walk_fp_chain_within_ranges(
    start_fp: usize,
    valid_ranges: &[(usize, usize)],
    max_frames: usize,
) -> Vec<u64> {
    if max_frames == 0 || start_fp == 0 {
        return Vec::new();
    }
    let mut pcs = Vec::with_capacity(max_frames.min(64));
    let mut cur_fp = start_fp;
    while pcs.len() < max_frames {
        if (cur_fp & 0x7) != 0 {
            break;
        }
        let Some(end_frame) = cur_fp.checked_add(16) else {
            break;
        };
        if !valid_ranges
            .iter()
            .any(|&(lo, hi)| cur_fp >= lo && end_frame <= hi)
        {
            break;
        }
        let fp_ptr = core::ptr::with_exposed_provenance::<usize>(cur_fp);
        // SAFETY: `[cur_fp, cur_fp + 16)` is 8-byte aligned and verified within mapped stack `[lo, hi]`.
        let (next_fp, raw_ret_pc) = unsafe { (fp_ptr.read(), fp_ptr.add(1).read()) };
        let clean_pc = u64::try_from(raw_ret_pc).unwrap_or(0) & 0x3FFF_FFFF_FFFF_FFFF;
        if clean_pc != 0 {
            pcs.push(clean_pc);
        }
        if next_fp <= cur_fp {
            break;
        }
        cur_fp = next_fp;
    }
    pcs
}
