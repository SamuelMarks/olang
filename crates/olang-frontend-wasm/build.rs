// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Build script for `olang-frontend-wasm` generating comment-stripped, LZ77-compressed
//! `stdlib/*.mli` tables for freestanding `wasm32-unknown-unknown` builds (`< 3 MB` `.wasm`).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Ordered topological 80-unit `(stem, module_name, ocmi_filename)` table matching `EMBEDDED_STDLIB_UNITS`.
const STDLIB_80_META: [(&str, &str, &str); 80] = [
    (
        "camlinternalFormatBasics",
        "CamlinternalFormatBasics",
        "camlinternalformatbasics.ocmi",
    ),
    (
        "camlinternalAtomic",
        "CamlinternalAtomic",
        "camlinternalatomic.ocmi",
    ),
    (
        "camlinternalLazy",
        "CamlinternalLazy",
        "camlinternallazy.ocmi",
    ),
    ("camlinternalMod", "CamlinternalMod", "camlinternalmod.ocmi"),
    ("camlinternalOO", "CamlinternalOO", "camlinternaloo.ocmi"),
    ("oo", "Oo", "oo.ocmi"),
    ("stdlib", "Stdlib", "stdlib.ocmi"),
    ("unit", "Unit", "unit.ocmi"),
    ("bool", "Bool", "bool.ocmi"),
    ("char", "Char", "char.ocmi"),
    ("uchar", "Uchar", "uchar.ocmi"),
    ("sys", "Sys", "sys.ocmi"),
    ("obj", "Obj", "obj.ocmi"),
    ("int", "Int", "int.ocmi"),
    ("int32", "Int32", "int32.ocmi"),
    ("int64", "Int64", "int64.ocmi"),
    ("nativeint", "Nativeint", "nativeint.ocmi"),
    ("float", "Float", "float.ocmi"),
    ("complex", "Complex", "complex.ocmi"),
    ("bytes", "Bytes", "bytes.ocmi"),
    ("bytesLabels", "BytesLabels", "byteslabels.ocmi"),
    ("string", "String", "string.ocmi"),
    ("stringLabels", "StringLabels", "stringlabels.ocmi"),
    ("fun", "Fun", "fun.ocmi"),
    ("option", "Option", "option.ocmi"),
    ("result", "Result", "result.ocmi"),
    ("either", "Either", "either.ocmi"),
    ("pair", "Pair", "pair.ocmi"),
    ("list", "List", "list.ocmi"),
    ("listLabels", "ListLabels", "listlabels.ocmi"),
    ("seq", "Seq", "seq.ocmi"),
    ("array", "Array", "array.ocmi"),
    ("arrayLabels", "ArrayLabels", "arraylabels.ocmi"),
    ("iarray", "Iarray", "iarray.ocmi"),
    ("dynarray", "Dynarray", "dynarray.ocmi"),
    ("pqueue", "Pqueue", "pqueue.ocmi"),
    ("repr", "Repr", "repr.ocmi"),
    ("queue", "Queue", "queue.ocmi"),
    ("stack", "Stack", "stack.ocmi"),
    ("hashtbl", "Hashtbl", "hashtbl.ocmi"),
    ("map", "Map", "map.ocmi"),
    ("set", "Set", "set.ocmi"),
    ("moreLabels", "MoreLabels", "morelabels.ocmi"),
    ("stdLabels", "StdLabels", "stdlabels.ocmi"),
    ("buffer", "Buffer", "buffer.ocmi"),
    ("digest", "Digest", "digest.ocmi"),
    ("random", "Random", "random.ocmi"),
    ("lexing", "Lexing", "lexing.ocmi"),
    ("parsing", "Parsing", "parsing.ocmi"),
    ("effect", "Effect", "effect.ocmi"),
    ("atomic", "Atomic", "atomic.ocmi"),
    ("type", "Type", "type.ocmi"),
    ("mutex", "Mutex", "mutex.ocmi"),
    ("condition", "Condition", "condition.ocmi"),
    ("semaphore", "Semaphore", "semaphore.ocmi"),
    ("domain", "Domain", "domain.ocmi"),
    ("lazy", "Lazy", "lazy.ocmi"),
    ("weak", "Weak", "weak.ocmi"),
    ("ephemeron", "Ephemeron", "ephemeron.ocmi"),
    ("gc", "Gc", "gc.ocmi"),
    ("callback", "Callback", "callback.ocmi"),
    ("marshal", "Marshal", "marshal.ocmi"),
    ("printexc", "Printexc", "printexc.ocmi"),
    (
        "camlinternalFormat",
        "CamlinternalFormat",
        "camlinternalformat.ocmi",
    ),
    ("printf", "Printf", "printf.ocmi"),
    ("format", "Format", "format.ocmi"),
    ("scanf", "Scanf", "scanf.ocmi"),
    ("in_channel", "In_channel", "in_channel.ocmi"),
    ("out_channel", "Out_channel", "out_channel.ocmi"),
    ("filename", "Filename", "filename.ocmi"),
    ("arg", "Arg", "arg.ocmi"),
    ("bigarray", "Bigarray", "bigarray.ocmi"),
    ("unix", "Unix", "unix.ocmi"),
    ("unixLabels", "UnixLabels", "unixlabels.ocmi"),
    ("str", "Str", "str.ocmi"),
    ("runtime_events", "Runtime_events", "runtime_events.ocmi"),
    ("thread", "Thread", "thread.ocmi"),
    ("event", "Event", "event.ocmi"),
    ("dynlink", "Dynlink", "dynlink.ocmi"),
    ("std_exit", "Std_exit", "std_exit.ocmi"),
];

/// Strips nested OCaml `(* ... *)` comments (preserving string literals) and trims empty lines.
///
/// # Arguments
/// * `source` - Raw UTF-8 `.mli` text.
///
/// # Returns
/// Compact `.mli` signature text with comments and blank lines removed.
fn strip_ocaml_comments(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut cleaned = Vec::with_capacity(bytes.len());
    let mut idx: usize = 0;
    let mut comment_depth: usize = 0;
    let mut in_string = false;

    while let Some(&b) = bytes.get(idx) {
        let next = bytes.get(idx.saturating_add(1)).copied();
        if comment_depth == 0 {
            if in_string {
                cleaned.push(b);
                if b == b'\\' {
                    if let Some(escaped) = next {
                        cleaned.push(escaped);
                        idx = idx.saturating_add(2);
                        continue;
                    }
                } else if b == b'"' {
                    in_string = false;
                }
                idx = idx.saturating_add(1);
            } else if b == b'"' {
                let prev_is_quote = idx
                    .checked_sub(1)
                    .and_then(|p| bytes.get(p))
                    .is_some_and(|&pb| pb == b'\'');
                let is_char_quote = prev_is_quote && next == Some(b'\'');
                if !is_char_quote {
                    in_string = true;
                }
                cleaned.push(b);
                idx = idx.saturating_add(1);
            } else if b == b'(' && next == Some(b'*') {
                comment_depth = 1;
                idx = idx.saturating_add(2);
            } else {
                cleaned.push(b);
                idx = idx.saturating_add(1);
            }
        } else if b == b'(' && next == Some(b'*') {
            comment_depth = comment_depth.saturating_add(1);
            idx = idx.saturating_add(2);
        } else if b == b'*' && next == Some(b')') {
            comment_depth = comment_depth.saturating_sub(1);
            idx = idx.saturating_add(2);
        } else {
            idx = idx.saturating_add(1);
        }
    }

    let raw_str = String::from_utf8(cleaned).unwrap_or_default();
    let mut out = String::with_capacity(raw_str.len());
    for line in raw_str.lines() {
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            out.push_str(trimmed);
            out.push('\n');
        }
    }
    out
}

/// Flushes buffered literal bytes (`1..=128` per chunk) into `out`.
///
/// # Arguments
/// * `lits` - Pending literal byte accumulator (cleared upon return).
/// * `out` - Destination LZ77 byte stream.
fn flush_literals(lits: &mut Vec<u8>, out: &mut Vec<u8>) {
    for chunk in lits.chunks(128) {
        let count_minus_one = u8::try_from(chunk.len().saturating_sub(1)).unwrap_or(0);
        out.push(count_minus_one);
        out.extend_from_slice(chunk);
    }
    lits.clear();
}

/// Records a 4-byte sliding-window hash entry at `pos` inside `table`.
///
/// # Arguments
/// * `buf` - Input uncompressed byte slice.
/// * `pos` - Byte offset into `buf`.
/// * `table` - 4-byte prefix index table.
fn record_prefix(buf: &[u8], pos: usize, table: &mut BTreeMap<[u8; 4], Vec<usize>>) {
    if let Some(window) = buf.get(pos..pos.saturating_add(4))
        && let Ok(key) = <[u8; 4]>::try_from(window)
    {
        let bucket = table.entry(key).or_default();
        if bucket.len() >= 32 {
            let _ = bucket.remove(0);
        }
        bucket.push(pos);
    }
}

/// Compresses `buf` using a byte-aligned 64 KiB sliding-window LZ77 stream.
///
/// Token byte layout:
/// - `0x00..=0x7F`: `(tok + 1)` literal bytes follow (`1..=128`).
/// - `0x80..=0xFF`: backreference of length `((tok & 0x7F) + 4)` (`4..=131`), followed by little-endian `u16` distance (`1..=65535`).
///
/// # Arguments
/// * `buf` - Uncompressed UTF-8 `.mli` bundle bytes.
///
/// # Returns
/// Compressed LZ77 byte vector.
fn lz77_compress(buf: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(buf.len() / 3);
    let mut lits = Vec::new();
    let mut table: BTreeMap<[u8; 4], Vec<usize>> = BTreeMap::new();
    let mut idx: usize = 0;

    while let Some(&cur_byte) = buf.get(idx) {
        let mut best_len: usize = 0;
        let mut best_dist: usize = 0;

        if let Some(window) = buf.get(idx..idx.saturating_add(4))
            && let Ok(key) = <[u8; 4]>::try_from(window)
            && let Some(candidates) = table.get(&key)
        {
            let max_match = buf.len().saturating_sub(idx).min(131);
            for &cand in candidates.iter().rev() {
                let dist = idx.saturating_sub(cand);
                if dist == 0 || dist > usize::from(u16::MAX) {
                    break;
                }
                let mut mlen: usize = 4;
                while mlen < max_match
                    && buf.get(cand.saturating_add(mlen)) == buf.get(idx.saturating_add(mlen))
                {
                    mlen = mlen.saturating_add(1);
                }
                if mlen > best_len {
                    best_len = mlen;
                    best_dist = dist;
                    if best_len == 131 {
                        break;
                    }
                }
            }
        }

        record_prefix(buf, idx, &mut table);

        if best_len >= 4
            && let Ok(dist_u16) = u16::try_from(best_dist)
        {
            flush_literals(&mut lits, &mut out);
            for step in 1..best_len {
                record_prefix(buf, idx.saturating_add(step), &mut table);
            }
            let len_code = u8::try_from(best_len.saturating_sub(4)).unwrap_or(0);
            out.push(0x80 | len_code);
            out.extend_from_slice(&dist_u16.to_le_bytes());
            idx = idx.saturating_add(best_len);
        } else {
            lits.push(cur_byte);
            idx = idx.saturating_add(1);
        }
    }
    flush_literals(&mut lits, &mut out);
    out
}

/// Formats a `usize` decimal literal with `_` thousands separators to satisfy `clippy::unreadable_literal`.
///
/// # Arguments
/// * `val` - Unsigned integer value to render.
///
/// # Returns
/// Rust integer literal string grouped in 3-digit blocks (e.g. `"177_208"`).
fn format_usize_with_separators(val: usize) -> String {
    let raw = val.to_string();
    let len = raw.len();
    let mut out = String::with_capacity(len.saturating_add(len / 3));
    for (idx, ch) in raw.chars().enumerate() {
        let rem = len.saturating_sub(idx);
        if idx > 0 && rem.is_multiple_of(3) {
            out.push('_');
        }
        out.push(ch);
    }
    out
}

/// Emits `stdlib_wasm_lz77.bin` and `stdlib_wasm_index.rs` into `out_dir` from `manifest_dir/../../stdlib`.
///
/// # Arguments
/// * `manifest_dir` - Path to `crates/olang-frontend-wasm`.
/// * `out_dir` - Cargo `OUT_DIR` destination directory.
///
/// # Returns
/// `Ok(())` when all 80 `.mli` units are stripped, compressed, and written.
///
/// # Errors
/// Returns an error message string if any `.mli` read or output write fails.
fn generate_compressed_wasm_stdlib(manifest_dir: &Path, out_dir: &Path) -> Result<(), String> {
    let stdlib_dir = manifest_dir.join("../../stdlib");
    let mut concat_text = String::with_capacity(190_000);
    let mut slices: Vec<(&str, &str, &str, usize, usize)> =
        Vec::with_capacity(STDLIB_80_META.len());

    for &(stem, module_name, ocmi_filename) in &STDLIB_80_META {
        let mli_path = stdlib_dir.join(format!("{stem}.mli"));
        println!("cargo::rerun-if-changed={}", mli_path.display());
        let raw = std::fs::read_to_string(&mli_path)
            .map_err(|e| format!("failed to read {}: {e}", mli_path.display()))?;
        let stripped = strip_ocaml_comments(&raw);
        let start = concat_text.len();
        let len = stripped.len();
        concat_text.push_str(&stripped);
        slices.push((stem, module_name, ocmi_filename, start, len));
    }

    let compressed = lz77_compress(concat_text.as_bytes());
    let bin_path = out_dir.join("stdlib_wasm_lz77.bin");
    std::fs::write(&bin_path, &compressed)
        .map_err(|e| format!("failed to write {}: {e}", bin_path.display()))?;

    let mut index_rs = String::with_capacity(8_192);
    let _ = writeln!(
        index_rs,
        "/// Total uncompressed UTF-8 byte length of all 80 comment-stripped `stdlib/*.mli` units."
    );
    let _ = writeln!(
        index_rs,
        "const WASM_STDLIB_UNCOMPRESSED_LEN: usize = {};",
        format_usize_with_separators(concat_text.len())
    );
    let _ = writeln!(
        index_rs,
        "/// Topological `(stem, module_name, ocmi_filename, byte_start, byte_len)` slice table."
    );
    let _ = writeln!(
        index_rs,
        "const WASM_STDLIB_UNIT_SLICES: [(&str, &str, &str, usize, usize); 80] = ["
    );
    for (stem, mod_name, ocmi_name, start, len) in slices {
        let start_lit = format_usize_with_separators(start);
        let len_lit = format_usize_with_separators(len);
        let _ = writeln!(
            index_rs,
            "    ({stem:?}, {mod_name:?}, {ocmi_name:?}, {start_lit}, {len_lit}),"
        );
    }
    let _ = writeln!(index_rs, "];");

    let rs_path = out_dir.join("stdlib_wasm_index.rs");
    std::fs::write(&rs_path, index_rs)
        .map_err(|e| format!("failed to write {}: {e}", rs_path.display()))?;
    Ok(())
}

/// Entrypoint generating compressed `stdlib/*.mli` data when targeting `wasm32-unknown-unknown`.
///
/// # Returns
/// [`ExitCode::SUCCESS`] on success, [`ExitCode::FAILURE`] on I/O failure.
fn main() -> ExitCode {
    println!("cargo::rerun-if-changed=build.rs");
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if arch == "wasm32" && os == "unknown" {
        let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
        let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap_or_default());
        if let Err(msg) = generate_compressed_wasm_stdlib(&manifest_dir, &out_dir) {
            eprintln!("olang-frontend-wasm build.rs error: {msg}");
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}
