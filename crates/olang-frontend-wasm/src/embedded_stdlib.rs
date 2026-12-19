// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Embedded 80-unit OCaml 5.5.2 `stdlib/*.mli` virtual library and lazy `.ocmi` interface cache.
//!
//! Bundles all 80 clean-room `stdlib/*.mli` signatures directly inside `olang-frontend-wasm` and
//! compiles transitive `.ocmi` interfaces on demand into an in-memory cache so browser and WASI
//! compilation sessions resolve the complete OCaml 5.5.2 standard library with zero disk I/O.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use olang_error::OlangResult;
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_sema::{
    SemaAliasDepsMode, SemaConfig, check_interface,
    cmi::{CompiledInterface, format_sig_body_canonical},
};

/// Virtual directory path inside [`InMemoryFs`] where embedded `stdlib` `.ocmi` files are staged.
pub const VIRTUAL_STDLIB_DIR: &str = "/stdlib";

/// Descriptor for a single embedded OCaml 5.5.2 standard library `.mli` interface unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbeddedStdlibUnit {
    /// File stem under `stdlib/` (e.g. `"camlinternalFormatBasics"`, `"list"`).
    pub stem: &'static str,
    /// Capitalized OCaml compilation-unit module identifier (e.g. `"List"`, `"Effect"`).
    pub module_name: &'static str,
    /// Canonical lowercase `.ocmi` filename (e.g. `"list.ocmi"`, `"effect.ocmi"`).
    pub ocmi_filename: &'static str,
    /// Embedded UTF-8 `.mli` signature source text.
    pub mli_source: &'static str,
}

/// Complete 80-unit OCaml 5.5.2 `stdlib/*.mli` table ordered in acyclic topological build sequence.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub const EMBEDDED_STDLIB_UNITS: [EmbeddedStdlibUnit; 80] = [
    EmbeddedStdlibUnit {
        stem: "camlinternalFormatBasics",
        module_name: "CamlinternalFormatBasics",
        ocmi_filename: "camlinternalformatbasics.ocmi",
        mli_source: include_str!("../../../stdlib/camlinternalFormatBasics.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "camlinternalAtomic",
        module_name: "CamlinternalAtomic",
        ocmi_filename: "camlinternalatomic.ocmi",
        mli_source: include_str!("../../../stdlib/camlinternalAtomic.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "camlinternalLazy",
        module_name: "CamlinternalLazy",
        ocmi_filename: "camlinternallazy.ocmi",
        mli_source: include_str!("../../../stdlib/camlinternalLazy.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "camlinternalMod",
        module_name: "CamlinternalMod",
        ocmi_filename: "camlinternalmod.ocmi",
        mli_source: include_str!("../../../stdlib/camlinternalMod.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "camlinternalOO",
        module_name: "CamlinternalOO",
        ocmi_filename: "camlinternaloo.ocmi",
        mli_source: include_str!("../../../stdlib/camlinternalOO.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "oo",
        module_name: "Oo",
        ocmi_filename: "oo.ocmi",
        mli_source: include_str!("../../../stdlib/oo.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "stdlib",
        module_name: "Stdlib",
        ocmi_filename: "stdlib.ocmi",
        mli_source: include_str!("../../../stdlib/stdlib.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "unit",
        module_name: "Unit",
        ocmi_filename: "unit.ocmi",
        mli_source: include_str!("../../../stdlib/unit.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "bool",
        module_name: "Bool",
        ocmi_filename: "bool.ocmi",
        mli_source: include_str!("../../../stdlib/bool.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "char",
        module_name: "Char",
        ocmi_filename: "char.ocmi",
        mli_source: include_str!("../../../stdlib/char.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "uchar",
        module_name: "Uchar",
        ocmi_filename: "uchar.ocmi",
        mli_source: include_str!("../../../stdlib/uchar.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "sys",
        module_name: "Sys",
        ocmi_filename: "sys.ocmi",
        mli_source: include_str!("../../../stdlib/sys.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "obj",
        module_name: "Obj",
        ocmi_filename: "obj.ocmi",
        mli_source: include_str!("../../../stdlib/obj.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "int",
        module_name: "Int",
        ocmi_filename: "int.ocmi",
        mli_source: include_str!("../../../stdlib/int.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "int32",
        module_name: "Int32",
        ocmi_filename: "int32.ocmi",
        mli_source: include_str!("../../../stdlib/int32.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "int64",
        module_name: "Int64",
        ocmi_filename: "int64.ocmi",
        mli_source: include_str!("../../../stdlib/int64.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "nativeint",
        module_name: "Nativeint",
        ocmi_filename: "nativeint.ocmi",
        mli_source: include_str!("../../../stdlib/nativeint.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "float",
        module_name: "Float",
        ocmi_filename: "float.ocmi",
        mli_source: include_str!("../../../stdlib/float.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "complex",
        module_name: "Complex",
        ocmi_filename: "complex.ocmi",
        mli_source: include_str!("../../../stdlib/complex.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "bytes",
        module_name: "Bytes",
        ocmi_filename: "bytes.ocmi",
        mli_source: include_str!("../../../stdlib/bytes.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "bytesLabels",
        module_name: "BytesLabels",
        ocmi_filename: "byteslabels.ocmi",
        mli_source: include_str!("../../../stdlib/bytesLabels.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "string",
        module_name: "String",
        ocmi_filename: "string.ocmi",
        mli_source: include_str!("../../../stdlib/string.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "stringLabels",
        module_name: "StringLabels",
        ocmi_filename: "stringlabels.ocmi",
        mli_source: include_str!("../../../stdlib/stringLabels.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "fun",
        module_name: "Fun",
        ocmi_filename: "fun.ocmi",
        mli_source: include_str!("../../../stdlib/fun.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "option",
        module_name: "Option",
        ocmi_filename: "option.ocmi",
        mli_source: include_str!("../../../stdlib/option.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "result",
        module_name: "Result",
        ocmi_filename: "result.ocmi",
        mli_source: include_str!("../../../stdlib/result.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "either",
        module_name: "Either",
        ocmi_filename: "either.ocmi",
        mli_source: include_str!("../../../stdlib/either.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "pair",
        module_name: "Pair",
        ocmi_filename: "pair.ocmi",
        mli_source: include_str!("../../../stdlib/pair.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "list",
        module_name: "List",
        ocmi_filename: "list.ocmi",
        mli_source: include_str!("../../../stdlib/list.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "listLabels",
        module_name: "ListLabels",
        ocmi_filename: "listlabels.ocmi",
        mli_source: include_str!("../../../stdlib/listLabels.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "seq",
        module_name: "Seq",
        ocmi_filename: "seq.ocmi",
        mli_source: include_str!("../../../stdlib/seq.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "array",
        module_name: "Array",
        ocmi_filename: "array.ocmi",
        mli_source: include_str!("../../../stdlib/array.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "arrayLabels",
        module_name: "ArrayLabels",
        ocmi_filename: "arraylabels.ocmi",
        mli_source: include_str!("../../../stdlib/arrayLabels.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "iarray",
        module_name: "Iarray",
        ocmi_filename: "iarray.ocmi",
        mli_source: include_str!("../../../stdlib/iarray.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "dynarray",
        module_name: "Dynarray",
        ocmi_filename: "dynarray.ocmi",
        mli_source: include_str!("../../../stdlib/dynarray.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "pqueue",
        module_name: "Pqueue",
        ocmi_filename: "pqueue.ocmi",
        mli_source: include_str!("../../../stdlib/pqueue.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "repr",
        module_name: "Repr",
        ocmi_filename: "repr.ocmi",
        mli_source: include_str!("../../../stdlib/repr.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "queue",
        module_name: "Queue",
        ocmi_filename: "queue.ocmi",
        mli_source: include_str!("../../../stdlib/queue.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "stack",
        module_name: "Stack",
        ocmi_filename: "stack.ocmi",
        mli_source: include_str!("../../../stdlib/stack.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "hashtbl",
        module_name: "Hashtbl",
        ocmi_filename: "hashtbl.ocmi",
        mli_source: include_str!("../../../stdlib/hashtbl.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "map",
        module_name: "Map",
        ocmi_filename: "map.ocmi",
        mli_source: include_str!("../../../stdlib/map.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "set",
        module_name: "Set",
        ocmi_filename: "set.ocmi",
        mli_source: include_str!("../../../stdlib/set.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "moreLabels",
        module_name: "MoreLabels",
        ocmi_filename: "morelabels.ocmi",
        mli_source: include_str!("../../../stdlib/moreLabels.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "stdLabels",
        module_name: "StdLabels",
        ocmi_filename: "stdlabels.ocmi",
        mli_source: include_str!("../../../stdlib/stdLabels.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "buffer",
        module_name: "Buffer",
        ocmi_filename: "buffer.ocmi",
        mli_source: include_str!("../../../stdlib/buffer.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "digest",
        module_name: "Digest",
        ocmi_filename: "digest.ocmi",
        mli_source: include_str!("../../../stdlib/digest.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "random",
        module_name: "Random",
        ocmi_filename: "random.ocmi",
        mli_source: include_str!("../../../stdlib/random.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "lexing",
        module_name: "Lexing",
        ocmi_filename: "lexing.ocmi",
        mli_source: include_str!("../../../stdlib/lexing.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "parsing",
        module_name: "Parsing",
        ocmi_filename: "parsing.ocmi",
        mli_source: include_str!("../../../stdlib/parsing.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "effect",
        module_name: "Effect",
        ocmi_filename: "effect.ocmi",
        mli_source: include_str!("../../../stdlib/effect.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "atomic",
        module_name: "Atomic",
        ocmi_filename: "atomic.ocmi",
        mli_source: include_str!("../../../stdlib/atomic.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "type",
        module_name: "Type",
        ocmi_filename: "type.ocmi",
        mli_source: include_str!("../../../stdlib/type.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "mutex",
        module_name: "Mutex",
        ocmi_filename: "mutex.ocmi",
        mli_source: include_str!("../../../stdlib/mutex.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "condition",
        module_name: "Condition",
        ocmi_filename: "condition.ocmi",
        mli_source: include_str!("../../../stdlib/condition.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "semaphore",
        module_name: "Semaphore",
        ocmi_filename: "semaphore.ocmi",
        mli_source: include_str!("../../../stdlib/semaphore.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "domain",
        module_name: "Domain",
        ocmi_filename: "domain.ocmi",
        mli_source: include_str!("../../../stdlib/domain.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "lazy",
        module_name: "Lazy",
        ocmi_filename: "lazy.ocmi",
        mli_source: include_str!("../../../stdlib/lazy.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "weak",
        module_name: "Weak",
        ocmi_filename: "weak.ocmi",
        mli_source: include_str!("../../../stdlib/weak.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "ephemeron",
        module_name: "Ephemeron",
        ocmi_filename: "ephemeron.ocmi",
        mli_source: include_str!("../../../stdlib/ephemeron.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "gc",
        module_name: "Gc",
        ocmi_filename: "gc.ocmi",
        mli_source: include_str!("../../../stdlib/gc.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "callback",
        module_name: "Callback",
        ocmi_filename: "callback.ocmi",
        mli_source: include_str!("../../../stdlib/callback.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "marshal",
        module_name: "Marshal",
        ocmi_filename: "marshal.ocmi",
        mli_source: include_str!("../../../stdlib/marshal.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "printexc",
        module_name: "Printexc",
        ocmi_filename: "printexc.ocmi",
        mli_source: include_str!("../../../stdlib/printexc.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "camlinternalFormat",
        module_name: "CamlinternalFormat",
        ocmi_filename: "camlinternalformat.ocmi",
        mli_source: include_str!("../../../stdlib/camlinternalFormat.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "printf",
        module_name: "Printf",
        ocmi_filename: "printf.ocmi",
        mli_source: include_str!("../../../stdlib/printf.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "format",
        module_name: "Format",
        ocmi_filename: "format.ocmi",
        mli_source: include_str!("../../../stdlib/format.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "scanf",
        module_name: "Scanf",
        ocmi_filename: "scanf.ocmi",
        mli_source: include_str!("../../../stdlib/scanf.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "in_channel",
        module_name: "In_channel",
        ocmi_filename: "in_channel.ocmi",
        mli_source: include_str!("../../../stdlib/in_channel.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "out_channel",
        module_name: "Out_channel",
        ocmi_filename: "out_channel.ocmi",
        mli_source: include_str!("../../../stdlib/out_channel.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "filename",
        module_name: "Filename",
        ocmi_filename: "filename.ocmi",
        mli_source: include_str!("../../../stdlib/filename.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "arg",
        module_name: "Arg",
        ocmi_filename: "arg.ocmi",
        mli_source: include_str!("../../../stdlib/arg.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "bigarray",
        module_name: "Bigarray",
        ocmi_filename: "bigarray.ocmi",
        mli_source: include_str!("../../../stdlib/bigarray.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "unix",
        module_name: "Unix",
        ocmi_filename: "unix.ocmi",
        mli_source: include_str!("../../../stdlib/unix.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "unixLabels",
        module_name: "UnixLabels",
        ocmi_filename: "unixlabels.ocmi",
        mli_source: include_str!("../../../stdlib/unixLabels.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "str",
        module_name: "Str",
        ocmi_filename: "str.ocmi",
        mli_source: include_str!("../../../stdlib/str.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "runtime_events",
        module_name: "Runtime_events",
        ocmi_filename: "runtime_events.ocmi",
        mli_source: include_str!("../../../stdlib/runtime_events.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "thread",
        module_name: "Thread",
        ocmi_filename: "thread.ocmi",
        mli_source: include_str!("../../../stdlib/thread.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "event",
        module_name: "Event",
        ocmi_filename: "event.ocmi",
        mli_source: include_str!("../../../stdlib/event.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "dynlink",
        module_name: "Dynlink",
        ocmi_filename: "dynlink.ocmi",
        mli_source: include_str!("../../../stdlib/dynlink.mli"),
    },
    EmbeddedStdlibUnit {
        stem: "std_exit",
        module_name: "Std_exit",
        ocmi_filename: "std_exit.ocmi",
        mli_source: include_str!("../../../stdlib/std_exit.mli"),
    },
];

/// Compact LZ77-compressed `stdlib/*.mli` loader used on freestanding `wasm32-unknown-unknown` builds.
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
mod wasm_compact_stdlib {
    use std::sync::OnceLock;

    use super::EmbeddedStdlibUnit;

    /// LZ77-compressed byte stream containing all 80 comment-stripped `stdlib/*.mli` interfaces.
    const WASM_STDLIB_LZ77_BLOB: &[u8] =
        include_bytes!(concat!(env!("OUT_DIR"), "/stdlib_wasm_lz77.bin"));

    include!(concat!(env!("OUT_DIR"), "/stdlib_wasm_index.rs"));

    /// Lazily decompressed 80-unit table retained for the lifetime of the WASM module instance.
    static DECOMPRESSED_UNITS: OnceLock<&'static [EmbeddedStdlibUnit]> = OnceLock::new();

    /// Decompresses `WASM_STDLIB_LZ77_BLOB` into a contiguous UTF-8 byte buffer.
    ///
    /// # Returns
    /// Uncompressed UTF-8 byte vector of length `WASM_STDLIB_UNCOMPRESSED_LEN`.
    fn decompress_lz77_stdlib() -> Vec<u8> {
        let mut out = Vec::with_capacity(WASM_STDLIB_UNCOMPRESSED_LEN);
        let mut idx: usize = 0;
        while let Some(&tok) = WASM_STDLIB_LZ77_BLOB.get(idx) {
            idx = idx.saturating_add(1);
            if tok < 0x80 {
                let run_len = usize::from(tok).saturating_add(1);
                let end = idx.saturating_add(run_len);
                if let Some(chunk) = WASM_STDLIB_LZ77_BLOB.get(idx..end) {
                    out.extend_from_slice(chunk);
                }
                idx = end;
            } else {
                let match_len = usize::from(tok & 0x7F).saturating_add(4);
                let lo = WASM_STDLIB_LZ77_BLOB.get(idx).copied().unwrap_or(0);
                let hi = WASM_STDLIB_LZ77_BLOB
                    .get(idx.saturating_add(1))
                    .copied()
                    .unwrap_or(0);
                idx = idx.saturating_add(2);
                let dist = usize::from(u16::from_le_bytes([lo, hi]));
                let start = out.len().saturating_sub(dist);
                for step in 0..match_len {
                    let b = out.get(start.saturating_add(step)).copied().unwrap_or(b' ');
                    out.push(b);
                }
            }
        }
        out
    }

    /// Returns the lazily decompressed 80-unit [`EmbeddedStdlibUnit`] slice.
    ///
    /// # Returns
    /// Static slice of 80 [`EmbeddedStdlibUnit`] descriptors.
    pub(super) fn units() -> &'static [EmbeddedStdlibUnit] {
        DECOMPRESSED_UNITS.get_or_init(|| {
            let text: &'static str = String::from_utf8(decompress_lz77_stdlib())
                .unwrap_or_default()
                .leak();
            let mut list = Vec::with_capacity(WASM_STDLIB_UNIT_SLICES.len());
            for &(stem, module_name, ocmi_filename, start, len) in &WASM_STDLIB_UNIT_SLICES {
                let mli_source = text.get(start..start.saturating_add(len)).unwrap_or("");
                list.push(EmbeddedStdlibUnit {
                    stem,
                    module_name,
                    ocmi_filename,
                    mli_source,
                });
            }
            list.leak()
        })
    }
}

/// Pre-indexed module-name lookup and `.mli` dependency adjacency list for [`embedded_stdlib_units`].
#[derive(Debug)]
struct StdlibDepGraph {
    /// Maps capitalized OCaml module name (`"List"`) to its topological index in `0..80`.
    by_module_name: BTreeMap<&'static str, usize>,
    /// Maps each unit index to the topological indices of `.mli` modules it references.
    direct_deps: Vec<Vec<usize>>,
}

/// Process-wide lazily initialized dependency graph for [`embedded_stdlib_units`].
static STDLIB_DEP_GRAPH: OnceLock<StdlibDepGraph> = OnceLock::new();

/// Process-wide lazily populated cache of compiled `.ocmi` bytes keyed by `ocmi_filename`.
static STDLIB_OCMI_CACHE: Mutex<BTreeMap<String, Vec<u8>>> = Mutex::new(BTreeMap::new());

/// Returns the static slice of all 80 embedded OCaml 5.5.2 `stdlib/*.mli` descriptors.
///
/// # Returns
/// Borrowed slice of 80 [`EmbeddedStdlibUnit`] items in topological build order.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
#[must_use]
pub const fn embedded_stdlib_units() -> &'static [EmbeddedStdlibUnit] {
    &EMBEDDED_STDLIB_UNITS
}

/// Returns the lazily decompressed slice of all 80 embedded OCaml 5.5.2 `stdlib/*.mli` descriptors on `wasm32`.
///
/// # Returns
/// Borrowed slice of 80 [`EmbeddedStdlibUnit`] items in topological build order.
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
#[must_use]
pub fn embedded_stdlib_units() -> &'static [EmbeddedStdlibUnit] {
    wasm_compact_stdlib::units()
}

/// Scans `text` for ASCII OCaml uppercase identifiers (`[A-Z][A-Za-z0-9_']*`) and inserts them into `out`.
///
/// # Arguments
/// * `text` - UTF-8 OCaml source, interface, or `.ocmi` signature text.
/// * `out` - Destination set receiving candidate module identifiers.
pub fn collect_uppercase_identifiers(text: &str, out: &mut BTreeSet<String>) {
    for token in text.split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_' && ch != '\'') {
        if token.as_bytes().first().is_some_and(u8::is_ascii_uppercase) {
            out.insert(token.to_owned());
        }
    }
}

impl StdlibDepGraph {
    /// Builds a [`StdlibDepGraph`] over an ordered slice of [`EmbeddedStdlibUnit`] descriptors.
    ///
    /// # Arguments
    /// * `units` - Topologically ordered [`EmbeddedStdlibUnit`] descriptors.
    ///
    /// # Returns
    /// Indexed [`StdlibDepGraph`].
    fn build(units: &[EmbeddedStdlibUnit]) -> Self {
        let mut by_module_name = BTreeMap::new();
        for (idx, unit) in units.iter().enumerate() {
            by_module_name.insert(unit.module_name, idx);
        }
        let mut direct_deps = Vec::with_capacity(units.len());
        for (self_idx, unit) in units.iter().enumerate() {
            let mut ids = BTreeSet::new();
            let scan_src: String;
            let eff_src = if unit.stem == "stdlib" {
                scan_src = strip_self_module_alias_lines(unit.mli_source);
                scan_src.as_str()
            } else {
                unit.mli_source
            };
            collect_uppercase_identifiers(eff_src, &mut ids);
            let mut deps = Vec::new();
            for name in &ids {
                if let Some(&dep_idx) = by_module_name.get(name.as_str())
                    && dep_idx != self_idx
                {
                    deps.push(dep_idx);
                }
            }
            direct_deps.push(deps);
        }
        Self {
            by_module_name,
            direct_deps,
        }
    }

    /// Computes the transitive `.mli` dependency closure of `seed_names` as sorted topological indices.
    ///
    /// # Arguments
    /// * `seed_names` - Candidate uppercase identifiers observed in user sources.
    ///
    /// # Returns
    /// Sorted [`BTreeSet`] of required unit indices.
    fn transitive_closure(&self, seed_names: &BTreeSet<String>) -> BTreeSet<usize> {
        let mut selected = BTreeSet::new();
        let mut worklist = Vec::new();
        for name in seed_names {
            if let Some(&idx) = self.by_module_name.get(name.as_str()) {
                selected.insert(idx);
                worklist.push(idx);
            }
        }
        while let Some(idx) = worklist.pop() {
            let deps = self.direct_deps.get(idx).map_or(&[][..], Vec::as_slice);
            for &dep_idx in deps {
                if selected.insert(dep_idx) {
                    worklist.push(dep_idx);
                }
            }
        }
        selected
    }
}

/// Returns the cached [`StdlibDepGraph`] for [`embedded_stdlib_units`].
///
/// # Returns
/// Static reference to [`StdlibDepGraph`].
fn global_stdlib_dep_graph() -> &'static StdlibDepGraph {
    STDLIB_DEP_GRAPH.get_or_init(|| StdlibDepGraph::build(embedded_stdlib_units()))
}

/// Strips top-level `module <M> = <M>` companion alias lines when scanning `stdlib.mli`
/// so `-no-alias-deps` companion exports do not introduce forward `.mli` edges.
///
/// # Arguments
/// * `source` - Raw `stdlib.mli` UTF-8 text.
///
/// # Returns
/// Filtered text omitting `module <M> = <M>` lines.
fn strip_self_module_alias_lines(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    for line in source.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("module ")
            && let Some((lhs, rhs)) = rest.split_once('=')
            && lhs.trim() == rhs.trim()
        {
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Elaborates a single `.mli` interface unit against `include_dir` and encodes binary `.ocmi` bytes.
///
/// # Arguments
/// * `mli_path` - Logical `.mli` path used for diagnostics and module naming.
/// * `mli_source` - UTF-8 OCaml `.mli` interface source text.
/// * `include_dir` - Directory on `fs` containing already-compiled dependency `.ocmi` files.
/// * `fs` - [`FsPort`] backing `include_dir`.
///
/// # Returns
/// Deterministically encoded `OLANGCMI\x01` `.ocmi` byte vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if `mli_source` fails lexical, syntax, or signature checking.
pub fn compile_interface_to_ocmi_bytes(
    mli_path: &Path,
    mli_source: &str,
    include_dir: &Path,
    fs: &dyn FsPort,
) -> OlangResult<Vec<u8>> {
    let is_stdlib = mli_path
        .file_stem()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("stdlib"));
    let cfg = SemaConfig {
        include_dirs: vec![include_dir.to_path_buf()],
        emit_ocmi_output: None,
        alias_deps: if is_stdlib {
            SemaAliasDepsMode::NoAliasDeps
        } else {
            SemaAliasDepsMode::TrackAliasDeps
        },
        ..SemaConfig::default()
    };
    let typed = check_interface(mli_path, mli_source, &cfg, Some(fs))?;
    let canonical_signature = format_sig_body_canonical(&typed.arena, &typed.sig_body);
    let cmi = CompiledInterface {
        module_name: typed.unit_name,
        canonical_signature,
    };
    Ok(cmi.encode_bytes())
}

/// Compiles or fetches `.ocmi` byte payloads for `selected_indices` within `units` using `cache`.
///
/// # Arguments
/// * `units` - Topologically ordered [`EmbeddedStdlibUnit`] table.
/// * `selected_indices` - Closed set of topological unit indices required.
/// * `cache` - Mutex-guarded `ocmi_filename -> ocmi_bytes` cache map.
///
/// # Returns
/// Ordered `(ocmi_filename, ocmi_bytes)` pairs for all selected units.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any uncached unit fails interface elaboration.
pub fn compile_units_with_cache(
    units: &[EmbeddedStdlibUnit],
    selected_indices: &BTreeSet<usize>,
    cache: &Mutex<BTreeMap<String, Vec<u8>>>,
) -> OlangResult<Vec<(String, Vec<u8>)>> {
    let mut guard = cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut cached_hits = Vec::with_capacity(selected_indices.len());
    let mut missing_any = false;
    for (idx, unit) in units.iter().enumerate() {
        if selected_indices.contains(&idx) {
            if let Some(bytes) = guard.get(unit.ocmi_filename) {
                cached_hits.push((unit.ocmi_filename.to_owned(), bytes.clone()));
            } else {
                missing_any = true;
            }
        }
    }
    if !missing_any {
        return Ok(cached_hits);
    }

    let scratch_fs = InMemoryFs::new();
    let vdir = Path::new(VIRTUAL_STDLIB_DIR);
    let mut out = Vec::with_capacity(selected_indices.len());
    for (idx, unit) in units.iter().enumerate() {
        if !selected_indices.contains(&idx) {
            continue;
        }
        let bytes = if let Some(existing) = guard.get(unit.ocmi_filename) {
            existing.clone()
        } else {
            let mli_path = vdir.join(format!("{}.mli", unit.stem));
            let compiled =
                compile_interface_to_ocmi_bytes(&mli_path, unit.mli_source, vdir, &scratch_fs)?;
            guard.insert(unit.ocmi_filename.to_owned(), compiled.clone());
            compiled
        };
        let _ = scratch_fs.write_bytes(&vdir.join(unit.ocmi_filename), &bytes);
        out.push((unit.ocmi_filename.to_owned(), bytes));
    }
    drop(guard);
    Ok(out)
}

/// Stages compiled `.ocmi` files from an explicit `units` table and `cache` for modules
/// transitively referenced by `source_texts`.
///
/// # Arguments
/// * `units` - Ordered [`EmbeddedStdlibUnit`] table.
/// * `cache` - Mutex-guarded `.ocmi` byte cache.
/// * `fs` - Target [`FsPort`] receiving staged `.ocmi` files.
/// * `stdlib_dir` - Directory path on `fs`.
/// * `source_texts` - User `.ml`/`.mli`/`.ocmi` UTF-8 texts scanned for uppercase identifiers.
///
/// # Returns
/// Number of `.ocmi` interface files staged into `stdlib_dir`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on interface compilation or `fs.write_bytes` failure.
pub fn stage_units_ocmis_for_sources(
    units: &[EmbeddedStdlibUnit],
    cache: &Mutex<BTreeMap<String, Vec<u8>>>,
    fs: &dyn FsPort,
    stdlib_dir: &Path,
    source_texts: &[&str],
) -> OlangResult<usize> {
    let mut seeds = BTreeSet::new();
    for text in source_texts {
        collect_uppercase_identifiers(text, &mut seeds);
    }
    let selected = if std::ptr::eq(units, embedded_stdlib_units()) {
        global_stdlib_dep_graph().transitive_closure(&seeds)
    } else {
        StdlibDepGraph::build(units).transitive_closure(&seeds)
    };
    if selected.is_empty() {
        return Ok(0);
    }
    let artifacts = compile_units_with_cache(units, &selected, cache)?;
    for (fname, bytes) in &artifacts {
        fs.write_bytes(&stdlib_dir.join(fname), bytes)?;
    }
    Ok(artifacts.len())
}

/// Compiles (if uncached) and stages every unit in `units` into `stdlib_dir` using `cache`.
///
/// # Arguments
/// * `units` - Ordered [`EmbeddedStdlibUnit`] table.
/// * `cache` - Mutex-guarded `.ocmi` byte cache.
/// * `fs` - Target [`FsPort`] receiving `.ocmi` files.
/// * `stdlib_dir` - Directory path on `fs`.
///
/// # Returns
/// Total number of staged `.ocmi` units.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on interface compilation or `fs.write_bytes` failure.
pub fn stage_all_units_ocmis(
    units: &[EmbeddedStdlibUnit],
    cache: &Mutex<BTreeMap<String, Vec<u8>>>,
    fs: &dyn FsPort,
    stdlib_dir: &Path,
) -> OlangResult<usize> {
    let all_indices: BTreeSet<usize> = (0..units.len()).collect();
    let artifacts = compile_units_with_cache(units, &all_indices, cache)?;
    for (fname, bytes) in &artifacts {
        fs.write_bytes(&stdlib_dir.join(fname), bytes)?;
    }
    Ok(artifacts.len())
}

/// Stages compiled `.ocmi` files into `stdlib_dir` on `fs` for all embedded stdlib modules
/// transitively referenced by `source_texts`.
///
/// # Arguments
/// * `fs` - Target [`FsPort`] receiving staged `.ocmi` files.
/// * `stdlib_dir` - Directory path on `fs` (typically [`VIRTUAL_STDLIB_DIR`]).
/// * `source_texts` - User `.ml`/`.mli`/`.ocmi` UTF-8 texts scanned for uppercase module identifiers.
///
/// # Returns
/// Number of `.ocmi` interface files staged into `stdlib_dir`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on interface compilation or `fs.write_bytes` failure.
pub fn stage_referenced_stdlib_ocmis(
    fs: &dyn FsPort,
    stdlib_dir: &Path,
    source_texts: &[&str],
) -> OlangResult<usize> {
    stage_units_ocmis_for_sources(
        embedded_stdlib_units(),
        &STDLIB_OCMI_CACHE,
        fs,
        stdlib_dir,
        source_texts,
    )
}

/// Compiles (if uncached) and stages all 80 embedded OCaml 5.5.2 `stdlib` `.ocmi` units into `stdlib_dir`.
///
/// # Arguments
/// * `fs` - Target [`FsPort`] receiving all 80 `.ocmi` files.
/// * `stdlib_dir` - Directory path on `fs` (typically [`VIRTUAL_STDLIB_DIR`]).
///
/// # Returns
/// Total number of staged `.ocmi` units (`80`).
///
/// # Errors
/// Returns [`olang_error::OlangError`] on interface compilation or `fs.write_bytes` failure.
pub fn stage_all_embedded_stdlib_ocmis(fs: &dyn FsPort, stdlib_dir: &Path) -> OlangResult<usize> {
    stage_all_units_ocmis(embedded_stdlib_units(), &STDLIB_OCMI_CACHE, fs, stdlib_dir)
}
