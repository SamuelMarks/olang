// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Embedded OCaml 5.5 `Stdlib` interface graph, `LspOverlayFs`, `OpenDoc`, and UTF-16 incremental buffer sync.

use super::server_dispatch::run_sema_check;
use super::{
    LspPosition, LspRange, LspServer, RecoveryHoleMode, push_unique_path, uri_to_path,
    utf16_position_to_byte_offset,
};
use crate::dep_tool::module_name_of_file;
use olang_error::OlangResult;
use olang_ports::fs::FileStatMetadata;
use olang_ports::fs::FsPort;
use olang_ports::fs::InMemoryFs;
use olang_sema::SemaAliasDepsMode;
use olang_sema::SemaConfig;
use olang_sema::check_interface;
use olang_sema::cmi::CompiledInterface;
use olang_sema::cmi::format_sig_body_canonical;
use serde_json::Value;
use serde_json::json;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::OnceLock;

/// Embedded OCaml 5.5.2 `stdlib/*.mli` entry for zero-config out-of-the-box `List.` / `Map.` / `Effect.` resolution.
pub(super) struct EmbeddedStdlibEntry {
    /// Lowercase or camelCase file stem.
    stem: &'static str,
    /// Capitalized OCaml module name.
    pub(super) module_name: &'static str,
    /// Lowercase `.ocmi` filename.
    ocmi_filename: &'static str,
    /// Raw `.mli` interface text.
    pub(super) mli_source: &'static str,
}

/// Topological embedded OCaml 5.5.2 standard-library table powering out-of-the-box `olang-lsp` resolution.
pub(super) const LSP_STDLIB_UNITS: [EmbeddedStdlibEntry; 80] = [
    EmbeddedStdlibEntry {
        stem: "camlinternalFormatBasics",
        module_name: "CamlinternalFormatBasics",
        ocmi_filename: "camlinternalformatbasics.ocmi",
        mli_source: include_str!("../../../../stdlib/camlinternalFormatBasics.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "camlinternalAtomic",
        module_name: "CamlinternalAtomic",
        ocmi_filename: "camlinternalatomic.ocmi",
        mli_source: include_str!("../../../../stdlib/camlinternalAtomic.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "camlinternalLazy",
        module_name: "CamlinternalLazy",
        ocmi_filename: "camlinternallazy.ocmi",
        mli_source: include_str!("../../../../stdlib/camlinternalLazy.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "camlinternalMod",
        module_name: "CamlinternalMod",
        ocmi_filename: "camlinternalmod.ocmi",
        mli_source: include_str!("../../../../stdlib/camlinternalMod.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "camlinternalOO",
        module_name: "CamlinternalOO",
        ocmi_filename: "camlinternaloo.ocmi",
        mli_source: include_str!("../../../../stdlib/camlinternalOO.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "oo",
        module_name: "Oo",
        ocmi_filename: "oo.ocmi",
        mli_source: include_str!("../../../../stdlib/oo.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "stdlib",
        module_name: "Stdlib",
        ocmi_filename: "stdlib.ocmi",
        mli_source: include_str!("../../../../stdlib/stdlib.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "unit",
        module_name: "Unit",
        ocmi_filename: "unit.ocmi",
        mli_source: include_str!("../../../../stdlib/unit.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "bool",
        module_name: "Bool",
        ocmi_filename: "bool.ocmi",
        mli_source: include_str!("../../../../stdlib/bool.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "char",
        module_name: "Char",
        ocmi_filename: "char.ocmi",
        mli_source: include_str!("../../../../stdlib/char.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "uchar",
        module_name: "Uchar",
        ocmi_filename: "uchar.ocmi",
        mli_source: include_str!("../../../../stdlib/uchar.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "sys",
        module_name: "Sys",
        ocmi_filename: "sys.ocmi",
        mli_source: include_str!("../../../../stdlib/sys.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "obj",
        module_name: "Obj",
        ocmi_filename: "obj.ocmi",
        mli_source: include_str!("../../../../stdlib/obj.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "int",
        module_name: "Int",
        ocmi_filename: "int.ocmi",
        mli_source: include_str!("../../../../stdlib/int.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "int32",
        module_name: "Int32",
        ocmi_filename: "int32.ocmi",
        mli_source: include_str!("../../../../stdlib/int32.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "int64",
        module_name: "Int64",
        ocmi_filename: "int64.ocmi",
        mli_source: include_str!("../../../../stdlib/int64.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "nativeint",
        module_name: "Nativeint",
        ocmi_filename: "nativeint.ocmi",
        mli_source: include_str!("../../../../stdlib/nativeint.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "float",
        module_name: "Float",
        ocmi_filename: "float.ocmi",
        mli_source: include_str!("../../../../stdlib/float.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "complex",
        module_name: "Complex",
        ocmi_filename: "complex.ocmi",
        mli_source: include_str!("../../../../stdlib/complex.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "bytes",
        module_name: "Bytes",
        ocmi_filename: "bytes.ocmi",
        mli_source: include_str!("../../../../stdlib/bytes.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "bytesLabels",
        module_name: "BytesLabels",
        ocmi_filename: "byteslabels.ocmi",
        mli_source: include_str!("../../../../stdlib/bytesLabels.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "string",
        module_name: "String",
        ocmi_filename: "string.ocmi",
        mli_source: include_str!("../../../../stdlib/string.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "stringLabels",
        module_name: "StringLabels",
        ocmi_filename: "stringlabels.ocmi",
        mli_source: include_str!("../../../../stdlib/stringLabels.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "fun",
        module_name: "Fun",
        ocmi_filename: "fun.ocmi",
        mli_source: include_str!("../../../../stdlib/fun.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "option",
        module_name: "Option",
        ocmi_filename: "option.ocmi",
        mli_source: include_str!("../../../../stdlib/option.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "result",
        module_name: "Result",
        ocmi_filename: "result.ocmi",
        mli_source: include_str!("../../../../stdlib/result.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "either",
        module_name: "Either",
        ocmi_filename: "either.ocmi",
        mli_source: include_str!("../../../../stdlib/either.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "pair",
        module_name: "Pair",
        ocmi_filename: "pair.ocmi",
        mli_source: include_str!("../../../../stdlib/pair.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "list",
        module_name: "List",
        ocmi_filename: "list.ocmi",
        mli_source: include_str!("../../../../stdlib/list.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "listLabels",
        module_name: "ListLabels",
        ocmi_filename: "listlabels.ocmi",
        mli_source: include_str!("../../../../stdlib/listLabels.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "seq",
        module_name: "Seq",
        ocmi_filename: "seq.ocmi",
        mli_source: include_str!("../../../../stdlib/seq.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "array",
        module_name: "Array",
        ocmi_filename: "array.ocmi",
        mli_source: include_str!("../../../../stdlib/array.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "arrayLabels",
        module_name: "ArrayLabels",
        ocmi_filename: "arraylabels.ocmi",
        mli_source: include_str!("../../../../stdlib/arrayLabels.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "iarray",
        module_name: "Iarray",
        ocmi_filename: "iarray.ocmi",
        mli_source: include_str!("../../../../stdlib/iarray.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "dynarray",
        module_name: "Dynarray",
        ocmi_filename: "dynarray.ocmi",
        mli_source: include_str!("../../../../stdlib/dynarray.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "pqueue",
        module_name: "Pqueue",
        ocmi_filename: "pqueue.ocmi",
        mli_source: include_str!("../../../../stdlib/pqueue.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "repr",
        module_name: "Repr",
        ocmi_filename: "repr.ocmi",
        mli_source: include_str!("../../../../stdlib/repr.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "queue",
        module_name: "Queue",
        ocmi_filename: "queue.ocmi",
        mli_source: include_str!("../../../../stdlib/queue.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "stack",
        module_name: "Stack",
        ocmi_filename: "stack.ocmi",
        mli_source: include_str!("../../../../stdlib/stack.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "hashtbl",
        module_name: "Hashtbl",
        ocmi_filename: "hashtbl.ocmi",
        mli_source: include_str!("../../../../stdlib/hashtbl.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "map",
        module_name: "Map",
        ocmi_filename: "map.ocmi",
        mli_source: include_str!("../../../../stdlib/map.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "set",
        module_name: "Set",
        ocmi_filename: "set.ocmi",
        mli_source: include_str!("../../../../stdlib/set.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "moreLabels",
        module_name: "MoreLabels",
        ocmi_filename: "morelabels.ocmi",
        mli_source: include_str!("../../../../stdlib/moreLabels.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "stdLabels",
        module_name: "StdLabels",
        ocmi_filename: "stdlabels.ocmi",
        mli_source: include_str!("../../../../stdlib/stdLabels.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "buffer",
        module_name: "Buffer",
        ocmi_filename: "buffer.ocmi",
        mli_source: include_str!("../../../../stdlib/buffer.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "digest",
        module_name: "Digest",
        ocmi_filename: "digest.ocmi",
        mli_source: include_str!("../../../../stdlib/digest.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "random",
        module_name: "Random",
        ocmi_filename: "random.ocmi",
        mli_source: include_str!("../../../../stdlib/random.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "lexing",
        module_name: "Lexing",
        ocmi_filename: "lexing.ocmi",
        mli_source: include_str!("../../../../stdlib/lexing.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "parsing",
        module_name: "Parsing",
        ocmi_filename: "parsing.ocmi",
        mli_source: include_str!("../../../../stdlib/parsing.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "effect",
        module_name: "Effect",
        ocmi_filename: "effect.ocmi",
        mli_source: include_str!("../../../../stdlib/effect.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "atomic",
        module_name: "Atomic",
        ocmi_filename: "atomic.ocmi",
        mli_source: include_str!("../../../../stdlib/atomic.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "type",
        module_name: "Type",
        ocmi_filename: "type.ocmi",
        mli_source: include_str!("../../../../stdlib/type.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "mutex",
        module_name: "Mutex",
        ocmi_filename: "mutex.ocmi",
        mli_source: include_str!("../../../../stdlib/mutex.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "condition",
        module_name: "Condition",
        ocmi_filename: "condition.ocmi",
        mli_source: include_str!("../../../../stdlib/condition.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "semaphore",
        module_name: "Semaphore",
        ocmi_filename: "semaphore.ocmi",
        mli_source: include_str!("../../../../stdlib/semaphore.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "domain",
        module_name: "Domain",
        ocmi_filename: "domain.ocmi",
        mli_source: include_str!("../../../../stdlib/domain.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "lazy",
        module_name: "Lazy",
        ocmi_filename: "lazy.ocmi",
        mli_source: include_str!("../../../../stdlib/lazy.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "weak",
        module_name: "Weak",
        ocmi_filename: "weak.ocmi",
        mli_source: include_str!("../../../../stdlib/weak.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "ephemeron",
        module_name: "Ephemeron",
        ocmi_filename: "ephemeron.ocmi",
        mli_source: include_str!("../../../../stdlib/ephemeron.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "gc",
        module_name: "Gc",
        ocmi_filename: "gc.ocmi",
        mli_source: include_str!("../../../../stdlib/gc.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "callback",
        module_name: "Callback",
        ocmi_filename: "callback.ocmi",
        mli_source: include_str!("../../../../stdlib/callback.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "marshal",
        module_name: "Marshal",
        ocmi_filename: "marshal.ocmi",
        mli_source: include_str!("../../../../stdlib/marshal.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "printexc",
        module_name: "Printexc",
        ocmi_filename: "printexc.ocmi",
        mli_source: include_str!("../../../../stdlib/printexc.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "camlinternalFormat",
        module_name: "CamlinternalFormat",
        ocmi_filename: "camlinternalformat.ocmi",
        mli_source: include_str!("../../../../stdlib/camlinternalFormat.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "printf",
        module_name: "Printf",
        ocmi_filename: "printf.ocmi",
        mli_source: include_str!("../../../../stdlib/printf.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "format",
        module_name: "Format",
        ocmi_filename: "format.ocmi",
        mli_source: include_str!("../../../../stdlib/format.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "scanf",
        module_name: "Scanf",
        ocmi_filename: "scanf.ocmi",
        mli_source: include_str!("../../../../stdlib/scanf.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "in_channel",
        module_name: "In_channel",
        ocmi_filename: "in_channel.ocmi",
        mli_source: include_str!("../../../../stdlib/in_channel.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "out_channel",
        module_name: "Out_channel",
        ocmi_filename: "out_channel.ocmi",
        mli_source: include_str!("../../../../stdlib/out_channel.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "filename",
        module_name: "Filename",
        ocmi_filename: "filename.ocmi",
        mli_source: include_str!("../../../../stdlib/filename.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "arg",
        module_name: "Arg",
        ocmi_filename: "arg.ocmi",
        mli_source: include_str!("../../../../stdlib/arg.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "bigarray",
        module_name: "Bigarray",
        ocmi_filename: "bigarray.ocmi",
        mli_source: include_str!("../../../../stdlib/bigarray.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "unix",
        module_name: "Unix",
        ocmi_filename: "unix.ocmi",
        mli_source: include_str!("../../../../stdlib/unix.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "unixLabels",
        module_name: "UnixLabels",
        ocmi_filename: "unixlabels.ocmi",
        mli_source: include_str!("../../../../stdlib/unixLabels.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "str",
        module_name: "Str",
        ocmi_filename: "str.ocmi",
        mli_source: include_str!("../../../../stdlib/str.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "runtime_events",
        module_name: "Runtime_events",
        ocmi_filename: "runtime_events.ocmi",
        mli_source: include_str!("../../../../stdlib/runtime_events.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "thread",
        module_name: "Thread",
        ocmi_filename: "thread.ocmi",
        mli_source: include_str!("../../../../stdlib/thread.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "event",
        module_name: "Event",
        ocmi_filename: "event.ocmi",
        mli_source: include_str!("../../../../stdlib/event.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "dynlink",
        module_name: "Dynlink",
        ocmi_filename: "dynlink.ocmi",
        mli_source: include_str!("../../../../stdlib/dynlink.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "std_exit",
        module_name: "Std_exit",
        ocmi_filename: "std_exit.ocmi",
        mli_source: include_str!("../../../../stdlib/std_exit.mli"),
    },
];

/// Virtual directory path hosting demand-compiled embedded `stdlib` `.ocmi` interfaces.
pub(super) const VIRTUAL_LSP_STDLIB_DIR: &str = "/__olang_lsp_stdlib";

/// Virtual directory path hosting live `.ocmi` interfaces synthesized from open workspace documents.
pub(super) const VIRTUAL_LSP_OPEN_DOCS_DIR: &str = "/__olang_lsp_open_docs";

/// Pre-indexed dependency graph over [`LSP_STDLIB_UNITS`].
struct LspStdlibGraph {
    /// Module name -> topological index in `0..80`.
    by_mod: BTreeMap<&'static str, usize>,
    /// Direct dependency indices per unit.
    deps: Vec<Vec<usize>>,
}

/// Global lazy dependency graph for [`LSP_STDLIB_UNITS`].
static LSP_STDLIB_GRAPH: OnceLock<LspStdlibGraph> = OnceLock::new();

/// Global demand-compiled `.ocmi` byte cache for [`LSP_STDLIB_UNITS`].
static LSP_STDLIB_CACHE: Mutex<BTreeMap<String, Vec<u8>>> = Mutex::new(BTreeMap::new());

/// Builds or fetches the static [`LspStdlibGraph`].
///
/// # Returns
/// Static reference to [`LspStdlibGraph`].
fn lsp_stdlib_graph() -> &'static LspStdlibGraph {
    LSP_STDLIB_GRAPH.get_or_init(|| {
        let mut by_mod = BTreeMap::new();
        for (i, u) in LSP_STDLIB_UNITS.iter().enumerate() {
            by_mod.insert(u.module_name, i);
        }
        let mut deps = Vec::with_capacity(LSP_STDLIB_UNITS.len());
        for (self_idx, u) in LSP_STDLIB_UNITS.iter().enumerate() {
            let mut ids = BTreeSet::new();
            let filtered: String;
            let scan_txt = if u.stem == "stdlib" {
                filtered = u
                    .mli_source
                    .lines()
                    .filter(|ln| !ln.trim_start().starts_with("module "))
                    .collect::<Vec<_>>()
                    .join("\n");
                filtered.as_str()
            } else {
                u.mli_source
            };
            scan_uppercase_tokens(scan_txt, &mut ids);
            let mut unit_deps = Vec::new();
            for name in ids {
                if let Some(&d_idx) = by_mod.get(name.as_str())
                    && d_idx != self_idx
                {
                    unit_deps.push(d_idx);
                }
            }
            deps.push(unit_deps);
        }
        LspStdlibGraph { by_mod, deps }
    })
}

/// Scans `text` for uppercase OCaml module tokens (`[A-Z][A-Za-z0-9_']*`) and inserts them into `out`.
///
/// # Arguments
/// * `text` - UTF-8 OCaml text.
/// * `out` - Destination identifier set.
fn scan_uppercase_tokens(text: &str, out: &mut BTreeSet<String>) {
    for tok in text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '\'') {
        if tok.as_bytes().first().is_some_and(u8::is_ascii_uppercase) {
            out.insert(tok.to_owned());
        }
    }
}

/// Compiles and returns `(ocmi_filename, ocmi_bytes)` for all embedded `stdlib` units transitively
/// referenced by `seed_names` (plus `extra_all` when `CodeAction` searches all stdlib signatures).
///
/// # Arguments
/// * `seed_names` - Referenced uppercase module names.
///
/// # Returns
/// Ordered `(ocmi_filename, ocmi_bytes)` pairs.
fn demand_compile_stdlib_ocmis(seed_names: &BTreeSet<String>) -> Vec<(String, Vec<u8>)> {
    let graph = lsp_stdlib_graph();
    let mut selected = BTreeSet::new();
    let mut work = Vec::new();
    for name in seed_names {
        if let Some(&idx) = graph.by_mod.get(name.as_str()) {
            selected.insert(idx);
            work.push(idx);
        }
    }
    while let Some(idx) = work.pop() {
        let empty: &[usize] = &[];
        for &d_idx in graph.deps.get(idx).map_or(empty, Vec::as_slice) {
            if selected.insert(d_idx) {
                work.push(d_idx);
            }
        }
    }
    if selected.is_empty() {
        return Vec::new();
    }
    let scratch = InMemoryFs::new();
    let vdir = Path::new(VIRTUAL_LSP_STDLIB_DIR);
    let mut out = Vec::with_capacity(selected.len());
    for (idx, unit) in LSP_STDLIB_UNITS.iter().enumerate() {
        if !selected.contains(&idx) {
            continue;
        }
        let cached = LSP_STDLIB_CACHE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(unit.ocmi_filename)
            .cloned();
        let bytes = cached
            .or_else(|| {
                let mli_p = vdir.join(format!("{}.mli", unit.stem));
                let cfg = SemaConfig {
                    include_dirs: vec![vdir.to_path_buf()],
                    alias_deps: if unit.stem == "stdlib" {
                        SemaAliasDepsMode::NoAliasDeps
                    } else {
                        SemaAliasDepsMode::TrackAliasDeps
                    },
                    ..SemaConfig::default()
                };
                check_interface(&mli_p, unit.mli_source, &cfg, Some(&scratch))
                    .ok()
                    .map(|typed| {
                        let sig = format_sig_body_canonical(&typed.arena, &typed.sig_body);
                        let cmi = CompiledInterface {
                            module_name: typed.unit_name,
                            canonical_signature: sig,
                        };
                        let enc = cmi.encode_bytes();
                        LSP_STDLIB_CACHE
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .insert(unit.ocmi_filename.to_owned(), enc.clone());
                        enc
                    })
            })
            .unwrap_or_default();
        let _ = scratch.write_bytes(&vdir.join(unit.ocmi_filename), &bytes);
        out.push((unit.ocmi_filename.to_owned(), bytes));
    }
    out
}

/// Overlay [`FsPort`] layering virtual `.ocmi` artifacts (open docs + embedded stdlib) above an optional host [`FsPort`].
#[derive(Debug)]
pub struct LspOverlayFs<'a> {
    /// Virtual in-memory layer checked first.
    pub(super) overlay: InMemoryFs,
    /// Optional backing workspace [`FsPort`].
    backing: Option<&'a dyn FsPort>,
}

impl<'a> LspOverlayFs<'a> {
    /// Creates a new [`LspOverlayFs`] combining an [`InMemoryFs`] overlay with an optional backing [`FsPort`].
    ///
    /// # Arguments
    /// * `overlay` - High-priority virtual [`InMemoryFs`].
    /// * `backing` - Optional fallback workspace [`FsPort`].
    ///
    /// # Returns
    /// Initialized [`LspOverlayFs`].
    #[must_use]
    pub const fn new(overlay: InMemoryFs, backing: Option<&'a dyn FsPort>) -> Self {
        Self { overlay, backing }
    }
}

impl FsPort for LspOverlayFs<'_> {
    fn read_to_string(&self, path: &Path) -> OlangResult<String> {
        if self.overlay.exists(path) {
            return self.overlay.read_to_string(path);
        }
        if let Some(fs) = self.backing {
            return fs.read_to_string(path);
        }
        self.overlay.read_to_string(path)
    }

    fn read_bytes(&self, path: &Path) -> OlangResult<Vec<u8>> {
        if self.overlay.exists(path) {
            return self.overlay.read_bytes(path);
        }
        if let Some(fs) = self.backing {
            return fs.read_bytes(path);
        }
        self.overlay.read_bytes(path)
    }

    fn write_bytes(&self, path: &Path, contents: &[u8]) -> OlangResult<()> {
        self.overlay.write_bytes(path, contents)
    }

    fn remove_file(&self, path: &Path) -> OlangResult<()> {
        self.overlay.remove_file(path)
    }

    fn create_dir_all(&self, path: &Path) -> OlangResult<()> {
        self.overlay.create_dir_all(path)
    }

    fn remove_dir_all(&self, path: &Path) -> OlangResult<()> {
        self.overlay.remove_dir_all(path)
    }

    fn exists(&self, path: &Path) -> bool {
        self.overlay.exists(path) || self.backing.is_some_and(|fs| fs.exists(path))
    }

    fn set_executable(&self, path: &Path) -> OlangResult<()> {
        self.overlay.set_executable(path)
    }

    fn is_executable(&self, path: &Path) -> bool {
        self.overlay.is_executable(path) || self.backing.is_some_and(|fs| fs.is_executable(path))
    }

    fn file_stat(&self, path: &Path) -> OlangResult<FileStatMetadata> {
        if self.overlay.exists(path) {
            return self.overlay.file_stat(path);
        }
        if let Some(fs) = self.backing {
            return fs.file_stat(path);
        }
        self.overlay.file_stat(path)
    }

    fn list_files_recursive(&self, dir: &Path) -> OlangResult<Vec<PathBuf>> {
        let mut out = self.overlay.list_files_recursive(dir).unwrap_or_default();
        if let Some(fs) = self.backing
            && fs.exists(dir)
        {
            out.extend(fs.list_files_recursive(dir)?);
        }
        out.sort();
        out.dedup();
        Ok(out)
    }
}

/// Tracked open text document in [`LspServer`].
#[derive(Clone, Debug)]
pub(super) struct OpenDoc {
    /// Canonical `file://...` URI.
    pub(super) uri: String,
    /// Local filesystem path derived from `uri`.
    pub(super) path: PathBuf,
    /// Current full UTF-8 document text.
    pub(super) text: String,
}

impl LspServer {
    /// Handles `textDocument/didOpen`, discovering ancestor `.merlin`/`_build` and publishing diagnostics.
    ///
    /// # Arguments
    /// * `params` - RPC `params`.
    /// * `fs` - Optional [`FsPort`].
    /// * `out` - Outgoing message list.
    pub(super) fn on_did_open(
        &mut self,
        params: &Value,
        fs: Option<&dyn FsPort>,
        out: &mut Vec<Value>,
    ) {
        let Some(td) = params.get("textDocument") else {
            return;
        };
        let uri = td
            .get("uri")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        if uri.is_empty() {
            return;
        }
        let text = td
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let path = uri_to_path(&uri);
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            self.discover_workspace_from_dir(parent, fs);
            push_unique_path(&mut self.source_dirs, parent.to_path_buf());
        }
        let doc = OpenDoc {
            uri: uri.clone(),
            path,
            text,
        };
        self.docs.insert(uri, doc.clone());
        self.publish_diagnostics_for(&doc, fs, out);
    }

    /// Handles `textDocument/didChange`, applying UTF-16 incremental range edits or full-text updates.
    ///
    /// # Arguments
    /// * `params` - RPC `params`.
    /// * `fs` - Optional [`FsPort`].
    /// * `out` - Outgoing message list.
    pub(super) fn on_did_change(
        &mut self,
        params: &Value,
        fs: Option<&dyn FsPort>,
        out: &mut Vec<Value>,
    ) {
        let uri = params
            .get("textDocument")
            .and_then(|t| t.get("uri"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let Some(changes) = params.get("contentChanges").and_then(Value::as_array) else {
            return;
        };
        let Some(doc) = self.docs.get_mut(&uri) else {
            return;
        };
        for ch in changes {
            let Some(new_text) = ch.get("text").and_then(Value::as_str) else {
                continue;
            };
            if let Some(range) = ch.get("range").and_then(parse_lsp_range_json) {
                apply_utf16_incremental_edit(&mut doc.text, range, new_text);
            } else {
                new_text.clone_into(&mut doc.text);
            }
        }
        let snap = doc.clone();
        self.publish_diagnostics_for(&snap, fs, out);
    }

    /// Handles `textDocument/didClose`, removing the open buffer and clearing client diagnostics.
    ///
    /// # Arguments
    /// * `params` - RPC `params`.
    /// * `out` - Outgoing message list.
    pub(super) fn on_did_close(&mut self, params: &Value, out: &mut Vec<Value>) {
        let uri = params
            .get("textDocument")
            .and_then(|t| t.get("uri"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let _ = self.docs.remove(uri);
        out.push(json!({
            "jsonrpc": "2.0",
            "method": "textDocument/publishDiagnostics",
            "params": { "uri": uri, "diagnostics": [] }
        }));
    }
    /// Builds an [`LspOverlayFs`] and [`SemaConfig`] combining user `-I` dirs, `_build/default`,
    /// live peer open-doc `.ocmi`s, and demand-compiled embedded `stdlib` `.ocmi`s.
    ///
    /// # Arguments
    /// * `doc` - Primary [`OpenDoc`] being analyzed.
    /// * `fs` - Optional backing [`FsPort`].
    ///
    /// # Returns
    /// Pair `(SemaConfig, LspOverlayFs)`.
    pub(super) fn prepare_sema_env<'a>(
        &self,
        doc: &OpenDoc,
        fs: Option<&'a dyn FsPort>,
    ) -> (SemaConfig, LspOverlayFs<'a>) {
        let overlay = InMemoryFs::new();
        let mut inc_dirs = self.include_dirs.clone();
        for d in &self.discovered_dirs {
            push_unique_path(&mut inc_dirs, d.clone());
        }
        if let Some(parent) = doc.path.parent()
            && !parent.as_os_str().is_empty()
        {
            push_unique_path(&mut inc_dirs, parent.to_path_buf());
        }

        // Stage sibling .mli from open docs if open in memory, and compile open peer units into .ocmi!
        let self_mod = module_name_of_file(&doc.path);
        let mut staged_open_peers = false;
        let mut seeds = BTreeSet::new();
        scan_uppercase_tokens(&doc.text, &mut seeds);
        for peer in self.docs.values() {
            scan_uppercase_tokens(&peer.text, &mut seeds);
            if peer.uri == doc.uri {
                continue;
            }
            if peer.path == doc.path.with_extension("mli") {
                let _ = overlay.write_bytes(&peer.path, peer.text.as_bytes());
                continue;
            }
            let peer_mod = module_name_of_file(&peer.path);
            if peer_mod == self_mod {
                continue;
            }
            if let Some(cmi_bytes) = compile_open_peer_cmi(peer, &inc_dirs, fs) {
                let fname = format!("{}.ocmi", peer_mod.to_ascii_lowercase());
                let _ = overlay.write_bytes(
                    &Path::new(VIRTUAL_LSP_OPEN_DOCS_DIR).join(fname),
                    &cmi_bytes,
                );
                staged_open_peers = true;
            }
        }
        if staged_open_peers {
            inc_dirs.insert(0, PathBuf::from(VIRTUAL_LSP_OPEN_DOCS_DIR));
        }

        // Demand-stage embedded 80-unit stdlib .ocmi interfaces for any referenced Stdlib modules!
        for om in &self.open_modules {
            seeds.insert(om.clone());
        }
        let std_artifacts = demand_compile_stdlib_ocmis(&seeds);
        if !std_artifacts.is_empty() {
            let sdir = Path::new(VIRTUAL_LSP_STDLIB_DIR);
            for (fname, bytes) in std_artifacts {
                let _ = overlay.write_bytes(&sdir.join(fname), &bytes);
            }
            push_unique_path(&mut inc_dirs, sdir.to_path_buf());
        }

        let cfg = SemaConfig {
            include_dirs: inc_dirs,
            warning_filters: self.warning_filters,
            ..SemaConfig::default()
        };
        (cfg, LspOverlayFs::new(overlay, fs))
    }

    /// Builds the implicit `-open` and Dune wrapped-library alias prelude for `doc`.
    ///
    /// # Arguments
    /// * `doc` - Primary [`OpenDoc`].
    /// * `with_hole_prim` - Whether to bind `external __olang_typed_hole : unit -> 'a = "%identity"`.
    ///
    /// # Returns
    /// Prelude string ending with `# 1\n` (empty when no opens/aliases/holes are needed).
    pub(super) fn build_unit_prelude(
        &self,
        doc: &OpenDoc,
        with_hole_prim: RecoveryHoleMode,
    ) -> String {
        let is_mli = doc.path.extension().and_then(|e| e.to_str()) == Some("mli");
        let self_mod = module_name_of_file(&doc.path);
        let mut pre = String::new();
        if !is_mli {
            for (short_m, full_m) in &self.dune_module_aliases {
                if short_m != &self_mod && full_m != &self_mod {
                    let _ = writeln!(pre, "module {short_m} = {full_m}");
                }
            }
        }
        for om in &self.open_modules {
            if om != &self_mod {
                let _ = writeln!(pre, "open! {om}");
            }
        }
        if with_hole_prim == RecoveryHoleMode::IncludeHolePrimitive && !is_mli {
            let _ = writeln!(
                pre,
                "[@@@ocaml.warning \"-26-27-32-33-34-60\"] external __olang_typed_hole : unit -> 'a = \"%identity\""
            );
        }
        if pre.is_empty() {
            pre
        } else {
            format!("# 1 \"__olang_prelude__.ml\"\n{pre}# 1\n")
        }
    }
}

/// Parses an [`LspRange`] from a JSON value `{ "start": { "line", "character" }, "end": ... }`.
///
/// # Arguments
/// * `val` - JSON range object.
///
/// # Returns
/// `Some(LspRange)` when valid.
pub(super) fn parse_lsp_range_json(val: &Value) -> Option<LspRange> {
    let s = val.get("start")?;
    let e = val.get("end")?;
    let sl = usize::try_from(s.get("line")?.as_u64()?).unwrap_or(usize::MAX);
    let sc = usize::try_from(s.get("character")?.as_u64()?).unwrap_or(usize::MAX);
    let el = usize::try_from(e.get("line")?.as_u64()?).unwrap_or(usize::MAX);
    let ec = usize::try_from(e.get("character")?.as_u64()?).unwrap_or(usize::MAX);
    Some(LspRange {
        start: LspPosition {
            line: sl,
            character: sc,
        },
        end: LspPosition {
            line: el,
            character: ec,
        },
    })
}

/// Applies a single UTF-16 incremental `contentChange` (`range` -> `replacement`) in place on `text`.
///
/// # Arguments
/// * `text` - Mutable UTF-8 document text.
/// * `range` - Half-open UTF-16 [`LspRange`] to replace.
/// * `replacement` - Inserted UTF-8 text.
fn apply_utf16_incremental_edit(text: &mut String, range: LspRange, replacement: &str) {
    let start_b = utf16_position_to_byte_offset(text, range.start);
    let end_b = utf16_position_to_byte_offset(text, range.end).max(start_b);
    let prefix = text.get(..start_b).unwrap_or("").to_owned();
    let suffix = text.get(end_b..).unwrap_or("").to_owned();
    let mut updated = String::with_capacity(
        prefix
            .len()
            .saturating_add(replacement.len())
            .saturating_add(suffix.len()),
    );
    updated.push_str(&prefix);
    updated.push_str(replacement);
    updated.push_str(&suffix);
    *text = updated;
}

/// Compiles an open peer document into in-memory `.ocmi` bytes when it typechecks cleanly.
///
/// # Arguments
/// * `peer` - Peer [`OpenDoc`].
/// * `include_dirs` - Base `-I` search directories.
/// * `fs` - Optional [`FsPort`].
///
/// # Returns
/// Encoded `OLANGCMI\x01` bytes if elaboration succeeds.
fn compile_open_peer_cmi(
    peer: &OpenDoc,
    include_dirs: &[PathBuf],
    fs: Option<&dyn FsPort>,
) -> Option<Vec<u8>> {
    let mut cfg = SemaConfig {
        include_dirs: include_dirs.to_vec(),
        ..SemaConfig::default()
    };
    let _ = cfg.warning_filters.apply_warning_spec("-70");
    let is_mli = peer.path.extension().and_then(|e| e.to_str()) == Some("mli");
    let typed = run_sema_check(is_mli, &peer.path, &peer.text, &cfg, fs).ok()?;
    CompiledInterface::encode_v2_from_typed(&typed)
        .ok()
        .map(|(_, bytes)| bytes)
}
