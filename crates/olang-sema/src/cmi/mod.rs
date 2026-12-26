// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Deterministic `.cmi` / `.ocmi` v2 binary interface codec, `PersistentSigLoader`, and `.ocmt` v2 codec.
//!
//! Provides `O(1)` demand-driven persistent signature loading, canonical OCaml 5.5.2 signature
//! unparsing, and span-indexed [`CompiledTypedArtifact`] serialization.
//! Serializes minimal reachable [`crate::types::SemSig`] + [`crate::types::TypeArena`] subgraphs under [`OCMI_V2_MAGIC`]
//! (`OLANGCMI\x02`) with SHA-256 payload integrity and cross-module nominal [`olang_types::compiler::StampId`] identity,
//! while remaining 100% backward-compatible with legacy [`OCMI_MAGIC`] (`OLANGCMI\x01`) envelopes.

/// Deterministic canonical OCaml 5.5 signature pretty-printer and self-prefix stripper.
pub mod canonical_text;
/// Binary `.ocmi` v2 wire serializers and bounds-checked deserializers for types, rows, and bodies.
mod decode_bin;
/// Reachable semantic signature & TypeArena subgraph collector (`SubgraphCollector`).
mod encode_bin;
/// BinarySemSigGraph hydration into TypeArena and LexicalEnv with nominal stamp alignment.
mod hydrate;
/// `.ocmt` v2 span-indexed typed-AST, lexical-scope, docstring, and symbol-occurrence codec.
mod ocmt_symbols;
/// Bounds-checked binary reader/writer, SHA-256 envelope framing, and CompiledInterface codecs.
mod wire_io;
/// Binary wire DTO schema types and primitive flag/tag codecs for `.ocmi` v2 subgraphs.
mod wire_schema;

use crate::checker::TypeChecker;
use crate::modules::check_sig_items;
use crate::resolve::LexicalEnv;
use crate::resolve::SymbolTable;
use crate::types::SemSig;
use crate::types::SigId;
use crate::types::TypeArena;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_ports::fs::FsPort;
use olang_syntax::parser::parse_interface_with_source_map;
use olang_types::compiler::StampId;
use olang_types::compiler::UpperIdent;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::path::Path;
use std::path::PathBuf;

pub(crate) use self::canonical_text::collect_ty_referenced_stamps;
pub use self::canonical_text::format_sig_body_canonical;
pub use self::ocmt_symbols::{
    CompiledTypedArtifact, OcmtDocEntry, OcmtRefSite, OcmtScopeEntry, OcmtSymbolOccurrence,
    OcmtTypedSpanEntry,
};
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
use self::wire_io::decode_v1_cmi_wasm_only;
pub use self::wire_io::{CompiledInterface, decode_binary_cmi_v2, encode_binary_cmi_v2};
pub use self::wire_schema::{BinarySemSigGraph, BinaryStampOrigin};

/// 9-byte binary header magic identifying a clean-room `olang` `.ocmi` v1 interface file.
pub const OCMI_MAGIC: &[u8; 9] = b"OLANGCMI\x01";

/// 9-byte binary header magic identifying a clean-room `olang` `.cmi` / `.ocmi` v2 binary subgraph file.
pub const OCMI_V2_MAGIC: &[u8; 9] = b"OLANGCMI\x02";

/// 9-byte binary header magic identifying a clean-room `olang` `.cmt` / `.ocmt` v2 typed artifact file.
pub const OCMT_V2_MAGIC: &[u8; 9] = b"OLANGCMT\x02";

/// Imported interface assumption entry `(module_name, sha256_digest)` recorded in `.cmi` / `.ocmi` artifacts.
pub type CmiAssumptionEntry = (String, [u8; 32]);

/// On-demand callback loading a missing root module into `(TypeArena, LexicalEnv)` during hydration.
type DemandModuleHook<'a> =
    dyn FnMut(&str, &mut TypeArena, &mut LexicalEnv) -> OlangResult<()> + 'a;

/// Typestate Stage 1 (`RawCmiEnvelope`): unverified raw `.cmi` / `.ocmi` bytes read from disk.
#[derive(Clone, Copy, Debug)]
pub struct RawCmiEnvelope<'a> {
    /// Artifact path for diagnostics.
    path: &'a Path,
    /// Unverified raw artifact bytes.
    bytes: &'a [u8],
}

/// Typestate Stage 2 (`ChecksumVerifiedCmi`): outer magic and SHA-256 integrity verified, assumptions not yet checked.
#[derive(Clone, Debug)]
pub struct ChecksumVerifiedCmi {
    /// Source artifact path.
    path: PathBuf,
    /// Decoded canonical [`CompiledInterface`].
    cmi: CompiledInterface,
    /// Embedded imported `(module_name, sha256)` assumptions.
    assumptions: Vec<CmiAssumptionEntry>,
    /// Embedded `OLANGCMI\x02` [`BinarySemSigGraph`] (`None` for legacy `OLANGCMI\x01`).
    binary_graph: Option<BinarySemSigGraph>,
}

/// Typestate Stage 3 (`AssumptionsVerifiedCmi`): self and transitive SHA-256 assumptions verified against [`TypeArena`].
#[derive(Clone, Debug)]
pub struct AssumptionsVerifiedCmi {
    /// Source artifact path.
    path: PathBuf,
    /// Decoded canonical [`CompiledInterface`].
    cmi: CompiledInterface,
    /// Optional `OLANGCMI\x02` [`BinarySemSigGraph`].
    binary_graph: Option<BinarySemSigGraph>,
}

/// Typestate Stage 4 (`HydratedSemSig`): module signature hydrated into [`TypeArena`] and bound in [`LexicalEnv`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HydratedSemSig {
    /// Capitalized OCaml compilation unit module name.
    pub module_name: String,
    /// Minted module [`StampId`] registered in [`LexicalEnv`].
    pub module_stamp: StampId,
    /// Hydrated root [`SigId`] in [`TypeArena`].
    pub sig_id: SigId,
}

impl<'a> RawCmiEnvelope<'a> {
    /// Wraps raw `.cmi` / `.ocmi` bytes at `path` into the initial [`RawCmiEnvelope`] typestate.
    ///
    /// # Arguments
    /// * `path` - `.cmi` / `.ocmi` path.
    /// * `bytes` - Raw file bytes.
    ///
    /// # Returns
    /// Unverified [`RawCmiEnvelope`].
    #[must_use]
    pub const fn new(path: &'a Path, bytes: &'a [u8]) -> Self {
        Self { path, bytes }
    }

    /// Verifies the `OLANGCMI\x02` or `OLANGCMI\x01` header and outer SHA-256 checksum, advancing to [`ChecksumVerifiedCmi`].
    ///
    /// # Returns
    /// [`ChecksumVerifiedCmi`] ready for assumption verification.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on bad magic, checksum mismatch, or malformed payload.
    pub fn verify_checksum(self) -> OlangResult<ChecksumVerifiedCmi> {
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        let (cmi, assumptions, binary_graph) = decode_binary_cmi_v2(self.path, self.bytes)?;
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        let (cmi, assumptions, binary_graph) = {
            let (v1_cmi, v1_assumptions) = decode_v1_cmi_wasm_only(self.path, self.bytes)?;
            (v1_cmi, v1_assumptions, None)
        };
        Ok(ChecksumVerifiedCmi {
            path: self.path.to_path_buf(),
            cmi,
            assumptions,
            binary_graph,
        })
    }
}

impl ChecksumVerifiedCmi {
    /// Borrows the decoded [`CompiledInterface`].
    ///
    /// # Returns
    /// Shared reference to [`CompiledInterface`].
    #[must_use]
    pub const fn interface(&self) -> &CompiledInterface {
        &self.cmi
    }

    /// Borrows the embedded imported `(module_name, sha256)` assumptions.
    ///
    /// # Returns
    /// Slice of [`CmiAssumptionEntry`] pairs.
    #[must_use]
    pub fn assumptions(&self) -> &[CmiAssumptionEntry] {
        &self.assumptions
    }

    /// Borrows the optional `OLANGCMI\x02` [`BinarySemSigGraph`].
    ///
    /// # Returns
    /// `Some(&BinarySemSigGraph)` for v2 envelopes, `None` for legacy v1 envelopes.
    #[must_use]
    pub const fn binary_graph(&self) -> Option<&BinarySemSigGraph> {
        self.binary_graph.as_ref()
    }

    /// Verifies self and imported `(module_name, sha256)` assumptions against `arena`, advancing to [`AssumptionsVerifiedCmi`].
    ///
    /// # Arguments
    /// * `arena` - Target [`TypeArena`] tracking active compilation unit assumptions.
    ///
    /// # Returns
    /// [`AssumptionsVerifiedCmi`] ready for arena hydration.
    ///
    /// # Errors
    /// Returns [`OlangError::InconsistentAssumptions`] if any digest conflicts with `arena`.
    pub fn verify_assumptions(self, arena: &mut TypeArena) -> OlangResult<AssumptionsVerifiedCmi> {
        arena.record_cmi_assumption(
            &self.cmi.module_name,
            &self.cmi.module_name,
            self.cmi.interface_digest(),
            &self.path,
        )?;
        for (dep_mod, dep_digest) in &self.assumptions {
            arena.record_cmi_assumption(&self.cmi.module_name, dep_mod, *dep_digest, &self.path)?;
        }
        Ok(AssumptionsVerifiedCmi {
            path: self.path,
            cmi: self.cmi,
            binary_graph: self.binary_graph,
        })
    }
}

impl AssumptionsVerifiedCmi {
    /// Hydrates this verified interface into `(arena, env)`, advancing to [`HydratedSemSig`].
    ///
    /// Uses `O(subgraph_size)` zero-parse binary hydration for `OLANGCMI\x02` and scoped elaboration for legacy `OLANGCMI\x01`.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `env` - Mutable [`LexicalEnv`].
    ///
    /// # Returns
    /// Completed [`HydratedSemSig`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if binary hydration or legacy v1 signature elaboration fails.
    pub fn hydrate(
        self,
        arena: &mut TypeArena,
        env: &mut LexicalEnv,
    ) -> OlangResult<HydratedSemSig> {
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        if let Some(graph) = self.binary_graph {
            let (module_stamp, sig_id) =
                graph.hydrate_and_register_module(&self.path, arena, env)?;
            return Ok(HydratedSemSig {
                module_name: self.cmi.module_name,
                module_stamp,
                sig_id,
            });
        }
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        let _ = self.binary_graph;
        let (iface_unit, smap) =
            parse_interface_with_source_map(&self.path, &self.cmi.canonical_signature)?;
        let (module_stamp, sig_id) =
            elaborate_parsed_cmi_scoped(&self.cmi.module_name, &iface_unit, &smap, arena, env)?;
        Ok(HydratedSemSig {
            module_name: self.cmi.module_name,
            module_stamp,
            sig_id,
        })
    }
}

/// Derives the OCaml capitalized compilation-unit module name from a `.ml` or `.mli` file stem.
///
/// # Arguments
/// * `source_path` - Source `.ml` or `.mli` path.
///
/// # Returns
/// Capitalized module identifier string (defaulting to `"Unit"`).
#[must_use]
pub fn module_name_from_path(source_path: &Path) -> String {
    let stem = source_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unit");
    let mut out = String::new();
    for (idx, ch) in stem.chars().enumerate() {
        if idx == 0 {
            for up in ch.to_uppercase() {
                out.push(up);
            }
        } else if olang_types::compiler::is_ocaml_ident_continue(ch) {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if UpperIdent::new(out.clone()).is_ok() {
        out
    } else {
        format!("M_{out}")
    }
}

/// Returns the topological build rank for standard-library `.ocmi` / `.cmi` stems.
///
/// # Arguments
/// * `path` - Candidate `.ocmi` or `.cmi` path.
///
/// # Returns
/// Monotonic topological rank (`0` for `camlinternalformatbasics`, `usize::MAX` for user units).
fn ocmi_topological_rank(path: &Path) -> usize {
    const ORDER: [&str; 80] = [
        "camlinternalformatbasics",
        "camlinternalatomic",
        "camlinternallazy",
        "camlinternalmod",
        "camlinternaloo",
        "oo",
        "stdlib",
        "unit",
        "bool",
        "char",
        "uchar",
        "sys",
        "obj",
        "int",
        "int32",
        "int64",
        "nativeint",
        "float",
        "complex",
        "bytes",
        "byteslabels",
        "string",
        "stringlabels",
        "fun",
        "option",
        "result",
        "either",
        "pair",
        "list",
        "listlabels",
        "seq",
        "array",
        "arraylabels",
        "iarray",
        "dynarray",
        "pqueue",
        "repr",
        "queue",
        "stack",
        "hashtbl",
        "map",
        "set",
        "morelabels",
        "stdlabels",
        "buffer",
        "digest",
        "random",
        "lexing",
        "parsing",
        "effect",
        "atomic",
        "type",
        "mutex",
        "condition",
        "semaphore",
        "domain",
        "lazy",
        "weak",
        "ephemeron",
        "gc",
        "callback",
        "marshal",
        "printexc",
        "camlinternalformat",
        "printf",
        "format",
        "scanf",
        "in_channel",
        "out_channel",
        "filename",
        "arg",
        "bigarray",
        "unix",
        "unixlabels",
        "str",
        "runtime_events",
        "thread",
        "event",
        "dynlink",
        "std_exit",
    ];
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    ORDER
        .iter()
        .position(|&known| known == stem)
        .unwrap_or(usize::MAX)
}

/// Reports whether `path` carries a recognized `.ocmi` or `.cmi` interface extension.
///
/// # Arguments
/// * `path` - Candidate filesystem path.
///
/// # Returns
/// `true` if the extension is `"ocmi"` or `"cmi"`.
fn is_cmi_or_ocmi_path(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("ocmi" | "cmi")
    )
}

/// Visibility tier of an indexed `.cmi` / `.ocmi` artifact (`-I` visible vs `-H` hidden).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmiVisibility {
    /// Visible top-level module discovered in `-I <dir>`.
    Visible,
    /// Hidden transitive dependency module discovered in `-H <dir>`.
    Hidden,
}

/// Policy governing whether `.ocmi` / `.cmi` assumption digests are verified eagerly on load or deferred to reference activation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AssumptionVerifyPolicy {
    /// Verify `arena.record_cmi_assumption` immediately upon loading (`load_module` / `load_ocmi_module_on_demand`).
    Immediate,
    /// Register `arena.register_available_cmi` so assumption verification runs lazily on `activate_cmi_module` (`load_include_ocmi_dirs`).
    DeferToActivation,
}

/// Indexed `.cmi` / `.ocmi` artifact location and visibility inside [`PersistentSigLoader`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexedCmiArtifact {
    /// Filesystem path to the `.ocmi` or `.cmi` file.
    pub path: PathBuf,
    /// Visibility tier (`Visible` for `-I`, `Hidden` for `-H`).
    pub visibility: CmiVisibility,
}

/// `O(1)` demand-driven persistent signature loader resolving both `.ocmi` and `.cmi` artifacts
/// across `-I` (visible) and `-H` (hidden) search directories without `O(M^2)` retry cloning.
#[derive(Clone, Debug, Default)]
pub struct PersistentSigLoader {
    /// Ordered `-I <dir>` visible search directories.
    include_dirs: Vec<PathBuf>,
    /// Ordered `-H <dir>` hidden search directories.
    hidden_dirs: Vec<PathBuf>,
    /// `O(1)` map from lowercase stem (`"foo"`, `"exactcap"`) to winning [`IndexedCmiArtifact`] (first `-I` wins).
    by_lower_stem: BTreeMap<String, IndexedCmiArtifact>,
    /// Ordered visible artifact paths in deterministic topological/precedence order.
    ordered_visible: Vec<PathBuf>,
    /// Memoized canonical module names loaded from disk by this loader -> [`SigId`].
    loaded_from_disk: BTreeMap<String, SigId>,
    /// Memoized artifact paths already hydrated by this loader.
    loaded_paths: BTreeSet<PathBuf>,
}

impl PersistentSigLoader {
    /// Indexes `.ocmi` and `.cmi` artifacts across `include_dirs` (`-I`) and `hidden_dirs` (`-H`) in one scan.
    ///
    /// # Arguments
    /// * `include_dirs` - Ordered `-I <dir>` visible search directories.
    /// * `hidden_dirs` - Ordered `-H <dir>` hidden search directories.
    /// * `fs` - [`FsPort`] implementation.
    ///
    /// # Returns
    /// Indexed [`PersistentSigLoader`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on directory listing I/O errors.
    pub fn new(
        include_dirs: &[PathBuf],
        hidden_dirs: &[PathBuf],
        fs: &dyn FsPort,
    ) -> OlangResult<Self> {
        let mut loader = Self {
            include_dirs: include_dirs.to_vec(),
            hidden_dirs: hidden_dirs.to_vec(),
            by_lower_stem: BTreeMap::new(),
            ordered_visible: Vec::new(),
            loaded_from_disk: BTreeMap::new(),
            loaded_paths: BTreeSet::new(),
        };
        loader.scan_dirs(include_dirs, CmiVisibility::Visible, fs)?;
        loader.scan_dirs(hidden_dirs, CmiVisibility::Hidden, fs)?;
        Ok(loader)
    }

    /// Scans `dirs` once and populates `self.by_lower_stem` (and `self.ordered_visible` for visible dirs).
    ///
    /// # Arguments
    /// * `dirs` - Search directory slice.
    /// * `visibility` - [`CmiVisibility`] tier.
    /// * `fs` - [`FsPort`] implementation.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `fs.list_files_recursive` fails.
    fn scan_dirs(
        &mut self,
        dirs: &[PathBuf],
        visibility: CmiVisibility,
        fs: &dyn FsPort,
    ) -> OlangResult<()> {
        for dir in dirs {
            if !fs.exists(dir) {
                continue;
            }
            let mut files = fs.list_files_recursive(dir)?;
            files.retain(|p| is_cmi_or_ocmi_path(p));
            files.sort_by(|a, b| {
                let ext_rank_a: u8 =
                    u8::from(a.extension().and_then(|e| e.to_str()) != Some("ocmi"));
                let ext_rank_b: u8 =
                    u8::from(b.extension().and_then(|e| e.to_str()) != Some("ocmi"));
                ocmi_topological_rank(a)
                    .cmp(&ocmi_topological_rank(b))
                    .then_with(|| ext_rank_a.cmp(&ext_rank_b))
                    .then_with(|| a.cmp(b))
            });
            for fpath in files {
                let stem_lower = fpath
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                if self.by_lower_stem.contains_key(&stem_lower) {
                    continue;
                }
                if visibility == CmiVisibility::Visible {
                    self.ordered_visible.push(fpath.clone());
                }
                self.by_lower_stem.insert(
                    stem_lower,
                    IndexedCmiArtifact {
                        path: fpath,
                        visibility,
                    },
                );
            }
        }
        Ok(())
    }

    /// Returns the number of indexed `.ocmi` / `.cmi` artifacts across `-I` and `-H`.
    ///
    /// # Returns
    /// Count of unique indexed module stems.
    #[must_use]
    pub const fn indexed_count(&self) -> usize {
        self.by_lower_stem.len()
    }

    /// Resolves `module_name` to its winning `.ocmi` or `.cmi` [`IndexedCmiArtifact`] in `O(1)`.
    ///
    /// # Arguments
    /// * `module_name` - Capitalized OCaml module name (`"Foo"`, `"ExactCap"`, `"CamlinternalFormatBasics"`).
    /// * `fs` - [`FsPort`] fallback probe if files were added after indexing.
    ///
    /// # Returns
    /// Matching [`IndexedCmiArtifact`] if found.
    #[must_use]
    pub fn find_artifact(&self, module_name: &str, fs: &dyn FsPort) -> Option<IndexedCmiArtifact> {
        let lower = module_name.to_ascii_lowercase();
        if let Some(indexed) = self.by_lower_stem.get(&lower) {
            return Some(indexed.clone());
        }
        let candidates = candidate_cmi_filenames(module_name);
        for dir in &self.include_dirs {
            for cand in &candidates {
                let joined = dir.join(cand);
                if fs.exists(&joined) {
                    return Some(IndexedCmiArtifact {
                        path: joined,
                        visibility: CmiVisibility::Visible,
                    });
                }
            }
        }
        for dir in &self.hidden_dirs {
            for cand in &candidates {
                let joined = dir.join(cand);
                if fs.exists(&joined) {
                    return Some(IndexedCmiArtifact {
                        path: joined,
                        visibility: CmiVisibility::Hidden,
                    });
                }
            }
        }
        None
    }

    /// Lazily loads `module_name` (and its transitive assumptions) on demand in `O(subgraph_size)`,
    /// verifying SHA-256 assumptions via `arena.record_cmi_assumption`.
    ///
    /// # Arguments
    /// * `module_name` - Capitalized OCaml module name.
    /// * `fs` - [`FsPort`] implementation.
    /// * `arena` - Mutable [`TypeArena`].
    /// * `env` - Mutable [`LexicalEnv`].
    ///
    /// # Returns
    /// `Ok(Some(sig_id))` if already in `env` or loaded from `.ocmi` / `.cmi`, or `Ok(None)` if absent.
    ///
    /// # Errors
    /// Returns [`OlangError::InconsistentAssumptions`] on SHA-256 conflict or [`OlangError`] on corrupt interface.
    pub fn load_module(
        &mut self,
        module_name: &str,
        fs: &dyn FsPort,
        arena: &mut TypeArena,
        env: &mut LexicalEnv,
    ) -> OlangResult<Option<SigId>> {
        if let Some(&existing) = env.root_module_sigs().get(module_name) {
            return Ok(Some(existing));
        }
        let mut visiting = BTreeSet::new();
        self.load_module_inner(
            module_name,
            fs,
            arena,
            env,
            AssumptionVerifyPolicy::Immediate,
            &mut visiting,
        )
    }

    /// Loads all indexed visible `-I` artifacts in dependency-driven topological order without retry loops.
    ///
    /// # Arguments
    /// * `fs` - [`FsPort`] implementation.
    /// * `arena` - Mutable [`TypeArena`].
    /// * `env` - Mutable [`LexicalEnv`].
    ///
    /// # Returns
    /// Number of visible `.ocmi` / `.cmi` modules hydrated into `env`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if any visible artifact is corrupted or has unresolvable signature references.
    fn preload_all_visible(
        &mut self,
        fs: &dyn FsPort,
        arena: &mut TypeArena,
        env: &mut LexicalEnv,
    ) -> OlangResult<usize> {
        let paths = self.ordered_visible.clone();
        let mut visiting = BTreeSet::new();
        for path in paths {
            if self.loaded_paths.contains(&path) {
                continue;
            }
            let _ = self.load_artifact_at_path(
                &path,
                CmiVisibility::Visible,
                fs,
                arena,
                env,
                (AssumptionVerifyPolicy::DeferToActivation, &mut visiting),
            )?;
        }
        Ok(self.loaded_paths.len())
    }

    /// Cycle-guarded recursive worker resolving `module_name` via [`Self::find_artifact`].
    ///
    /// # Arguments
    /// * `module_name` - Capitalized module name.
    /// * `fs` - [`FsPort`] implementation.
    /// * `arena` - Mutable [`TypeArena`].
    /// * `env` - Mutable [`LexicalEnv`].
    /// * `policy` - [`AssumptionVerifyPolicy`].
    /// * `visiting` - Active cycle-detection set.
    ///
    /// # Returns
    /// Optional loaded [`SigId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on inconsistent assumptions or corrupt `.ocmi` / `.cmi`.
    fn load_module_inner(
        &mut self,
        module_name: &str,
        fs: &dyn FsPort,
        arena: &mut TypeArena,
        env: &mut LexicalEnv,
        policy: AssumptionVerifyPolicy,
        visiting: &mut BTreeSet<String>,
    ) -> OlangResult<Option<SigId>> {
        if let Some(&loaded_sig) = self.loaded_from_disk.get(module_name) {
            return Ok(Some(loaded_sig));
        }
        if policy == AssumptionVerifyPolicy::Immediate
            && let Some(&existing) = env.root_module_sigs().get(module_name)
        {
            return Ok(Some(existing));
        }
        let Some(artifact) = self.find_artifact(module_name, fs) else {
            return Ok(env
                .root_module_sigs()
                .get(module_name)
                .copied()
                .or_else(|| env.hidden_module_sigs().get(module_name).map(|&(_, s)| s)));
        };
        if !visiting.insert(module_name.to_owned()) {
            return Ok(None);
        }
        let res = self.load_artifact_at_path(
            &artifact.path,
            artifact.visibility,
            fs,
            arena,
            env,
            (policy, visiting),
        );
        visiting.remove(module_name);
        res.map(Some)
    }

    /// Reads, verifies, demand-loads dependencies for, and hydrates a single `.ocmi` / `.cmi` file at `path`.
    ///
    /// # Arguments
    /// * `path` - `.ocmi` or `.cmi` path.
    /// * `visibility` - [`CmiVisibility`] tier (`Visible` or `Hidden`).
    /// * `fs` - [`FsPort`] implementation.
    /// * `arena` - Mutable [`TypeArena`].
    /// * `env` - Mutable [`LexicalEnv`].
    /// * `policy_and_visiting` - Pair `(AssumptionVerifyPolicy, &mut BTreeSet<String>)`.
    ///
    /// # Returns
    /// Hydrated [`SigId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on checksum, assumption, or elaboration failure.
    fn load_artifact_at_path(
        &mut self,
        path: &Path,
        visibility: CmiVisibility,
        fs: &dyn FsPort,
        arena: &mut TypeArena,
        env: &mut LexicalEnv,
        policy_and_visiting: (AssumptionVerifyPolicy, &mut BTreeSet<String>),
    ) -> OlangResult<SigId> {
        let (policy, visiting) = policy_and_visiting;
        let raw = fs.read_bytes(path)?;
        let verified = RawCmiEnvelope::new(path, &raw).verify_checksum()?;
        let mod_name = verified.interface().module_name.clone();
        if let Some(&already) = self.loaded_from_disk.get(&mod_name) {
            self.loaded_paths.insert(path.to_path_buf());
            return Ok(already);
        }
        visiting.insert(mod_name.clone());

        let self_digest = verified.interface().interface_digest();
        let deps: Vec<CmiAssumptionEntry> = verified.assumptions().to_vec();
        match policy {
            AssumptionVerifyPolicy::Immediate => {
                arena.record_cmi_assumption(&mod_name, &mod_name, self_digest, path)?;
                for (dep_mod, dep_digest) in &deps {
                    let _ = self.load_module_inner(dep_mod, fs, arena, env, policy, visiting)?;
                    arena.record_cmi_assumption(&mod_name, dep_mod, *dep_digest, path)?;
                }
            }
            AssumptionVerifyPolicy::DeferToActivation => {
                arena.register_available_cmi(
                    &mod_name,
                    self_digest,
                    path.to_path_buf(),
                    deps.clone(),
                );
                for (dep_mod, _) in &deps {
                    let _ = self.load_module_inner(dep_mod, fs, arena, env, policy, visiting)?;
                }
            }
        }

        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        let sig_id = if let Some(graph) = verified.binary_graph {
            let mut hook =
                |ext_root: &str, a: &mut TypeArena, e: &mut LexicalEnv| -> OlangResult<()> {
                    let _ = self.load_module_inner(ext_root, fs, a, e, policy, visiting)?;
                    Ok(())
                };
            let sid = graph.hydrate_with_demand_hook(path, arena, env, &mut hook)?;
            let mstamp = arena.fresh_stamp();
            bind_hydrated_module(env, visibility, &mod_name, mstamp, sid);
            sid
        } else {
            self.elaborate_legacy_v1_on_demand(
                path,
                &verified.cmi,
                visibility,
                fs,
                arena,
                (env, policy, visiting),
            )?
        };
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        let sig_id = {
            let _ = verified.binary_graph;
            self.elaborate_legacy_v1_on_demand(
                path,
                &verified.cmi,
                visibility,
                fs,
                arena,
                (env, policy, visiting),
            )?
        };

        self.loaded_from_disk.insert(mod_name, sig_id);
        self.loaded_paths.insert(path.to_path_buf());
        Ok(sig_id)
    }

    /// Elaborates a legacy `OLANGCMI\x01` text signature, demand-loading any unindexed forward module
    /// references in `O(1)` without cloning [`LexicalEnv`].
    ///
    /// # Arguments
    /// * `path` - `.ocmi` / `.cmi` path.
    /// * `cmi` - Decoded [`CompiledInterface`].
    /// * `visibility` - [`CmiVisibility`].
    /// * `fs` - [`FsPort`].
    /// * `arena` - Mutable [`TypeArena`].
    /// * `env_policy_visiting` - Triple `(&mut LexicalEnv, AssumptionVerifyPolicy, &mut BTreeSet<String>)`.
    ///
    /// # Returns
    /// Elaborated [`SigId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if parsing or elaboration fails.
    fn elaborate_legacy_v1_on_demand(
        &mut self,
        path: &Path,
        cmi: &CompiledInterface,
        visibility: CmiVisibility,
        fs: &dyn FsPort,
        arena: &mut TypeArena,
        env_policy_visiting: (
            &mut LexicalEnv,
            AssumptionVerifyPolicy,
            &mut BTreeSet<String>,
        ),
    ) -> OlangResult<SigId> {
        let (env, policy, visiting) = env_policy_visiting;
        let (iface_unit, smap) = parse_interface_with_source_map(path, &cmi.canonical_signature)?;
        loop {
            match elaborate_sig_only_scoped(&iface_unit, &smap, arena, env) {
                Ok(sig_id) => {
                    let mstamp = arena.fresh_stamp();
                    bind_hydrated_module(env, visibility, &cmi.module_name, mstamp, sig_id);
                    return Ok(sig_id);
                }
                Err(err) => {
                    if let OlangError::NameResolution {
                        namespace: "module",
                        ref symbol,
                        ..
                    } = err
                        && self
                            .load_module_inner(symbol, fs, arena, env, policy, visiting)?
                            .is_some()
                    {
                        continue;
                    }
                    return Err(err);
                }
            }
        }
    }
}

/// Binds a hydrated module into `env` according to its [`CmiVisibility`] (`Visible` vs `Hidden`).
///
/// # Arguments
/// * `env` - Mutable [`LexicalEnv`].
/// * `visibility` - [`CmiVisibility`] tier.
/// * `module_name` - Capitalized module name.
/// * `mstamp` - Minted module [`StampId`].
/// * `sig_id` - Hydrated [`SigId`].
fn bind_hydrated_module(
    env: &mut LexicalEnv,
    visibility: CmiVisibility,
    module_name: &str,
    mstamp: StampId,
    sig_id: SigId,
) {
    match visibility {
        CmiVisibility::Visible => env.insert_module(module_name, mstamp, sig_id, None),
        CmiVisibility::Hidden => env.insert_hidden_module(module_name, mstamp, sig_id),
    }
}

/// Builds the 6 candidate `.ocmi` and `.cmi` filenames for `module_name` (`<uncap>`, `<lower>`, `<Exact>`).
///
/// # Arguments
/// * `module_name` - Capitalized OCaml module name.
///
/// # Returns
/// Ordered candidate filename array preferring `.ocmi` then `.cmi`.
fn candidate_cmi_filenames(module_name: &str) -> [String; 6] {
    let mut uncap = String::with_capacity(module_name.len());
    for (idx, ch) in module_name.chars().enumerate() {
        uncap.push(if idx == 0 {
            ch.to_ascii_lowercase()
        } else {
            ch
        });
    }
    let lower = module_name.to_ascii_lowercase();
    [
        format!("{uncap}.ocmi"),
        format!("{uncap}.cmi"),
        format!("{lower}.ocmi"),
        format!("{lower}.cmi"),
        format!("{module_name}.ocmi"),
        format!("{module_name}.cmi"),
    ]
}

/// Elaborates a pre-parsed [`olang_syntax::ast::InterfaceUnit`] inside a temporary `env` scope frame.
///
/// # Arguments
/// * `iface_unit` - Pre-parsed [`olang_syntax::ast::InterfaceUnit`].
/// * `smap` - Companion [`olang_syntax::source_map::SourceMap`].
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
///
/// # Returns
/// Allocated [`SigId`].
///
/// # Errors
/// Returns [`OlangError`] if signature elaboration fails.
fn elaborate_sig_only_scoped(
    iface_unit: &olang_syntax::ast::InterfaceUnit,
    smap: &olang_syntax::source_map::SourceMap,
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
) -> OlangResult<SigId> {
    let mut scratch_syms = SymbolTable::new();
    env.push_scope();
    let res = {
        let mut tc = TypeChecker::new(&iface_unit.arena, smap, arena, env, &mut scratch_syms);
        tc.alias_deps = crate::SemaAliasDepsMode::NoAliasDeps;
        check_sig_items(&mut tc, &iface_unit.items)
    };
    env.pop_scope();
    let body = res?;
    Ok(arena.alloc_sig(SemSig::Structure(Box::new(body))))
}

/// Elaborates a pre-parsed interface AST inside a scoped frame and binds `module_name` into `env`.
///
/// # Arguments
/// * `module_name` - Capitalized module name.
/// * `iface_unit` - Pre-parsed [`olang_syntax::ast::InterfaceUnit`].
/// * `smap` - Companion [`olang_syntax::source_map::SourceMap`].
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
///
/// # Returns
/// Pair `(module_stamp, sig_id)`.
///
/// # Errors
/// Returns [`OlangError`] if signature elaboration fails.
fn elaborate_parsed_cmi_scoped(
    module_name: &str,
    iface_unit: &olang_syntax::ast::InterfaceUnit,
    smap: &olang_syntax::source_map::SourceMap,
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
) -> OlangResult<(StampId, SigId)> {
    let sig_id = elaborate_sig_only_scoped(iface_unit, smap, arena, env)?;
    let mstamp = arena.fresh_stamp();
    env.insert_module(module_name, mstamp, sig_id, None);
    Ok((mstamp, sig_id))
}

/// Scans `include_dirs` (`-I <dir>`) via [`PersistentSigLoader`] and hydrates visible `.ocmi` / `.cmi` interfaces.
///
/// # Arguments
/// * `include_dirs` - Ordered `-I <dir>` search directories.
/// * `fs` - [`FsPort`] implementation.
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
///
/// # Returns
/// Number of `.ocmi` / `.cmi` interfaces loaded into `env`.
///
/// # Errors
/// Returns [`OlangError`] if any `.ocmi` / `.cmi` file is corrupted or contains an unresolvable signature.
pub fn load_include_ocmi_dirs(
    include_dirs: &[PathBuf],
    fs: &dyn FsPort,
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
) -> OlangResult<usize> {
    let mut loader = PersistentSigLoader::new(include_dirs, &[], fs)?;
    loader.preload_all_visible(fs, arena, env)
}

/// Parses and registers a decoded [`CompiledInterface`] into `arena` and `env`.
///
/// # Arguments
/// * `cmi_path` - Path of the `.ocmi` / `.cmi` file.
/// * `cmi` - Decoded [`CompiledInterface`].
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
///
/// # Errors
/// Returns [`OlangError`] if `canonical_signature` fails parsing or elaboration.
pub fn register_decoded_cmi(
    cmi_path: &Path,
    cmi: &CompiledInterface,
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
) -> OlangResult<()> {
    let (iface_unit, smap) = parse_interface_with_source_map(cmi_path, &cmi.canonical_signature)?;
    arena.record_cmi_assumption(
        &cmi.module_name,
        &cmi.module_name,
        cmi.interface_digest(),
        cmi_path,
    )?;
    let _ = elaborate_parsed_cmi_scoped(&cmi.module_name, &iface_unit, &smap, arena, env)?;
    Ok(())
}

/// Lazily locates, assumption-verifies, and hydrates `<module_name>.{ocmi,cmi}` on demand from `include_dirs`.
///
/// Recursively resolves transitive `.ocmi` / `.cmi` module dependencies via [`PersistentSigLoader`]
/// and hydrates `OLANGCMI\x02` binary subgraphs in `O(subgraph_size)` without `.mli` re-parsing.
///
/// # Arguments
/// * `module_name` - Capitalized OCaml module name (`"Foo"`, `"Counter"`).
/// * `include_dirs` - Ordered `-I <dir>` search directories.
/// * `fs` - [`FsPort`] implementation.
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
///
/// # Returns
/// `Ok(Some(sig_id))` if found or already loaded, or `Ok(None)` if no matching `.ocmi` / `.cmi` exists.
///
/// # Errors
/// Returns [`OlangError::InconsistentAssumptions`] on SHA-256 digest mismatch or [`OlangError`] on corrupt artifact.
pub fn load_ocmi_module_on_demand(
    module_name: &str,
    include_dirs: &[PathBuf],
    fs: &dyn FsPort,
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
) -> OlangResult<Option<SigId>> {
    if let Some(&existing) = env.root_module_sigs().get(module_name) {
        return Ok(Some(existing));
    }
    let mut loader = PersistentSigLoader::new(include_dirs, &[], fs)?;
    loader.load_module(module_name, fs, arena, env)
}
