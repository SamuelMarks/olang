// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Pure-Rust in-memory execution engine for all 9 `olang-frontend-wasm` compiler phases.
//!
//! Coordinates `olang-syntax`, `olang-sema`, `InMemoryFs`, virtual multi-file workspaces, and the
//! embedded 80-unit OCaml 5.5.2 `stdlib` `.ocmi` cache to produce [`FrontendWasmResponse`] payloads.

/// Broken-buffer error recovery, UTF-16 coordinate mapping, and `CompleteAt` / `HoverAt` IDE queries.
mod ide_queries;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_sema::{
    SemaConfig, TypedModule, check_implementation, check_interface,
    cmi::{format_sig_body_canonical, module_name_from_path},
};
use olang_syntax::{
    format::format_ocaml_source_preserving_comments,
    lexer::tokenize_and_format,
    preprocess::{PreprocessConfig, preprocess_source},
    unparse::{parse_and_unparse_implementation, parse_and_unparse_interface},
};
use olang_types::paths::{OcamlInterfacePath, OcamlSourcePath};

use crate::{
    embedded_stdlib::{VIRTUAL_STDLIB_DIR, stage_referenced_stdlib_ocmis},
    protocol::{
        CompiledCmiArtifact, FrontendWasmRequest, FrontendWasmResponse, StdlibMode, WasmDiagnostic,
        WasmDiagnosticSeverity, WasmFrontendPhase, WasmResponseStatus,
    },
};

use self::ide_queries::{
    Utf16Pos, compute_wasm_completions, compute_wasm_hover, elaborate_recovering_unit,
};

/// Root directory inside [`InMemoryFs`] holding primary and virtual `.ml`/`.mli` workspace sources.
const VIRTUAL_WORKSPACE_ROOT: &str = "/workspace";

/// Directory inside [`InMemoryFs`] holding caller-supplied `precompiled_cmis` payloads.
const PRECOMPILED_CMI_DIR: &str = "/workspace_cmis";

/// Validated OCaml unit kind (`.ml` implementation vs `.mli` interface).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrontendSourceKind {
    /// `.ml` implementation unit.
    Implementation,
    /// `.mli` module interface unit.
    Interface,
}

/// Purely lexical/syntactic phases that require no semantic environment or `.ocmi` staging.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SyntacticPhase {
    /// `-E` source normalization and `#line` directive preprocessing.
    Preprocess,
    /// `-dump-tokens` lexical token stream dump.
    DumpTokens,
    /// `-fdebug-unparse` canonical AST formatter.
    FormatUnparse,
    /// `-format` comment-preserving Wadler-Lindig formatter.
    FormatSource,
}

/// Strict semantic phases operating over elaborated [`TypedModule`] units and virtual `.ocmi` workspaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SemanticPhase {
    /// `-fsyntax-only` full type and algebraic effect checking.
    TypeAndEffectCheck,
    /// `-fdebug-dump-symbols` resolved `DEF`/`REF` symbol dump.
    DumpSymbols,
    /// `-emit-cmi` `.ocmi` interface compilation.
    EmitCmi,
}

/// Error-recovering IDE query phases operating at UTF-16 `(cursor_line, cursor_character)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IdePhase {
    /// `-complete-at` broken-buffer completion query.
    CompleteAt,
    /// `-hover-at` broken-buffer hover query.
    HoverAt,
}

/// Categorized phase dispatch target avoiding unreachable match arms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PhaseGroup {
    /// Lexical or parser-only phase.
    Syntactic(SyntacticPhase),
    /// Strict typechecker-backed phase.
    Semantic(SemanticPhase),
    /// Error-recovering IDE query phase.
    Ide(IdePhase),
}

/// Virtual workspace peer `.ml` or `.mli` unit staged inside [`InMemoryFs`].
#[derive(Clone, Debug)]
struct VirtualPeerUnit {
    /// `.ml` or `.mli` classification.
    kind: FrontendSourceKind,
    /// User-facing relative path (`"helper.mli"`).
    display_name: String,
    /// Full virtual path under `/workspace` (`"/workspace/helper.mli"`).
    vpath: PathBuf,
    /// UTF-8 OCaml source text.
    source: String,
}

/// Top-level synchronization chunk for broken-buffer error recovery.
pub(super) struct SyncChunk {
    /// 1-based physical start line in `req.source`.
    pub(super) start_line_1: usize,
    /// Raw UTF-8 chunk text.
    pub(super) raw_text: String,
}

/// Splits an OCaml source buffer into top-level synchronization chunks at column-0 declaration keywords.
///
/// # Arguments
/// * `source` - Raw UTF-8 OCaml text.
///
/// # Returns
/// Ordered [`SyncChunk`] vector.
pub(super) fn split_wasm_sync_chunks(source: &str) -> Vec<SyncChunk> {
    let mut out = Vec::new();
    let mut cur_lines: Vec<&str> = Vec::new();
    let mut start_line: usize = 1;
    let mut comment_depth: usize = 0;

    for (idx, raw_line) in source.split('\n').enumerate() {
        let line_1 = idx.saturating_add(1);
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let is_boundary = comment_depth == 0 && is_wasm_sync_keyword_line(line);
        if is_boundary && cur_lines.iter().any(|l| !l.trim().is_empty()) {
            out.push(SyncChunk {
                start_line_1: start_line,
                raw_text: cur_lines.join("\n"),
            });
            cur_lines.clear();
            start_line = line_1;
        } else if cur_lines.is_empty() {
            start_line = line_1;
        }
        advance_wasm_comment_depth(line, &mut comment_depth);
        cur_lines.push(line);
    }
    if cur_lines.iter().any(|l| !l.trim().is_empty()) {
        out.push(SyncChunk {
            start_line_1: start_line,
            raw_text: cur_lines.join("\n"),
        });
    }
    out
}

/// Checks whether `line` begins at column 0 with a top-level OCaml synchronization keyword or `;;`.
///
/// # Arguments
/// * `line` - Single LF-stripped source line.
///
/// # Returns
/// `true` when `line` starts a new top-level item.
fn is_wasm_sync_keyword_line(line: &str) -> bool {
    if line.starts_with(";;") {
        return true;
    }
    for kw in [
        "let",
        "type",
        "module",
        "val",
        "external",
        "exception",
        "class",
        "open",
        "include",
    ] {
        if let Some(rest) = line.strip_prefix(kw)
            && (rest.is_empty() || rest.starts_with([' ', '\t', '!']))
        {
            return true;
        }
    }
    false
}

/// Updates nested OCaml `(* ... *)` comment depth across `line`.
///
/// # Arguments
/// * `line` - Single source line.
/// * `depth` - Mutable comment nesting counter.
fn advance_wasm_comment_depth(line: &str, depth: &mut usize) {
    let bytes = line.as_bytes();
    let mut i: usize = 0;
    let mut in_str = false;
    while let Some(&b) = bytes.get(i) {
        if *depth == 0 && b == b'"' {
            in_str = !in_str;
            i = i.saturating_add(1);
        } else if in_str && b == b'\\' {
            i = i.saturating_add(2);
        } else if !in_str && b == b'(' && bytes.get(i.saturating_add(1)) == Some(&b'*') {
            *depth = depth.saturating_add(1);
            i = i.saturating_add(2);
        } else if !in_str
            && *depth > 0
            && b == b'*'
            && bytes.get(i.saturating_add(1)) == Some(&b')')
        {
            *depth = depth.saturating_sub(1);
            i = i.saturating_add(2);
        } else {
            i = i.saturating_add(1);
        }
    }
}

/// Outcome of staging the virtual workspace and compiling peer `.ml`/`.mli` units into `.ocmi`s.
enum WorkspacePrepOutcome {
    /// Workspace staged cleanly and all peer `.ocmi` interfaces compiled.
    Ready {
        /// Prepared [`SemaConfig`] with ordered `-I` search directories.
        cfg: SemaConfig,
        /// Compiled virtual peer `.ocmi` artifacts keyed by `.ocmi` filename.
        workspace_cmis: BTreeMap<String, CompiledCmiArtifact>,
        /// Non-fatal peer warning diagnostics accumulated during peer compilation.
        diagnostics: Vec<WasmDiagnostic>,
    },
    /// Workspace staging or peer compilation failed with a structured [`FrontendWasmResponse`].
    Failed(Box<FrontendWasmResponse>),
}

/// Categorizes a [`WasmFrontendPhase`] into [`PhaseGroup`].
///
/// # Arguments
/// * `phase` - Requested [`WasmFrontendPhase`].
///
/// # Returns
/// [`PhaseGroup::Syntactic`], [`PhaseGroup::Semantic`], or [`PhaseGroup::Ide`].
const fn classify_phase_group(phase: WasmFrontendPhase) -> PhaseGroup {
    match phase {
        WasmFrontendPhase::Preprocess => PhaseGroup::Syntactic(SyntacticPhase::Preprocess),
        WasmFrontendPhase::DumpTokens => PhaseGroup::Syntactic(SyntacticPhase::DumpTokens),
        WasmFrontendPhase::FormatUnparse => PhaseGroup::Syntactic(SyntacticPhase::FormatUnparse),
        WasmFrontendPhase::FormatSource => PhaseGroup::Syntactic(SyntacticPhase::FormatSource),
        WasmFrontendPhase::TypeAndEffectCheck => {
            PhaseGroup::Semantic(SemanticPhase::TypeAndEffectCheck)
        }
        WasmFrontendPhase::DumpSymbols => PhaseGroup::Semantic(SemanticPhase::DumpSymbols),
        WasmFrontendPhase::EmitCmi => PhaseGroup::Semantic(SemanticPhase::EmitCmi),
        WasmFrontendPhase::CompleteAt => PhaseGroup::Ide(IdePhase::CompleteAt),
        WasmFrontendPhase::HoverAt => PhaseGroup::Ide(IdePhase::HoverAt),
    }
}

/// Normalizes a caller-supplied filename into a forward-slash path relative to `/workspace`.
///
/// # Arguments
/// * `raw` - Raw filename string from JSON request.
///
/// # Returns
/// Clean relative path string without leading `./`, `/`, or `/workspace/`.
#[must_use]
pub fn normalize_virtual_rel_path(raw: &str) -> String {
    let forward = raw.replace('\\', "/");
    let no_dot = forward.strip_prefix("./").unwrap_or(&forward);
    let no_ws = no_dot.strip_prefix("/workspace/").unwrap_or(no_dot);
    no_ws.trim_start_matches('/').to_owned()
}

/// Validates an OCaml `.ml` or `.mli` filename and resolves its virtual `/workspace/...` path.
///
/// # Arguments
/// * `raw_filename` - Candidate `.ml` or `.mli` filename.
///
/// # Returns
/// Tuple `(FrontendSourceKind, clean_rel_name, virtual_workspace_path)`.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] if `raw_filename` ends with neither `.ml` nor `.mli`.
pub fn classify_virtual_source_path(
    raw_filename: &str,
) -> OlangResult<(FrontendSourceKind, String, PathBuf)> {
    let clean_rel = normalize_virtual_rel_path(raw_filename);
    let virtual_str = format!("{VIRTUAL_WORKSPACE_ROOT}/{clean_rel}");
    if OcamlSourcePath::new(&virtual_str).is_ok() {
        return Ok((
            FrontendSourceKind::Implementation,
            clean_rel,
            PathBuf::from(virtual_str),
        ));
    }
    if OcamlInterfacePath::new(&virtual_str).is_ok() {
        return Ok((
            FrontendSourceKind::Interface,
            clean_rel,
            PathBuf::from(virtual_str),
        ));
    }
    Err(OlangError::InvalidDomainValue {
        type_name: "FrontendSourceKind",
        rejected_value: raw_filename.to_owned(),
        constraint: "input filename must end with .ml or .mli",
    })
}

/// Executes a purely syntactic phase (`-E`, `-dump-tokens`, `-fdebug-unparse`, `-format`).
///
/// # Arguments
/// * `phase` - Selected [`SyntacticPhase`].
/// * `kind` - `.ml` or `.mli` classification.
/// * `display_path` - Clean user-facing path for source coordinates.
/// * `source` - UTF-8 OCaml source text.
///
/// # Returns
/// Textual phase output.
///
/// # Errors
/// Returns [`OlangError`] on preprocessing, lexical, or syntax errors.
fn run_syntactic_phase(
    phase: SyntacticPhase,
    kind: FrontendSourceKind,
    display_path: &Path,
    source: &str,
) -> OlangResult<String> {
    match phase {
        SyntacticPhase::Preprocess => {
            let unit = preprocess_source(display_path, source, &PreprocessConfig::default(), None)?;
            Ok(unit.text)
        }
        SyntacticPhase::DumpTokens => tokenize_and_format(display_path, source),
        SyntacticPhase::FormatUnparse => match kind {
            FrontendSourceKind::Implementation => {
                parse_and_unparse_implementation(display_path, source)
            }
            FrontendSourceKind::Interface => parse_and_unparse_interface(display_path, source),
        },
        SyntacticPhase::FormatSource => {
            format_ocaml_source_preserving_comments(display_path, source)
        }
    }
}

/// Typechecks a `.ml` or `.mli` unit using `olang-sema`.
///
/// # Arguments
/// * `kind` - `.ml` or `.mli` classification.
/// * `vpath` - Virtual `/workspace/...` path on `mem_fs`.
/// * `source` - UTF-8 OCaml source text.
/// * `cfg` - [`SemaConfig`] with ordered `-I` directories.
/// * `mem_fs` - Virtual [`FsPort`].
///
/// # Returns
/// Elaborated [`TypedModule`].
///
/// # Errors
/// Returns [`OlangError`] on lexical, syntax, resolution, type, GADT, module, or `.ocmi` errors.
pub(super) fn typecheck_virtual_unit(
    kind: FrontendSourceKind,
    vpath: &Path,
    source: &str,
    cfg: &SemaConfig,
    mem_fs: &dyn FsPort,
) -> OlangResult<TypedModule> {
    match kind {
        FrontendSourceKind::Implementation => {
            check_implementation(vpath, source, cfg, Some(mem_fs))
        }
        FrontendSourceKind::Interface => check_interface(vpath, source, cfg, Some(mem_fs)),
    }
}

/// Stages referenced embedded 80-unit `stdlib` `.ocmi` interfaces when [`StdlibMode::EmbeddedStdlib`] is active.
///
/// # Arguments
/// * `req` - Incoming [`FrontendWasmRequest`].
/// * `mem_fs` - Target [`FsPort`].
/// * `include_dirs` - Mutable `-I` include directory list updated when at least one stdlib unit is staged.
///
/// # Errors
/// Returns [`OlangError`] on [`FsPort`] write failures.
fn stage_embedded_stdlib_for_request(
    req: &FrontendWasmRequest,
    mem_fs: &dyn FsPort,
    include_dirs: &mut Vec<PathBuf>,
) -> OlangResult<()> {
    if req.stdlib_mode != StdlibMode::EmbeddedStdlib {
        return Ok(());
    }
    let lossy_cmis: Vec<String> = req
        .precompiled_cmis
        .values()
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .collect();
    let mut texts: Vec<&str> = Vec::with_capacity(
        1_usize
            .saturating_add(req.virtual_files.len())
            .saturating_add(lossy_cmis.len()),
    );
    texts.push(&req.source);
    for vsrc in req.virtual_files.values() {
        texts.push(vsrc);
    }
    for cmi_txt in &lossy_cmis {
        texts.push(cmi_txt);
    }
    let staged = stage_referenced_stdlib_ocmis(mem_fs, Path::new(VIRTUAL_STDLIB_DIR), &texts)?;
    if staged > 0 {
        include_dirs.push(PathBuf::from(VIRTUAL_STDLIB_DIR));
    }
    Ok(())
}

/// Stages embedded `stdlib` `.ocmi`s, `precompiled_cmis`, `virtual_files`, and primary source into `mem_fs`.
///
/// # Arguments
/// * `req` - Incoming [`FrontendWasmRequest`].
/// * `primary_kind` - Primary unit [`FrontendSourceKind`].
/// * `primary_vpath` - Virtual `/workspace/...` path of the primary unit.
/// * `mem_fs` - Target [`FsPort`].
///
/// # Returns
/// Tuple `(SemaConfig, cmi_peers, impl_conformance_peers)`.
///
/// # Errors
/// Returns [`OlangError`] on invalid virtual filenames or [`FsPort`] write failures.
fn stage_semantic_workspace(
    req: &FrontendWasmRequest,
    primary_kind: FrontendSourceKind,
    primary_vpath: &Path,
    mem_fs: &dyn FsPort,
) -> OlangResult<(SemaConfig, Vec<VirtualPeerUnit>, Vec<VirtualPeerUnit>)> {
    let mut include_dirs = Vec::new();
    stage_embedded_stdlib_for_request(req, mem_fs, &mut include_dirs)?;

    if !req.precompiled_cmis.is_empty() {
        let cmi_root = Path::new(PRECOMPILED_CMI_DIR);
        for (raw_name, bytes) in &req.precompiled_cmis {
            let clean_name = normalize_virtual_rel_path(raw_name);
            mem_fs.write_bytes(&cmi_root.join(clean_name), bytes)?;
        }
        include_dirs.push(cmi_root.to_path_buf());
    }

    mem_fs.write_bytes(primary_vpath, req.source.as_bytes())?;
    let ws_root = Path::new(VIRTUAL_WORKSPACE_ROOT);
    let mut workspace_dirs = BTreeSet::new();
    workspace_dirs.insert(ws_root.to_path_buf());
    workspace_dirs.insert(primary_vpath.parent().unwrap_or(ws_root).to_path_buf());

    let mut parsed_virtual = Vec::with_capacity(req.virtual_files.len());
    let mut mli_vpaths = BTreeSet::new();
    for (raw_vname, vsrc) in &req.virtual_files {
        let (vkind, clean_rel, vpath) = classify_virtual_source_path(raw_vname)?;
        if vpath != primary_vpath {
            mem_fs.write_bytes(&vpath, vsrc.as_bytes())?;
            workspace_dirs.insert(vpath.parent().unwrap_or(ws_root).to_path_buf());
            if vkind == FrontendSourceKind::Interface {
                mli_vpaths.insert(vpath.clone());
            }
            parsed_virtual.push(VirtualPeerUnit {
                kind: vkind,
                display_name: clean_rel,
                vpath,
                source: vsrc.clone(),
            });
        }
    }

    let primary_sibling_mli = if primary_kind == FrontendSourceKind::Implementation {
        Some(primary_vpath.with_extension("mli"))
    } else {
        None
    };

    let mut cmi_peers = Vec::new();
    let mut impl_peers = Vec::new();
    for peer in parsed_virtual {
        if primary_sibling_mli.as_deref() == Some(peer.vpath.as_path()) {
            continue;
        }
        match peer.kind {
            FrontendSourceKind::Interface => cmi_peers.push(peer),
            FrontendSourceKind::Implementation => {
                if mli_vpaths.contains(&peer.vpath.with_extension("mli")) {
                    impl_peers.push(peer);
                } else {
                    cmi_peers.push(peer);
                }
            }
        }
    }

    include_dirs.extend(workspace_dirs);
    let cfg = SemaConfig {
        include_dirs,
        emit_ocmi_output: None,
        ..SemaConfig::default()
    };
    Ok((cfg, cmi_peers, impl_peers))
}

/// Compiles all virtual workspace peer units in dependency order and checks `.ml`/`.mli` pairs.
///
/// # Arguments
/// * `cmi_peers` - Peer units whose `.ocmi` interfaces must be staged before checking the primary unit.
/// * `impl_peers` - Peer `.ml` units accompanied by a sibling `.mli` in `virtual_files`.
/// * `cfg` - Active [`SemaConfig`].
/// * `mem_fs` - Virtual [`FsPort`].
/// * `diagnostics` - Accumulator for non-fatal warnings emitted by peer units.
/// * `workspace_cmis` - Accumulator for compiled peer [`CompiledCmiArtifact`] payloads.
///
/// # Returns
/// `Ok(None)` when all peer units succeed, or `Ok(Some(error_diagnostic))` on a peer semantic error.
///
/// # Errors
/// Returns [`OlangError`] on virtual filesystem write failure.
fn compile_workspace_peers(
    mut cmi_peers: Vec<VirtualPeerUnit>,
    impl_peers: &[VirtualPeerUnit],
    cfg: &SemaConfig,
    mem_fs: &dyn FsPort,
    diagnostics: &mut Vec<WasmDiagnostic>,
    workspace_cmis: &mut BTreeMap<String, CompiledCmiArtifact>,
) -> OlangResult<Option<WasmDiagnostic>> {
    while !cmi_peers.is_empty() {
        let mut deferred = Vec::new();
        let mut progressed = false;
        let mut first_err: Option<(String, OlangError)> = None;
        for peer in cmi_peers {
            match typecheck_virtual_unit(peer.kind, &peer.vpath, &peer.source, cfg, mem_fs) {
                Ok(typed) => {
                    diagnostics.extend(
                        typed
                            .warnings
                            .iter()
                            .map(WasmDiagnostic::from_sema_diagnostic),
                    );
                    let sig = format_sig_body_canonical(&typed.arena, &typed.sig_body);
                    let artifact = CompiledCmiArtifact::from_signature(typed.unit_name, sig);
                    let cmi_path = peer.vpath.with_file_name(&artifact.ocmi_filename);
                    mem_fs.write_bytes(&cmi_path, &artifact.ocmi_bytes)?;
                    workspace_cmis.insert(artifact.ocmi_filename.clone(), artifact);
                    progressed = true;
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some((peer.display_name.clone(), err));
                    }
                    deferred.push(peer);
                }
            }
        }
        if let Some((err_file, err)) = first_err
            && !progressed
        {
            return Ok(Some(WasmDiagnostic::from_olang_error(&err, &err_file)));
        }
        cmi_peers = deferred;
    }

    for impl_peer in impl_peers {
        match check_implementation(&impl_peer.vpath, &impl_peer.source, cfg, Some(mem_fs)) {
            Ok(typed) => {
                diagnostics.extend(
                    typed
                        .warnings
                        .iter()
                        .map(WasmDiagnostic::from_sema_diagnostic),
                );
            }
            Err(err) => {
                return Ok(Some(WasmDiagnostic::from_olang_error(
                    &err,
                    &impl_peer.display_name,
                )));
            }
        }
    }
    Ok(None)
}

/// Assembles the successful [`FrontendWasmResponse`] for an elaborated [`TypedModule`].
///
/// # Arguments
/// * `phase` - Echoed [`WasmFrontendPhase`].
/// * `sem_phase` - Categorized [`SemanticPhase`].
/// * `typed` - Elaborated [`TypedModule`].
/// * `workspace_cmis` - Compiled virtual peer `.ocmi` artifacts.
/// * `diagnostics` - Accumulated non-fatal [`WasmDiagnostic`] warnings.
///
/// # Returns
/// Successful [`FrontendWasmResponse`].
fn build_semantic_ok_response(
    phase: WasmFrontendPhase,
    sem_phase: SemanticPhase,
    typed: TypedModule,
    workspace_cmis: BTreeMap<String, CompiledCmiArtifact>,
    mut diagnostics: Vec<WasmDiagnostic>,
) -> FrontendWasmResponse {
    diagnostics.extend(
        typed
            .warnings
            .iter()
            .map(WasmDiagnostic::from_sema_diagnostic),
    );
    let canonical_sig = format_sig_body_canonical(&typed.arena, &typed.sig_body);
    let (output, cmi_artifact) = match sem_phase {
        SemanticPhase::TypeAndEffectCheck => (canonical_sig.clone(), None),
        SemanticPhase::DumpSymbols => (typed.symbols.format_dump(&typed.arena), None),
        SemanticPhase::EmitCmi => {
            let art =
                CompiledCmiArtifact::from_signature(typed.unit_name.clone(), canonical_sig.clone());
            (canonical_sig.clone(), Some(art))
        }
    };
    FrontendWasmResponse {
        status: WasmResponseStatus::Ok,
        phase,
        unit_name: typed.unit_name,
        output,
        inferred_signature: Some(canonical_sig),
        cmi_artifact,
        workspace_cmis,
        diagnostics,
        completions: Vec::new(),
        hover: None,
    }
}

/// Stages the virtual workspace and compiles peer units into `.ocmi` interfaces.
///
/// # Arguments
/// * `req` - Incoming [`FrontendWasmRequest`].
/// * `primary_kind` - Primary `.ml` or `.mli` classification.
/// * `clean_rel` - Normalized relative filename.
/// * `primary_vpath` - Virtual `/workspace/...` path.
/// * `mem_fs` - Virtual [`FsPort`].
///
/// # Returns
/// [`WorkspacePrepOutcome::Ready`] on success or [`WorkspacePrepOutcome::Failed`] containing error diagnostics.
fn prepare_workspace_and_peers(
    req: &FrontendWasmRequest,
    primary_kind: FrontendSourceKind,
    clean_rel: &str,
    primary_vpath: &Path,
    mem_fs: &dyn FsPort,
) -> WorkspacePrepOutcome {
    let (cfg, cmi_peers, impl_peers) =
        match stage_semantic_workspace(req, primary_kind, primary_vpath, mem_fs) {
            Ok(staged) => staged,
            Err(err) => {
                return WorkspacePrepOutcome::Failed(Box::new(
                    FrontendWasmResponse::from_error_diagnostic(
                        req.phase,
                        WasmDiagnostic::from_olang_error(&err, clean_rel),
                    ),
                ));
            }
        };

    let mut diagnostics = Vec::new();
    let mut workspace_cmis = BTreeMap::new();
    let peer_outcome = compile_workspace_peers(
        cmi_peers,
        &impl_peers,
        &cfg,
        mem_fs,
        &mut diagnostics,
        &mut workspace_cmis,
    );
    let peer_err_opt = match peer_outcome {
        Ok(maybe_diag) => maybe_diag,
        Err(io_err) => Some(WasmDiagnostic::from_olang_error(&io_err, clean_rel)),
    };
    if let Some(err_diag) = peer_err_opt {
        diagnostics.push(err_diag);
        return WorkspacePrepOutcome::Failed(Box::new(FrontendWasmResponse {
            status: WasmResponseStatus::Error,
            phase: req.phase,
            unit_name: String::new(),
            output: String::new(),
            inferred_signature: None,
            cmi_artifact: None,
            workspace_cmis,
            diagnostics,
            completions: Vec::new(),
            hover: None,
        }));
    }
    WorkspacePrepOutcome::Ready {
        cfg,
        workspace_cmis,
        diagnostics,
    }
}

/// Executes a semantic phase (`TypeAndEffectCheck`, `DumpSymbols`, or `EmitCmi`) against `mem_fs`.
///
/// # Arguments
/// * `req` - Incoming [`FrontendWasmRequest`].
/// * `sem_phase` - Categorized [`SemanticPhase`].
/// * `primary_kind` - Primary `.ml` or `.mli` classification.
/// * `clean_rel` - Normalized relative filename.
/// * `primary_vpath` - Virtual `/workspace/...` path.
/// * `mem_fs` - Virtual [`FsPort`].
///
/// # Returns
/// Populated [`FrontendWasmResponse`].
fn run_semantic_phase(
    req: &FrontendWasmRequest,
    sem_phase: SemanticPhase,
    primary_kind: FrontendSourceKind,
    clean_rel: &str,
    primary_vpath: &Path,
    mem_fs: &dyn FsPort,
) -> FrontendWasmResponse {
    let (cfg, workspace_cmis, mut diagnostics) =
        match prepare_workspace_and_peers(req, primary_kind, clean_rel, primary_vpath, mem_fs) {
            WorkspacePrepOutcome::Ready {
                cfg,
                workspace_cmis,
                diagnostics,
            } => (cfg, workspace_cmis, diagnostics),
            WorkspacePrepOutcome::Failed(err_resp) => return *err_resp,
        };

    match typecheck_virtual_unit(primary_kind, primary_vpath, &req.source, &cfg, mem_fs) {
        Ok(typed) => {
            build_semantic_ok_response(req.phase, sem_phase, typed, workspace_cmis, diagnostics)
        }
        Err(err) => {
            diagnostics.push(WasmDiagnostic::from_olang_error(&err, clean_rel));
            FrontendWasmResponse {
                status: WasmResponseStatus::Error,
                phase: req.phase,
                unit_name: module_name_from_path(primary_vpath),
                output: String::new(),
                inferred_signature: None,
                cmi_artifact: None,
                workspace_cmis,
                diagnostics,
                completions: Vec::new(),
                hover: None,
            }
        }
    }
}

/// Executes an error-recovering IDE phase (`CompleteAt` or `HoverAt`) against the 80-unit embedded `stdlib`.
///
/// # Arguments
/// * `req` - Incoming [`FrontendWasmRequest`].
/// * `ide_phase` - Selected [`IdePhase`].
/// * `primary_kind` - `.ml` or `.mli` classification.
/// * `clean_rel` - Normalized relative filename.
/// * `primary_vpath` - Virtual `/workspace/...` path.
/// * `mem_fs` - Virtual [`FsPort`].
///
/// # Returns
/// [`FrontendWasmResponse`] with `status == WasmResponseStatus::Ok`, `completions`/`hover`, and any broken-buffer `diagnostics`.
fn run_ide_phase(
    req: &FrontendWasmRequest,
    ide_phase: IdePhase,
    primary_kind: FrontendSourceKind,
    clean_rel: &str,
    primary_vpath: &Path,
    mem_fs: &dyn FsPort,
) -> FrontendWasmResponse {
    let (cfg, workspace_cmis, mut diagnostics) =
        match prepare_workspace_and_peers(req, primary_kind, clean_rel, primary_vpath, mem_fs) {
            WorkspacePrepOutcome::Ready {
                cfg,
                workspace_cmis,
                diagnostics,
            } => (cfg, workspace_cmis, diagnostics),
            WorkspacePrepOutcome::Failed(err_resp) => return *err_resp,
        };

    let typed_opt = elaborate_recovering_unit(
        primary_kind,
        clean_rel,
        primary_vpath,
        &req.source,
        &cfg,
        mem_fs,
        &mut diagnostics,
    );
    let pos = Utf16Pos {
        line: req.cursor_line.unwrap_or(0),
        character: req.cursor_character.unwrap_or(0),
    };
    let unit_name = typed_opt.as_ref().map_or_else(
        || module_name_from_path(primary_vpath),
        |t| t.unit_name.clone(),
    );
    let inferred_signature = typed_opt
        .as_ref()
        .map(|t| format_sig_body_canonical(&t.arena, &t.sig_body));

    let (output, completions, hover) = match ide_phase {
        IdePhase::CompleteAt => {
            let items = compute_wasm_completions(&req.source, pos, typed_opt.as_ref());
            let mut text = String::new();
            for it in &items {
                let _ = writeln!(text, "{} : {}", it.label, it.detail);
            }
            (text, items, None)
        }
        IdePhase::HoverAt => {
            let info = typed_opt
                .as_ref()
                .and_then(|t| compute_wasm_hover(&req.source, pos, t));
            let text = info
                .as_ref()
                .map_or_else(String::new, |h| h.markdown.clone());
            (text, Vec::new(), info)
        }
    };

    FrontendWasmResponse {
        status: WasmResponseStatus::Ok,
        phase: req.phase,
        unit_name,
        output,
        inferred_signature,
        cmi_artifact: None,
        workspace_cmis,
        diagnostics,
        completions,
        hover,
    }
}

/// Executes a [`FrontendWasmRequest`] using an injectable [`FsPort`] virtual workspace.
///
/// # Arguments
/// * `req` - Validated [`FrontendWasmRequest`].
/// * `mem_fs` - Virtual [`FsPort`] (typically [`InMemoryFs`]).
///
/// # Returns
/// Structured [`FrontendWasmResponse`].
#[must_use]
pub fn execute_frontend_request_with_fs(
    req: &FrontendWasmRequest,
    mem_fs: &dyn FsPort,
) -> FrontendWasmResponse {
    let (primary_kind, clean_rel, primary_vpath) = match classify_virtual_source_path(&req.filename)
    {
        Ok(classified) => classified,
        Err(err) => {
            return FrontendWasmResponse::from_error_diagnostic(
                req.phase,
                WasmDiagnostic::from_olang_error(&err, &req.filename),
            );
        }
    };

    match classify_phase_group(req.phase) {
        PhaseGroup::Syntactic(syn_phase) => {
            match run_syntactic_phase(syn_phase, primary_kind, Path::new(&clean_rel), &req.source) {
                Ok(output) => FrontendWasmResponse {
                    status: WasmResponseStatus::Ok,
                    phase: req.phase,
                    unit_name: module_name_from_path(&primary_vpath),
                    output,
                    inferred_signature: None,
                    cmi_artifact: None,
                    workspace_cmis: BTreeMap::new(),
                    diagnostics: Vec::new(),
                    completions: Vec::new(),
                    hover: None,
                },
                Err(err) => FrontendWasmResponse::from_error_diagnostic(
                    req.phase,
                    WasmDiagnostic::from_olang_error(&err, &clean_rel),
                ),
            }
        }
        PhaseGroup::Semantic(sem_phase) => run_semantic_phase(
            req,
            sem_phase,
            primary_kind,
            &clean_rel,
            &primary_vpath,
            mem_fs,
        ),
        PhaseGroup::Ide(ide_phase) => run_ide_phase(
            req,
            ide_phase,
            primary_kind,
            &clean_rel,
            &primary_vpath,
            mem_fs,
        ),
    }
}

/// Executes a [`FrontendWasmRequest`] in an isolated [`InMemoryFs`] with zero host filesystem I/O.
///
/// # Arguments
/// * `req` - Structured [`FrontendWasmRequest`].
///
/// # Returns
/// Structured [`FrontendWasmResponse`].
#[must_use]
pub fn execute_frontend_request(req: &FrontendWasmRequest) -> FrontendWasmResponse {
    let mem_fs = InMemoryFs::new();
    execute_frontend_request_with_fs(req, &mem_fs)
}

/// Decodes a UTF-8 JSON request byte slice, runs the compiler frontend, and serializes a JSON response.
///
/// Never panics or traps: invalid UTF-8 or malformed JSON yields a valid serialized
/// [`FrontendWasmResponse`] with [`WasmResponseStatus::Error`].
///
/// # Arguments
/// * `raw_json` - Raw UTF-8 JSON byte slice representing a [`FrontendWasmRequest`].
///
/// # Returns
/// UTF-8 JSON string encoding [`FrontendWasmResponse`].
#[must_use]
pub fn execute_frontend_json_bytes(raw_json: &[u8]) -> String {
    let response = match std::str::from_utf8(raw_json) {
        Ok(json_str) => match serde_json::from_str::<FrontendWasmRequest>(json_str) {
            Ok(req) => execute_frontend_request(&req),
            Err(json_err) => FrontendWasmResponse::from_error_diagnostic(
                WasmFrontendPhase::TypeAndEffectCheck,
                WasmDiagnostic {
                    file: String::from("<request.json>"),
                    line: json_err.line(),
                    column: json_err.column(),
                    severity: WasmDiagnosticSeverity::Error,
                    message: format!("invalid FrontendWasmRequest JSON: {json_err}"),
                },
            ),
        },
        Err(utf8_err) => FrontendWasmResponse::from_error_diagnostic(
            WasmFrontendPhase::TypeAndEffectCheck,
            WasmDiagnostic {
                file: String::from("<request.json>"),
                line: 0,
                column: 0,
                severity: WasmDiagnosticSeverity::Error,
                message: format!("invalid UTF-8 in FrontendWasmRequest buffer: {utf8_err}"),
            },
        ),
    };
    serde_json::to_string(&response).unwrap_or_default()
}
