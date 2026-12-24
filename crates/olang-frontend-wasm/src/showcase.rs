// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Multi-tier showcase, VM runner, and [`olang_bc::TimeTravelDebugger`] WASM bridge.
//!
//! Powers `passglass_compile_json`, `passglass_run_json`, and `passglass_debug_json` inside
//! `olang-frontend-wasm`, combining OCaml `5.0`–`5.5` standard enforcement, pure-Rust
//! `hloml` -> `oml` -> LLVM IR (`.ll`) -> `.wat`/`.wasm` + `x86_64` + `AArch64` emission, and
//! sub-millisecond copy-on-write time-travel debugging (`step_back` restoring both heap values
//! and captured `stdout`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use olang_bc::{
    Breakpoint, DebugLocation, DebugStopReason, TimeTravelDebugger, Vm, VmStepFuel,
    compile_typed_module,
};
use olang_error::OlangResult;
use olang_lower_hloml::lower_typed_module_to_spec;
use olang_lower_oml::{ShowcaseTargetArtifacts, lower_hloml_spec_to_showcase_artifacts};
use olang_mlir::LineRange;
use olang_ports::fs::InMemoryFs;
use olang_sema::{
    SemaConfig, TypedModule, check_implementation, cmi::format_sig_body_canonical,
    resolve::Namespace,
};
use olang_types::OcamlStandard;
use serde::{Deserialize, Serialize};

use crate::embedded_stdlib::{VIRTUAL_STDLIB_DIR, stage_referenced_stdlib_ocmis};
use crate::protocol::{
    WasmDiagnostic, WasmDiagnosticSeverity, WasmResponseStatus, encode_hex_lowercase,
};

/// Maximum concurrent [`TimeTravelDebugger`] sessions retained in WASM linear memory before oldest eviction.
pub const MAX_DEBUG_SESSIONS: usize = 16;

/// Default instruction step fuel (`2_000_000` steps) enforced by `passglass_run_json`.
pub const DEFAULT_PASSGLASS_RUN_FUEL: u64 = 2_000_000;

/// Default source filename used when `filename` is omitted from Passglass JSON requests.
///
/// # Returns
/// Default `"main.ml"` filename string.
fn default_passglass_filename() -> String {
    String::from("main.ml")
}

/// Target assembly dialect selected for `selected_asm` and `asmRange` correlation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShowcaseAsmTarget {
    /// WebAssembly Text Format (`.wat`) + standalone `.wasm` binary (`return_call` + `simd128`).
    #[default]
    #[serde(alias = "wasm", alias = "wasm32")]
    Wat,
    /// `SysV` 64-bit `x86_64` assembly (`.s`).
    #[serde(alias = "x86-64")]
    X86_64,
    /// AAPCS64 `AArch64` assembly (`.s`).
    #[serde(alias = "arm64")]
    Aarch64,
}

/// Initial execution behavior when handling a `start` command in `passglass_debug_json`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DebugStartMode {
    /// Pause immediately at entry step `0` (`DebugStopReason::Initial`).
    #[default]
    PauseAtEntry,
    /// Run forward immediately to the first registered breakpoint or program termination.
    RunToFirstBreakpoint,
}

/// Inclusive 1-based `[startLine, endLine]` span serialized for Passglass editor highlighting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PassglassLineRange {
    /// 1-based inclusive start line number.
    pub start_line: u32,
    /// 1-based inclusive end line number.
    pub end_line: u32,
}

impl From<LineRange> for PassglassLineRange {
    fn from(range: LineRange) -> Self {
        Self {
            start_line: range.start_line,
            end_line: range.end_line,
        }
    }
}

/// Correlated `(sourceLine, mlirRange, llvmRange, asmRange)` record linking 1-based OCaml source
/// lines to lowered MLIR, LLVM IR, and target assembly spans.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CorrelatedLineSpan {
    /// 1-based OCaml `.ml` source line number.
    pub source_line: u32,
    /// Optional 1-based line span inside the lowered `oml` (or `hloml`) MLIR output.
    pub mlir_range: Option<PassglassLineRange>,
    /// Optional 1-based line span inside the high-level `hloml` MLIR output.
    pub hloml_range: Option<PassglassLineRange>,
    /// Optional 1-based line span inside the opaque-pointer LLVM IR (`.ll`) output.
    pub llvm_range: Option<PassglassLineRange>,
    /// Optional 1-based line span inside the active target assembly (`.wat` or `.s`) output.
    pub asm_range: Option<PassglassLineRange>,
}

/// Inferred Hindley-Milner type summary for a user-defined binding in `TypedModule`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InferredBindingType {
    /// Source-level OCaml value identifier.
    pub name: String,
    /// Canonical Hindley-Milner type scheme string (e.g. `"'a -> 'a"`, `"int -> int"`).
    pub ocaml_type: String,
    /// 1-based declaration line number (`0` for synthesized module exports).
    pub line: usize,
}

/// JSON request consumed by `passglass_compile_json`.
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PassglassCompileRequest {
    /// UTF-8 OCaml 5.0–5.5 implementation source text.
    pub source: String,
    /// Logical `.ml` filename (defaults to `"main.ml"`).
    #[serde(default = "default_passglass_filename")]
    pub filename: String,
    /// Target OCaml language standard token (`"ocaml5.0"`..`"ocaml5.5"`, defaults to `"ocaml5.5"`).
    #[serde(default)]
    pub standard: Option<String>,
    /// Active target assembly selector (`"wat"`, `"x86_64"`, or `"aarch64"`).
    #[serde(default)]
    pub target: ShowcaseAsmTarget,
}

/// JSON response returned by `passglass_compile_json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PassglassCompileResponse {
    /// `"ok"` on successful lowering, `"error"` on lexical/syntax/standard/type failure.
    pub status: WasmResponseStatus,
    /// Canonical `"ocaml5.x"` standard token applied during compilation.
    pub standard: String,
    /// Selected assembly target (`"wat"`, `"x86_64"`, or `"aarch64"`).
    pub target: ShowcaseAsmTarget,
    /// Canonical inferred `.mli` module signature.
    pub canonical_signature: String,
    /// Optimized `hloml` MLIR dialect text with `loc(...)` suffixes.
    pub hloml_mlir: String,
    /// Optimized `oml` MLIR runtime/GC dialect text with `loc(...)` suffixes.
    pub oml_mlir: String,
    /// Opaque-pointer LLVM 23 IR (`.ll`) text with `@olang_frametable_<unit>`.
    pub llvm_ir: String,
    /// WebAssembly Text Format (`.wat`) with `return_call`, `simd128` `f64x2`, and `host_write_stdout`.
    pub wat: String,
    /// `SysV` 64-bit `x86_64` assembly (`.s`).
    pub x86_64_asm: String,
    /// AAPCS64 `AArch64` assembly (`.s`).
    pub aarch64_asm: String,
    /// Assembly text matching `self.target`.
    pub selected_asm: String,
    /// Lowercase hex encoding of the standalone executable `.wasm` binary.
    pub wasm_hex: String,
    /// Ordered `(sourceLine, mlirRange, llvmRange, asmRange)` span correlations across all active source lines.
    pub line_correlations: Vec<CorrelatedLineSpan>,
    /// Inferred Hindley-Milner types of user bindings.
    pub inferred_types: Vec<InferredBindingType>,
    /// Structured compiler warnings and errors.
    pub diagnostics: Vec<WasmDiagnostic>,
}

/// JSON request consumed by `passglass_run_json`.
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PassglassRunRequest {
    /// UTF-8 OCaml 5.0–5.5 implementation source text.
    pub source: String,
    /// Logical `.ml` filename (defaults to `"main.ml"`).
    #[serde(default = "default_passglass_filename")]
    pub filename: String,
    /// Target OCaml language standard token (`"ocaml5.0"`..`"ocaml5.5"`, defaults to `"ocaml5.5"`).
    #[serde(default)]
    pub standard: Option<String>,
    /// Optional VM step fuel cap (defaults to [`DEFAULT_PASSGLASS_RUN_FUEL`]).
    #[serde(default)]
    pub fuel: Option<u64>,
}

/// Evaluated top-level binding pairing its inferred Hindley-Milner type with its structural `VmValue` string.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvaluatedBinding {
    /// Top-level binding identifier.
    pub name: String,
    /// Canonical Hindley-Milner type string from `TypedModule`.
    pub ocaml_type: String,
    /// Structural OCaml runtime value rendered by `olang_bc::Vm`.
    pub value: String,
}

/// JSON response returned by `passglass_run_json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PassglassRunResponse {
    /// `"ok"` when compilation and VM execution succeed, `"error"` otherwise.
    pub status: WasmResponseStatus,
    /// Canonical `"ocaml5.x"` standard token applied.
    pub standard: String,
    /// Captured `stdout` text emitted during program execution.
    pub stdout: String,
    /// Captured `stderr` text emitted during program execution.
    pub stderr: String,
    /// Formatted terminal return value (`"()"` for unit modules).
    pub result_value: String,
    /// Total VM bytecode instructions executed.
    pub steps_executed: u64,
    /// Evaluated top-level module bindings paired with Hindley-Milner types.
    pub bindings: Vec<EvaluatedBinding>,
    /// Compiler or runtime diagnostics.
    pub diagnostics: Vec<WasmDiagnostic>,
}

/// Command verb dispatched through `passglass_debug_json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PassglassDebugCommand {
    /// Compile source to `BytecodeUnit`, register breakpoints, and initialize a `NonZeroU32` session.
    Start,
    /// Run forward until the next `BreakpointHit`, `Finished`, or `UncaughtException`.
    Continue,
    /// Execute one single instruction forward (`TimeTravelDebugger::step`).
    StepInto,
    /// Step over function calls on the current line (`TimeTravelDebugger::step_over`).
    StepOver,
    /// Run until the active stack frame returns (`TimeTravelDebugger::step_out`).
    StepOut,
    /// Rewind one step backward via deterministic `CowHeap` checkpoint replay (`TimeTravelDebugger::backstep`).
    StepBack,
    /// Replace the active `Breakpoint::Line` set in place without restarting execution.
    SyncBreakpoints,
}

/// Non-`Start` command action operating on an existing `NonZeroU32` debugger session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SessionStepAction {
    /// Run forward to next breakpoint or termination.
    Continue,
    /// Step one bytecode instruction forward.
    StepInto,
    /// Step over nested calls on the active line.
    StepOver,
    /// Step out of the active call frame.
    StepOut,
    /// Step backward one instruction via COW checkpoint replay.
    StepBack,
    /// Update line breakpoints in place.
    SyncBreakpoints,
}

/// JSON request consumed by `passglass_debug_json`.
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PassglassDebugRequest {
    /// Debug protocol command (`start`, `continue`, `step_into`, `step_over`, `step_out`, `step_back`, `sync_breakpoints`).
    pub command: PassglassDebugCommand,
    /// Session handle returned by `start` (required for all commands other than `start`).
    #[serde(default, alias = "session_id")]
    pub session_id: Option<u32>,
    /// OCaml source text (required for `start`).
    #[serde(default)]
    pub source: Option<String>,
    /// Logical `.ml` filename for `start` (defaults to `"main.ml"`).
    #[serde(default = "default_passglass_filename")]
    pub filename: String,
    /// Optional OCaml standard token (`"ocaml5.0"`..`"ocaml5.5"`) for `start`.
    #[serde(default)]
    pub standard: Option<String>,
    /// Assembly dialect used to populate `asmRange` correlations (`wat`, `x86_64`, `aarch64`).
    #[serde(default)]
    pub target: ShowcaseAsmTarget,
    /// 1-based line numbers registered on `start` or updated on `sync_breakpoints`.
    #[serde(default)]
    pub breakpoints: Vec<u32>,
    /// Whether `start` pauses at entry step `0` or runs immediately to the first breakpoint.
    #[serde(default, alias = "start_mode")]
    pub start_mode: DebugStartMode,
}

/// Lexical provenance of a variable inside a debug snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DebugVarScope {
    /// Active stack-frame local variable or parameter.
    Local,
    /// Initialized top-level compilation-unit binding.
    ModuleGlobal,
}

/// Variable entry in a debug snapshot pairing Hindley-Milner type inference with live `VmValue` state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DebugTypedVariable {
    /// Variable identifier.
    pub name: String,
    /// Inferred Hindley-Milner type string from `TypedModule`.
    pub ocaml_type: String,
    /// Live structural `VmValue` rendering at the current time-travel step.
    pub value: String,
    /// `local` vs `module_global` classification.
    pub scope: DebugVarScope,
}

/// Symbolized call-stack frame serialized from [`DebugLocation`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PassglassStackFrame {
    /// Capitalized compilation unit name (`"Main"`).
    pub unit_name: String,
    /// Active function name (`"__init"`, `"fact"`).
    pub func_name: String,
    /// Logical source filename (`"main.ml"`).
    pub file: String,
    /// 1-based logical source line number.
    pub line: u32,
    /// Zero-based bytecode program counter within `func_name`.
    pub pc: usize,
    /// Monotonic VM instruction step count.
    pub step_count: u64,
}

impl From<DebugLocation> for PassglassStackFrame {
    fn from(loc: DebugLocation) -> Self {
        Self {
            unit_name: loc.unit_name,
            func_name: loc.func_name,
            file: loc.file,
            line: loc.line,
            pc: loc.pc,
            step_count: loc.step_count,
        }
    }
}

/// JSON response returned by `passglass_debug_json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PassglassDebugResponse {
    /// `"ok"` when the command succeeded, `"error"` on invalid request/session or compile error.
    pub status: WasmResponseStatus,
    /// Active `NonZeroU32` session identifier (`0` only on pre-session error responses).
    pub session_id: u32,
    /// Canonical stop reason tag (`"initial"`, `"step"`, `"breakpoint_hit"`, `"finished"`, `"uncaught_exception"`, `"beginning_of_history"`).
    pub stop_reason: String,
    /// Optional stop detail (final return value or uncaught exception payload).
    pub stop_detail: Option<String>,
    /// Current monotonic VM instruction step index (`0` at entry).
    pub step_count: u64,
    /// Current paused 1-based source line (`None` once halted with empty call stack).
    pub current_line: Option<u32>,
    /// Live local and module-global variables paired with inferred Hindley-Milner types.
    pub variables: Vec<DebugTypedVariable>,
    /// Call stack frames from innermost active frame (`#0`) to root frame.
    pub call_stack: Vec<PassglassStackFrame>,
    /// Full captured `stdout` up to `step_count` (deterministically rewound on `step_back`!).
    pub stdout: String,
    /// Incremental `stdout` suffix appended since the previous snapshot (`""` on rewind or no new output).
    pub stdout_delta: String,
    /// Sorted active 1-based line breakpoints registered on this session.
    pub active_breakpoints: Vec<u32>,
    /// Correlated `(sourceLine, mlirRange, llvmRange, asmRange)` at `current_line`.
    pub correlation: Option<CorrelatedLineSpan>,
    /// Structured compiler or debugger diagnostics.
    pub diagnostics: Vec<WasmDiagnostic>,
}

/// Active stateful [`TimeTravelDebugger`] entry stored inside [`DebugSessionTable`].
#[derive(Debug)]
struct ShowcaseDebugSession {
    /// Underlying copy-on-write checkpoint + replay bytecode debugger.
    debugger: TimeTravelDebugger,
    /// Active assembly dialect for `asmRange` lookup.
    target: ShowcaseAsmTarget,
    /// Map `identifier -> canonical Hindley-Milner type` extracted from `TypedModule`.
    type_by_name: BTreeMap<String, String>,
    /// Ordered top-level exported value identifiers in declaration order.
    module_globals: Vec<String>,
    /// Sorted 1-based active line breakpoints registered via Passglass.
    active_lines: BTreeSet<u32>,
    /// `source_line -> hloml_line_range` table.
    hloml_ranges: BTreeMap<u32, LineRange>,
    /// `source_line -> oml_line_range` table.
    oml_ranges: BTreeMap<u32, LineRange>,
    /// `source_line -> llvm_line_range` table.
    llvm_ranges: BTreeMap<u32, LineRange>,
    /// `source_line -> wat_line_range` table.
    wat_ranges: BTreeMap<u32, LineRange>,
    /// `source_line -> x86_64_line_range` table.
    x86_64_ranges: BTreeMap<u32, LineRange>,
    /// `source_line -> aarch64_line_range` table.
    aarch64_ranges: BTreeMap<u32, LineRange>,
    /// Byte length of `stdout` at the previous snapshot for computing `stdout_delta`.
    prev_stdout_len: usize,
}

/// Bounded session table keyed by [`NonZeroU32`] handles with FIFO eviction at [`MAX_DEBUG_SESSIONS`].
#[derive(Debug)]
struct DebugSessionTable {
    /// Next raw session counter (`1..=u32::MAX`, wrapping back to `1` on overflow).
    next_raw_id: u32,
    /// Insertion queue of live handles for deterministic oldest-session eviction.
    order: VecDeque<NonZeroU32>,
    /// Live `NonZeroU32 -> ShowcaseDebugSession` map.
    sessions: BTreeMap<NonZeroU32, ShowcaseDebugSession>,
}

impl DebugSessionTable {
    /// Allocates a fresh [`NonZeroU32`] handle, inserts `session`, evicts the oldest session if
    /// capacity exceeds `max_cap`, and returns `(handle, &mut session)`.
    ///
    /// # Arguments
    /// * `session` - Initialized [`ShowcaseDebugSession`].
    /// * `max_cap` - Maximum retained concurrent sessions (`>= 1`).
    ///
    /// # Returns
    /// Pair `(assigned_handle, mutable_session_ref)`.
    fn insert_bounded(
        &mut self,
        session: ShowcaseDebugSession,
        max_cap: usize,
    ) -> (NonZeroU32, &mut ShowcaseDebugSession) {
        let cap = max_cap.max(1);
        while self.sessions.len() >= cap {
            let _ = self
                .order
                .pop_front()
                .and_then(|oldest| self.sessions.remove(&oldest));
        }
        let raw = self.next_raw_id;
        self.next_raw_id = raw.checked_add(1).unwrap_or(1);
        let handle = NonZeroU32::new(raw).unwrap_or(NonZeroU32::MIN);
        self.order.push_back(handle);
        let _ = self.sessions.remove(&handle);
        let slot = self.sessions.entry(handle).or_insert(session);
        (handle, slot)
    }

    /// Inserts `session` via [`Self::insert_bounded`] and immediately captures its [`PassglassDebugResponse`] snapshot.
    ///
    /// # Arguments
    /// * `session` - Initialized [`ShowcaseDebugSession`].
    /// * `max_cap` - Maximum retained concurrent sessions (`>= 1`).
    /// * `reason` - Startup [`DebugStopReason`].
    /// * `warnings` - Semantic warnings emitted during startup compilation.
    ///
    /// # Returns
    /// Initial [`PassglassDebugResponse`] snapshot.
    fn insert_and_snapshot(
        &mut self,
        session: ShowcaseDebugSession,
        max_cap: usize,
        reason: &DebugStopReason,
        warnings: Vec<WasmDiagnostic>,
    ) -> PassglassDebugResponse {
        let (handle, stored) = self.insert_bounded(session, max_cap);
        snapshot_session(handle, stored, reason, warnings)
    }
}

/// Global mutex-protected Passglass [`DebugSessionTable`].
static DEBUG_SESSIONS: Mutex<DebugSessionTable> = Mutex::new(DebugSessionTable {
    next_raw_id: 1,
    order: VecDeque::new(),
    sessions: BTreeMap::new(),
});

/// Acquires the [`DEBUG_SESSIONS`] lock without panicking on mutex poison.
///
/// # Returns
/// Guard over [`DebugSessionTable`].
fn lock_sessions() -> MutexGuard<'static, DebugSessionTable> {
    DEBUG_SESSIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Clears all active [`TimeTravelDebugger`] sessions (used for deterministic test isolation).
pub fn clear_passglass_debug_sessions() {
    let mut guard = lock_sessions();
    guard.sessions.clear();
    guard.order.clear();
    guard.next_raw_id = 1;
}

/// Parses an optional standard token into [`OcamlStandard`] (defaulting to [`OcamlStandard::V5_5`]).
///
/// # Arguments
/// * `raw` - Optional standard token (`Some("ocaml5.3")`, `None`, etc.).
///
/// # Returns
/// Validated [`OcamlStandard`].
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] if `raw` is non-empty and unrecognized.
fn resolve_request_standard(raw: Option<&str>) -> OlangResult<OcamlStandard> {
    raw.map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or(Ok(OcamlStandard::V5_5), OcamlStandard::parse_token)
}

/// Typechecks `source` against the 80-unit `Stdlib` under `standard`.
///
/// # Arguments
/// * `filename` - Logical `.ml` filename.
/// * `source` - UTF-8 OCaml implementation source.
/// * `standard` - Enforced [`OcamlStandard`].
///
/// # Returns
/// Elaborated [`TypedModule`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lexical, syntax, standard-era, or type errors.
fn typecheck_showcase_source(
    filename: &str,
    source: &str,
    standard: OcamlStandard,
) -> OlangResult<TypedModule> {
    let mem_fs = InMemoryFs::new();
    let _ = stage_referenced_stdlib_ocmis(&mem_fs, Path::new(VIRTUAL_STDLIB_DIR), &[source])?;
    let mut cfg = SemaConfig {
        include_dirs: vec![PathBuf::from(VIRTUAL_STDLIB_DIR)],
        standard,
        ..SemaConfig::default()
    };
    let _ = cfg.warning_filters.apply_warning_spec("-70");
    check_implementation(Path::new(filename), source, &cfg, Some(&mem_fs))
}

/// Extracts `(ordered_inferred_bindings, name_to_type_map, module_global_names)` from `typed`.
///
/// # Arguments
/// * `typed` - Elaborated [`TypedModule`].
///
/// # Returns
/// Triple `(inferred_list, type_by_name, module_globals)`.
fn extract_inferred_types(
    typed: &TypedModule,
) -> (
    Vec<InferredBindingType>,
    BTreeMap<String, String>,
    Vec<String>,
) {
    let mut list = Vec::new();
    let mut by_name = BTreeMap::new();
    for def in typed.symbols.defs() {
        if def.namespace == Namespace::Value {
            let _ = def
                .scheme
                .as_ref()
                .zip(def.loc.as_ref())
                .map(|(scheme, loc)| {
                    let formatted = typed.arena.format_scheme(scheme);
                    by_name.insert(def.name.clone(), formatted.clone());
                    list.push(InferredBindingType {
                        name: def.name.clone(),
                        ocaml_type: formatted,
                        line: loc.line.get(),
                    });
                });
        }
    }
    let mut globals: Vec<String> = typed.sig_body.values.keys().cloned().collect();
    for (name, entry) in &typed.sig_body.values {
        by_name.insert(name.clone(), typed.arena.format_scheme(&entry.scheme));
    }
    globals.dedup();
    (list, by_name, globals)
}

/// Selects the target assembly `(text, &source_line_ranges)` for `target` from `artifacts`.
///
/// # Arguments
/// * `artifacts` - Emitted [`ShowcaseTargetArtifacts`].
/// * `target` - Requested [`ShowcaseAsmTarget`].
///
/// # Returns
/// Pair `(selected_asm_text, selected_asm_ranges)`.
fn select_target_asm(
    artifacts: &ShowcaseTargetArtifacts,
    target: ShowcaseAsmTarget,
) -> (String, &BTreeMap<u32, LineRange>) {
    match target {
        ShowcaseAsmTarget::Wat => (
            artifacts.wat.text.clone(),
            &artifacts.wat.source_line_ranges,
        ),
        ShowcaseAsmTarget::X86_64 => (
            artifacts.x86_64_asm.text.clone(),
            &artifacts.x86_64_asm.source_line_ranges,
        ),
        ShowcaseAsmTarget::Aarch64 => (
            artifacts.aarch64_asm.text.clone(),
            &artifacts.aarch64_asm.source_line_ranges,
        ),
    }
}

/// Builds a [`CorrelatedLineSpan`] for `source_line` across `hloml`, `oml`, `llvm`, and `asm` maps.
///
/// # Arguments
/// * `source_line` - 1-based OCaml source line.
/// * `hloml_map` - `hloml` source-line map.
/// * `oml_map` - `oml` source-line map.
/// * `llvm_map` - LLVM IR `.ll` source-line map.
/// * `asm_map` - Selected target assembly source-line map.
///
/// # Returns
/// Populated [`CorrelatedLineSpan`].
fn build_correlated_span(
    source_line: u32,
    hloml_map: &BTreeMap<u32, LineRange>,
    oml_map: &BTreeMap<u32, LineRange>,
    llvm_map: &BTreeMap<u32, LineRange>,
    asm_map: &BTreeMap<u32, LineRange>,
) -> CorrelatedLineSpan {
    let hloml_range = hloml_map
        .get(&source_line)
        .copied()
        .map(PassglassLineRange::from);
    let mlir_range = oml_map
        .get(&source_line)
        .copied()
        .map(PassglassLineRange::from)
        .or(hloml_range);
    let llvm_range = llvm_map
        .get(&source_line)
        .copied()
        .map(PassglassLineRange::from);
    let asm_range = asm_map
        .get(&source_line)
        .copied()
        .map(PassglassLineRange::from);
    CorrelatedLineSpan {
        source_line,
        mlir_range,
        hloml_range,
        llvm_range,
        asm_range,
    }
}

/// Executes a typed [`PassglassCompileRequest`] and returns a [`PassglassCompileResponse`].
///
/// # Arguments
/// * `req` - Deserialized [`PassglassCompileRequest`].
///
/// # Returns
/// Complete [`PassglassCompileResponse`].
#[must_use]
pub fn execute_passglass_compile_request(
    req: &PassglassCompileRequest,
) -> PassglassCompileResponse {
    let standard = match resolve_request_standard(req.standard.as_deref()) {
        Ok(resolved) => resolved,
        Err(err) => {
            return compile_error_response(
                OcamlStandard::V5_5,
                req.target,
                vec![WasmDiagnostic::from_olang_error(&err, &req.filename)],
            );
        }
    };
    let pipeline_res =
        typecheck_showcase_source(&req.filename, &req.source, standard).and_then(|typed| {
            lower_typed_module_to_spec(&typed)
                .and_then(|spec| lower_hloml_spec_to_showcase_artifacts(&typed.unit_name, &spec))
                .map(|artifacts| (typed, artifacts))
        });

    match pipeline_res {
        Ok((typed, artifacts)) => {
            let diagnostics: Vec<WasmDiagnostic> = typed
                .warnings
                .iter()
                .map(WasmDiagnostic::from_sema_diagnostic)
                .collect();
            let canonical_signature = format_sig_body_canonical(&typed.arena, &typed.sig_body);
            let (inferred_types, _, _) = extract_inferred_types(&typed);
            let (selected_asm, asm_ranges) = select_target_asm(&artifacts, req.target);
            let mut all_lines = BTreeSet::new();
            all_lines.extend(artifacts.hloml_mlir.source_line_ranges.keys().copied());
            all_lines.extend(artifacts.oml_mlir.source_line_ranges.keys().copied());
            all_lines.extend(artifacts.llvm_ir.source_line_ranges.keys().copied());
            all_lines.extend(asm_ranges.keys().copied());

            let line_correlations: Vec<CorrelatedLineSpan> = all_lines
                .into_iter()
                .map(|sl| {
                    build_correlated_span(
                        sl,
                        &artifacts.hloml_mlir.source_line_ranges,
                        &artifacts.oml_mlir.source_line_ranges,
                        &artifacts.llvm_ir.source_line_ranges,
                        asm_ranges,
                    )
                })
                .collect();
            let wasm_hex = encode_hex_lowercase(&artifacts.wasm_bytes);

            PassglassCompileResponse {
                status: WasmResponseStatus::Ok,
                standard: standard.as_token().to_owned(),
                target: req.target,
                canonical_signature,
                hloml_mlir: artifacts.hloml_mlir.text,
                oml_mlir: artifacts.oml_mlir.text,
                llvm_ir: artifacts.llvm_ir.text,
                wat: artifacts.wat.text,
                x86_64_asm: artifacts.x86_64_asm.text,
                aarch64_asm: artifacts.aarch64_asm.text,
                selected_asm,
                wasm_hex,
                line_correlations,
                inferred_types,
                diagnostics,
            }
        }
        Err(err) => compile_error_response(
            standard,
            req.target,
            vec![WasmDiagnostic::from_olang_error(&err, &req.filename)],
        ),
    }
}

/// Constructs an error [`PassglassCompileResponse`].
///
/// # Arguments
/// * `standard` - Active [`OcamlStandard`].
/// * `target` - Requested [`ShowcaseAsmTarget`].
/// * `diagnostics` - Error diagnostics.
///
/// # Returns
/// Error [`PassglassCompileResponse`].
fn compile_error_response(
    standard: OcamlStandard,
    target: ShowcaseAsmTarget,
    diagnostics: Vec<WasmDiagnostic>,
) -> PassglassCompileResponse {
    PassglassCompileResponse {
        status: WasmResponseStatus::Error,
        standard: standard.as_token().to_owned(),
        target,
        canonical_signature: String::new(),
        hloml_mlir: String::new(),
        oml_mlir: String::new(),
        llvm_ir: String::new(),
        wat: String::new(),
        x86_64_asm: String::new(),
        aarch64_asm: String::new(),
        selected_asm: String::new(),
        wasm_hex: String::new(),
        line_correlations: Vec::new(),
        inferred_types: Vec::new(),
        diagnostics,
    }
}

/// Deserializes UTF-8 JSON `request_bytes`, runs [`execute_passglass_compile_request`], and returns serialized JSON.
///
/// # Arguments
/// * `request_bytes` - Raw UTF-8 JSON payload.
///
/// # Returns
/// Serialized UTF-8 JSON [`PassglassCompileResponse`].
#[must_use]
pub fn execute_passglass_compile_json_bytes(request_bytes: &[u8]) -> String {
    let resp = match serde_json::from_slice::<PassglassCompileRequest>(request_bytes) {
        Ok(req) => execute_passglass_compile_request(&req),
        Err(err) => compile_error_response(
            OcamlStandard::V5_5,
            ShowcaseAsmTarget::Wat,
            vec![json_error_diag(&err.to_string())],
        ),
    };
    serde_json::to_string(&resp).unwrap_or_default()
}

/// Executes a typed [`PassglassRunRequest`] on `olang_bc::Vm` and returns a [`PassglassRunResponse`].
///
/// # Arguments
/// * `req` - Deserialized [`PassglassRunRequest`].
///
/// # Returns
/// Complete [`PassglassRunResponse`].
#[must_use]
pub fn execute_passglass_run_request(req: &PassglassRunRequest) -> PassglassRunResponse {
    let standard = match resolve_request_standard(req.standard.as_deref()) {
        Ok(resolved) => resolved,
        Err(err) => {
            return run_error_response(
                OcamlStandard::V5_5,
                String::new(),
                String::new(),
                0,
                vec![WasmDiagnostic::from_olang_error(&err, &req.filename)],
            );
        }
    };
    let prep_res =
        typecheck_showcase_source(&req.filename, &req.source, standard).and_then(|typed| {
            compile_typed_module(&typed, Path::new(&req.filename))
                .and_then(|unit| Vm::new().map(|vm| (typed, unit, vm)))
        });

    let (typed, unit, mut vm) = match prep_res {
        Ok(tuple) => tuple,
        Err(err) => {
            return run_error_response(
                standard,
                String::new(),
                String::new(),
                0,
                vec![WasmDiagnostic::from_olang_error(&err, &req.filename)],
            );
        }
    };

    let mut diagnostics: Vec<WasmDiagnostic> = typed
        .warnings
        .iter()
        .map(WasmDiagnostic::from_sema_diagnostic)
        .collect();
    let (_, type_by_name, module_globals) = extract_inferred_types(&typed);

    let raw_fuel = req.fuel.unwrap_or(DEFAULT_PASSGLASS_RUN_FUEL).max(1);
    vm.set_step_fuel(VmStepFuel::Bounded(raw_fuel));

    match vm.eval_unit(unit) {
        Ok(val) => {
            let result_value = vm.format_value(&val);
            let stdout = vm.stdout().to_owned();
            let stderr = vm.stderr().to_owned();
            let steps_executed = vm.state().step_count;
            let bindings: Vec<EvaluatedBinding> =
                vm.state().unit_globals.last().map_or_default(|unit_map| {
                    module_globals
                        .iter()
                        .filter_map(|gname| {
                            unit_map.get(gname).map(|gval| EvaluatedBinding {
                                name: gname.clone(),
                                ocaml_type: type_by_name
                                    .get(gname)
                                    .map_or("'a", String::as_str)
                                    .to_owned(),
                                value: vm.format_value(gval),
                            })
                        })
                        .collect()
                });
            PassglassRunResponse {
                status: WasmResponseStatus::Ok,
                standard: standard.as_token().to_owned(),
                stdout,
                stderr,
                result_value,
                steps_executed,
                bindings,
                diagnostics,
            }
        }
        Err(err) => {
            diagnostics.push(WasmDiagnostic::from_olang_error(&err, &req.filename));
            run_error_response(
                standard,
                vm.stdout().to_owned(),
                vm.stderr().to_owned(),
                vm.state().step_count,
                diagnostics,
            )
        }
    }
}

/// Constructs an error [`PassglassRunResponse`].
///
/// # Arguments
/// * `standard` - Active [`OcamlStandard`].
/// * `stdout` - Any partial `stdout` emitted prior to fault/exception.
/// * `stderr` - Any partial `stderr` emitted prior to fault/exception.
/// * `steps_executed` - VM instructions executed prior to fault/exception.
/// * `diagnostics` - Error diagnostics.
///
/// # Returns
/// Error [`PassglassRunResponse`].
fn run_error_response(
    standard: OcamlStandard,
    stdout: String,
    stderr: String,
    steps_executed: u64,
    diagnostics: Vec<WasmDiagnostic>,
) -> PassglassRunResponse {
    PassglassRunResponse {
        status: WasmResponseStatus::Error,
        standard: standard.as_token().to_owned(),
        stdout,
        stderr,
        result_value: String::new(),
        steps_executed,
        bindings: Vec::new(),
        diagnostics,
    }
}

/// Deserializes UTF-8 JSON `request_bytes`, runs [`execute_passglass_run_request`], and returns serialized JSON.
///
/// # Arguments
/// * `request_bytes` - Raw UTF-8 JSON payload.
///
/// # Returns
/// Serialized UTF-8 JSON [`PassglassRunResponse`].
#[must_use]
pub fn execute_passglass_run_json_bytes(request_bytes: &[u8]) -> String {
    let resp = match serde_json::from_slice::<PassglassRunRequest>(request_bytes) {
        Ok(req) => execute_passglass_run_request(&req),
        Err(err) => run_error_response(
            OcamlStandard::V5_5,
            String::new(),
            String::new(),
            0,
            vec![json_error_diag(&err.to_string())],
        ),
    };
    serde_json::to_string(&resp).unwrap_or_default()
}

/// Executes a typed [`PassglassDebugRequest`] against the bounded [`TimeTravelDebugger`] session table.
///
/// # Arguments
/// * `req` - Deserialized [`PassglassDebugRequest`].
///
/// # Returns
/// Enriched [`PassglassDebugResponse`] snapshot.
#[must_use]
pub fn execute_passglass_debug_request(req: &PassglassDebugRequest) -> PassglassDebugResponse {
    match req.command {
        PassglassDebugCommand::Start => start_debug_session(req, MAX_DEBUG_SESSIONS),
        PassglassDebugCommand::Continue => {
            step_existing_debug_session(req, SessionStepAction::Continue)
        }
        PassglassDebugCommand::StepInto => {
            step_existing_debug_session(req, SessionStepAction::StepInto)
        }
        PassglassDebugCommand::StepOver => {
            step_existing_debug_session(req, SessionStepAction::StepOver)
        }
        PassglassDebugCommand::StepOut => {
            step_existing_debug_session(req, SessionStepAction::StepOut)
        }
        PassglassDebugCommand::StepBack => {
            step_existing_debug_session(req, SessionStepAction::StepBack)
        }
        PassglassDebugCommand::SyncBreakpoints => {
            step_existing_debug_session(req, SessionStepAction::SyncBreakpoints)
        }
    }
}

/// Starts a new [`TimeTravelDebugger`] session with explicit `max_sessions` bound (enabling deterministic eviction tests).
///
/// # Arguments
/// * `req` - `start` [`PassglassDebugRequest`].
/// * `max_sessions` - Session table capacity bound (`>= 1`).
///
/// # Returns
/// Initial [`PassglassDebugResponse`] snapshot.
#[must_use]
pub fn start_debug_session_with_capacity(
    req: &PassglassDebugRequest,
    max_sessions: usize,
) -> PassglassDebugResponse {
    start_debug_session(req, max_sessions)
}

/// Compiles `req.source`, initializes a [`TimeTravelDebugger`], registers breakpoints, and stores a `NonZeroU32` session.
///
/// # Arguments
/// * `req` - `start` [`PassglassDebugRequest`].
/// * `max_sessions` - Maximum retained concurrent sessions.
///
/// # Returns
/// Initial [`PassglassDebugResponse`] snapshot.
fn start_debug_session(req: &PassglassDebugRequest, max_sessions: usize) -> PassglassDebugResponse {
    let Some(source) = req.source.as_deref() else {
        return debug_error_response(
            0,
            vec![request_error_diag(
                &req.filename,
                "`start` requires `source`",
            )],
        );
    };

    let build_res = resolve_request_standard(req.standard.as_deref())
        .and_then(|standard| typecheck_showcase_source(&req.filename, source, standard))
        .and_then(|typed| {
            lower_typed_module_to_spec(&typed)
                .and_then(|spec| lower_hloml_spec_to_showcase_artifacts(&typed.unit_name, &spec))
                .and_then(|artifacts| {
                    compile_typed_module(&typed, Path::new(&req.filename)).and_then(|unit| {
                        TimeTravelDebugger::new(vec![unit])
                            .map(|debugger| (typed, artifacts, debugger))
                    })
                })
        })
        .and_then(|(typed, artifacts, mut debugger)| {
            let active_lines = sync_debugger_line_breakpoints(&mut debugger, &req.breakpoints);
            let stop_res = match req.start_mode {
                DebugStartMode::PauseAtEntry => Ok(DebugStopReason::Initial),
                DebugStartMode::RunToFirstBreakpoint => debugger.continue_forward(),
            };
            stop_res.map(|reason| (typed, artifacts, debugger, active_lines, reason))
        });

    match build_res {
        Ok((typed, artifacts, debugger, active_lines, reason)) => {
            let startup_warnings: Vec<WasmDiagnostic> = typed
                .warnings
                .iter()
                .map(WasmDiagnostic::from_sema_diagnostic)
                .collect();
            let (_, type_by_name, module_globals) = extract_inferred_types(&typed);
            let session = ShowcaseDebugSession {
                debugger,
                target: req.target,
                type_by_name,
                module_globals,
                active_lines,
                hloml_ranges: artifacts.hloml_mlir.source_line_ranges,
                oml_ranges: artifacts.oml_mlir.source_line_ranges,
                llvm_ranges: artifacts.llvm_ir.source_line_ranges,
                wat_ranges: artifacts.wat.source_line_ranges,
                x86_64_ranges: artifacts.x86_64_asm.source_line_ranges,
                aarch64_ranges: artifacts.aarch64_asm.source_line_ranges,
                prev_stdout_len: 0,
            };
            lock_sessions().insert_and_snapshot(session, max_sessions, &reason, startup_warnings)
        }
        Err(err) => debug_error_response(
            0,
            vec![WasmDiagnostic::from_olang_error(&err, &req.filename)],
        ),
    }
}

/// Converts a [`TimeTravelDebugger`] step [`OlangResult`] into a [`DebugStopReason`].
///
/// # Arguments
/// * `res` - Debugger step outcome.
///
/// # Returns
/// Resolved [`DebugStopReason`], mapping VM faults to [`DebugStopReason::UncaughtException`].
fn step_result_to_reason(res: OlangResult<DebugStopReason>) -> DebugStopReason {
    match res {
        Ok(reason) => reason,
        Err(err) => DebugStopReason::UncaughtException(err.to_string()),
    }
}

/// Dispatches `action` on an existing `NonZeroU32` session inside [`DEBUG_SESSIONS`].
///
/// # Arguments
/// * `req` - [`PassglassDebugRequest`] carrying `session_id`.
/// * `action` - [`SessionStepAction`] to perform.
///
/// # Returns
/// Updated [`PassglassDebugResponse`] snapshot.
fn step_existing_debug_session(
    req: &PassglassDebugRequest,
    action: SessionStepAction,
) -> PassglassDebugResponse {
    let Some(handle) = req.session_id.and_then(NonZeroU32::new) else {
        return debug_error_response(
            0,
            vec![request_error_diag(
                &req.filename,
                "missing or zero `sessionId`",
            )],
        );
    };

    let maybe_resp = lock_sessions().sessions.get_mut(&handle).map(|session| {
        let step_res = match action {
            SessionStepAction::Continue => session.debugger.continue_forward(),
            SessionStepAction::StepInto => session.debugger.step(),
            SessionStepAction::StepOver => session.debugger.step_over(),
            SessionStepAction::StepOut => session.debugger.step_out(),
            SessionStepAction::StepBack => Ok(session.debugger.backstep()),
            SessionStepAction::SyncBreakpoints => {
                session.active_lines =
                    sync_debugger_line_breakpoints(&mut session.debugger, &req.breakpoints);
                Ok(session.debugger.stop_reason().clone())
            }
        };
        let reason = step_result_to_reason(step_res);
        snapshot_session(handle, session, &reason, Vec::new())
    });

    maybe_resp.unwrap_or_else(|| {
        debug_error_response(
            handle.get(),
            vec![request_error_diag(
                &req.filename,
                &format!("unknown or evicted debug session {}", handle.get()),
            )],
        )
    })
}

/// Synchronizes `debugger`'s active [`Breakpoint::Line`] set in place to match `lines`.
///
/// # Arguments
/// * `debugger` - Target [`TimeTravelDebugger`].
/// * `lines` - Desired 1-based breakpoint line numbers (`0` entries are ignored).
///
/// # Returns
/// Sorted set of active 1-based breakpoint line numbers.
fn sync_debugger_line_breakpoints(
    debugger: &mut TimeTravelDebugger,
    lines: &[u32],
) -> BTreeSet<u32> {
    let clean_lines: BTreeSet<u32> = lines.iter().copied().filter(|&l| l >= 1).collect();
    let desired: BTreeSet<Breakpoint> = clean_lines
        .iter()
        .copied()
        .map(|line| Breakpoint::Line { file: None, line })
        .collect();
    let existing: Vec<Breakpoint> = debugger.breakpoints().iter().cloned().collect();
    for old_bp in existing {
        if !desired.contains(&old_bp) {
            let _ = debugger.remove_breakpoint(&old_bp);
        }
    }
    for new_bp in desired {
        debugger.add_breakpoint(new_bp);
    }
    clean_lines
}

/// Builds an enriched [`PassglassDebugResponse`] snapshot from `session` at `reason`.
///
/// # Arguments
/// * `handle` - Active [`NonZeroU32`] session handle.
/// * `session` - Mutable [`ShowcaseDebugSession`].
/// * `reason` - Current [`DebugStopReason`].
/// * `diagnostics` - Non-fatal diagnostics to attach.
///
/// # Returns
/// Enriched [`PassglassDebugResponse`].
fn snapshot_session(
    handle: NonZeroU32,
    session: &mut ShowcaseDebugSession,
    reason: &DebugStopReason,
    diagnostics: Vec<WasmDiagnostic>,
) -> PassglassDebugResponse {
    let (stop_reason, stop_detail) = format_stop_reason(reason);
    let call_stack: Vec<PassglassStackFrame> = session
        .debugger
        .backtrace()
        .into_iter()
        .map(PassglassStackFrame::from)
        .collect();
    let current_line = call_stack.first().map(|f| f.line);

    let mut variables = Vec::new();
    let mut seen_names = BTreeSet::new();
    for (lname, lval) in session.debugger.inspect_locals() {
        seen_names.insert(lname.clone());
        let ocaml_type = session
            .type_by_name
            .get(&lname)
            .map_or("'a", String::as_str)
            .to_owned();
        variables.push(DebugTypedVariable {
            name: lname,
            ocaml_type,
            value: lval,
            scope: DebugVarScope::Local,
        });
    }
    for gname in &session.module_globals {
        if !seen_names.contains(gname)
            && let Some(gval) = session.debugger.inspect_value(gname)
        {
            let ocaml_type = session
                .type_by_name
                .get(gname)
                .map_or("'a", String::as_str)
                .to_owned();
            variables.push(DebugTypedVariable {
                name: gname.clone(),
                ocaml_type,
                value: gval,
                scope: DebugVarScope::ModuleGlobal,
            });
        }
    }

    let full_stdout = session.debugger.stdout().to_owned();
    let stdout_delta = if full_stdout.len() >= session.prev_stdout_len {
        full_stdout
            .get(session.prev_stdout_len..)
            .unwrap_or("")
            .to_owned()
    } else {
        String::new()
    };
    session.prev_stdout_len = full_stdout.len();

    let active_breakpoints: Vec<u32> = session.active_lines.iter().copied().collect();

    let asm_map = match session.target {
        ShowcaseAsmTarget::Wat => &session.wat_ranges,
        ShowcaseAsmTarget::X86_64 => &session.x86_64_ranges,
        ShowcaseAsmTarget::Aarch64 => &session.aarch64_ranges,
    };
    let correlation = current_line.map(|sl| {
        build_correlated_span(
            sl,
            &session.hloml_ranges,
            &session.oml_ranges,
            &session.llvm_ranges,
            asm_map,
        )
    });

    PassglassDebugResponse {
        status: WasmResponseStatus::Ok,
        session_id: handle.get(),
        stop_reason,
        stop_detail,
        step_count: session.debugger.current_step(),
        current_line,
        variables,
        call_stack,
        stdout: full_stdout,
        stdout_delta,
        active_breakpoints,
        correlation,
        diagnostics,
    }
}

/// Formats a [`DebugStopReason`] into `(kind_slug, optional_detail)`.
///
/// # Arguments
/// * `reason` - [`DebugStopReason`] from [`TimeTravelDebugger`].
///
/// # Returns
/// Pair `(stop_reason_tag, stop_detail)`.
fn format_stop_reason(reason: &DebugStopReason) -> (String, Option<String>) {
    match reason {
        DebugStopReason::Initial => (String::from("initial"), None),
        DebugStopReason::Step => (String::from("step"), None),
        DebugStopReason::BeginningOfHistory => (String::from("beginning_of_history"), None),
        DebugStopReason::BreakpointHit(_) => (String::from("breakpoint_hit"), None),
        DebugStopReason::Finished(val) => (String::from("finished"), Some(val.clone())),
        DebugStopReason::UncaughtException(exn) => {
            (String::from("uncaught_exception"), Some(exn.clone()))
        }
    }
}

/// Constructs an error [`PassglassDebugResponse`].
///
/// # Arguments
/// * `session_id` - Session identifier (`0` if unassigned).
/// * `diagnostics` - Error diagnostics.
///
/// # Returns
/// Error [`PassglassDebugResponse`].
fn debug_error_response(
    session_id: u32,
    diagnostics: Vec<WasmDiagnostic>,
) -> PassglassDebugResponse {
    PassglassDebugResponse {
        status: WasmResponseStatus::Error,
        session_id,
        stop_reason: String::from("error"),
        stop_detail: None,
        step_count: 0,
        current_line: None,
        variables: Vec::new(),
        call_stack: Vec::new(),
        stdout: String::new(),
        stdout_delta: String::new(),
        active_breakpoints: Vec::new(),
        correlation: None,
        diagnostics,
    }
}

/// Deserializes UTF-8 JSON `request_bytes`, runs [`execute_passglass_debug_request`], and returns serialized JSON.
///
/// # Arguments
/// * `request_bytes` - Raw UTF-8 JSON payload.
///
/// # Returns
/// Serialized UTF-8 JSON [`PassglassDebugResponse`].
#[must_use]
pub fn execute_passglass_debug_json_bytes(request_bytes: &[u8]) -> String {
    let resp = match serde_json::from_slice::<PassglassDebugRequest>(request_bytes) {
        Ok(req) => execute_passglass_debug_request(&req),
        Err(err) => debug_error_response(0, vec![json_error_diag(&err.to_string())]),
    };
    serde_json::to_string(&resp).unwrap_or_default()
}

/// Builds a `<request>` JSON parse error [`WasmDiagnostic`].
///
/// # Arguments
/// * `detail` - `serde_json` error description.
///
/// # Returns
/// Error [`WasmDiagnostic`].
fn json_error_diag(detail: &str) -> WasmDiagnostic {
    WasmDiagnostic {
        file: String::from("<request>"),
        line: 0,
        column: 0,
        severity: WasmDiagnosticSeverity::Error,
        message: format!("invalid Passglass JSON request: {detail}"),
    }
}

/// Builds a protocol validation error [`WasmDiagnostic`] for `file`.
///
/// # Arguments
/// * `file` - Logical filename.
/// * `message` - Validation error description.
///
/// # Returns
/// Error [`WasmDiagnostic`].
fn request_error_diag(file: &str, message: &str) -> WasmDiagnostic {
    WasmDiagnostic {
        file: file.to_owned(),
        line: 0,
        column: 0,
        severity: WasmDiagnosticSeverity::Error,
        message: message.to_owned(),
    }
}
