// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `wasm-ld` link builder, `Binaryen` `wasm-opt` (`--asyncify`), Split-DWARF, and Wasm validator.
//!
//! Constructs `wasm-ld` and `wasm-component-ld` [`CommandSpec`] invocations, runs demand-driven
//! `Binaryen` `wasm-opt` / `--asyncify` post-link passes, splits `.debug_*` DWARF custom sections
//! into `<out>.debug.wasm`, emits `.wat` disassembly, and validates LEB128 `WebAssembly` binaries.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use olang_codegen::{DebugInfoMode, LtoMode};
use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::FsPort,
    process::{CommandSpec, ProcessPort},
};
use olang_types::{
    WasmEhMode, WasmExecModel, WasmFeatureSet, WasmFiberMode, WasmMemorySharing, WasmOptMode,
    compiler::{NativeLinkerFlavor, TargetAbiEnv, TargetArchFamily, TargetTriple},
    modes::TimeoutMillis,
};

use crate::{
    cli::{DriverInput, OlangDriverArgs, WasmDwarfSplitMode, WasmExportPolicy, WasmWatEmitMode},
    stdlib_cache::{DriverToolchainPaths, PreparedStdlib, host_toolchain_env},
};

/// 4-byte `WebAssembly` binary magic (`"\0asm"`).
pub const WASM_MAGIC: [u8; 4] = [0x00, 0x61, 0x73, 0x6D];

/// 4-byte core `WebAssembly` version 1 header (`[1, 0, 0, 0]`).
pub const WASM_CORE_V1_VERSION: [u8; 4] = [0x01, 0x00, 0x00, 0x00];

/// 4-byte WASI Preview 2 Component Model binary version header (`[0x0d, 0x00, 0x01, 0x00]`).
pub const WASM_COMPONENT_VERSION: [u8; 4] = [0x0D, 0x00, 0x01, 0x00];

/// Comma-separated `asyncify-imports` pass argument forwarded to `Binaryen` `wasm-opt --asyncify`.
pub const BINARYEN_ASYNCIFY_IMPORTS_ARG: &str = "--pass-arg=asyncify-imports@asyncify.asyncify_start_unwind,asyncify.asyncify_stop_unwind,asyncify.asyncify_start_rewind,asyncify.asyncify_stop_rewind,asyncify.asyncify_get_state";

/// Coordinates symbol stripping between `wasm-ld` and post-link `wasm-opt` / Split-DWARF stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WasmStripCoordination {
    /// Pass `--strip-all` directly to `wasm-ld` (no post-link `wasm-opt` or `--wasm-split-dwarf`).
    StripInLinker,
    /// Omit `--strip-all` on `wasm-ld` so `wasm-opt` or Split-DWARF can inspect names/sections first.
    DeferStripToPostLink,
    /// Link a core Wasm module with `wasm-ld` on `wasm32-wasip2` prior to `wasm-opt --asyncify` + componentization.
    CorePreAsyncifyForComponent,
}

/// Controls whether `"asyncify"` imports are permitted during [`verify_wasm_binary_sections`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AsyncifyImportCheck {
    /// Allow `"asyncify"` imports prior to running `wasm-opt --asyncify`.
    AllowPreOptimization,
    /// Reject any remaining `"asyncify"` or `"__olang_asyncify"` import in a finalized `.wasm` binary.
    ForbidRemaining,
}

/// Decoded section, import, and export metadata returned by [`verify_wasm_binary_sections`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WasmBinaryInspection {
    /// `true` when the binary carries the WASI Preview 2 Component Model version header.
    pub is_component: bool,
    /// Ordered custom section names (`section_id == 0`) present in a core Wasm module.
    pub custom_sections: Vec<String>,
    /// Ordered `(import_module, import_name)` pairs decoded from Section 2 (`IMPORT`).
    pub imports: Vec<(String, String)>,
    /// Ordered export symbol names decoded from Section 7 (`EXPORT`).
    pub exports: Vec<String>,
}

/// Whether post-optimization `oml` retains any unfused OCaml 5 effect fiber operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WasmEffectRetention {
    /// Zero unfused effect fiber operations remain across all linked compilation units.
    ZeroCapturedEffects,
    /// At least one linked unit retains unfused `perform`/`match_with` effect fiber operations.
    RetainsCapturedEffects,
}

impl WasmEffectRetention {
    /// Converts a boolean effect-retention summary into [`WasmEffectRetention`].
    ///
    /// # Arguments
    /// * `retains` - `true` when at least one unit retains unfused effect operations.
    ///
    /// # Returns
    /// [`Self::RetainsCapturedEffects`] when `retains`, else [`Self::ZeroCapturedEffects`].
    #[must_use]
    pub const fn from_bool(retains: bool) -> Self {
        if retains {
            Self::RetainsCapturedEffects
        } else {
            Self::ZeroCapturedEffects
        }
    }
}

/// Post-link `Binaryen` `wasm-opt --asyncify` pass policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WasmAsyncifyPassPolicy {
    /// Run standard `wasm-opt` optimization (or skip `wasm-opt` if unconfigured) without `--asyncify`.
    SkipAsyncify,
    /// Run `Binaryen` `--asyncify` stack-unwinding instrumentation.
    RunAsyncify,
}

impl WasmAsyncifyPassPolicy {
    /// Reports whether `self` requires `wasm-opt --asyncify` instrumentation.
    ///
    /// # Returns
    /// `true` iff `self` is [`Self::RunAsyncify`].
    #[must_use]
    pub const fn is_asyncify_required(self) -> bool {
        matches!(self, Self::RunAsyncify)
    }
}

/// Determines whether post-link `Binaryen` `--asyncify` instrumentation is required.
///
/// # Arguments
/// * `args` - Driver CLI configuration (`wasm_fiber_mode`, `wasm_eh_mode`).
/// * `effect_retention` - [`WasmEffectRetention`] across linked `oml` compilation units.
///
/// # Returns
/// [`WasmAsyncifyPassPolicy::RunAsyncify`] if `wasm-opt --asyncify` must run after `wasm-ld`,
/// otherwise [`WasmAsyncifyPassPolicy::SkipAsyncify`].
#[must_use]
pub const fn requires_postlink_asyncify(
    args: &OlangDriverArgs,
    effect_retention: WasmEffectRetention,
) -> WasmAsyncifyPassPolicy {
    if matches!(args.wasm_eh_mode, WasmEhMode::AsyncifyUnwind) {
        return WasmAsyncifyPassPolicy::RunAsyncify;
    }
    match args.wasm_fiber_mode {
        WasmFiberMode::AlwaysAsyncify => WasmAsyncifyPassPolicy::RunAsyncify,
        WasmFiberMode::AutoDemandAsyncify => match effect_retention {
            WasmEffectRetention::RetainsCapturedEffects => WasmAsyncifyPassPolicy::RunAsyncify,
            WasmEffectRetention::ZeroCapturedEffects => WasmAsyncifyPassPolicy::SkipAsyncify,
        },
        WasmFiberMode::WasmFxCont | WasmFiberMode::DisabledTrap => {
            WasmAsyncifyPassPolicy::SkipAsyncify
        }
    }
}

/// Appends memory, stack, shared-threads, and TLS flags onto `link_args` for `wasm-ld`.
///
/// # Arguments
/// * `link_args` - Mutable `wasm-ld` CLI argument accumulator.
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
///
/// # Errors
/// Returns [`OlangError`] if linear-memory bounds fail page alignment or stack headroom validation.
fn append_wasm_memory_and_stack_flags(
    link_args: &mut Vec<OsString>,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
) -> OlangResult<()> {
    link_args.push(OsString::from("--stack-first"));
    link_args.push(OsString::from("-z"));
    link_args.push(OsString::from(format!(
        "stack-size={}",
        args.wasm_stack_bytes.bytes()
    )));
    link_args.push(OsString::from("--export-memory"));
    link_args.push(OsString::from("--gc-sections"));

    let bounds = args.effective_wasm_memory_bounds(triple)?;
    if bounds.sharing() == WasmMemorySharing::SharedThreads {
        link_args.push(OsString::from("--shared-memory"));
        link_args.push(OsString::from("--import-memory"));
        for tls_sym in ["__wasm_init_tls", "__tls_base", "__tls_size", "__tls_align"] {
            link_args.push(OsString::from(format!("--export-if-defined={tls_sym}")));
        }
    }
    if let Some(init) = bounds.initial() {
        link_args.push(OsString::from(format!(
            "--initial-memory={}",
            init.byte_len()
        )));
    }
    if let Some(max) = bounds.maximum() {
        link_args.push(OsString::from(format!("--max-memory={}", max.byte_len())));
    }
    Ok(())
}

/// Appends `--entry` / `--no-entry`, WASI 0.2 `cabi_realloc` exports, and `--export` flags onto `link_args`.
///
/// # Arguments
/// * `link_args` - Output `wasm-ld` argument vector.
/// * `exec_model` - Effective [`WasmExecModel`].
/// * `native_wasip2_component` - `true` when `wasm-component-ld` links native `wasm32-wasip2` `crt1` objects.
/// * `is_wasip2` - `true` when targeting `TargetAbiEnv::WasiPreview2`.
/// * `extra_exports` - `[@@wasm_export]` symbols collected across compiled OCaml units.
/// * `args` - Driver CLI configuration.
fn append_wasm_exec_and_export_flags(
    link_args: &mut Vec<OsString>,
    exec_model: WasmExecModel,
    native_wasip2_component: bool,
    is_wasip2: bool,
    extra_exports: &[String],
    args: &OlangDriverArgs,
) {
    let mut exported = BTreeSet::new();
    if is_wasip2 {
        for sym in ["cabi_realloc", "__main_void"] {
            link_args.push(OsString::from(format!("--export-if-defined={sym}")));
            let _ = exported.insert(String::from(sym));
        }
    }
    match exec_model {
        WasmExecModel::Command => {
            if !native_wasip2_component {
                link_args.push(OsString::from("--entry=_start"));
                let _ = exported.insert(String::from("_start"));
            }
        }
        WasmExecModel::Reactor => {
            link_args.push(OsString::from("--no-entry"));
            link_args.push(OsString::from("--export=_initialize"));
            let _ = exported.insert(String::from("_initialize"));
        }
    }
    for sym in extra_exports.iter().chain(args.wasm_exports.iter()) {
        if exported.insert(sym.clone()) {
            link_args.push(OsString::from(format!("--export={sym}")));
        }
    }
    if args.wasm_export_policy == WasmExportPolicy::ExportAll {
        link_args.push(OsString::from("--export-all"));
    }
}

/// Borrowed inputs required by [`build_wasm_ld_link_spec`].
pub struct WasmLdLinkRequest<'a> {
    /// Resolved [`DriverToolchainPaths`].
    pub tc: &'a DriverToolchainPaths,
    /// Ordered `.o` and `.wasm` object inputs (beginning with `crt1` / `olang_startup.o`).
    pub link_objects: &'a [PathBuf],
    /// Optional [`PreparedStdlib`] static archive.
    pub prepared_stdlib: Option<&'a PreparedStdlib>,
    /// `[@@wasm_export]` symbols extracted across compiled OCaml units.
    pub extra_exports: &'a [String],
    /// Destination `.wasm` output path.
    pub exe_out: &'a Path,
    /// Driver CLI configuration.
    pub args: &'a OlangDriverArgs,
    /// Target [`TargetTriple`].
    pub triple: &'a TargetTriple,
    /// [`WasmStripCoordination`] coordinating `--strip-all` with post-link passes.
    pub strip_coord: WasmStripCoordination,
}

/// Constructs a direct `wasm-ld` or `wasm-component-ld` [`CommandSpec`].
///
/// # Arguments
/// * `req` - [`WasmLdLinkRequest`] describing toolchain, objects, exports, target, and strip policy.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Configured `wasm-ld` or `wasm-component-ld` [`CommandSpec`].
///
/// # Errors
/// Returns [`OlangError`] if memory/stack bounds fail validation.
pub fn build_wasm_ld_link_spec(
    req: &WasmLdLinkRequest<'_>,
    fs: &dyn FsPort,
) -> OlangResult<CommandSpec> {
    let WasmLdLinkRequest {
        tc,
        link_objects,
        prepared_stdlib,
        extra_exports,
        exe_out,
        args,
        triple,
        strip_coord,
    } = *req;
    let exec_model = args.effective_wasm_exec_model(triple);
    let is_wasip2 = triple.abi_env() == TargetAbiEnv::WasiPreview2;
    let has_wasi_crt = tc
        .wasi_crt
        .crt1_for_exec_model(exec_model)
        .is_some_and(|(crt1, libc)| fs.exists(crt1) && fs.exists(libc));
    let use_component_ld = is_wasip2
        && tc.linker.0 == NativeLinkerFlavor::WasmComponentLd
        && strip_coord != WasmStripCoordination::CorePreAsyncifyForComponent;

    let mut link_args = Vec::new();
    let binary = if use_component_ld {
        if let Some(wld) = &tc.wasm_ld_bin {
            link_args.push(OsString::from("--wasm-ld-path"));
            link_args.push(wld.as_os_str().to_owned());
        }
        if !has_wasi_crt {
            link_args.push(OsString::from("--wasi-adapter"));
            link_args.push(OsString::from(exec_model.as_attr_str()));
        }
        for inp in &args.inputs {
            if let DriverInput::WitInterface(wit_path) = inp {
                link_args.push(OsString::from("--component-type"));
                link_args.push(wit_path.as_os_str().to_owned());
            }
        }
        tc.linker.1.clone()
    } else {
        tc.wasm_ld_bin
            .clone()
            .unwrap_or_else(|| tc.linker.1.clone())
    };

    if triple.arch_family() == TargetArchFamily::Wasm64 {
        link_args.push(OsString::from("-mwasm64"));
    }
    append_wasm_memory_and_stack_flags(&mut link_args, args, triple)?;
    append_wasm_exec_and_export_flags(
        &mut link_args,
        exec_model,
        use_component_ld && has_wasi_crt,
        is_wasip2,
        extra_exports,
        args,
    );

    if matches!(args.lto_mode, LtoMode::ThinLto | LtoMode::FullLto) {
        link_args.push(OsString::from("--lto-O3"));
        if args.lto_mode == LtoMode::ThinLto {
            let cache_dir = tc.cache_root_dir.join("thinlto-wasm");
            let _ = fs.create_dir_all(&cache_dir);
            link_args.push(OsString::from(format!(
                "--thinlto-cache-dir={}",
                cache_dir.display()
            )));
        }
    }
    if args.effective_debug_info(triple) == DebugInfoMode::Disabled {
        if strip_coord == WasmStripCoordination::StripInLinker && !use_component_ld {
            link_args.push(OsString::from("--compress-relocations"));
            link_args.push(OsString::from("--strip-all"));
        } else if args.wasm_dwarf_mode == WasmDwarfSplitMode::InlineSections {
            link_args.push(OsString::from("--compress-relocations"));
            link_args.push(OsString::from("--strip-debug"));
        }
    }

    for obj in link_objects {
        link_args.push(obj.as_os_str().to_owned());
    }
    if let Some(ps) = prepared_stdlib
        && fs.exists(&ps.archive_path)
    {
        link_args.push(ps.archive_path.as_os_str().to_owned());
    }
    link_args.push(tc.libolang_rt_path.as_os_str().to_owned());
    if let Some((_, libc_a)) = tc.wasi_crt.crt1_for_exec_model(exec_model)
        && fs.exists(libc_a)
    {
        link_args.push(libc_a.as_os_str().to_owned());
    }
    link_args.push(OsString::from("-o"));
    link_args.push(exe_out.as_os_str().to_owned());

    Ok(CommandSpec {
        binary,
        args: link_args,
        working_dir: None,
        env: host_toolchain_env(),
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    })
}

/// Builds the `Binaryen` `wasm-opt` [`CommandSpec`] for non-Asyncify optimization or single-pass `--asyncify`.
///
/// # Arguments
/// * `wasm_opt_bin` - Path to `wasm-opt`.
/// * `in_wasm` - Input `.wasm` or `.wat` path.
/// * `out_wasm` - Output `.wasm` path.
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
/// * `asyncify_policy` - [`WasmAsyncifyPassPolicy`] controlling `--asyncify` instrumentation.
///
/// # Returns
/// Configured `wasm-opt` [`CommandSpec`].
#[must_use]
pub fn build_wasm_opt_spec(
    wasm_opt_bin: &Path,
    in_wasm: &Path,
    out_wasm: &Path,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    asyncify_policy: WasmAsyncifyPassPolicy,
) -> CommandSpec {
    let mut opt_args = Vec::new();
    let level_flag = args
        .wasm_opt_mode
        .resolve_binaryen_level_flag(args.opt_level)
        .unwrap_or("-O2");
    if asyncify_policy.is_asyncify_required() {
        opt_args.push(OsString::from("--asyncify"));
        opt_args.push(OsString::from(level_flag));
        opt_args.push(OsString::from(BINARYEN_ASYNCIFY_IMPORTS_ARG));
    } else {
        opt_args.push(OsString::from(level_flag));
        if matches!(
            args.wasm_opt_mode,
            WasmOptMode::O3 | WasmOptMode::O4 | WasmOptMode::Oz
        ) {
            opt_args.push(OsString::from("--converge"));
        }
    }

    let features = WasmFeatureSet::for_target_and_cpu(triple, &args.cpu_policy);
    for flag in features.to_binaryen_flags() {
        opt_args.push(OsString::from(flag));
    }
    if args.effective_debug_info(triple) == DebugInfoMode::Disabled
        && args.wasm_dwarf_mode == WasmDwarfSplitMode::InlineSections
    {
        opt_args.push(OsString::from("--strip-debug"));
    }
    opt_args.push(in_wasm.as_os_str().to_owned());
    opt_args.push(OsString::from("-o"));
    opt_args.push(out_wasm.as_os_str().to_owned());

    CommandSpec {
        binary: wasm_opt_bin.to_path_buf(),
        args: opt_args,
        working_dir: None,
        env: host_toolchain_env(),
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    }
}

/// Runs a `wasm-opt` [`CommandSpec`] and maps non-zero exits to [`OlangError::WasmOptimization`].
///
/// # Arguments
/// * `spec` - `wasm-opt` [`CommandSpec`].
/// * `binary_path` - Target `.wasm` artifact path for diagnostics.
/// * `stage` - Stage label (`"wasm-opt"` or `"asyncify"`).
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Errors
/// Returns [`OlangError::WasmOptimization`] if `wasm-opt` exits non-zero.
fn run_checked_wasm_opt(
    spec: &CommandSpec,
    binary_path: &Path,
    stage: &'static str,
    runner: &dyn ProcessPort,
) -> OlangResult<()> {
    let out = runner.run_command(spec)?;
    if !out.exit_code.is_success() {
        return Err(OlangError::WasmOptimization {
            binary_path: binary_path.to_path_buf(),
            stage,
            reason: format!(
                "wasm-opt exited with code {}: {}",
                out.exit_code.raw_code(),
                out.stderr_utf8()?
            ),
        });
    }
    Ok(())
}

/// Rewrites `olang-rt` `"asyncify"."asyncify_*"` WAT imports into local trampolines + `Binaryen` intrinsic names.
///
/// Keeps `"asyncify"` imports out of `(elem ...)` function-pointer tables (preventing `Binaryen` 134's
/// exact-ref validator mismatch) and normalizes `asyncify_start_unwind` -> `start_unwind` and
/// `asyncify_get_state` -> `__olang_asyncify.get_state`.
///
/// # Arguments
/// * `wat_src` - Disassembled `.wat` source emitted by `wasm-opt -S`.
///
/// # Returns
/// Patched `.wat` source ready for `wasm-opt --asyncify`.
#[must_use]
pub fn rewrite_wat_for_binaryen_asyncify(wat_src: &str) -> String {
    let mut out_lines = Vec::new();
    let mut wrappers = Vec::new();
    let mut call_rewrites = Vec::new();

    for line in wat_src.lines() {
        let trimmed = line.trim();
        if let Some((imp_line, wrap_line, old_fn, bin_fn)) =
            try_rewrite_single_asyncify_import_line(trimmed)
        {
            out_lines.push(format!(" {imp_line}"));
            wrappers.push(format!(" {wrap_line}"));
            call_rewrites.push((old_fn, bin_fn));
        } else {
            out_lines.push(line.to_owned());
        }
    }
    if wrappers.is_empty() {
        let pre = desugar_wat_try_table_for_asyncify(wat_src);
        let onlylist = compute_wat_asyncify_onlylist(&pre);
        return desugar_wat_return_calls_for_onlylist(&pre, &onlylist);
    }
    for line in &mut out_lines {
        for (old_fn, bin_fn) in &call_rewrites {
            *line = rewrite_direct_wat_call_target(line, old_fn, bin_fn);
        }
    }
    if let Some(last_close) = out_lines.iter().rposition(|l| l.trim() == ")") {
        for (offset, w) in wrappers.into_iter().enumerate() {
            out_lines.insert(last_close.saturating_add(offset), w);
        }
    }
    let mut joined = out_lines.join("\n");
    joined.push('\n');
    let pre = desugar_wat_try_table_for_asyncify(&joined);
    let onlylist = compute_wat_asyncify_onlylist(&pre);
    desugar_wat_return_calls_for_onlylist(&pre, &onlylist)
}

/// Parses a leading WAT `$<ident>` or quoted `$"<ident>"` token starting at `$`.
///
/// # Arguments
/// * `from_dollar` - Slice starting with `'$'`.
///
/// # Returns
/// `Some((full_dollar_token, byte_len))` when a non-empty WAT identifier is parsed.
fn parse_wat_dollar_ident(from_dollar: &str) -> Option<(String, usize)> {
    if let Some(after_open) = from_dollar.strip_prefix("$\"") {
        let mut escaped = false;
        for (idx, ch) in after_open.char_indices() {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                let end = idx.saturating_add(3);
                return from_dollar.get(..end).map(|s| (s.to_owned(), end));
            }
        }
        return None;
    }
    if !from_dollar.starts_with('$') {
        return None;
    }
    let id: String = from_dollar
        .chars()
        .take_while(|c| !c.is_whitespace() && *c != '(' && *c != ')')
        .collect();
    let len = id.len();
    (len > 1).then_some((id, len))
}

/// Extracts the `$<ident>` WAT function name from a `(func $<ident> ...)` header line.
///
/// # Arguments
/// * `trimmed` - Trimmed `.wat` source line.
///
/// # Returns
/// `Some("$<ident>")` when `trimmed` opens a named WAT function definition (excluding imports).
fn extract_wat_func_def_name(trimmed: &str) -> Option<String> {
    let after = trimmed.strip_prefix("(func ")?.trim_start();
    parse_wat_dollar_ident(after).map(|(id, _)| id)
}

/// Collects all `$<ident>` tokens appearing on `line` after `(call ` or `(return_call `.
///
/// # Arguments
/// * `line` - Single `.wat` line.
/// * `callees` - Destination `$<ident>` callee set.
fn collect_direct_wat_callees_on_line(line: &str, callees: &mut BTreeSet<String>) {
    for kw in ["(call $", "(return_call $"] {
        let mut rest = line;
        while let Some(pos) = rest.find(kw) {
            let from_dollar = rest
                .get(pos.saturating_add(kw.len().saturating_sub(1))..)
                .unwrap_or("");
            let adv = if let Some((id, consumed)) = parse_wat_dollar_ident(from_dollar) {
                let _ = callees.insert(id);
                consumed
            } else {
                1
            };
            rest = from_dollar.get(adv..).unwrap_or("");
        }
    }
}

/// Checks whether a WAT function identifier or direct callee triggers OCaml 5 fiber unwind/rewind.
///
/// # Arguments
/// * `sym` - WAT `$<ident>` symbol string.
///
/// # Returns
/// `true` if `sym` names a `Binaryen` Asyncify intrinsic or `olang-rt` fiber switch entrypoint.
fn is_wat_suspending_root_symbol(sym: &str) -> bool {
    const ROOT_PATTERNS: [&str; 9] = [
        "$__olang_bin_start_unwind",
        "$__olang_bin_stop_unwind",
        "$__olang_bin_start_rewind",
        "$__olang_bin_stop_rewind",
        "$__olang_bin_get_state",
        "asyncify_start_unwind",
        "asyncify_start_rewind",
        "olang_rt_perform",
        "olang_rt_runstack",
    ];
    ROOT_PATTERNS.iter().any(|pat| sym.contains(pat))
}

/// Computes the backward-reachable SCC set of WAT `$<fn>` names that can transitively reach
/// an algebraic-effect suspension point (`@olang_rt_perform` / `@olang_rt_runstack` / `asyncify.*`).
///
/// Functions outside this returned set are guaranteed never to be on the active Wasm call stack
/// during fiber unwinding, allowing them to retain native Wasm `return_call` / `return_call_indirect`
/// constant-space tail calls and bypass `Binaryen` Asyncify state-machine instrumentation.
///
/// # Arguments
/// * `wat_src` - Disassembled `.wat` module text.
///
/// # Returns
/// Set of `$<fn>` identifiers requiring Asyncify instrumentation.
#[must_use]
pub fn compute_wat_asyncify_onlylist(wat_src: &str) -> BTreeSet<String> {
    let mut direct_callees: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut indirect_callers: BTreeSet<String> = BTreeSet::new();
    let mut elem_fns: BTreeSet<String> = BTreeSet::new();
    let mut current_fn: Option<(String, isize)> = None;
    let mut depth: isize = 0;

    for line in wat_src.lines() {
        let trimmed = line.trim();
        if current_fn.is_none() && trimmed.starts_with("(elem ") {
            let mut rest = trimmed;
            while let Some(pos) = rest.find('$') {
                let from_dollar = rest.get(pos..).unwrap_or("");
                let adv = if let Some((id, consumed)) = parse_wat_dollar_ident(from_dollar) {
                    let _ = elem_fns.insert(id);
                    consumed
                } else {
                    1
                };
                rest = from_dollar.get(adv..).unwrap_or("");
            }
        }
        if current_fn.is_none()
            && depth == 1
            && let Some(fn_id) = extract_wat_func_def_name(trimmed)
        {
            let _ = direct_callees.entry(fn_id.clone()).or_default();
            current_fn = Some((fn_id, depth));
        }
        if let Some((ref fn_id, _)) = current_fn {
            let _ = direct_callees
                .get_mut(fn_id)
                .map(|set| collect_direct_wat_callees_on_line(trimmed, set));
            if [
                "(call_indirect",
                "(return_call_indirect",
                "(call_ref",
                "(return_call_ref",
            ]
            .iter()
            .any(|pat| trimmed.contains(pat))
            {
                let _ = indirect_callers.insert(fn_id.clone());
            }
        }
        depth = depth.saturating_add(wat_line_paren_delta(line));
        if let Some((_, open_depth)) = current_fn
            && depth <= open_depth
        {
            current_fn = None;
        }
    }

    let mut suspending: BTreeSet<String> = BTreeSet::new();
    for (fn_id, callees) in &direct_callees {
        if is_wat_suspending_root_symbol(fn_id)
            || callees.iter().any(|c| is_wat_suspending_root_symbol(c))
        {
            let _ = suspending.insert(fn_id.clone());
        }
    }
    loop {
        let prev_len = suspending.len();
        let table_suspends = elem_fns.iter().any(|ef| suspending.contains(ef));
        for (fn_id, callees) in &direct_callees {
            if suspending.contains(fn_id) {
                continue;
            }
            let calls_susp = callees.iter().any(|c| suspending.contains(c));
            let ind_susp = table_suspends && indirect_callers.contains(fn_id);
            if calls_susp || ind_susp {
                let _ = suspending.insert(fn_id.clone());
            }
        }
        if suspending.len() == prev_len {
            break;
        }
    }
    suspending
}

/// Desugars `(return_call* ...)` ONLY inside functions present in `onlylist`, preserving native
/// Wasm `return_call` / `return_call_indirect` tail-call optimization on all non-suspending functions.
///
/// # Arguments
/// * `wat` - Disassembled `.wat` module text.
/// * `onlylist` - Set of `$<fn>` identifiers that may suspend across an effect handler.
///
/// # Returns
/// Scoped `.wat` text with tail calls preserved on every non-suspending function.
#[must_use]
pub fn desugar_wat_return_calls_for_onlylist(wat: &str, onlylist: &BTreeSet<String>) -> String {
    if onlylist.is_empty() {
        return wat.to_owned();
    }
    let mut out_chunks: Vec<String> = Vec::new();
    let mut active_buf: Option<(String, isize)> = None;
    let mut depth: isize = 0;
    for line in wat.lines() {
        let trimmed = line.trim();
        if active_buf.is_none()
            && depth == 1
            && let Some(fn_id) = extract_wat_func_def_name(trimmed)
            && onlylist.contains(&fn_id)
        {
            active_buf = Some((String::new(), depth));
        }
        depth = depth.saturating_add(wat_line_paren_delta(line));
        if let Some((mut buf, open_depth)) = active_buf.take() {
            if !buf.is_empty() {
                buf.push('\n');
            }
            buf.push_str(line);
            if depth <= open_depth {
                out_chunks.push(desugar_wat_return_calls(&buf));
            } else {
                active_buf = Some((buf, open_depth));
            }
        } else {
            out_chunks.push(line.to_owned());
        }
    }
    if let Some((leftover, _)) = active_buf {
        out_chunks.push(desugar_wat_return_calls(&leftover));
    }
    let mut joined = out_chunks.join("\n");
    if wat.ends_with('\n') {
        joined.push('\n');
    }
    joined
}

/// Sanitizes a WAT `$<fn>` set into a deduplicated comma-separated `Binaryen` `asyncify-onlylist` pattern string.
///
/// # Arguments
/// * `onlylist` - Set of WAT `$<fn>` identifiers returned by [`compute_wat_asyncify_onlylist`].
///
/// # Returns
/// `Some(String)` comma-joined pattern payload when `onlylist` contains at least one non-empty name, else `None`.
fn sanitize_binaryen_asyncify_onlylist_csv(onlylist: &BTreeSet<String>) -> Option<String> {
    let mut patterns: BTreeSet<String> = BTreeSet::new();
    for raw in onlylist {
        let clean = raw.strip_prefix('$').unwrap_or(raw).trim_matches('"');
        if clean.is_empty() {
            continue;
        }
        let mut sanitized = String::with_capacity(clean.len());
        let mut prev_star = false;
        for c in clean.chars() {
            let is_wild = matches!(
                c,
                '*' | ',' | '@' | ' ' | '\t' | '"' | '[' | ']' | '\\' | '!'
            );
            if is_wild {
                if !prev_star {
                    sanitized.push('*');
                    prev_star = true;
                }
            } else {
                sanitized.push(c);
                prev_star = false;
            }
        }
        let _ = patterns.insert(sanitized);
    }
    (!patterns.is_empty()).then(|| {
        let joined: Vec<&str> = patterns.iter().map(String::as_str).collect();
        joined.join(",")
    })
}

/// Formats `--pass-arg=asyncify-onlylist@<fn1>,<fn2>,...` from a WAT `$<fn>` set for `Binaryen` `wasm-opt`.
///
/// # Arguments
/// * `onlylist` - Set of WAT `$<fn>` identifiers returned by [`compute_wat_asyncify_onlylist`].
///
/// # Returns
/// `Some(OsString)` pass flag when `onlylist` is non-empty, or `None` when empty.
#[must_use]
pub fn format_binaryen_asyncify_onlylist_arg(onlylist: &BTreeSet<String>) -> Option<OsString> {
    sanitize_binaryen_asyncify_onlylist_csv(onlylist)
        .map(|csv| OsString::from(format!("--pass-arg=asyncify-onlylist@{csv}")))
}

/// Replaces direct `(call <old_fn>` occurrences on `line` with `(call <new_fn>` while preserving `(elem ...)`.
///
/// # Arguments
/// * `line` - Single `.wat` source line.
/// * `old_fn` - Original wrapper function identifier (e.g. `"$fimport$2"`).
/// * `new_fn` - Direct `Binaryen` import identifier (e.g. `"$__olang_bin_stop_unwind"`).
///
/// # Returns
/// Line with direct `(call <old_fn>` occurrences rewritten.
fn rewrite_direct_wat_call_target(line: &str, old_fn: &str, new_fn: &str) -> String {
    let needle = format!("(call {old_fn}");
    if !line.contains(&needle) {
        return line.to_owned();
    }
    let mut out = String::with_capacity(line.len().saturating_add(16));
    let mut rest = line;
    while let Some(pos) = rest.find(&needle) {
        let prefix = rest.get(..pos).unwrap_or("");
        let after = rest.get(pos.saturating_add(needle.len())..).unwrap_or("");
        let boundary =
            after.is_empty() || after.starts_with(')') || after.starts_with(char::is_whitespace);
        out.push_str(prefix);
        if boundary {
            out.push_str("(call ");
            out.push_str(new_fn);
        } else {
            out.push_str(&needle);
        }
        rest = after;
    }
    out.push_str(rest);
    out
}

/// Counts net parenthesis nesting delta (`'('` minus `')'`) outside string literals on `line`.
///
/// # Arguments
/// * `line` - Single `.wat` line.
///
/// # Returns
/// Signed parenthesis nesting delta.
fn wat_line_paren_delta(line: &str) -> isize {
    let mut delta: isize = 0;
    let mut in_str = false;
    let mut esc = false;
    for ch in line.chars() {
        if in_str {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
        } else if ch == '"' {
            in_str = true;
        } else if ch == '(' {
            delta = delta.saturating_add(1);
        } else if ch == ')' {
            delta = delta.saturating_sub(1);
        }
    }
    delta
}

/// Rewrites `(block $lbl (result i64) (try_table (catch $tag $lbl) ...) (unreachable))` to
/// legacy `(try (result i64) (do ...) (catch $tag))` prior to `Binaryen` `--asyncify --translate-to-exnref`.
///
/// # Arguments
/// * `wat` - Disassembled `.wat` source emitted by `wasm-opt -S`.
///
/// # Returns
/// `.wat` text compatible with `Binaryen` 134's `Flatten` pass during `--asyncify`.
#[must_use]
pub fn desugar_wat_try_table_for_asyncify(wat: &str) -> String {
    let lines: Vec<&str> = wat.lines().collect();
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut pending_catches: Vec<(isize, String)> = Vec::new();
    let mut wait_unreachable_tag: Option<String> = None;
    let mut depth: isize = 0;
    let mut idx = 0_usize;

    while let Some(&line) = lines.get(idx) {
        let trimmed = line.trim();
        if let Some(tag_id) = wait_unreachable_tag.take()
            && trimmed == "(unreachable)"
        {
            out.push(format!("  (catch {tag_id})"));
            idx = idx.saturating_add(1);
            continue;
        }
        if let Some(&next_line) = lines.get(idx.saturating_add(1))
            && let Some((tag_id, lbl_id)) = next_line
                .trim()
                .strip_prefix("(try_table (catch ")
                .and_then(|s| s.strip_suffix(')'))
                .and_then(|s| s.split_once(' '))
            && trimmed == format!("(block {lbl_id} (result i64)")
        {
            out.push(String::from("  (try (result i64)"));
            out.push(String::from("   (do"));
            let do_close_depth = depth.saturating_add(1);
            depth = depth.saturating_add(2);
            pending_catches.push((do_close_depth, tag_id.to_owned()));
            idx = idx.saturating_add(2);
            continue;
        }
        depth = depth.saturating_add(wat_line_paren_delta(line));
        if pending_catches.last().map(|(d, _)| *d) == Some(depth) {
            wait_unreachable_tag = pending_catches.pop().map(|(_, tag_id)| tag_id);
        }
        out.push(line.to_owned());
        idx = idx.saturating_add(1);
    }
    let mut res = out.join("\n");
    if wat.ends_with('\n') {
        res.push('\n');
    }
    res
}

/// Desugars `(return_call* ...)` folded WAT expressions into `(return (call* ...))` for `Binaryen` `--asyncify`.
///
/// # Arguments
/// * `wat` - Disassembled `.wat` source emitted by `wasm-opt -S`.
///
/// # Returns
/// `.wat` text with tail-call S-expressions lowered to `return` + `call` for `Asyncify`.
#[must_use]
pub fn desugar_wat_return_calls(wat: &str) -> String {
    let mut out = String::with_capacity(wat.len().saturating_add(128));
    let mut close_depths: Vec<usize> = Vec::new();
    let mut depth: usize = 0;
    let mut in_str = false;
    let mut escaped = false;
    let mut chars = wat.chars();
    while let Some(ch) = chars.next() {
        if in_str {
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        if ch == '"' {
            in_str = true;
            out.push(ch);
            continue;
        }
        if ch == '(' {
            let tail = chars.as_str();
            let matched = tail
                .strip_prefix("return_call_indirect")
                .map(|r| (r, "(return (call_indirect"))
                .or_else(|| {
                    tail.strip_prefix("return_call_ref")
                        .map(|r| (r, "(return (call_ref"))
                })
                .or_else(|| {
                    tail.strip_prefix("return_call")
                        .map(|r| (r, "(return (call"))
                })
                .filter(|(r, _)| r.starts_with(char::is_whitespace));
            if let Some((rest, replacement)) = matched {
                depth = depth.saturating_add(1);
                close_depths.push(depth);
                out.push_str(replacement);
                chars = rest.chars();
                continue;
            }
            depth = depth.saturating_add(1);
            out.push('(');
        } else if ch == ')' {
            if close_depths.last().copied() == Some(depth) {
                let _ = close_depths.pop();
                out.push_str("))");
            } else {
                out.push(')');
            }
            depth = depth.saturating_sub(1);
        } else {
            out.push(ch);
        }
    }
    out
}

/// Rewritten `"asyncify"` import tuple `(import_line, wrapper_fn_line, old_fn_id, binaryen_fn_id)`.
type AsyncifyImportRewrite = (String, String, String, &'static str);

/// Matches a single `(import "asyncify" "asyncify_*" (func $<id> ...))` WAT line.
///
/// # Arguments
/// * `trimmed` - Trimmed `.wat` source line.
///
/// # Returns
/// `Some((replacement_import_line, wrapper_func_line, old_fn_id, binaryen_fn_id))` when matched.
fn try_rewrite_single_asyncify_import_line(trimmed: &str) -> Option<AsyncifyImportRewrite> {
    let rest = trimmed.strip_prefix("(import \"asyncify\" \"")?;
    let (field_name, after_field) = rest.split_once('"')?;
    let (_, from_func) = after_field.split_once("(func ")?;
    let fn_id: String = from_func
        .trim_start()
        .chars()
        .take_while(|c| !c.is_whitespace() && *c != ')')
        .collect();
    if fn_id.is_empty() {
        return None;
    }
    match field_name {
        "asyncify_start_unwind" => Some((
            String::from(
                "(import \"asyncify\" \"start_unwind\" (func $__olang_bin_start_unwind (param i32)))",
            ),
            format!(
                "(func {fn_id} (param $p i32) (call $__olang_bin_start_unwind (local.get $p)))"
            ),
            fn_id,
            "$__olang_bin_start_unwind",
        )),
        "asyncify_stop_unwind" => Some((
            String::from("(import \"asyncify\" \"stop_unwind\" (func $__olang_bin_stop_unwind))"),
            format!("(func {fn_id} (call $__olang_bin_stop_unwind))"),
            fn_id,
            "$__olang_bin_stop_unwind",
        )),
        "asyncify_start_rewind" => Some((
            String::from(
                "(import \"asyncify\" \"start_rewind\" (func $__olang_bin_start_rewind (param i32)))",
            ),
            format!(
                "(func {fn_id} (param $p i32) (call $__olang_bin_start_rewind (local.get $p)))"
            ),
            fn_id,
            "$__olang_bin_start_rewind",
        )),
        "asyncify_stop_rewind" => Some((
            String::from("(import \"asyncify\" \"stop_rewind\" (func $__olang_bin_stop_rewind))"),
            format!("(func {fn_id} (call $__olang_bin_stop_rewind))"),
            fn_id,
            "$__olang_bin_stop_rewind",
        )),
        "asyncify_get_state" => Some((
            String::from(
                "(import \"__olang_asyncify\" \"get_state\" (func $__olang_bin_get_state (result i32)))",
            ),
            format!("(func {fn_id} (result i32) (call $__olang_bin_get_state))"),
            fn_id,
            "$__olang_bin_get_state",
        )),
        _ => None,
    }
}

/// Wires `(import "__olang_asyncify" "get_state" (func $<id> ...))` to `Binaryen`'s synthesized `$asyncify_get_state`.
///
/// # Arguments
/// * `post_asyncify_wat` - `.wat` text emitted by `wasm-opt --asyncify -S`.
///
/// # Returns
/// Self-contained `.wat` text with zero remaining `"asyncify"` or `"__olang_asyncify"` imports.
#[must_use]
pub fn wire_wat_asyncify_get_state(post_asyncify_wat: &str) -> String {
    let mut out_lines = Vec::new();
    let mut wired_fns = Vec::new();
    for line in post_asyncify_wat.lines() {
        let trimmed = line.trim();
        if let Some(after_prefix) =
            trimmed.strip_prefix("(import \"__olang_asyncify\" \"get_state\"")
            && let Some((_, from_func)) = after_prefix.split_once("(func ")
        {
            let fn_id: String = from_func
                .trim_start()
                .chars()
                .take_while(|c| !c.is_whitespace() && *c != ')')
                .collect();
            if !fn_id.is_empty() {
                wired_fns.push(format!(
                    " (func {fn_id} (result i32) (call $asyncify_get_state))"
                ));
                continue;
            }
        }
        out_lines.push(line.to_owned());
    }
    if wired_fns.is_empty() {
        return post_asyncify_wat.to_owned();
    }
    if let Some(last_close) = out_lines.iter().rposition(|l| l.trim() == ")") {
        for (offset, w) in wired_fns.into_iter().enumerate() {
            out_lines.insert(last_close.saturating_add(offset), w);
        }
    }
    let mut joined = out_lines.join("\n");
    joined.push('\n');
    joined
}

/// Runs the multi-stage WAT-bridged `wasm-opt --asyncify` pipeline when `olang-rt` `asyncify_*` imports are present.
///
/// # Arguments
/// * `wasm_opt_bin` - Path to `Binaryen` `wasm-opt`.
/// * `target_wasm` - In-place `.wasm` binary path to transform.
/// * `work_dir` - Ephemeral build directory for `.wat` staging.
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
/// * `ports` - `(fs, runner)` ports.
///
/// # Errors
/// Returns [`OlangError`] on `wasm-opt` failure or filesystem I/O error.
fn run_bridged_binaryen_asyncify(
    wasm_opt_bin: &Path,
    target_wasm: &Path,
    work_dir: &Path,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    ports: (&dyn FsPort, &dyn ProcessPort),
) -> OlangResult<()> {
    let (fs, runner) = ports;
    let features = WasmFeatureSet::for_target_and_cpu(triple, &args.cpu_policy);
    let feat_flags: Vec<OsString> = features
        .to_binaryen_flags()
        .into_iter()
        .map(OsString::from)
        .collect();
    let pre_wat_path = work_dir.join("asyncify_pre.wat");
    let mut dis_args = feat_flags.clone();
    dis_args.push(OsString::from("-S"));
    dis_args.push(target_wasm.as_os_str().to_owned());
    dis_args.push(OsString::from("-o"));
    dis_args.push(pre_wat_path.as_os_str().to_owned());
    let dis_spec = CommandSpec {
        binary: wasm_opt_bin.to_path_buf(),
        args: dis_args,
        working_dir: None,
        env: host_toolchain_env(),
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    };
    run_checked_wasm_opt(&dis_spec, target_wasm, "asyncify", runner)?;

    let raw_pre_wat = fs.read_to_string(&pre_wat_path)?;
    let rewritten_pre = rewrite_wat_for_binaryen_asyncify(&raw_pre_wat);
    let onlylist = compute_wat_asyncify_onlylist(&rewritten_pre);
    let stage1_in_wat = work_dir.join("asyncify_stage1_in.wat");
    let stage1_out_wat = work_dir.join("asyncify_stage1_out.wat");
    let stage1_wat_text = desugar_wat_return_calls(&rewritten_pre);
    fs.write_bytes(&stage1_in_wat, stage1_wat_text.as_bytes())?;

    let level_flag = args
        .wasm_opt_mode
        .resolve_binaryen_level_flag(args.opt_level)
        .unwrap_or("-O1");
    let mut async_args = vec![
        OsString::from("--asyncify"),
        OsString::from(level_flag),
        OsString::from("--translate-to-exnref"),
        OsString::from(BINARYEN_ASYNCIFY_IMPORTS_ARG),
    ];
    if let Some(onlylist_csv) = sanitize_binaryen_asyncify_onlylist_csv(&onlylist) {
        let onlylist_path = work_dir.join("asyncify_onlylist.txt");
        fs.write_bytes(&onlylist_path, onlylist_csv.as_bytes())?;
        let mut onlylist_arg = OsString::from("--pass-arg=asyncify-onlylist@@");
        onlylist_arg.push(onlylist_path.as_os_str());
        async_args.push(onlylist_arg);
    }
    async_args.push(OsString::from("-S"));
    async_args.extend(feat_flags.clone());
    async_args.push(stage1_in_wat.as_os_str().to_owned());
    async_args.push(OsString::from("-o"));
    async_args.push(stage1_out_wat.as_os_str().to_owned());
    let async_spec = CommandSpec {
        binary: wasm_opt_bin.to_path_buf(),
        args: async_args,
        working_dir: None,
        env: host_toolchain_env(),
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    };
    run_checked_wasm_opt(&async_spec, target_wasm, "asyncify", runner)?;

    let raw_post_wat = fs.read_to_string(&stage1_out_wat)?;
    let wired_wat = wire_wat_asyncify_get_state(&raw_post_wat);
    let stage2_in_wat = work_dir.join("asyncify_stage2_in.wat");
    fs.write_bytes(&stage2_in_wat, wired_wat.as_bytes())?;

    let final_spec = build_post_asyncify_assemble_spec(
        wasm_opt_bin,
        &stage2_in_wat,
        target_wasm,
        feat_flags,
        args,
        triple,
    );
    run_checked_wasm_opt(&final_spec, target_wasm, "asyncify", runner)
}

/// Builds the final `wasm-opt` assembly [`CommandSpec`] turning post-Asyncify `.wat` into `.wasm`
/// without redundant whole-binary `-O2` re-optimization.
///
/// # Arguments
/// * `wasm_opt_bin` - Path to `wasm-opt`.
/// * `in_wat` - Wired post-Asyncify `.wat` path.
/// * `out_wasm` - Final `.wasm` binary path.
/// * `feat_flags` - Target `WebAssembly` feature flags.
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
///
/// # Returns
/// Configured `wasm-opt` [`CommandSpec`].
#[must_use]
pub fn build_post_asyncify_assemble_spec(
    wasm_opt_bin: &Path,
    in_wat: &Path,
    out_wasm: &Path,
    mut feat_flags: Vec<OsString>,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
) -> CommandSpec {
    if let Some(explicit_lvl) = args
        .wasm_opt_mode
        .resolve_binaryen_level_flag(args.opt_level)
    {
        feat_flags.push(OsString::from(explicit_lvl));
    }
    if args.effective_debug_info(triple) == DebugInfoMode::Disabled
        && args.wasm_dwarf_mode == WasmDwarfSplitMode::InlineSections
    {
        feat_flags.push(OsString::from("--strip-debug"));
    }
    feat_flags.push(in_wat.as_os_str().to_owned());
    feat_flags.push(OsString::from("-o"));
    feat_flags.push(out_wasm.as_os_str().to_owned());
    CommandSpec {
        binary: wasm_opt_bin.to_path_buf(),
        args: feat_flags,
        working_dir: None,
        env: host_toolchain_env(),
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    }
}

/// Executes post-link `wasm-opt` (`--asyncify`), `wasip2` componentization, Split-DWARF, and `.wat`.
///
/// # Arguments
/// * `tc` - Resolved [`DriverToolchainPaths`].
/// * `paths` - `(linked_wasm, exe_out, work_dir)` post-link artifact and scratch paths.
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
/// * `asyncify_policy` - [`WasmAsyncifyPassPolicy`] controlling `--asyncify` instrumentation.
/// * `ports` - `(fs, runner)` ports.
///
/// # Errors
/// Returns [`OlangError`] on missing required `wasm-opt`/`wasm-tools`, optimizer failure, or binary validation failure.
pub fn finalize_postlink_wasm_artifacts(
    tc: &DriverToolchainPaths,
    paths: (&Path, &Path, &Path),
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    asyncify_policy: WasmAsyncifyPassPolicy,
    ports: (&dyn FsPort, &dyn ProcessPort),
) -> OlangResult<()> {
    let (linked_wasm, exe_out, work_dir) = paths;
    let (fs, runner) = ports;
    let is_wasip2 = triple.abi_env() == TargetAbiEnv::WasiPreview2;

    if asyncify_policy.is_asyncify_required() {
        let wasm_opt_bin = tc.wasm_opt_bin.as_deref().ok_or_else(|| {
            OlangError::WasmToolchainDiscovery {
                component: "wasm-opt",
                target_triple: triple.as_str().to_owned(),
                searched_locations: String::from("BINARYEN_ROOT/bin; exe_dir; PATH"),
                reason: String::from(
                    "OCaml 5 non-local effect fibers / --wasm-effects=asyncify require Binaryen wasm-opt",
                ),
            }
        })?;
        let has_prefixed_rt_imports = fs.exists(linked_wasm)
            && verify_wasm_binary_sections(
                linked_wasm,
                triple,
                AsyncifyImportCheck::AllowPreOptimization,
                fs,
            )
            .is_ok_and(|insp| {
                insp.imports.iter().any(|(m, n)| {
                    m == "asyncify" && (n == "asyncify_get_state" || n == "asyncify_start_unwind")
                })
            });
        if has_prefixed_rt_imports {
            run_bridged_binaryen_asyncify(
                wasm_opt_bin,
                linked_wasm,
                work_dir,
                args,
                triple,
                ports,
            )?;
        } else {
            let spec = build_wasm_opt_spec(
                wasm_opt_bin,
                linked_wasm,
                linked_wasm,
                args,
                triple,
                WasmAsyncifyPassPolicy::RunAsyncify,
            );
            run_checked_wasm_opt(&spec, linked_wasm, "asyncify", runner)?;
        }
        if is_wasip2 {
            if fs.exists(linked_wasm) {
                let _ = verify_wasm_binary_sections(
                    linked_wasm,
                    triple,
                    AsyncifyImportCheck::ForbidRemaining,
                    fs,
                )?;
            }
            componentize_wasip2_core_module(tc, linked_wasm, exe_out, runner)?;
        }
    } else if !is_wasip2
        && args
            .wasm_opt_mode
            .resolve_binaryen_level_flag(args.opt_level)
            .is_some()
    {
        if let Some(wasm_opt_bin) = tc.wasm_opt_bin.as_deref() {
            let spec = build_wasm_opt_spec(
                wasm_opt_bin,
                exe_out,
                exe_out,
                args,
                triple,
                WasmAsyncifyPassPolicy::SkipAsyncify,
            );
            run_checked_wasm_opt(&spec, exe_out, "wasm-opt", runner)?;
        } else if !matches!(
            args.wasm_opt_mode,
            WasmOptMode::AutoByOptLevel | WasmOptMode::Disabled
        ) {
            return Err(OlangError::WasmToolchainDiscovery {
                component: "wasm-opt",
                target_triple: triple.as_str().to_owned(),
                searched_locations: String::from("BINARYEN_ROOT/bin; exe_dir; PATH"),
                reason: String::from(
                    "explicit --wasm-opt requested, but Binaryen wasm-opt was not found",
                ),
            });
        }
    }

    if args.wasm_dwarf_mode == WasmDwarfSplitMode::SplitDebugFile && fs.exists(exe_out) {
        let _ = split_wasm_dwarf_sections(exe_out, fs)?;
    }
    if fs.exists(exe_out) {
        let _ =
            verify_wasm_binary_sections(exe_out, triple, AsyncifyImportCheck::ForbidRemaining, fs)?;
    }
    if args.wasm_wat_mode == WasmWatEmitMode::EmitWat {
        emit_wasm_wat_disassembly(tc, exe_out, args, triple, runner)?;
    }
    Ok(())
}

/// Wraps a post-`wasm-opt --asyncify` core `.wasm` module into a WASI 0.2 Component via `wasm-tools component new`.
///
/// # Arguments
/// * `tc` - [`DriverToolchainPaths`] providing `wasm_tools_bin` and optional `wasi_adapter_wasm`.
/// * `core_wasm` - Input asyncified core `.wasm` path.
/// * `component_out` - Destination WASI 0.2 Component `.wasm` path.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Errors
/// Returns [`OlangError::WasmOptimization`] if `wasm-tools` is unavailable or exits non-zero.
fn componentize_wasip2_core_module(
    tc: &DriverToolchainPaths,
    core_wasm: &Path,
    component_out: &Path,
    runner: &dyn ProcessPort,
) -> OlangResult<()> {
    let Some(wasm_tools) = &tc.wasm_tools_bin else {
        return Err(OlangError::WasmOptimization {
            binary_path: component_out.to_path_buf(),
            stage: "wasip2-component",
            reason: String::from(
                "wasm32-wasip2 post-Asyncify componentization requires wasm-tools (`wasm-tools component new`)",
            ),
        });
    };
    let mut c_args = vec![
        OsString::from("component"),
        OsString::from("new"),
        core_wasm.as_os_str().to_owned(),
    ];
    if let Some(adapter) = &tc.wasi_adapter_wasm {
        c_args.push(OsString::from("--adapt"));
        c_args.push(adapter.as_os_str().to_owned());
    }
    c_args.push(OsString::from("-o"));
    c_args.push(component_out.as_os_str().to_owned());

    let spec = CommandSpec {
        binary: wasm_tools.clone(),
        args: c_args,
        working_dir: None,
        env: host_toolchain_env(),
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    };
    let out = runner.run_command(&spec)?;
    if !out.exit_code.is_success() {
        return Err(OlangError::WasmOptimization {
            binary_path: component_out.to_path_buf(),
            stage: "wasip2-component",
            reason: format!(
                "wasm-tools component new failed (exit {}): {}",
                out.exit_code.raw_code(),
                out.stderr_utf8()?
            ),
        });
    }
    Ok(())
}

/// Emits `<stem>.wat` alongside `exe_out` via `wasm2wat`, `wasm-tools print`, or `wasm-opt -S`.
///
/// # Arguments
/// * `tc` - [`DriverToolchainPaths`].
/// * `exe_out` - Input `.wasm` binary path.
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Errors
/// Returns [`OlangError::WasmToolchainDiscovery`] if no WAT disassembler is installed, or
/// [`OlangError::WasmOptimization`] if disassembly exits non-zero.
pub fn emit_wasm_wat_disassembly(
    tc: &DriverToolchainPaths,
    exe_out: &Path,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    runner: &dyn ProcessPort,
) -> OlangResult<()> {
    let wat_out = exe_out.with_extension("wat");
    let (binary, dis_args) = if let Some(w2w) = &tc.wasm2wat_bin {
        (
            w2w.clone(),
            vec![
                OsString::from("--enable-all"),
                exe_out.as_os_str().to_owned(),
                OsString::from("-o"),
                wat_out.as_os_str().to_owned(),
            ],
        )
    } else if let Some(wt) = &tc.wasm_tools_bin {
        (
            wt.clone(),
            vec![
                OsString::from("print"),
                exe_out.as_os_str().to_owned(),
                OsString::from("-o"),
                wat_out.as_os_str().to_owned(),
            ],
        )
    } else if let Some(wopt) = &tc.wasm_opt_bin {
        let features = WasmFeatureSet::for_target_and_cpu(triple, &args.cpu_policy);
        let mut v: Vec<OsString> = features
            .to_binaryen_flags()
            .into_iter()
            .map(OsString::from)
            .collect();
        v.push(OsString::from("-S"));
        v.push(exe_out.as_os_str().to_owned());
        v.push(OsString::from("-o"));
        v.push(wat_out.as_os_str().to_owned());
        (wopt.clone(), v)
    } else {
        return Err(OlangError::WasmToolchainDiscovery {
            component: "wasm2wat",
            target_triple: triple.as_str().to_owned(),
            searched_locations: String::from("exe_dir; PATH; BINARYEN_ROOT/bin"),
            reason: String::from("--emit-wat requires wasm2wat, wasm-tools, or Binaryen wasm-opt"),
        });
    };

    let spec = CommandSpec {
        binary,
        args: dis_args,
        working_dir: None,
        env: host_toolchain_env(),
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    };
    let out = runner.run_command(&spec)?;
    if !out.exit_code.is_success() {
        return Err(OlangError::WasmOptimization {
            binary_path: wat_out,
            stage: "emit-wat",
            reason: format!(
                "WAT disassembly failed (exit {}): {}",
                out.exit_code.raw_code(),
                out.stderr_utf8()?
            ),
        });
    }
    Ok(())
}

/// Encodes `val` as an unsigned LEB128 byte sequence appended onto `out`.
///
/// # Arguments
/// * `mut_val` - Unsigned 32-bit integer to encode.
/// * `out` - Destination byte buffer.
fn push_uleb128_u32(mut mut_val: u32, out: &mut Vec<u8>) {
    loop {
        let low = u8::try_from(mut_val & 0x7F).unwrap_or(0);
        mut_val >>= 7;
        if mut_val == 0 {
            out.push(low);
            break;
        }
        out.push(low | 0x80);
    }
}

/// Splits `.debug_*` custom sections out of `wasm_path` into `<stem>.debug.wasm` and writes an
/// `external_debug_info` custom section link onto `wasm_path`.
///
/// # Arguments
/// * `wasm_path` - Core `.wasm` binary path updated in-place.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Path to the written `<stem>.debug.wasm` companion DWARF file.
///
/// # Errors
/// Returns [`OlangError::WasmOptimization`] if `wasm_path` is a WASI 0.2 Component or [`OlangError::WasmBinaryValidation`] if malformed.
pub fn split_wasm_dwarf_sections(wasm_path: &Path, fs: &dyn FsPort) -> OlangResult<PathBuf> {
    let raw = fs.read_bytes(wasm_path)?;
    if raw.get(0..4) != Some(&WASM_MAGIC) {
        return Err(OlangError::WasmBinaryValidation {
            artifact: wasm_path.to_path_buf(),
            offset: 0,
            reason: String::from("missing '\\0asm' magic header before Split-DWARF pass"),
        });
    }
    if raw.get(4..8) == Some(&WASM_COMPONENT_VERSION) {
        return Err(OlangError::WasmOptimization {
            binary_path: wasm_path.to_path_buf(),
            stage: "split-dwarf",
            reason: String::from(
                "--wasm-split-dwarf operates on core WebAssembly v1 modules, not WASI Preview 2 Components",
            ),
        });
    }
    if raw.get(4..8) != Some(&WASM_CORE_V1_VERSION) {
        return Err(OlangError::WasmBinaryValidation {
            artifact: wasm_path.to_path_buf(),
            offset: 4,
            reason: String::from("unsupported WebAssembly version header before Split-DWARF pass"),
        });
    }

    let mut main_out = Vec::with_capacity(raw.len());
    main_out.extend_from_slice(&WASM_MAGIC);
    main_out.extend_from_slice(&WASM_CORE_V1_VERSION);
    let mut debug_out = Vec::new();
    debug_out.extend_from_slice(&WASM_MAGIC);
    debug_out.extend_from_slice(&WASM_CORE_V1_VERSION);

    let mut cursor: usize = 8;
    while cursor < raw.len() {
        let sec_start = cursor;
        let sec_id = *raw.get(cursor).unwrap_or(&0xFF);
        if sec_id > 13 {
            return Err(OlangError::WasmBinaryValidation {
                artifact: wasm_path.to_path_buf(),
                offset: sec_start,
                reason: format!("invalid WebAssembly section ID {sec_id} before Split-DWARF pass"),
            });
        }
        cursor = cursor.saturating_add(1);
        let sec_len = usize::try_from(read_uleb128_u32(&raw, &mut cursor, 0, wasm_path)?)
            .unwrap_or(usize::MAX);
        let payload_end = cursor
            .checked_add(sec_len)
            .filter(|&end| end <= raw.len())
            .ok_or_else(|| OlangError::WasmBinaryValidation {
                artifact: wasm_path.to_path_buf(),
                offset: sec_start,
                reason: String::from("section length exceeds WebAssembly binary bounds"),
            })?;
        let full_sec = raw.get(sec_start..payload_end).unwrap_or_default();
        if sec_id == 0 {
            let payload = raw.get(cursor..payload_end).unwrap_or_default();
            let mut sub = 0;
            let name = read_wasm_utf8_name(payload, &mut sub, cursor, wasm_path)?;
            if name.starts_with(".debug_") {
                debug_out.extend_from_slice(full_sec);
            } else if name != "external_debug_info" {
                main_out.extend_from_slice(full_sec);
            }
        } else {
            main_out.extend_from_slice(full_sec);
        }
        cursor = payload_end;
    }

    let stem_name = wasm_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("a");
    let debug_filename = format!("{stem_name}.debug.wasm");
    let debug_path = wasm_path.with_file_name(&debug_filename);

    let sec_name = b"external_debug_info";
    let url_bytes = debug_filename.as_bytes();
    let mut custom_payload = Vec::with_capacity(
        sec_name
            .len()
            .saturating_add(url_bytes.len())
            .saturating_add(10),
    );
    push_uleb128_u32(
        u32::try_from(sec_name.len()).unwrap_or(0),
        &mut custom_payload,
    );
    custom_payload.extend_from_slice(sec_name);
    custom_payload.extend_from_slice(url_bytes);

    main_out.push(0x00);
    push_uleb128_u32(
        u32::try_from(custom_payload.len()).unwrap_or(0),
        &mut main_out,
    );
    main_out.extend_from_slice(&custom_payload);

    fs.write_bytes(&debug_path, &debug_out)?;
    fs.write_bytes(wasm_path, &main_out)?;
    Ok(debug_path)
}

/// Decodes a `u32` unsigned LEB128 integer from `buf` at `*cursor`.
///
/// # Arguments
/// * `buf` - Slice being decoded.
/// * `cursor` - Mutable byte offset within `buf`.
/// * `base_offset` - Starting file offset of `buf` for diagnostics.
/// * `artifact` - `.wasm` file path for diagnostics.
///
/// # Returns
/// Decoded `u32`.
///
/// # Errors
/// Returns [`OlangError::WasmBinaryValidation`] on EOF or > 5-byte `u32` LEB128 overflow.
fn read_uleb128_u32(
    buf: &[u8],
    cursor: &mut usize,
    base_offset: usize,
    artifact: &Path,
) -> OlangResult<u32> {
    let start = base_offset.saturating_add(*cursor);
    let mut result: u32 = 0;
    let mut shift: u32 = 0;
    for _ in 0..4_u8 {
        let byte = *buf
            .get(*cursor)
            .ok_or_else(|| OlangError::WasmBinaryValidation {
                artifact: artifact.to_path_buf(),
                offset: base_offset.saturating_add(*cursor),
                reason: String::from("truncated u32 LEB128 integer"),
            })?;
        *cursor = cursor.saturating_add(1);
        result |= u32::from(byte & 0x7F) << shift;
        if (byte & 0x80) == 0 {
            return Ok(result);
        }
        shift = shift.saturating_add(7);
    }
    let fifth = *buf
        .get(*cursor)
        .ok_or_else(|| OlangError::WasmBinaryValidation {
            artifact: artifact.to_path_buf(),
            offset: base_offset.saturating_add(*cursor),
            reason: String::from("truncated 5th byte of u32 LEB128 integer"),
        })?;
    *cursor = cursor.saturating_add(1);
    if (fifth & 0xF0) != 0 {
        return Err(OlangError::WasmBinaryValidation {
            artifact: artifact.to_path_buf(),
            offset: start,
            reason: String::from("u32 LEB128 integer overflows 32 bits"),
        });
    }
    Ok(result | (u32::from(fifth) << 28))
}

/// Skips a single LEB128-encoded integer (up to `max_bytes` bytes, e.g. `5` for 32-bit or `10` for 64-bit).
///
/// # Arguments
/// * `buf` - Slice being decoded.
/// * `cursor` - Mutable byte offset within `buf`.
/// * `max_bytes` - Maximum encoded byte length (`5` or `10`).
/// * `base_offset` - Starting file offset of `buf`.
/// * `artifact` - `.wasm` path for diagnostics.
///
/// # Errors
/// Returns [`OlangError::WasmBinaryValidation`] on EOF or unterminated LEB128 sequence.
fn skip_leb128_n(
    buf: &[u8],
    cursor: &mut usize,
    max_bytes: usize,
    base_offset: usize,
    artifact: &Path,
) -> OlangResult<()> {
    let start = base_offset.saturating_add(*cursor);
    for _ in 0..max_bytes {
        let b = *buf
            .get(*cursor)
            .ok_or_else(|| OlangError::WasmBinaryValidation {
                artifact: artifact.to_path_buf(),
                offset: base_offset.saturating_add(*cursor),
                reason: String::from("truncated LEB128 operand"),
            })?;
        *cursor = cursor.saturating_add(1);
        if (b & 0x80) == 0 {
            return Ok(());
        }
    }
    Err(OlangError::WasmBinaryValidation {
        artifact: artifact.to_path_buf(),
        offset: start,
        reason: String::from("overlong LEB128 operand"),
    })
}

/// Reads a length-prefixed UTF-8 `WebAssembly` name from `buf` at `*cursor`.
///
/// # Arguments
/// * `buf` - Section payload slice.
/// * `cursor` - Mutable byte offset within `buf`.
/// * `base_offset` - Starting file offset of `buf`.
/// * `artifact` - `.wasm` path for diagnostics.
///
/// # Returns
/// Decoded UTF-8 [`String`].
///
/// # Errors
/// Returns [`OlangError::WasmBinaryValidation`] on out-of-bounds length or invalid UTF-8.
fn read_wasm_utf8_name(
    buf: &[u8],
    cursor: &mut usize,
    base_offset: usize,
    artifact: &Path,
) -> OlangResult<String> {
    let len = usize::try_from(read_uleb128_u32(buf, cursor, base_offset, artifact)?)
        .unwrap_or(usize::MAX);
    let name_start = *cursor;
    let name_end = name_start
        .checked_add(len)
        .filter(|&end| end <= buf.len())
        .ok_or_else(|| OlangError::WasmBinaryValidation {
            artifact: artifact.to_path_buf(),
            offset: base_offset.saturating_add(name_start),
            reason: String::from("UTF-8 name exceeds section payload bounds"),
        })?;
    let slice = buf.get(name_start..name_end).unwrap_or_default();
    let s = std::str::from_utf8(slice).map_err(|_| OlangError::WasmBinaryValidation {
        artifact: artifact.to_path_buf(),
        offset: base_offset.saturating_add(name_start),
        reason: String::from("invalid UTF-8 in WebAssembly name"),
    })?;
    *cursor = name_end;
    Ok(s.to_owned())
}

/// Skips a single `WebAssembly` value/reference type encoding (`i32`..`v128`, `funcref`, or typed `(ref [null] ht)`).
///
/// # Arguments
/// * `buf` - Section payload slice.
/// * `cursor` - Mutable byte offset within `buf`.
/// * `base_offset` - Starting file offset of `buf`.
/// * `artifact` - `.wasm` path for diagnostics.
///
/// # Errors
/// Returns [`OlangError::WasmBinaryValidation`] on EOF or malformed heap-type LEB128.
fn skip_wasm_val_or_ref_type(
    buf: &[u8],
    cursor: &mut usize,
    base_offset: usize,
    artifact: &Path,
) -> OlangResult<()> {
    let lead = *buf
        .get(*cursor)
        .ok_or_else(|| OlangError::WasmBinaryValidation {
            artifact: artifact.to_path_buf(),
            offset: base_offset.saturating_add(*cursor),
            reason: String::from("truncated value/reference type"),
        })?;
    *cursor = cursor.saturating_add(1);
    if matches!(lead, 0x63 | 0x64) {
        let next = buf.get(*cursor).copied().unwrap_or(0);
        if next == 0x62 {
            *cursor = cursor.saturating_add(1);
        }
        skip_leb128_n(buf, cursor, 5, base_offset, artifact)?;
    }
    Ok(())
}

/// Skips a `WebAssembly` table or memory `limits` structure (`flags` + `initial` + optional `maximum`).
///
/// # Arguments
/// * `buf` - Section payload slice.
/// * `cursor` - Mutable byte offset within `buf`.
/// * `base_offset` - Starting file offset of `buf`.
/// * `artifact` - `.wasm` path for diagnostics.
///
/// # Errors
/// Returns [`OlangError::WasmBinaryValidation`] on EOF or invalid limits flags.
fn skip_wasm_limits(
    buf: &[u8],
    cursor: &mut usize,
    base_offset: usize,
    artifact: &Path,
) -> OlangResult<()> {
    let flags = *buf
        .get(*cursor)
        .ok_or_else(|| OlangError::WasmBinaryValidation {
            artifact: artifact.to_path_buf(),
            offset: base_offset.saturating_add(*cursor),
            reason: String::from("truncated limits flags byte"),
        })?;
    *cursor = cursor.saturating_add(1);
    skip_leb128_n(buf, cursor, 10, base_offset, artifact)?;
    if (flags & 0x01) != 0 {
        skip_leb128_n(buf, cursor, 10, base_offset, artifact)?;
    }
    if (flags & 0x08) != 0 {
        skip_leb128_n(buf, cursor, 10, base_offset, artifact)?;
    }
    Ok(())
}

/// Parses and validates Section 2 (`IMPORT`) entries from `payload`.
///
/// # Arguments
/// * `payload` - Raw Section 2 payload slice.
/// * `base_offset` - File byte offset of `payload`.
/// * `asyncify_check` - [`AsyncifyImportCheck`] policy.
/// * `artifact` - `.wasm` path for diagnostics.
///
/// # Returns
/// Ordered `(import_module, import_name)` pairs.
///
/// # Errors
/// Returns [`OlangError::WasmBinaryValidation`] on malformed entries, `GOT.*` PIC imports, or leftover `"asyncify"` imports.
fn parse_and_validate_import_section(
    payload: &[u8],
    base_offset: usize,
    asyncify_check: AsyncifyImportCheck,
    artifact: &Path,
) -> OlangResult<Vec<(String, String)>> {
    let mut cur = 0;
    let count =
        usize::try_from(read_uleb128_u32(payload, &mut cur, base_offset, artifact)?).unwrap_or(0);
    let mut imports = Vec::with_capacity(count.min(256));
    for _ in 0..count {
        let entry_off = base_offset.saturating_add(cur);
        let module = read_wasm_utf8_name(payload, &mut cur, base_offset, artifact)?;
        let field = read_wasm_utf8_name(payload, &mut cur, base_offset, artifact)?;
        let kind = *payload
            .get(cur)
            .ok_or_else(|| OlangError::WasmBinaryValidation {
                artifact: artifact.to_path_buf(),
                offset: base_offset.saturating_add(cur),
                reason: String::from("truncated import descriptor kind"),
            })?;
        cur = cur.saturating_add(1);
        match kind {
            0x00 => {
                let _ = read_uleb128_u32(payload, &mut cur, base_offset, artifact)?;
            }
            0x01 => {
                skip_wasm_val_or_ref_type(payload, &mut cur, base_offset, artifact)?;
                skip_wasm_limits(payload, &mut cur, base_offset, artifact)?;
            }
            0x02 => {
                skip_wasm_limits(payload, &mut cur, base_offset, artifact)?;
            }
            0x03 => {
                skip_wasm_val_or_ref_type(payload, &mut cur, base_offset, artifact)?;
                if payload.get(cur).is_none() {
                    return Err(OlangError::WasmBinaryValidation {
                        artifact: artifact.to_path_buf(),
                        offset: base_offset.saturating_add(cur),
                        reason: String::from("truncated global import mutability byte"),
                    });
                }
                cur = cur.saturating_add(1);
            }
            0x04 => {
                if payload.get(cur).is_none() {
                    return Err(OlangError::WasmBinaryValidation {
                        artifact: artifact.to_path_buf(),
                        offset: base_offset.saturating_add(cur),
                        reason: String::from("truncated exception tag import attribute byte"),
                    });
                }
                cur = cur.saturating_add(1);
                let _ = read_uleb128_u32(payload, &mut cur, base_offset, artifact)?;
            }
            other => {
                return Err(OlangError::WasmBinaryValidation {
                    artifact: artifact.to_path_buf(),
                    offset: base_offset.saturating_add(cur.saturating_sub(1)),
                    reason: format!("unknown WebAssembly import descriptor kind 0x{other:02x}"),
                });
            }
        }
        if module == "GOT.mem" || module == "GOT.func" {
            return Err(OlangError::WasmBinaryValidation {
                artifact: artifact.to_path_buf(),
                offset: entry_off,
                reason: format!(
                    "unexpected PIC dynamic relocation import '{module}.{field}' in static WebAssembly binary"
                ),
            });
        }
        if asyncify_check == AsyncifyImportCheck::ForbidRemaining
            && (module == "asyncify" || module == "__olang_asyncify")
        {
            return Err(OlangError::WasmBinaryValidation {
                artifact: artifact.to_path_buf(),
                offset: entry_off,
                reason: format!(
                    "unresolved Asyncify intrinsic import '{module}.{field}' remained in linked WebAssembly binary"
                ),
            });
        }
        imports.push((module, field));
    }
    Ok(imports)
}

/// Parses Section 7 (`EXPORT`) entries from `payload`.
///
/// # Arguments
/// * `payload` - Raw Section 7 payload slice.
/// * `base_offset` - File byte offset of `payload`.
/// * `artifact` - `.wasm` path for diagnostics.
///
/// # Returns
/// Ordered exported symbol names.
///
/// # Errors
/// Returns [`OlangError::WasmBinaryValidation`] on malformed export entries.
fn parse_export_section(
    payload: &[u8],
    base_offset: usize,
    artifact: &Path,
) -> OlangResult<Vec<String>> {
    let mut cur = 0;
    let count =
        usize::try_from(read_uleb128_u32(payload, &mut cur, base_offset, artifact)?).unwrap_or(0);
    let mut exports = Vec::with_capacity(count.min(256));
    for _ in 0..count {
        let name = read_wasm_utf8_name(payload, &mut cur, base_offset, artifact)?;
        let kind = *payload
            .get(cur)
            .ok_or_else(|| OlangError::WasmBinaryValidation {
                artifact: artifact.to_path_buf(),
                offset: base_offset.saturating_add(cur),
                reason: String::from("truncated export descriptor kind"),
            })?;
        cur = cur.saturating_add(1);
        if kind > 0x04 {
            return Err(OlangError::WasmBinaryValidation {
                artifact: artifact.to_path_buf(),
                offset: base_offset.saturating_add(cur.saturating_sub(1)),
                reason: format!("unknown WebAssembly export descriptor kind 0x{kind:02x}"),
            });
        }
        let _ = read_uleb128_u32(payload, &mut cur, base_offset, artifact)?;
        exports.push(name);
    }
    Ok(exports)
}

/// Validates a `.wasm` binary's magic, version, LEB128 section framing, and Import/Export invariants.
///
/// # Arguments
/// * `wasm_path` - Path to the `.wasm` module or WASI 0.2 Component on `fs`.
/// * `triple` - Target [`TargetTriple`] (`WasiPreview2` permits Component header `[0x0d, 0, 1, 0]`).
/// * `asyncify_check` - [`AsyncifyImportCheck`] governing `"asyncify"` imports.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Populated [`WasmBinaryInspection`].
///
/// # Errors
/// Returns [`OlangError::WasmBinaryValidation`] on malformed headers, section bounds, `GOT.*` imports,
/// or leftover `"asyncify"` imports.
pub fn verify_wasm_binary_sections(
    wasm_path: &Path,
    triple: &TargetTriple,
    asyncify_check: AsyncifyImportCheck,
    fs: &dyn FsPort,
) -> OlangResult<WasmBinaryInspection> {
    let raw = fs.read_bytes(wasm_path)?;
    if raw.len() < 8 || raw.get(0..4) != Some(&WASM_MAGIC) {
        return Err(OlangError::WasmBinaryValidation {
            artifact: wasm_path.to_path_buf(),
            offset: 0,
            reason: String::from("missing 4-byte '\\0asm' WebAssembly magic header"),
        });
    }
    let ver = raw.get(4..8).unwrap_or_default();
    if ver == WASM_COMPONENT_VERSION {
        if triple.abi_env() == TargetAbiEnv::WasiPreview2 {
            return Ok(WasmBinaryInspection {
                is_component: true,
                custom_sections: Vec::new(),
                imports: Vec::new(),
                exports: Vec::new(),
            });
        }
        return Err(OlangError::WasmBinaryValidation {
            artifact: wasm_path.to_path_buf(),
            offset: 4,
            reason: format!(
                "unexpected Component Model binary version on core target '{}'",
                triple.as_str()
            ),
        });
    }
    if ver != WASM_CORE_V1_VERSION {
        return Err(OlangError::WasmBinaryValidation {
            artifact: wasm_path.to_path_buf(),
            offset: 4,
            reason: format!("unsupported WebAssembly binary version {ver:?}"),
        });
    }

    let mut insp = WasmBinaryInspection::default();
    let mut cursor: usize = 8;
    while cursor < raw.len() {
        let sec_off = cursor;
        let sec_id = *raw.get(cursor).unwrap_or(&0xFF);
        if sec_id > 13 {
            return Err(OlangError::WasmBinaryValidation {
                artifact: wasm_path.to_path_buf(),
                offset: sec_off,
                reason: format!("invalid WebAssembly section ID {sec_id}"),
            });
        }
        cursor = cursor.saturating_add(1);
        let sec_len = usize::try_from(read_uleb128_u32(&raw, &mut cursor, 0, wasm_path)?)
            .unwrap_or(usize::MAX);
        let payload_end = cursor
            .checked_add(sec_len)
            .filter(|&end| end <= raw.len())
            .ok_or_else(|| OlangError::WasmBinaryValidation {
                artifact: wasm_path.to_path_buf(),
                offset: sec_off,
                reason: String::from("section payload length exceeds binary EOF"),
            })?;
        let payload = raw.get(cursor..payload_end).unwrap_or_default();
        if sec_id == 0 {
            let mut sub = 0;
            insp.custom_sections
                .push(read_wasm_utf8_name(payload, &mut sub, cursor, wasm_path)?);
        } else if sec_id == 2 {
            insp.imports =
                parse_and_validate_import_section(payload, cursor, asyncify_check, wasm_path)?;
        } else if sec_id == 7 {
            insp.exports = parse_export_section(payload, cursor, wasm_path)?;
        }
        cursor = payload_end;
    }
    Ok(insp)
}
