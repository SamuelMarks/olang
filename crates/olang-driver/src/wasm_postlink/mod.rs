// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `wasm-ld` link builder, `Binaryen` `wasm-opt` (`--asyncify`), Split-DWARF, and Wasm validator.
//!
//! Constructs `wasm-ld` and `wasm-component-ld` [`olang_ports::process::CommandSpec`] invocations, runs demand-driven
//! `Binaryen` `wasm-opt` / `--asyncify` post-link passes, splits `.debug_*` DWARF custom sections
//! into `<out>.debug.wasm`, emits `.wat` disassembly, and validates LEB128 `WebAssembly` binaries.

/// WASI Preview 2 componentization, Split-DWARF `.debug.wasm` splitting, and Wasm binary section validation.
mod binary_inspect_and_wit;

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use olang_codegen::{DebugInfoMode, LtoMode};
use olang_error::OlangResult;
use olang_ports::{
    fs::FsPort,
    process::{CommandSpec, ProcessPort},
};
use olang_types::{
    WasmEhMode, WasmExecModel, WasmFeatureSet, WasmFiberMode, WasmMemorySharing,
    compiler::{NativeLinkerFlavor, TargetAbiEnv, TargetArchFamily, TargetTriple},
    modes::TimeoutMillis,
};

use crate::{
    cli::{DriverInput, OlangDriverArgs, WasmDwarfSplitMode, WasmExportPolicy},
    stdlib_cache::{DriverToolchainPaths, PreparedStdlib, host_toolchain_env},
};

use binary_inspect_and_wit::run_checked_wasm_opt;
pub use binary_inspect_and_wit::{
    AsyncifyImportCheck, WASM_COMPONENT_VERSION, WASM_CORE_V1_VERSION, WASM_MAGIC,
    WasmBinaryInspection, build_post_asyncify_assemble_spec, build_wasm_opt_spec,
    emit_wasm_wat_disassembly, finalize_postlink_wasm_artifacts, split_wasm_dwarf_sections,
    verify_wasm_binary_sections,
};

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
/// Returns [`olang_error::OlangError`] if linear-memory bounds fail page alignment or stack headroom validation.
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
/// Returns [`olang_error::OlangError`] if memory/stack bounds fail validation.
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
/// Returns [`olang_error::OlangError`] on `wasm-opt` failure or filesystem I/O error.
pub(super) fn run_bridged_binaryen_asyncify(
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
