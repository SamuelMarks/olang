// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `wasm-opt` spec builders, `wasip2` componentization, Split-DWARF extraction, and Wasm binary validator.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use olang_codegen::DebugInfoMode;
use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::FsPort,
    process::{CommandSpec, ProcessPort},
};
use olang_types::{
    WasmFeatureSet, WasmOptMode,
    compiler::{TargetAbiEnv, TargetTriple},
    modes::TimeoutMillis,
};

use crate::{
    cli::{OlangDriverArgs, WasmDwarfSplitMode, WasmWatEmitMode},
    stdlib_cache::{DriverToolchainPaths, host_toolchain_env},
};

use super::{BINARYEN_ASYNCIFY_IMPORTS_ARG, WasmAsyncifyPassPolicy, run_bridged_binaryen_asyncify};

/// 4-byte `WebAssembly` binary magic (`"\0asm"`).
pub const WASM_MAGIC: [u8; 4] = [0x00, 0x61, 0x73, 0x6D];

/// 4-byte core `WebAssembly` version 1 header (`[1, 0, 0, 0]`).
pub const WASM_CORE_V1_VERSION: [u8; 4] = [0x01, 0x00, 0x00, 0x00];

/// 4-byte WASI Preview 2 Component Model binary version header (`[0x0d, 0x00, 0x01, 0x00]`).
pub const WASM_COMPONENT_VERSION: [u8; 4] = [0x0D, 0x00, 0x01, 0x00];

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
pub(super) fn run_checked_wasm_opt(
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
