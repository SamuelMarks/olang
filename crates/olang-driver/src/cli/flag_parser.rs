// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Dune, `ocamlopt`, `ocamlc`, PGO, `WebAssembly`, and PPX CLI flag parsing helpers.

use std::path::PathBuf;

use olang_codegen::{DebugInfoMode, LtoMode};
use olang_error::{
    DiagnosticColorMode, DiagnosticErrorStyle, OlangError, OlangResult, warnings::WarningFilterSet,
};
use olang_fc1::split_shell_words;
use olang_types::{
    WasmBindingsMode, WasmEhMode, WasmExecModel, WasmFiberMode, WasmOptMode, WasmPageCount,
    WasmStackBytes,
    compiler::{
        DriverOutputKind, MsvcCrtLinkage, OptimizationLevel, PgoMode, TargetArchFamily,
        TargetCpuPolicy, TargetTriple, UpperIdent,
    },
    paths::NonEmptyText,
};

use crate::{
    archive::ConfigMagicStyle,
    dep_graph::AliasDepsMode,
    mklib::{MklibDebugMode, OlangMklibCommand},
    stdlib_cache::OpaqueMode,
};

use super::{
    AbsnameMode, ArtifactExtensionStyle, BinAnnotMode, BinAnnotOccurrencesMode, CompilerDumpFlags,
    CustomRuntimeMode, DebugFlagOrigin, DriverInput, DriverPersona, DriverProbeQuery, DumpIrFlag,
    ExplicitSourceOverride, FunctionSectionsMode, KeepAsmMode, KeepDocsMode, KeepLocsMode,
    LabelsMode, LinkAllMode, LinkArtifactMode, LinkerOverride, OlangDriverArgs, OlangDriverCommand,
    PervasivesOpenMode, PieLinkMode, PrincipalTypingMode, PrintInferredIntfMode, RectypesMode,
    ShortPathsMode, StdlibLinkMode, StopAfterStage, StrictFormatsMode, StrictSequenceMode,
    SymbolStripMode, TextAnnotMode, ThreadFlagMode, UnboxedTypesPolicy, WasmDwarfSplitMode,
    WasmExportPolicy, WasmWatEmitMode, extract_persona_and_install_cmd,
};

/// Consumes a mandatory string argument following `flag`.
///
/// # Arguments
/// * `flag` - Preceding CLI flag name.
/// * `iter` - Remaining CLI argument iterator.
///
/// # Returns
/// Next argument string.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `iter` is empty.
pub(super) fn take_next_value<'a>(
    flag: &str,
    iter: &mut impl Iterator<Item = &'a String>,
) -> OlangResult<String> {
    iter.next().cloned().ok_or_else(|| OlangError::CliUsage {
        tool: "olang",
        message: format!("missing value after '{flag}'"),
    })
}

/// Parses a `u64` integer value for a CLI byte-size flag.
///
/// # Arguments
/// * `flag` - CLI flag label for diagnostics.
/// * `raw` - Raw decimal integer string.
///
/// # Returns
/// Parsed `u64` byte count.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `raw` is not a valid unsigned 64-bit integer.
fn parse_u64_cli_bytes(flag: &str, raw: &str) -> OlangResult<u64> {
    raw.parse::<u64>().map_err(|_| OlangError::CliUsage {
        tool: "olang",
        message: format!("invalid byte count '{raw}' for '{flag}'"),
    })
}

/// Maps an output-mode CLI flag to its corresponding [`DriverOutputKind`].
///
/// # Arguments
/// * `flag` - Candidate CLI flag.
///
/// # Returns
/// `Some(DriverOutputKind)` if `flag` selects an output stage, else `None`.
fn parse_output_kind_flag(flag: &str) -> Option<DriverOutputKind> {
    match flag {
        "-E" => Some(DriverOutputKind::PreprocessedSource),
        "-dump-tokens" => Some(DriverOutputKind::TokenDump),
        "-fdebug-unparse" => Some(DriverOutputKind::UnparsedSource),
        "-emit-cmi" => Some(DriverOutputKind::CompiledInterface),
        "-emit-hloml" => Some(DriverOutputKind::HlomlMlir),
        "-emit-oml" => Some(DriverOutputKind::OmlMlir),
        "-emit-llvm-dialect" => Some(DriverOutputKind::LlvmDialectMlir),
        "-emit-llvm" => Some(DriverOutputKind::LlvmIrText),
        _ => None,
    }
}

/// Parses `-march=<val>` and `-mcpu=<val>` flags into a [`TargetCpuPolicy`].
///
/// # Arguments
/// * `tok` - Raw CLI flag starting with `-march=` or `-mcpu=`.
///
/// # Returns
/// Validated [`TargetCpuPolicy`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if the CPU/architecture value is empty or unrecognized.
fn parse_cpu_policy_flag(tok: &str) -> OlangResult<TargetCpuPolicy> {
    if let Some(arch) = tok.strip_prefix("-march=") {
        return match arch {
            "native" => Ok(TargetCpuPolicy::HostNative),
            "x86-64-v3" => Ok(TargetCpuPolicy::X86_64V3Avx2Fma),
            "arm64-neon-lse" | "armv8.1-a" => Ok(TargetCpuPolicy::Arm64NeonLse),
            "wasm-relaxed-simd" => Ok(TargetCpuPolicy::WasmRelaxedSimd),
            "wasm-simd128" => Ok(TargetCpuPolicy::WasmSimd128TailCall),
            "generic" | "x86-64" => Ok(TargetCpuPolicy::GenericBaseline),
            other => Err(OlangError::CliUsage {
                tool: "olang",
                message: format!(
                    "unsupported -march value '{other}' (expected native, x86-64-v3, arm64-neon-lse, wasm-relaxed-simd, wasm-simd128, or generic)"
                ),
            }),
        };
    }
    let cpu_raw = tok.strip_prefix("-mcpu=").unwrap_or("");
    if cpu_raw == "native" {
        return Ok(TargetCpuPolicy::HostNative);
    }
    let validated = NonEmptyText::new(cpu_raw).map_err(|_| OlangError::CliUsage {
        tool: "olang",
        message: String::from("missing CPU identifier in '-mcpu='"),
    })?;
    Ok(TargetCpuPolicy::ExplicitCpu(validated))
}

/// Parses `-fprofile-generate[=<dir>]` and `-fprofile-use=<path>` into a [`PgoMode`].
///
/// # Arguments
/// * `tok` - Raw PGO CLI token.
///
/// # Returns
/// Parsed [`PgoMode`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if an `=` path value is empty.
fn parse_pgo_flag(tok: &str) -> OlangResult<PgoMode> {
    if tok == "-fprofile-generate" {
        return Ok(PgoMode::InstrumentGenerate(None));
    }
    if let Some(dir) = tok.strip_prefix("-fprofile-generate=") {
        if dir.trim().is_empty() {
            return Err(OlangError::CliUsage {
                tool: "olang",
                message: String::from("empty directory in '-fprofile-generate='"),
            });
        }
        return Ok(PgoMode::InstrumentGenerate(Some(PathBuf::from(dir))));
    }
    let prof = tok.strip_prefix("-fprofile-use=").unwrap_or("");
    if prof.trim().is_empty() {
        return Err(OlangError::CliUsage {
            tool: "olang",
            message: String::from("empty profile path in '-fprofile-use='"),
        });
    }
    Ok(PgoMode::ProfileUse(PathBuf::from(prof)))
}

/// Applies a `WebAssembly`-specific CLI flag token onto `args`.
///
/// # Arguments
/// * `tok` - Current CLI flag token.
/// * `iter` - Remaining CLI argument iterator.
/// * `args` - Mutable [`OlangDriverArgs`] accumulator.
///
/// # Returns
/// `Ok(true)` if `tok` was consumed, `Ok(false)` if not a `WebAssembly` flag.
///
/// # Errors
/// Returns [`OlangError`] on invalid `WebAssembly` flag values.
fn apply_wasm_cli_flag<'a>(
    tok: &str,
    iter: &mut impl Iterator<Item = &'a String>,
    args: &mut OlangDriverArgs,
) -> OlangResult<bool> {
    if let Some(raw) = tok
        .strip_prefix("--wasm-exec-model=")
        .or_else(|| tok.strip_prefix("-mexec-model="))
    {
        args.wasm_exec_model = Some(WasmExecModel::from_cli_value(raw)?);
    } else if tok == "--wasm-exec-model" {
        let raw = take_next_value("--wasm-exec-model", iter)?;
        args.wasm_exec_model = Some(WasmExecModel::from_cli_value(&raw)?);
    } else if apply_wasm_memory_or_export_flag(tok, iter, args)? {
        // Memory/stack/export flag applied.
    } else if tok == "--wasm-opt" {
        args.wasm_opt_mode = WasmOptMode::O3;
    } else if let Some(raw) = tok.strip_prefix("--wasm-opt=") {
        args.wasm_opt_mode = WasmOptMode::from_cli_value(raw)?;
    } else if tok == "--no-wasm-opt" {
        args.wasm_opt_mode = WasmOptMode::Disabled;
    } else if let Some(raw) = tok.strip_prefix("--wasm-effects=") {
        args.wasm_fiber_mode = WasmFiberMode::from_cli_value(raw)?;
    } else if tok == "--wasm-effects" {
        let raw = take_next_value("--wasm-effects", iter)?;
        args.wasm_fiber_mode = WasmFiberMode::from_cli_value(&raw)?;
    } else if let Some(raw) = tok.strip_prefix("--wasm-eh=") {
        args.wasm_eh_mode = WasmEhMode::from_cli_value(raw)?;
    } else if tok == "--wasm-eh" {
        let raw = take_next_value("--wasm-eh", iter)?;
        args.wasm_eh_mode = WasmEhMode::from_cli_value(&raw)?;
    } else if tok == "--wasm-relaxed-simd" {
        args.cpu_policy = TargetCpuPolicy::WasmRelaxedSimd;
    } else if tok == "--wasm-split-dwarf" {
        args.wasm_dwarf_mode = WasmDwarfSplitMode::SplitDebugFile;
    } else if matches!(tok, "--emit-js" | "--emit-bindings") {
        args.wasm_bindings_mode = args.wasm_bindings_mode.with_esm_ts();
    } else if tok == "--emit-wit" {
        args.wasm_bindings_mode = args.wasm_bindings_mode.with_wit();
    } else if tok == "--emit-wat" {
        args.wasm_wat_mode = WasmWatEmitMode::EmitWat;
    } else if let Some(dir) = tok.strip_prefix("--wasi-sysroot=") {
        set_wasi_sysroot_arg(dir, args)?;
    } else if tok == "--wasi-sysroot" {
        let dir = take_next_value("--wasi-sysroot", iter)?;
        set_wasi_sysroot_arg(&dir, args)?;
    } else {
        return Ok(false);
    }
    Ok(true)
}

/// Validates and stores `--wasi-sysroot` onto `args`.
///
/// # Arguments
/// * `raw` - Raw sysroot directory string.
/// * `args` - Mutable [`OlangDriverArgs`] accumulator.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `raw` is empty.
fn set_wasi_sysroot_arg(raw: &str, args: &mut OlangDriverArgs) -> OlangResult<()> {
    if raw.trim().is_empty() {
        return Err(OlangError::CliUsage {
            tool: "olang",
            message: String::from("empty directory in '--wasi-sysroot'"),
        });
    }
    args.wasi_sysroot = Some(PathBuf::from(raw));
    Ok(())
}

/// Applies `--wasm-initial-memory`, `--wasm-max-memory`, `--wasm-stack-size`, and `--wasm-export*` flags.
///
/// # Arguments
/// * `tok` - Current CLI flag token.
/// * `iter` - Remaining CLI argument iterator.
/// * `args` - Mutable [`OlangDriverArgs`] accumulator.
///
/// # Returns
/// `Ok(true)` if `tok` was handled, `Ok(false)` otherwise.
///
/// # Errors
/// Returns [`OlangError`] on invalid byte multiples or empty export names.
fn apply_wasm_memory_or_export_flag<'a>(
    tok: &str,
    iter: &mut impl Iterator<Item = &'a String>,
    args: &mut OlangDriverArgs,
) -> OlangResult<bool> {
    if let Some(raw) = tok.strip_prefix("--wasm-initial-memory=") {
        let b = parse_u64_cli_bytes("--wasm-initial-memory", raw)?;
        let _ = WasmPageCount::from_exact_bytes(b, TargetArchFamily::Wasm64)?;
        args.wasm_initial_memory_bytes = Some(b);
    } else if tok == "--wasm-initial-memory" {
        let raw = take_next_value("--wasm-initial-memory", iter)?;
        let b = parse_u64_cli_bytes("--wasm-initial-memory", &raw)?;
        let _ = WasmPageCount::from_exact_bytes(b, TargetArchFamily::Wasm64)?;
        args.wasm_initial_memory_bytes = Some(b);
    } else if let Some(raw) = tok.strip_prefix("--wasm-max-memory=") {
        let b = parse_u64_cli_bytes("--wasm-max-memory", raw)?;
        let _ = WasmPageCount::from_exact_bytes(b, TargetArchFamily::Wasm64)?;
        args.wasm_max_memory_bytes = Some(b);
    } else if tok == "--wasm-max-memory" {
        let raw = take_next_value("--wasm-max-memory", iter)?;
        let b = parse_u64_cli_bytes("--wasm-max-memory", &raw)?;
        let _ = WasmPageCount::from_exact_bytes(b, TargetArchFamily::Wasm64)?;
        args.wasm_max_memory_bytes = Some(b);
    } else if let Some(raw) = tok.strip_prefix("--wasm-stack-size=") {
        args.wasm_stack_bytes =
            WasmStackBytes::new(parse_u64_cli_bytes("--wasm-stack-size", raw)?)?;
    } else if tok == "--wasm-stack-size" {
        let raw = take_next_value("--wasm-stack-size", iter)?;
        args.wasm_stack_bytes =
            WasmStackBytes::new(parse_u64_cli_bytes("--wasm-stack-size", &raw)?)?;
    } else if let Some(sym) = tok.strip_prefix("--wasm-export=") {
        push_validated_wasm_export(sym, args)?;
    } else if tok == "--wasm-export" {
        let sym = take_next_value("--wasm-export", iter)?;
        push_validated_wasm_export(&sym, args)?;
    } else if tok == "--wasm-export-all" {
        args.wasm_export_policy = WasmExportPolicy::ExportAll;
    } else {
        return Ok(false);
    }
    Ok(true)
}

/// Validates and appends a `--wasm-export` symbol name onto `args.wasm_exports`.
///
/// # Arguments
/// * `sym` - Candidate export symbol string.
/// * `args` - Mutable [`OlangDriverArgs`] accumulator.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `sym` is blank.
fn push_validated_wasm_export(sym: &str, args: &mut OlangDriverArgs) -> OlangResult<()> {
    let trimmed = sym.trim();
    if trimmed.is_empty() {
        return Err(OlangError::CliUsage {
            tool: "olang",
            message: String::from("empty symbol in '--wasm-export'"),
        });
    }
    if !args.wasm_exports.iter().any(|e| e == trimmed) {
        args.wasm_exports.push(trimmed.to_owned());
    }
    Ok(())
}

/// Applies a codegen/linker optimization or target flag token onto `args`.
///
/// # Arguments
/// * `tok` - Current CLI flag token.
/// * `iter` - Remaining CLI argument iterator.
/// * `args` - Mutable [`OlangDriverArgs`] accumulator.
///
/// # Returns
/// `Ok(true)` if `tok` was consumed, `Ok(false)` if unrecognized.
///
/// # Errors
/// Returns [`OlangError`] on malformed flag values.
fn apply_extended_codegen_flag<'a>(
    tok: &str,
    iter: &mut impl Iterator<Item = &'a String>,
    args: &mut OlangDriverArgs,
) -> OlangResult<bool> {
    if tok == "--target" {
        let raw_triple = take_next_value("--target", iter)?;
        args.target_triple = Some(TargetTriple::new(raw_triple)?);
    } else if let Some(raw_triple) = tok.strip_prefix("--target=") {
        args.target_triple = Some(TargetTriple::new(raw_triple)?);
    } else if tok == "-g" {
        args.debug_info = DebugInfoMode::DwarfLineTables;
        args.debug_origin = DebugFlagOrigin::AutoFromDashG;
    } else if tok == "-gcodeview" {
        args.debug_info = DebugInfoMode::CodeViewPdb;
        args.debug_origin = DebugFlagOrigin::ExplicitMode;
    } else if tok == "-gdwarf-4" {
        args.debug_info = DebugInfoMode::DwarfLineTables;
        args.debug_origin = DebugFlagOrigin::ExplicitMode;
    } else if tok == "-s" {
        args.symbol_strip = SymbolStripMode::StripSymbols;
    } else if tok == "-flto=thin" {
        args.lto_mode = LtoMode::ThinLto;
    } else if matches!(tok, "-flto" | "-flto=full") {
        args.lto_mode = LtoMode::FullLto;
    } else if tok == "-fno-lto" {
        args.lto_mode = LtoMode::Disabled;
    } else if tok.starts_with("-march=") || tok.starts_with("-mcpu=") {
        args.cpu_policy = parse_cpu_policy_flag(tok)?;
    } else if tok == "-fprofile-generate"
        || tok.starts_with("-fprofile-generate=")
        || tok.starts_with("-fprofile-use=")
    {
        args.pgo_mode = parse_pgo_flag(tok)?;
    } else if let Some(ld_val) = tok.strip_prefix("-fuse-ld=") {
        args.linker_override = LinkerOverride::from_cli_value(ld_val)?;
    } else if let Some(crt_val) = tok.strip_prefix("-mscrt=") {
        args.msvc_crt = MsvcCrtLinkage::from_cli_value(crt_val)?;
    } else if apply_wasm_cli_flag(tok, iter, args)? {
        // WebAssembly CLI flag applied.
    } else {
        return Ok(false);
    }
    Ok(true)
}

/// Validates a dotted OCaml uppercase module path (`Foo` or `Foo.Bar`) for `-open` and `-for-pack`.
///
/// # Arguments
/// * `flag` - Originating CLI flag (`"-open"` or `"-for-pack"`).
/// * `raw` - Candidate module identifier or dotted path.
///
/// # Returns
/// Trimmed validated module path string.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `raw` is empty or any segment violates [`UpperIdent`].
fn validate_dotted_module_path(flag: &str, raw: &str) -> OlangResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(OlangError::CliUsage {
            tool: "olang",
            message: format!("empty module identifier for '{flag}'"),
        });
    }
    for seg in trimmed.split('.') {
        let _ = UpperIdent::new(seg).map_err(|_| OlangError::CliUsage {
            tool: "olang",
            message: format!("invalid OCaml module identifier '{raw}' for '{flag}'"),
        })?;
    }
    Ok(trimmed.to_owned())
}

/// Validates a non-empty path value supplied to `-impl`, `-intf`, `-cmi-file`, or `-intf-suffix`.
///
/// # Arguments
/// * `flag` - Originating CLI flag name.
/// * `raw` - Raw value string.
///
/// # Returns
/// Trimmed non-empty value slice.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `raw` is blank.
pub(super) fn require_non_empty_cli_val<'a>(flag: &str, raw: &'a str) -> OlangResult<&'a str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(OlangError::CliUsage {
            tool: "olang",
            message: format!("empty value supplied to '{flag}'"),
        });
    }
    Ok(trimmed)
}

/// Applies Dune and `ocamlfind` build-system CLI flags onto `args`.
///
/// Handles `-open`, `-opaque`, `-no-alias-deps`, `-H`, `-impl`, `-intf`, `-intf-suffix`,
/// `-cmi-file`, `-bin-annot`, `-linkall`, `-no-pie`, `-ccopt`, `-cclib`, and `-ppx`.
///
/// # Arguments
/// * `tok` - Current CLI token.
/// * `iter` - Remaining CLI argument iterator.
/// * `args` - Mutable [`OlangDriverArgs`] accumulator.
///
/// # Returns
/// `Ok(true)` if `tok` was handled, `Ok(false)` otherwise.
///
/// # Errors
/// Returns [`OlangError`] on missing values, invalid module identifiers, or malformed shell quoting.
fn apply_build_system_cli_flag<'a>(
    tok: &str,
    iter: &mut impl Iterator<Item = &'a String>,
    args: &mut OlangDriverArgs,
) -> OlangResult<bool> {
    if tok == "-open" {
        let raw = take_next_value("-open", iter)?;
        args.opened_modules
            .push(validate_dotted_module_path("-open", &raw)?);
    } else if tok == "-no-alias-deps" {
        args.alias_deps = AliasDepsMode::NoAliasDeps;
    } else if tok == "-opaque" {
        args.opaque_mode = OpaqueMode::Opaque;
    } else if tok == "-H" {
        args.hidden_include_dirs
            .push(PathBuf::from(take_next_value("-H", iter)?));
    } else if tok == "-impl" {
        let raw = take_next_value("-impl", iter)?;
        let clean = require_non_empty_cli_val("-impl", &raw)?;
        args.explicit_source_override = ExplicitSourceOverride::ExplicitImplOrIntf;
        args.inputs
            .push(DriverInput::Implementation(PathBuf::from(clean)));
    } else if tok == "-intf" {
        let raw = take_next_value("-intf", iter)?;
        let clean = require_non_empty_cli_val("-intf", &raw)?;
        args.explicit_source_override = ExplicitSourceOverride::ExplicitImplOrIntf;
        args.inputs
            .push(DriverInput::Interface(PathBuf::from(clean)));
    } else if tok == "-intf-suffix" {
        let raw = take_next_value("-intf-suffix", iter)?;
        args.intf_suffix = Some(require_non_empty_cli_val("-intf-suffix", &raw)?.to_owned());
    } else if tok == "-cmi-file" {
        let raw = take_next_value("-cmi-file", iter)?;
        args.cmi_file = Some(PathBuf::from(require_non_empty_cli_val("-cmi-file", &raw)?));
    } else if tok == "-bin-annot" {
        args.bin_annot = BinAnnotMode::EmitOcmt;
    } else if tok == "-linkall" {
        args.link_all = LinkAllMode::LinkAll;
    } else if tok == "-no-pie" {
        args.pie_mode = PieLinkMode::ExplicitNoPie;
    } else if tok == "-pie" {
        args.pie_mode = PieLinkMode::DefaultPie;
    } else if apply_c_or_ppx_passthrough_flag(tok, iter, args)? {
        // `-ccopt`, `-cclib`, `-ppx`, `-a`, `-shared`, `-pack`, `-for-pack`, `-output-obj` applied.
    } else {
        return Ok(false);
    }
    Ok(true)
}

/// Applies `-ccopt`, `-cclib`, `-ppx`, `-a`, `-shared`, `-pack`, `-for-pack`, `-output-obj`, and `-output-complete-obj`.
///
/// # Arguments
/// * `tok` - Current CLI token.
/// * `iter` - Remaining CLI argument iterator.
/// * `args` - Mutable [`OlangDriverArgs`] accumulator.
///
/// # Returns
/// `Ok(true)` if `tok` was handled, `Ok(false)` otherwise.
///
/// # Errors
/// Returns [`OlangError`] on missing values, malformed quoting, or invalid `-for-pack` module prefixes.
fn apply_c_or_ppx_passthrough_flag<'a>(
    tok: &str,
    iter: &mut impl Iterator<Item = &'a String>,
    args: &mut OlangDriverArgs,
) -> OlangResult<bool> {
    if tok == "-ccopt" {
        let raw = take_next_value("-ccopt", iter)?;
        args.ccopts.extend(split_shell_words("olang", &raw)?);
    } else if tok == "-cclib" {
        let raw = take_next_value("-cclib", iter)?;
        args.cclibs.extend(split_shell_words("olang", &raw)?);
    } else if tok == "-ppx" {
        let raw = take_next_value("-ppx", iter)?;
        let _ = split_shell_words("olang", &raw)?;
        args.ppx_cmds.push(raw);
    } else if tok == "-a" {
        args.link_artifact_mode = LinkArtifactMode::LibraryArchive;
    } else if tok == "-shared" {
        args.link_artifact_mode = LinkArtifactMode::SharedPlugin;
    } else if tok == "-pack" {
        args.link_artifact_mode = LinkArtifactMode::PackedModule;
    } else if tok == "-for-pack" {
        let raw = take_next_value("-for-pack", iter)?;
        args.for_pack_prefix = Some(validate_dotted_module_path("-for-pack", &raw)?);
    } else if tok == "-output-obj" {
        args.link_artifact_mode = LinkArtifactMode::OutputObj;
    } else if tok == "-output-complete-obj" {
        args.link_artifact_mode = LinkArtifactMode::OutputCompleteObj;
    } else if tok == "-output-complete-exe" {
        args.link_artifact_mode = LinkArtifactMode::OutputCompleteExe;
    } else if apply_dune_compat_cli_flag(tok, iter, args)? {
        // Dune / opam compatibility flag applied.
    } else {
        return Ok(false);
    }
    Ok(true)
}

/// Parses a `--cookie <key=expr>` or `-cookie <key=expr>` token into `(key, expr)`.
///
/// # Arguments
/// * `raw` - Raw `key=expr` string.
///
/// # Returns
/// Validated `(key, expr)` pair.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `=` is absent or `key` is blank.
fn parse_ppx_cookie_kv(raw: &str) -> OlangResult<(String, String)> {
    let Some((k, v)) = raw.split_once('=') else {
        return Err(OlangError::CliUsage {
            tool: "olang",
            message: format!("invalid --cookie '{raw}' (expected key=expr)"),
        });
    };
    let clean_k = k.trim();
    if clean_k.is_empty() {
        return Err(OlangError::CliUsage {
            tool: "olang",
            message: format!("empty cookie key in '{raw}'"),
        });
    }
    Ok((clean_k.to_owned(), v.trim().to_owned()))
}

/// Applies OCaml 5.5 `dune` / `opam` compatibility flags onto `args`.
///
/// Handles `-strict-sequence`, `-short-paths`, `-alert`, `-color`, `-error-style`, `-absname`,
/// `-unboxed-types`, `-rectypes`, `-nolabels`, `-principal`, `-safe-string`, `-thread`, `-custom`,
/// `-dllib`, `-dllpath`, `-annot`, `-bin-annot-occurrences`, `-stop-after`, `-dparsetree`,
/// `-dtypedtree`, `-dsource`, `-i`, `-nopervasives`, `-match-context-rows`, `-function-sections`,
/// `--ocaml-bridge`, and `--cookie`.
///
/// # Arguments
/// * `tok` - Current CLI token.
/// * `iter` - Remaining CLI argument iterator.
/// * `args` - Mutable [`OlangDriverArgs`] accumulator.
///
/// # Returns
/// `Ok(true)` if `tok` was consumed, `Ok(false)` otherwise.
///
/// # Errors
/// Returns [`OlangError`] on invalid values or missing arguments.
fn apply_dune_compat_cli_flag<'a>(
    tok: &str,
    iter: &mut impl Iterator<Item = &'a String>,
    args: &mut OlangDriverArgs,
) -> OlangResult<bool> {
    if tok == "-strict-sequence" {
        args.strict_sequence = StrictSequenceMode::Strict;
        args.warning_filters.apply_warning_spec("+10")?;
        args.warning_filters.apply_warn_error_spec("+10")?;
    } else if tok == "-no-strict-sequence" {
        args.strict_sequence = StrictSequenceMode::Relaxed;
    } else if tok == "-strict-formats" {
        args.strict_formats = StrictFormatsMode::Strict;
    } else if tok == "-no-strict-formats" {
        args.strict_formats = StrictFormatsMode::Legacy;
    } else if tok == "-short-paths" {
        args.short_paths = ShortPathsMode::ShortPaths;
    } else if tok == "-keep-locs" {
        args.keep_locs = KeepLocsMode::KeepLocs;
    } else if tok == "-no-keep-locs" {
        args.keep_locs = KeepLocsMode::StripLocs;
    } else if tok == "-keep-docs" {
        args.keep_docs = KeepDocsMode::KeepDocs;
    } else if tok == "-no-keep-docs" {
        args.keep_docs = KeepDocsMode::DropDocs;
    } else if tok == "-absname" {
        args.absname_mode = AbsnameMode::CanonicalAbsolute;
    } else if tok == "-no-absname" {
        args.absname_mode = AbsnameMode::Relative;
    } else if tok == "-unboxed-types" {
        args.unboxed_types_policy = UnboxedTypesPolicy::DefaultUnboxed;
    } else if tok == "-no-unboxed-types" {
        args.unboxed_types_policy = UnboxedTypesPolicy::ExplicitAttrOnly;
    } else if tok == "-rectypes" {
        args.rectypes_mode = RectypesMode::Equirecursive;
    } else if tok == "-nolabels" {
        args.labels_mode = LabelsMode::IgnoreLabels;
    } else if tok == "-principal" {
        args.principal_mode = PrincipalTypingMode::Principal;
    } else if tok == "-no-principal" {
        args.principal_mode = PrincipalTypingMode::Standard;
    } else if tok == "-safe-string" {
        // Default and sole string mutability mode in OCaml 5.5.
    } else if matches!(tok, "-thread" | "-vmthread") {
        args.thread_mode = ThreadFlagMode::SysthreadsEnabled;
    } else if tok == "-custom" {
        args.custom_runtime = CustomRuntimeMode::CustomEmbedded;
    } else if apply_dune_diag_or_pipeline_flag(tok, iter, args)? {
        // Diagnostic, stop-after, dump, or DLL flag applied.
    } else {
        return Ok(false);
    }
    Ok(true)
}

/// Applies diagnostic, pipeline-stage, dump, DLL, and cookie flags onto `args`.
///
/// # Arguments
/// * `tok` - Current CLI token.
/// * `iter` - Remaining CLI argument iterator.
/// * `args` - Mutable [`OlangDriverArgs`] accumulator.
///
/// # Returns
/// `Ok(true)` if consumed, `Ok(false)` otherwise.
///
/// # Errors
/// Returns [`OlangError`] on malformed option values.
fn apply_dune_diag_or_pipeline_flag<'a>(
    tok: &str,
    iter: &mut impl Iterator<Item = &'a String>,
    args: &mut OlangDriverArgs,
) -> OlangResult<bool> {
    if tok == "-alert" {
        let raw = take_next_value("-alert", iter)?;
        let clean = require_non_empty_cli_val("-alert", &raw)?.to_owned();
        if clean.starts_with("++") || clean.starts_with('@') {
            args.warning_filters.apply_warning_spec("+3")?;
            args.warning_filters.apply_warn_error_spec("+3")?;
        } else if clean.starts_with("--") || clean.starts_with('-') {
            args.warning_filters.apply_warning_spec("-3")?;
        }
        args.alert_specs.push(clean);
    } else if tok == "-color" {
        let raw = take_next_value("-color", iter)?;
        args.color_mode = DiagnosticColorMode::from_cli_value(&raw)?;
    } else if let Some(raw) = tok.strip_prefix("-color=") {
        args.color_mode = DiagnosticColorMode::from_cli_value(raw)?;
    } else if tok == "-error-style" {
        let raw = take_next_value("-error-style", iter)?;
        args.error_style = DiagnosticErrorStyle::from_cli_value(&raw)?;
    } else if let Some(raw) = tok.strip_prefix("-error-style=") {
        args.error_style = DiagnosticErrorStyle::from_cli_value(raw)?;
    } else if tok == "-dllib" {
        let raw = take_next_value("-dllib", iter)?;
        args.dllibs.extend(split_shell_words("olang", &raw)?);
    } else if tok == "-dllpath" {
        let raw = take_next_value("-dllpath", iter)?;
        args.dllpaths
            .push(PathBuf::from(require_non_empty_cli_val("-dllpath", &raw)?));
    } else if tok == "-annot" {
        args.text_annot = TextAnnotMode::EmitTextAnnot;
    } else if tok == "-bin-annot-occurrences" {
        args.bin_annot = BinAnnotMode::EmitOcmt;
        args.bin_annot_occurrences = BinAnnotOccurrencesMode::TrackOccurrences;
    } else if tok == "-stop-after" {
        let raw = take_next_value("-stop-after", iter)?;
        args.stop_after = StopAfterStage::from_cli_value(&raw)?;
    } else if tok == "-dsource" {
        args.dump_flags.source = DumpIrFlag::Enabled;
    } else if tok == "-dparsetree" {
        args.dump_flags.parsetree = DumpIrFlag::Enabled;
    } else if tok == "-dtypedtree" {
        args.dump_flags.typedtree = DumpIrFlag::Enabled;
    } else if tok == "-i" {
        args.print_inferred_intf = PrintInferredIntfMode::PrintMliToStdout;
    } else if tok == "-nopervasives" {
        args.pervasives_mode = PervasivesOpenMode::NoPervasives;
    } else if tok == "-match-context-rows" {
        let raw = take_next_value("-match-context-rows", iter)?;
        let rows =
            raw.parse::<u32>()
                .ok()
                .filter(|&n| n >= 1)
                .ok_or_else(|| OlangError::CliUsage {
                    tool: "olang",
                    message: format!("invalid -match-context-rows '{raw}' (expected integer >= 1)"),
                })?;
        args.match_context_rows = rows;
    } else if tok == "-function-sections" {
        args.function_sections = FunctionSectionsMode::Enabled;
    } else if tok == "-no-function-sections" {
        args.function_sections = FunctionSectionsMode::Disabled;
    } else if tok == "--ocaml-bridge" {
        args.config_magic_style = ConfigMagicStyle::Ocaml55Bridge;
        args.artifact_ext_style = ArtifactExtensionStyle::OcamlStandard;
    } else if matches!(tok, "--cookie" | "-cookie") {
        let raw = take_next_value(tok, iter)?;
        args.ppx_cookies.push(parse_ppx_cookie_kv(&raw)?);
    } else if let Some(raw) = tok.strip_prefix("--cookie=") {
        args.ppx_cookies.push(parse_ppx_cookie_kv(raw)?);
    } else {
        return Ok(false);
    }
    Ok(true)
}

/// Pending probe selector recorded while scanning CLI flags (`-vnum`, `-where`, `-config`, `-config-var`).
enum PendingProbe {
    /// `-vnum` probe.
    VersionNumber,
    /// `-where` probe.
    WhereStdlib,
    /// `-config` probe.
    FullConfig,
    /// `-config-var <key>` probe.
    ConfigVar(String),
}

/// Tracks whether `-c` and/or `-S` have been encountered on the command line.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct ObjectAsmFlagState {
    /// `-c` was seen.
    saw_c: bool,
    /// `-S` was seen.
    saw_s: bool,
}

/// Constructs default [`OlangDriverArgs`] prior to CLI token folding.
///
/// # Returns
/// Baseline [`OlangDriverArgs`].
fn default_driver_args() -> OlangDriverArgs {
    OlangDriverArgs {
        persona: DriverPersona::OlangNative,
        artifact_ext_style: ArtifactExtensionStyle::OlangCleanRoom,
        config_magic_style: ConfigMagicStyle::CleanRoomOlang,
        output_kind: DriverOutputKind::NativeExecutable,
        output_path: None,
        target_triple: None,
        include_dirs: Vec::new(),
        hidden_include_dirs: Vec::new(),
        opened_modules: Vec::new(),
        alias_deps: AliasDepsMode::TrackAliasDeps,
        opaque_mode: OpaqueMode::StandardCrossModule,
        intf_suffix: None,
        cmi_file: None,
        bin_annot: BinAnnotMode::Disabled,
        link_all: LinkAllMode::DefaultDeadStrip,
        pie_mode: PieLinkMode::DefaultPie,
        symbol_strip: SymbolStripMode::RetainSymbols,
        keep_asm: KeepAsmMode::Disabled,
        link_artifact_mode: LinkArtifactMode::Executable,
        for_pack_prefix: None,
        ccopts: Vec::new(),
        cclibs: Vec::new(),
        ppx_cmds: Vec::new(),
        warning_filters: WarningFilterSet::default(),
        warning_specs_ordered: Vec::new(),
        explicit_source_override: ExplicitSourceOverride::StandardExtensions,
        stdlib_mode: StdlibLinkMode::LinkStdlib,
        opt_level: OptimizationLevel::O2,
        debug_info: DebugInfoMode::Disabled,
        debug_origin: DebugFlagOrigin::ExplicitMode,
        lto_mode: LtoMode::Disabled,
        cpu_policy: TargetCpuPolicy::GenericBaseline,
        pgo_mode: PgoMode::Disabled,
        linker_override: LinkerOverride::Auto,
        msvc_crt: MsvcCrtLinkage::DynamicMd,
        wasm_exec_model: None,
        wasm_initial_memory_bytes: None,
        wasm_max_memory_bytes: None,
        wasm_stack_bytes: WasmStackBytes::default(),
        wasm_exports: Vec::new(),
        wasm_export_policy: WasmExportPolicy::ExplicitOnly,
        wasm_opt_mode: WasmOptMode::AutoByOptLevel,
        wasm_fiber_mode: WasmFiberMode::AutoDemandAsyncify,
        wasm_eh_mode: WasmEhMode::NativeWasmTag,
        wasm_dwarf_mode: WasmDwarfSplitMode::InlineSections,
        wasm_bindings_mode: WasmBindingsMode::Disabled,
        wasm_wat_mode: WasmWatEmitMode::Disabled,
        wasi_sysroot: None,
        warning_spec: None,
        warn_error_spec: None,
        preprocessor_cmd: None,
        strict_sequence: StrictSequenceMode::Relaxed,
        strict_formats: StrictFormatsMode::Strict,
        short_paths: ShortPathsMode::Standard,
        keep_locs: KeepLocsMode::KeepLocs,
        keep_docs: KeepDocsMode::DropDocs,
        alert_specs: Vec::new(),
        color_mode: DiagnosticColorMode::Auto,
        error_style: DiagnosticErrorStyle::Contextual,
        absname_mode: AbsnameMode::Relative,
        unboxed_types_policy: UnboxedTypesPolicy::ExplicitAttrOnly,
        rectypes_mode: RectypesMode::Disabled,
        labels_mode: LabelsMode::TypedLabels,
        principal_mode: PrincipalTypingMode::Standard,
        thread_mode: ThreadFlagMode::DefaultDomains,
        custom_runtime: CustomRuntimeMode::StandardNative,
        dllibs: Vec::new(),
        dllpaths: Vec::new(),
        text_annot: TextAnnotMode::Disabled,
        bin_annot_occurrences: BinAnnotOccurrencesMode::Disabled,
        stop_after: StopAfterStage::FullPipeline,
        dump_flags: CompilerDumpFlags::default(),
        print_inferred_intf: PrintInferredIntfMode::Disabled,
        pervasives_mode: PervasivesOpenMode::ImplicitStdlibOpen,
        match_context_rows: 32,
        function_sections: FunctionSectionsMode::Enabled,
        ppx_cookies: Vec::new(),
        inputs: Vec::new(),
    }
}

/// Builds baseline [`OlangDriverArgs`] used internally by `olang-mklib` when compiling `.c` or `.cmxa` units.
///
/// # Arguments
/// * `target_triple` - Optional `--target` triple.
/// * `debug_mode` - [`MklibDebugMode`] (`-g`).
/// * `ccopts` - Forwarded `-ccopt` options.
///
/// # Returns
/// Configured [`OlangDriverArgs`].
pub(crate) fn default_driver_args_for_mklib(
    target_triple: Option<TargetTriple>,
    debug_mode: MklibDebugMode,
    ccopts: Vec<String>,
) -> OlangDriverArgs {
    let mut args = default_driver_args();
    args.target_triple = target_triple;
    if debug_mode == MklibDebugMode::Enabled {
        args.debug_info = DebugInfoMode::DwarfLineTables;
        args.debug_origin = DebugFlagOrigin::AutoFromDashG;
    }
    args.ccopts = ccopts;
    args
}

/// Folds a single output-stage token (`-c`, `-S`, `-emit-*`, `-E`, etc.) preserving non-clobbering `-c -S`.
///
/// # Arguments
/// * `tok` - Current CLI token.
/// * `obj_asm` - Mutable [`ObjectAsmFlagState`] tracking `-c` + `-S` combinations.
/// * `args` - Mutable [`OlangDriverArgs`] accumulator.
///
/// # Returns
/// `true` if `tok` was an output-stage flag, `false` otherwise.
fn apply_output_stage_token(
    tok: &str,
    obj_asm: &mut ObjectAsmFlagState,
    args: &mut OlangDriverArgs,
) -> bool {
    if tok == "-c" {
        obj_asm.saw_c = true;
        args.output_kind = DriverOutputKind::NativeObject;
        if obj_asm.saw_s {
            args.keep_asm = KeepAsmMode::EmitAssemblyAlongsideObject;
        }
        return true;
    }
    if tok == "-S" {
        obj_asm.saw_s = true;
        if obj_asm.saw_c {
            args.keep_asm = KeepAsmMode::EmitAssemblyAlongsideObject;
        } else {
            args.output_kind = DriverOutputKind::NativeAssembly;
        }
        return true;
    }
    if let Some(kind) = parse_output_kind_flag(tok) {
        args.output_kind = kind;
        return true;
    }
    false
}

impl OlangDriverCommand {
    /// Parses `olang` CLI arguments (excluding `argv[0]`) under [`DriverPersona::OlangNative`].
    ///
    /// # Arguments
    /// * `raw_args` - Slice of CLI argument strings following the program name.
    ///
    /// # Returns
    /// Validated [`OlangDriverCommand`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on unknown flags, missing flag values, invalid target triples, or empty inputs.
    pub fn parse(raw_args: &[String]) -> OlangResult<Self> {
        Self::parse_with_argv0("olang", raw_args)
    }

    /// Parses CLI arguments honoring `argv0` toolchain personas (`olang`, `ocamlopt`, `ocamlopt.opt`,
    /// `olang-mklib`, `ocamlmklib`).
    ///
    /// # Arguments
    /// * `argv0` - Invoked executable name (`argv[0]`).
    /// * `raw_args` - Slice of CLI argument strings following `argv[0]`.
    ///
    /// # Returns
    /// Validated [`OlangDriverCommand`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on unknown flags, missing flag values, invalid target triples, or empty inputs.
    pub fn parse_with_argv0(argv0: &str, raw_args: &[String]) -> OlangResult<Self> {
        let (persona, install_dir, eff_args) = extract_persona_and_install_cmd(argv0, raw_args)?;
        if let Some(bin_dir) = install_dir {
            return Ok(Self::InstallOpamAliases { bin_dir });
        }
        if persona == DriverPersona::OcamlMklib {
            return Ok(Self::Mklib(Box::new(OlangMklibCommand::parse(&eff_args)?)));
        }
        if eff_args.len() == 1
            && matches!(
                eff_args.first().map(String::as_str),
                Some("-version" | "--version")
            )
        {
            return Ok(Self::ShowVersion);
        }

        let mut args = default_driver_args();
        args.persona = persona;
        if persona == DriverPersona::OcamlOpt {
            args.artifact_ext_style = ArtifactExtensionStyle::OcamlStandard;
        }
        let mut obj_asm = ObjectAsmFlagState::default();
        let mut pending_probe: Option<PendingProbe> = None;
        let mut iter = eff_args.iter();
        while let Some(tok) = iter.next() {
            if tok == "-vnum" {
                pending_probe = Some(PendingProbe::VersionNumber);
            } else if tok == "-where" {
                pending_probe = Some(PendingProbe::WhereStdlib);
            } else if tok == "-config" {
                pending_probe = Some(PendingProbe::FullConfig);
            } else if tok == "-config-var" {
                pending_probe = Some(PendingProbe::ConfigVar(take_next_value(
                    "-config-var",
                    &mut iter,
                )?));
            } else if apply_output_stage_token(tok, &mut obj_asm, &mut args) {
                // Output mode applied.
            } else if tok == "-o" {
                args.output_path = Some(PathBuf::from(take_next_value("-o", &mut iter)?));
            } else if tok == "-I" {
                args.include_dirs
                    .push(PathBuf::from(take_next_value("-I", &mut iter)?));
            } else if tok == "-nostdlib" {
                args.stdlib_mode = StdlibLinkMode::NoStdlib;
            } else if apply_extended_codegen_flag(tok, &mut iter, &mut args)?
                || apply_build_system_cli_flag(tok, &mut iter, &mut args)?
            {
                // Extended codegen, WebAssembly, or Dune build-system flag applied.
            } else if tok == "-w" {
                let spec = take_next_value("-w", &mut iter)?;
                args.warning_filters.apply_warning_spec(&spec)?;
                args.warning_specs_ordered.push(spec.clone());
                args.warning_spec = Some(spec);
            } else if tok == "-warn-error" {
                let spec = take_next_value("-warn-error", &mut iter)?;
                args.warning_filters.apply_warn_error_spec(&spec)?;
                args.warn_error_spec = Some(spec);
            } else if tok == "-pp" {
                let raw_pp = take_next_value("-pp", &mut iter)?;
                let _ = split_shell_words("olang", &raw_pp)?;
                args.preprocessor_cmd = Some(raw_pp);
            } else if tok == "-Oclassic" {
                args.opt_level = OptimizationLevel::O1;
            } else if tok.starts_with("-O") {
                args.opt_level = OptimizationLevel::from_cli_flag(tok)?;
            } else if tok.starts_with('-') {
                return Err(OlangError::CliUsage {
                    tool: "olang",
                    message: format!("unknown flag '{tok}'"),
                });
            } else {
                args.inputs.push(DriverInput::parse_with_intf_suffix(
                    tok,
                    args.intf_suffix.as_deref(),
                )?);
            }
        }

        finalize_parsed_driver_command(args, pending_probe)
    }
}

/// Finalizes probe dispatch, `-g` target adaptation, `-thread` `+threads` injection, Wasm memory bounds,
/// and non-empty input validation on `args`.
///
/// # Arguments
/// * `args` - Populated [`OlangDriverArgs`].
/// * `pending_probe` - Optional [`PendingProbe`] (`-vnum`, `-where`, `-config`, `-config-var`).
///
/// # Returns
/// Validated [`OlangDriverCommand`].
///
/// # Errors
/// Returns [`OlangError`] on invalid Wasm memory bounds or empty compilation inputs.
fn finalize_parsed_driver_command(
    mut args: OlangDriverArgs,
    pending_probe: Option<PendingProbe>,
) -> OlangResult<OlangDriverCommand> {
    if let Some(probe) = pending_probe {
        let query = match probe {
            PendingProbe::VersionNumber => DriverProbeQuery::VersionNumber,
            PendingProbe::WhereStdlib => DriverProbeQuery::WhereStdlib,
            PendingProbe::FullConfig => DriverProbeQuery::FullConfig {
                target_triple: args.target_triple,
                magic_style: args.config_magic_style,
            },
            PendingProbe::ConfigVar(key) => DriverProbeQuery::ConfigVar {
                key,
                target_triple: args.target_triple,
                magic_style: args.config_magic_style,
            },
        };
        return Ok(OlangDriverCommand::Probe(query));
    }

    if let Some(triple) = &args.target_triple
        && args.debug_origin == DebugFlagOrigin::AutoFromDashG
    {
        args.debug_info = DebugInfoMode::default_for_g_flag(triple);
    }

    if args.wasm_initial_memory_bytes.is_some() || args.wasm_max_memory_bytes.is_some() {
        let check_triple = match &args.target_triple {
            Some(t) => t.clone(),
            None => TargetTriple::new("wasm32-wasip1")?,
        };
        let _ = args.effective_wasm_memory_bounds(&check_triple)?;
    }

    if args.inputs.is_empty() {
        return Err(OlangError::CliUsage {
            tool: "olang",
            message: String::from("no input files specified"),
        });
    }

    Ok(OlangDriverCommand::Compile(Box::new(args)))
}
