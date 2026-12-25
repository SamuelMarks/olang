// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Single-unit textual, `-emit-cmi`, `-emit-hloml`/`-emit-oml`, `-emit-llvm`, `-S`, and `-c` pipelines.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use olang_codegen::{
    CodegenArtifactKind, CodegenRequest, CrossModuleInlineMode, ImportedOcmxTable,
    MlirDialectPurity, OcmxArtifactCache, OcmxSummary, SourceUnitMetadata,
};
use olang_error::{OlangError, OlangResult};
use olang_lower_hloml::{
    lower_implementation_to_hloml, lower_interface_to_hloml, lower_typed_module_with_ocmx,
};
use olang_lower_oml::{
    GcRootLoweringMode, hloml_passes::optimize_hloml, hloml_to_oml::convert_hloml_to_oml,
    lower_hloml_spec_to_llvm_dialect_with_mode, lower_hloml_spec_to_oml, oml_passes::optimize_oml,
    oml_to_llvm::convert_oml_to_llvm_in_memory,
};
use olang_mlir::{VerifiedMlirText, builder::MlirModuleSpec, raw_mlir_module};
use olang_ports::fs::FsPort;
use olang_sema::{
    SemaAliasDepsMode, SemaConfig, TypedModule, check_implementation, check_interface,
    emit_verified_cmi,
};
use olang_syntax::{
    lexer::tokenize_and_format,
    preprocess::{PreprocessConfig, preprocess_source},
    unparse::{parse_and_unparse_implementation, parse_and_unparse_interface},
};
use olang_types::{
    compiler::{
        ArtifactNamingConvention, DriverOutputKind, OptimizationLevel, TargetTriple, UpperIdent,
    },
    paths::NonEmptyText,
    span::LineNumber,
};

use crate::{
    BinAnnotMode, DriverExecution, DriverInput, DriverPorts, DriverToolchainPaths,
    ExplicitSourceOverride, KeepAsmMode, OcmtSummary, OlangDriverArgs, OpaqueMode,
    PervasivesOpenMode, StdlibLinkMode, TextAnnotMode, VirtualMliOverlayFs,
    compile_c_stub_to_object, deliver_text_output,
    dep_graph::AliasDepsMode,
    discover_packed_siblings_in_dirs, format_requested_compiler_dumps, load_source_with_filters,
    mangle_for_pack_unit_name, maybe_write_text_annot, process_unit_warnings,
    refresh_ocmx_exports_from_optimized_hloml, resolve_effective_triple,
    resolve_include_dirs_and_stdlib, resolve_virtual_mli_overlay, rewrite_mlir_spec_for_pack,
    rewrite_ocmx_exports_for_pack,
    startup::{
        append_unit_export_wrappers_in_memory_with_c_calls, collect_nested_slot_paths,
        extract_oml_c_call_arities, stackmap_symbol_for_triple,
    },
    stdlib_cache, unit_name_from_path,
};

/// Extracts `(path, SourceFlavor)` for single-source textual/interface emission modes.
///
/// # Arguments
/// * `args` - Driver CLI arguments.
///
/// # Returns
/// Pair `(source_path, SourceFlavor)`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if no `.ml` or `.mli` input was supplied.
pub(crate) fn require_single_ml_or_mli(
    args: &OlangDriverArgs,
) -> OlangResult<(&Path, SourceFlavor)> {
    for inp in &args.inputs {
        match inp {
            DriverInput::Implementation(p) => return Ok((p.as_path(), SourceFlavor::Impl)),
            DriverInput::Interface(p) => return Ok((p.as_path(), SourceFlavor::Intf)),
            DriverInput::CSource(_)
            | DriverInput::NativeObject(_)
            | DriverInput::OcamlCompiledUnit(_)
            | DriverInput::LibraryArchive(_)
            | DriverInput::WitInterface(_)
            | DriverInput::CompanionArchive(_) => {}
        }
    }
    Err(OlangError::CliUsage {
        tool: "olang",
        message: String::from("requested output mode requires a .ml or .mli source input"),
    })
}

/// Maps [`crate::dep_graph::AliasDepsMode`] to [`SemaAliasDepsMode`].
///
/// # Arguments
/// * `mode` - Driver [`crate::dep_graph::AliasDepsMode`].
///
/// # Returns
/// Corresponding [`SemaAliasDepsMode`].
pub(crate) const fn sema_alias_mode(mode: AliasDepsMode) -> SemaAliasDepsMode {
    match mode {
        AliasDepsMode::TrackAliasDeps => SemaAliasDepsMode::TrackAliasDeps,
        AliasDepsMode::NoAliasDeps => SemaAliasDepsMode::NoAliasDeps,
    }
}

/// Source unit kind selector avoiding raw `bool` flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SourceFlavor {
    /// `.ml` implementation unit.
    Impl,
    /// `.mli` interface unit.
    Intf,
}

/// Appends root module names from `args.opened_modules` (`-open <Module>`) excluding `self_unit`.
///
/// # Arguments
/// * `self_unit` - Capitalized name of the compilation unit being compiled.
/// * `args` - Driver CLI configuration.
/// * `deps` - Mutable dependency/seed module set.
pub(crate) fn insert_opened_module_roots(
    self_unit: &str,
    args: &OlangDriverArgs,
    deps: &mut BTreeSet<String>,
) {
    for opened in &args.opened_modules {
        let root = opened.split('.').next().unwrap_or(opened.as_str());
        if root != self_unit {
            deps.insert(root.to_owned());
        }
    }
}

/// Builds the synthesized prelude prefix (`[@@@ocaml.warning ...]`, `open Stdlib`, and `-open <Module>`).
///
/// # Arguments
/// * `self_unit` - Capitalized name of the unit being compiled.
/// * `flavor` - [`SourceFlavor`] (`Impl` vs `Intf`).
/// * `args` - Driver CLI configuration.
/// * `inc_dirs` - Active `.ocmi` search directories.
/// * `fs` - [`FsPort`] used to check for `stdlib.ocmi`.
///
/// # Returns
/// Synthesized prelude lines (empty when no implicit opens or `-w` attributes apply).
fn build_driver_prelude_lines(
    self_unit: &str,
    flavor: SourceFlavor,
    args: &OlangDriverArgs,
    inc_dirs: &[PathBuf],
    fs: &dyn FsPort,
) -> String {
    let term = match flavor {
        SourceFlavor::Impl => ";;",
        SourceFlavor::Intf => "",
    };
    let mut prefix = String::new();
    for w_spec in &args.warning_specs_ordered {
        let sema_spec = w_spec.replace('@', "+").replace('"', "");
        let _ = writeln!(prefix, "[@@@ocaml.warning \"{sema_spec}\"]{term}");
    }
    if args.stdlib_mode == StdlibLinkMode::LinkStdlib
        && args.pervasives_mode == PervasivesOpenMode::ImplicitStdlibOpen
        && inc_dirs
            .iter()
            .any(|d| fs.exists(&d.join("stdlib.ocmi")) || fs.exists(&d.join("stdlib.cmi")))
    {
        let _ = writeln!(prefix, "open Stdlib{term}");
    }
    for m in &args.opened_modules {
        if m != self_unit {
            let _ = writeln!(prefix, "open {m}{term}");
        }
    }
    prefix
}

/// Prepends `[@@@ocaml.warning ...]`, `open Stdlib`, and repeatable `-open <Module>` items while preserving
/// `# 1 "<path>"` line locations.
///
/// # Arguments
/// * `src_path` - Source `.ml` or `.mli` path.
/// * `source` - Loaded UTF-8 source text.
/// * `flavor` - [`SourceFlavor`].
/// * `args` - Driver CLI configuration.
/// * `inc_dirs` - Active `-I` `.ocmi` search directories.
/// * `fs` - [`FsPort`] used to check for `stdlib.ocmi`.
///
/// # Returns
/// Source text with implicit pervasive `open Stdlib` and `-open` directives.
pub(crate) fn with_implicit_stdlib_open(
    src_path: &Path,
    source: &str,
    flavor: SourceFlavor,
    args: &OlangDriverArgs,
    inc_dirs: &[PathBuf],
    fs: &dyn FsPort,
) -> String {
    let self_unit = unit_name_from_path(src_path).unwrap_or_default();
    let prefix = build_driver_prelude_lines(&self_unit, flavor, args, inc_dirs, fs);
    if prefix.is_empty() {
        return source.to_owned();
    }
    let clean_path = src_path.display().to_string().replace('"', "");
    format!("{prefix}# 1 \"{clean_path}\"\n{source}")
}

/// Executes `-E`, `-dump-tokens`, `-fdebug-unparse`, `-emit-cmi`, `-emit-hloml`, `-emit-oml`, and `-emit-llvm-dialect`.
///
/// # Arguments
/// * `args` - Driver CLI configuration.
/// * `toolchain` - Optional [`DriverToolchainPaths`].
/// * `ports` - Mutable [`DriverPorts`].
///
/// # Returns
/// [`DriverExecution`].
///
/// # Errors
/// Returns [`OlangError`] on frontend or MLIR lowering failure.
pub(crate) fn run_textual_or_cmi_mode(
    args: &OlangDriverArgs,
    toolchain: Option<&DriverToolchainPaths>,
    ports: &mut DriverPorts<'_>,
) -> OlangResult<DriverExecution> {
    let (src_path, flavor) = require_single_ml_or_mli(args)?;
    let source = load_source_with_filters(src_path, flavor, args, ports.fs, ports.runner)?;

    match args.output_kind {
        DriverOutputKind::PreprocessedSource => {
            let pp = preprocess_source(src_path, &source, &PreprocessConfig::default(), None)?;
            return deliver_text_output(
                args.output_path.as_deref(),
                pp.text,
                String::new(),
                ports.fs,
            );
        }
        DriverOutputKind::TokenDump => {
            let tok = tokenize_and_format(src_path, &source)?;
            return deliver_text_output(args.output_path.as_deref(), tok, String::new(), ports.fs);
        }
        DriverOutputKind::UnparsedSource => {
            let unparsed = match flavor {
                SourceFlavor::Impl => parse_and_unparse_implementation(src_path, &source)?,
                SourceFlavor::Intf => parse_and_unparse_interface(src_path, &source)?,
            };
            return deliver_text_output(
                args.output_path.as_deref(),
                unparsed,
                String::new(),
                ports.fs,
            );
        }
        DriverOutputKind::CompiledInterface
        | DriverOutputKind::HlomlMlir
        | DriverOutputKind::OmlMlir
        | DriverOutputKind::LlvmDialectMlir
        | DriverOutputKind::LlvmIrText
        | DriverOutputKind::NativeAssembly
        | DriverOutputKind::NativeObject
        | DriverOutputKind::NativeExecutable => {}
    }

    run_sema_or_mlir_text_mode(args, src_path, &source, flavor, toolchain, ports)
}

/// Executes `-emit-cmi`, `-emit-hloml`, `-emit-oml`, and `-emit-llvm-dialect` after syntax loading.
///
/// # Arguments
/// * `args` - Driver CLI configuration.
/// * `src_path` - Source `.ml` or `.mli` path.
/// * `source` - Preprocessed UTF-8 source text.
/// * `flavor` - [`SourceFlavor`].
/// * `toolchain` - Optional [`DriverToolchainPaths`].
/// * `ports` - Mutable [`DriverPorts`].
///
/// # Returns
/// [`DriverExecution`].
///
/// # Errors
/// Returns [`OlangError`] on semantic or MLIR lowering failure.
fn run_sema_or_mlir_text_mode(
    args: &OlangDriverArgs,
    src_path: &Path,
    source: &str,
    flavor: SourceFlavor,
    toolchain: Option<&DriverToolchainPaths>,
    ports: &mut DriverPorts<'_>,
) -> OlangResult<DriverExecution> {
    let mut refs = match flavor {
        SourceFlavor::Impl => {
            stdlib_cache::extract_unit_stdlib_refs_ml_with_mode(src_path, source, args.alias_deps)?
        }
        SourceFlavor::Intf => {
            stdlib_cache::extract_unit_stdlib_refs_mli_with_mode(src_path, source, args.alias_deps)?
        }
    };
    let self_unit = unit_name_from_path(src_path).unwrap_or_default();
    insert_opened_module_roots(&self_unit, args, &mut refs);
    let (inc_dirs, _) = resolve_include_dirs_and_stdlib(args, &refs, toolchain, ports)?;
    let effective_src =
        with_implicit_stdlib_open(src_path, source, flavor, args, &inc_dirs, ports.fs);
    let sema_cfg = SemaConfig {
        include_dirs: inc_dirs,
        emit_ocmi_output: (args.output_kind == DriverOutputKind::CompiledInterface)
            .then(|| args.output_path.clone())
            .flatten(),
        alias_deps: sema_alias_mode(args.alias_deps),
        ..SemaConfig::default()
    };

    if args.output_kind == DriverOutputKind::CompiledInterface {
        let typed = typecheck_by_flavor_with_args(
            src_path,
            src_path,
            &effective_src,
            flavor,
            args,
            &sema_cfg,
            ports.fs,
        )?;
        let warn_s = process_unit_warnings(&typed.warnings, args, src_path)?;
        let mut cmi_txt = emit_verified_cmi(&typed, src_path, &sema_cfg, Some(ports.fs))?;
        if args.bin_annot == BinAnnotMode::EmitOcmt
            && let Some(ref cmi_dest) = sema_cfg.emit_ocmi_output
        {
            let cmt_ext = match flavor {
                SourceFlavor::Impl => args.artifact_ext_style.cmt_impl_ext(),
                SourceFlavor::Intf => args.artifact_ext_style.cmt_intf_ext(),
            };
            OcmtSummary::from_typed_module(&typed, src_path)
                .write_to_fs(ports.fs, &cmi_dest.with_extension(cmt_ext))?;
        }
        cmi_txt.push('\n');
        return Ok(DriverExecution {
            stdout: cmi_txt,
            stderr: warn_s,
        });
    }

    if args.output_kind == DriverOutputKind::HlomlMlir {
        let (verified, warnings) = match flavor {
            SourceFlavor::Impl => lower_implementation_to_hloml(
                src_path,
                &effective_src,
                &sema_cfg,
                Some(ports.fs),
                ports.mlir_backend,
            )?,
            SourceFlavor::Intf => lower_interface_to_hloml(
                src_path,
                &effective_src,
                &sema_cfg,
                Some(ports.fs),
                ports.mlir_backend,
            )?,
        };
        let warn_s = process_unit_warnings(&warnings, args, src_path)?;
        return deliver_text_output(
            args.output_path.as_deref(),
            verified.as_str().to_owned(),
            warn_s,
            ports.fs,
        );
    }

    emit_oml_or_llvm_dialect_text(args, src_path, &effective_src, flavor, &sema_cfg, ports)
}

/// Lowers and delivers textual `-emit-oml` or `-emit-llvm-dialect` MLIR output.
///
/// # Arguments
/// * `args` - Driver CLI configuration.
/// * `src_path` - Source `.ml` or `.mli` path.
/// * `effective_src` - Preprocessed UTF-8 source text with implicit opens.
/// * `flavor` - [`SourceFlavor`].
/// * `sema_cfg` - [`SemaConfig`].
/// * `ports` - Mutable [`DriverPorts`].
///
/// # Returns
/// [`DriverExecution`].
///
/// # Errors
/// Returns [`OlangError`] on semantic or MLIR lowering failure.
fn emit_oml_or_llvm_dialect_text(
    args: &OlangDriverArgs,
    src_path: &Path,
    effective_src: &str,
    flavor: SourceFlavor,
    sema_cfg: &SemaConfig,
    ports: &mut DriverPorts<'_>,
) -> OlangResult<DriverExecution> {
    let typed = typecheck_by_flavor_with_args(
        src_path,
        src_path,
        effective_src,
        flavor,
        args,
        sema_cfg,
        ports.fs,
    )?;
    let warn_s = process_unit_warnings(&typed.warnings, args, src_path)?;
    let effective_triple = resolve_effective_triple(args, ports.llvm_target).ok();
    let referenced_units: BTreeSet<String> = typed.external_modules.keys().cloned().collect();
    let ocmx_cache = OcmxArtifactCache::new();
    let imported = match args.opaque_mode {
        OpaqueMode::Opaque => ImportedOcmxTable::default(),
        OpaqueMode::StandardCrossModule => ocmx_cache.load_referenced_units(
            &sema_cfg.include_dirs,
            &referenced_units,
            ports.fs,
            effective_triple.as_ref(),
            CrossModuleInlineMode::from_opt_level(args.opt_level),
        )?,
    };
    let (hloml_spec, _) = lower_typed_module_with_ocmx(&typed, &imported)?;
    let verified = if args.output_kind == DriverOutputKind::OmlMlir {
        lower_hloml_spec_to_oml(&typed.unit_name, &hloml_spec, ports.mlir_backend)?
    } else {
        let gc_mode = effective_triple.as_ref().map_or(
            GcRootLoweringMode::StatepointStackmaps,
            GcRootLoweringMode::default_for_target,
        );
        lower_hloml_spec_to_llvm_dialect_with_mode(
            &typed.unit_name,
            &hloml_spec,
            gc_mode,
            ports.mlir_backend,
        )?
    };
    deliver_text_output(
        args.output_path.as_deref(),
        verified.as_str().to_owned(),
        warn_s,
        ports.fs,
    )
}

/// Type-checks `logical_path` (backed by `raw_path` for `-cmi-file` / `-intf-suffix` overlays) as `.ml` or `.mli`.
///
/// # Arguments
/// * `logical_path` - Logical `.ml` or `.mli` path naming the unit.
/// * `raw_path` - Physical input path on `fs`.
/// * `source` - UTF-8 source text.
/// * `flavor` - [`SourceFlavor`].
/// * `args` - Driver CLI configuration (`-cmi-file`, `-intf-suffix`).
/// * `sema_cfg` - [`SemaConfig`].
/// * `fs` - [`FsPort`].
///
/// # Returns
/// Elaborated [`TypedModule`].
///
/// # Errors
/// Returns [`OlangError`] on frontend or semantic failure.
pub(crate) fn typecheck_by_flavor_with_args(
    logical_path: &Path,
    raw_path: &Path,
    source: &str,
    flavor: SourceFlavor,
    args: &OlangDriverArgs,
    sema_cfg: &SemaConfig,
    fs: &dyn FsPort,
) -> OlangResult<TypedModule> {
    match flavor {
        SourceFlavor::Intf => check_interface(logical_path, source, sema_cfg, Some(fs)),
        SourceFlavor::Impl => {
            let self_unit = unit_name_from_path(logical_path).unwrap_or_default();
            let intf_prelude = build_driver_prelude_lines(
                &self_unit,
                SourceFlavor::Intf,
                args,
                &sema_cfg.include_dirs,
                fs,
            );
            if let Some((v_mli, v_text)) =
                resolve_virtual_mli_overlay(logical_path, raw_path, args, &intf_prelude, fs)?
            {
                let mut eff_cfg = sema_cfg.clone();
                if eff_cfg.include_dirs.is_empty() {
                    let dot_dir = Path::new(".");
                    let parent_dir = logical_path
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .unwrap_or(dot_dir);
                    eff_cfg.include_dirs.push(parent_dir.to_path_buf());
                }
                let overlay = VirtualMliOverlayFs::new(fs, v_mli, v_text);
                check_implementation(logical_path, source, &eff_cfg, Some(&overlay))
            } else {
                check_implementation(logical_path, source, sema_cfg, Some(fs))
            }
        }
    }
}

/// Executes `-emit-llvm` (`.ll`), `-S` (`.s`/`.asm`), and `-c` (`.o`/`.obj` / `.ocmi` separate compilation).
///
/// # Arguments
/// * `args` - Driver CLI configuration.
/// * `toolchain` - Optional [`DriverToolchainPaths`].
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Returns
/// [`DriverExecution`].
///
/// # Errors
/// Returns [`OlangError`] on frontend, C compilation, or LLVM codegen failure.
pub(crate) fn run_single_codegen_mode(
    args: &OlangDriverArgs,
    toolchain: Option<&DriverToolchainPaths>,
    ports: &DriverPorts<'_>,
) -> OlangResult<DriverExecution> {
    if args.output_kind == DriverOutputKind::NativeObject
        && let Some(DriverInput::CSource(c_path)) = args.inputs.first()
    {
        let triple = resolve_effective_triple(args, ports.llvm_target)?;
        let naming = ArtifactNamingConvention::for_object_format(triple.object_format());
        let out_obj = args
            .output_path
            .clone()
            .unwrap_or_else(|| c_path.with_extension(naming.object_extension()));
        compile_c_stub_to_object(c_path, &out_obj, args, &triple, toolchain, ports.runner)?;
        return Ok(DriverExecution::default());
    }

    let (src_path, flavor) = require_single_ml_or_mli(args)?;
    let source = load_source_with_filters(src_path, flavor, args, ports.fs, ports.runner)?;
    let out_is_cmx = args
        .output_path
        .as_ref()
        .and_then(|p| p.extension())
        .is_some_and(|e| e.eq_ignore_ascii_case("cmx") || e.eq_ignore_ascii_case("ocmx"));
    let logical_path = if args.output_kind == DriverOutputKind::NativeObject
        && (args.explicit_source_override == ExplicitSourceOverride::ExplicitImplOrIntf
            || out_is_cmx)
    {
        args.output_path.as_ref().map_or_else(
            || src_path.to_path_buf(),
            |op| {
                op.with_extension(match flavor {
                    SourceFlavor::Impl => "ml",
                    SourceFlavor::Intf => "mli",
                })
            },
        )
    } else {
        src_path.to_path_buf()
    };
    let mut refs = match flavor {
        SourceFlavor::Impl => stdlib_cache::extract_unit_stdlib_refs_ml_with_mode(
            &logical_path,
            &source,
            args.alias_deps,
        )?,
        SourceFlavor::Intf => stdlib_cache::extract_unit_stdlib_refs_mli_with_mode(
            &logical_path,
            &source,
            args.alias_deps,
        )?,
    };
    let cap = unit_name_from_path(&logical_path)?;
    insert_opened_module_roots(&cap, args, &mut refs);
    let (inc_dirs, _) = resolve_include_dirs_and_stdlib(args, &refs, toolchain, ports)?;
    let effective_src =
        with_implicit_stdlib_open(&logical_path, &source, flavor, args, &inc_dirs, ports.fs);
    let dot_dir = Path::new(".");
    let default_cmi = logical_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(dot_dir)
        .join(format!(
            "{}.{}",
            cap.to_ascii_lowercase(),
            args.artifact_ext_style.cmi_ext()
        ));

    if flavor == SourceFlavor::Intf && args.output_kind == DriverOutputKind::NativeObject {
        return emit_single_intf_cmi_artifact(
            args,
            (src_path, &logical_path),
            (&source, &effective_src),
            inc_dirs,
            default_cmi,
            ports.fs,
        );
    }

    emit_single_unit_llvm_artifact(
        args,
        (src_path, &logical_path),
        &effective_src,
        flavor,
        inc_dirs,
        &default_cmi,
        ports,
    )
}

/// Type-checks a single `.mli` interface under `-c` and emits `.cmi`/`.ocmi` + optional `.cmti`/`.annot`.
///
/// # Arguments
/// * `args` - Driver CLI configuration.
/// * `src_paths` - `(raw_src_path, logical_path)` pair.
/// * `sources` - `(raw_source, effective_src)` pair.
/// * `inc_dirs` - Resolved `-I` directories.
/// * `default_cmi` - Default `.cmi`/`.ocmi` destination path.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// [`DriverExecution`] carrying warnings and optional compiler dumps.
///
/// # Errors
/// Returns [`OlangError`] on interface typechecking or serialization failure.
fn emit_single_intf_cmi_artifact(
    args: &OlangDriverArgs,
    src_paths: (&Path, &Path),
    sources: (&str, &str),
    inc_dirs: Vec<PathBuf>,
    default_cmi: PathBuf,
    fs: &dyn FsPort,
) -> OlangResult<DriverExecution> {
    let (src_path, logical_path) = src_paths;
    let (source, effective_src) = sources;
    let cmi_dest = args.output_path.clone().unwrap_or(default_cmi);
    let sema_cfg = SemaConfig {
        include_dirs: inc_dirs,
        emit_ocmi_output: Some(cmi_dest.clone()),
        alias_deps: sema_alias_mode(args.alias_deps),
        ..SemaConfig::default()
    };
    let typed = check_interface(logical_path, effective_src, &sema_cfg, Some(fs))?;
    let mut warn_s = process_unit_warnings(&typed.warnings, args, src_path)?;
    let _ = emit_verified_cmi(&typed, logical_path, &sema_cfg, Some(fs))?;
    if args.bin_annot == BinAnnotMode::EmitOcmt {
        OcmtSummary::from_typed_module(&typed, src_path).write_to_fs(
            fs,
            &cmi_dest.with_extension(args.artifact_ext_style.cmt_intf_ext()),
        )?;
    }
    maybe_write_text_annot(args, &cmi_dest, &typed, fs)?;
    warn_s.push_str(&format_requested_compiler_dumps(
        args,
        src_path,
        source,
        SourceFlavor::Intf,
        Some(&typed),
    )?);
    Ok(DriverExecution {
        stdout: String::new(),
        stderr: warn_s,
    })
}

/// Maps [`DriverOutputKind`] to [`CodegenArtifactKind`] for single-unit LLVM codegen.
///
/// # Arguments
/// * `kind` - Requested [`DriverOutputKind`].
///
/// # Returns
/// Corresponding [`CodegenArtifactKind`].
const fn codegen_artifact_for_driver_output(kind: DriverOutputKind) -> CodegenArtifactKind {
    match kind {
        DriverOutputKind::LlvmIrText => CodegenArtifactKind::LlvmIrText,
        DriverOutputKind::NativeAssembly => CodegenArtifactKind::TargetAssembly,
        DriverOutputKind::PreprocessedSource
        | DriverOutputKind::TokenDump
        | DriverOutputKind::UnparsedSource
        | DriverOutputKind::CompiledInterface
        | DriverOutputKind::HlomlMlir
        | DriverOutputKind::OmlMlir
        | DriverOutputKind::LlvmDialectMlir
        | DriverOutputKind::NativeObject
        | DriverOutputKind::NativeExecutable => CodegenArtifactKind::NativeObject,
    }
}
/// Persists `.ocmi`/`.cmi`, `.ocmt`/`.cmt` (`-bin-annot`), `.annot`, and `.ocmx`/`.cmx` summaries during `-c`.
///
/// # Arguments
/// * `args` - Driver CLI configuration.
/// * `paths` - `(raw_src_path, logical_src_path, default_cmi)` paths.
/// * `typed` - Elaborated [`TypedModule`].
/// * `unit_target` - `(effective_unit_name, sema_cfg, triple)` metadata tuple.
/// * `ocmx_exports` - Exported `.ocmx` direct-call symbols.
/// * `fs` - [`FsPort`] implementation.
///
/// # Errors
/// Returns [`OlangError`] on `.ocmi`, `.ocmt`, or `.ocmx` serialization/write failure.
fn persist_single_unit_sidecar_artifacts(
    args: &OlangDriverArgs,
    paths: (&Path, &Path, &Path),
    typed: &TypedModule,
    unit_target: (&str, &SemaConfig, &TargetTriple),
    ocmx_exports: Vec<olang_codegen::OcmxExportSymbol>,
    fs: &dyn FsPort,
) -> OlangResult<()> {
    let (raw_src_path, logical_src_path, default_cmi) = paths;
    let (effective_unit_name, sema_cfg, triple) = unit_target;
    if sema_cfg.emit_ocmi_output.is_some() {
        let _ = emit_verified_cmi(typed, logical_src_path, sema_cfg, Some(fs))?;
    }
    if args.bin_annot == BinAnnotMode::EmitOcmt {
        OcmtSummary::from_typed_module(typed, raw_src_path).write_to_fs(
            fs,
            &default_cmi.with_extension(args.artifact_ext_style.cmt_impl_ext()),
        )?;
    }
    maybe_write_text_annot(args, default_cmi, typed, fs)?;
    if args.output_kind == DriverOutputKind::NativeObject {
        let summary = OcmxSummary::from_exports(
            UpperIdent::new(effective_unit_name.to_owned())?,
            triple.clone(),
            args.opt_level,
            ocmx_exports,
        );
        let default_ocmx = default_cmi.with_extension(args.artifact_ext_style.cmx_ext());
        summary.write_to_fs(fs, &default_ocmx)?;
        if let Some(ref out_p) = args.output_path
            && out_p
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("cmx") || e.eq_ignore_ascii_case("ocmx"))
        {
            summary.write_to_fs(fs, out_p)?;
        }
    }
    Ok(())
}

/// Lowers and emits `.ll`, `.s`/`.asm`, or `.o`/`.obj` (plus optional `-c -S` assembly) for a single unit.
///
/// # Arguments
/// * `args` - Driver CLI configuration.
/// * `src_paths` - `(raw_src_path, logical_src_path)` pair.
/// * `source` - UTF-8 source text.
/// * `flavor` - [`SourceFlavor`].
/// * `inc_dirs` - Resolved `-I` search directories.
/// * `default_cmi` - Companion `.ocmi`/`.cmi` path for `-c`.
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Returns
/// [`DriverExecution`].
///
/// # Errors
/// Returns [`OlangError`] on lowering or LLVM codegen failure.
fn emit_single_unit_llvm_artifact(
    args: &OlangDriverArgs,
    src_paths: (&Path, &Path),
    source: &str,
    flavor: SourceFlavor,
    inc_dirs: Vec<PathBuf>,
    default_cmi: &Path,
    ports: &DriverPorts<'_>,
) -> OlangResult<DriverExecution> {
    let (raw_src_path, logical_src_path) = src_paths;
    let sema_cfg = SemaConfig {
        include_dirs: inc_dirs,
        emit_ocmi_output: (args.output_kind == DriverOutputKind::NativeObject
            && args.cmi_file.is_none())
        .then(|| default_cmi.to_path_buf()),
        alias_deps: sema_alias_mode(args.alias_deps),
        ..SemaConfig::default()
    };
    let typed = typecheck_by_flavor_with_args(
        logical_src_path,
        raw_src_path,
        source,
        flavor,
        args,
        &sema_cfg,
        ports.fs,
    )?;
    let mut warn_s = process_unit_warnings(&typed.warnings, args, raw_src_path)?;
    warn_s.push_str(&format_requested_compiler_dumps(
        args,
        raw_src_path,
        source,
        flavor,
        Some(&typed),
    )?);
    let triple = resolve_effective_triple(args, ports.llvm_target)?;
    let referenced_units: BTreeSet<String> = typed.external_modules.keys().cloned().collect();
    let ocmx_cache = OcmxArtifactCache::new();
    let imported = match args.opaque_mode {
        OpaqueMode::Opaque => ImportedOcmxTable::default(),
        OpaqueMode::StandardCrossModule => ocmx_cache.load_referenced_units(
            &sema_cfg.include_dirs,
            &referenced_units,
            ports.fs,
            Some(&triple),
            CrossModuleInlineMode::from_opt_level(args.opt_level),
        )?,
    };
    let effective_unit_name = args.for_pack_prefix.as_deref().map_or_else(
        || typed.unit_name.clone(),
        |pfx| mangle_for_pack_unit_name(pfx, &typed.unit_name),
    );
    let oml_spec = lower_single_unit_and_persist_sidecars(
        args,
        (raw_src_path, logical_src_path, default_cmi),
        (&typed, &effective_unit_name, &referenced_units),
        (&sema_cfg, &imported, &triple),
        ports.fs,
    )?;
    let gc_mode = GcRootLoweringMode::default_for_target(&triple);
    let base_mod = convert_oml_to_llvm_in_memory(
        &effective_unit_name,
        &oml_spec,
        gc_mode,
        ports.mlir_session,
    )?;
    let slot_paths = collect_nested_slot_paths(&typed.sig_body, &typed.arena);
    let final_mod = if flavor == SourceFlavor::Impl {
        let c_calls = extract_oml_c_call_arities(&oml_spec);
        append_unit_export_wrappers_in_memory_with_c_calls(
            ports.mlir_session,
            base_mod,
            &effective_unit_name,
            (&slot_paths, &c_calls),
            gc_mode,
            stackmap_symbol_for_triple(&triple),
        )?
    } else {
        base_mod
    };

    write_single_unit_llvm_outputs(
        args,
        (raw_src_path, logical_src_path),
        &effective_unit_name,
        &final_mod,
        triple,
        ports,
    )?;
    Ok(DriverExecution {
        stdout: String::new(),
        stderr: warn_s,
    })
}

/// Lowers `typed` to optimized `oml` (applying `-for-pack` mangling when requested) and writes sidecars.
///
/// # Arguments
/// * `args` - [`OlangDriverArgs`].
/// * `paths` - `(raw_src_path, logical_src_path, default_cmi)` paths.
/// * `unit_ctx` - `(typed, effective_unit_name, referenced_units)` tuple.
/// * `sema_and_ocmx` - `(sema_cfg, imported, triple)` tuple.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Optimized `oml` [`MlirModuleSpec`].
///
/// # Errors
/// Returns [`OlangError`] on lowering or sidecar serialization failure.
fn lower_single_unit_and_persist_sidecars(
    args: &OlangDriverArgs,
    paths: (&Path, &Path, &Path),
    unit_ctx: (&TypedModule, &str, &BTreeSet<String>),
    sema_and_ocmx: (&SemaConfig, &ImportedOcmxTable, &TargetTriple),
    fs: &dyn FsPort,
) -> OlangResult<MlirModuleSpec> {
    let (typed, effective_unit_name, referenced_units) = unit_ctx;
    let (sema_cfg, imported, triple) = sema_and_ocmx;
    let (raw_hloml, mut ocmx_exports) = lower_typed_module_with_ocmx(typed, imported)?;
    let hloml_spec = if args.opt_level == OptimizationLevel::O0 {
        raw_hloml
    } else {
        optimize_hloml(&raw_hloml)
    };
    if args.opaque_mode == OpaqueMode::Opaque {
        ocmx_exports.clear();
    } else {
        refresh_ocmx_exports_from_optimized_hloml(&hloml_spec, &mut ocmx_exports);
    }
    let raw_oml = convert_hloml_to_oml(&hloml_spec)?;
    let mut oml_spec = if args.opt_level == OptimizationLevel::O0 {
        raw_oml
    } else {
        optimize_oml(&raw_oml)
    };
    if let Some(ref pack_pfx) = args.for_pack_prefix {
        let sibs = discover_packed_siblings_in_dirs(
            pack_pfx,
            referenced_units,
            &sema_cfg.include_dirs,
            fs,
        );
        let sib_pairs: Vec<(String, String)> = sibs
            .into_iter()
            .map(|s| {
                let m = mangle_for_pack_unit_name(pack_pfx, &s);
                (s, m)
            })
            .collect();
        rewrite_mlir_spec_for_pack(
            &mut oml_spec,
            &typed.unit_name,
            effective_unit_name,
            &sib_pairs,
        );
        rewrite_ocmx_exports_for_pack(&mut ocmx_exports, &typed.unit_name, effective_unit_name);
    }
    if args.output_kind == DriverOutputKind::NativeObject
        || args.bin_annot == BinAnnotMode::EmitOcmt
        || args.text_annot == TextAnnotMode::EmitTextAnnot
    {
        persist_single_unit_sidecar_artifacts(
            args,
            paths,
            typed,
            (effective_unit_name, sema_cfg, triple),
            ocmx_exports,
            fs,
        )?;
    }
    Ok(oml_spec)
}

/// Translates `final_mod` to LLVM IR / assembly / object code and writes `-o` (plus `-c -S` companion `.s`).
///
/// # Arguments
/// * `args` - Driver CLI configuration.
/// * `src_paths` - `(raw_src_path, logical_src_path)` pair.
/// * `unit_name` - Capitalized OCaml unit name.
/// * `final_mod` - Verified in-memory MLIR `llvm`-dialect module.
/// * `triple` - Target [`TargetTriple`].
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Errors
/// Returns [`OlangError`] on LLVM codegen or filesystem write failure.
fn write_single_unit_llvm_outputs(
    args: &OlangDriverArgs,
    src_paths: (&Path, &Path),
    unit_name: &str,
    final_mod: &olang_mlir::InMemoryModule<'_>,
    triple: TargetTriple,
    ports: &DriverPorts<'_>,
) -> OlangResult<()> {
    let (raw_src_path, logical_src_path) = src_paths;
    let artifact_kind = codegen_artifact_for_driver_output(args.output_kind);
    let src_name = raw_src_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("unit.ml");
    let dot_dir = Path::new(".");
    let meta = SourceUnitMetadata::new(
        NonEmptyText::new(unit_name)?,
        NonEmptyText::new(src_name)?,
        raw_src_path.parent().unwrap_or(dot_dir),
        LineNumber::ONE,
    );
    let obj_fmt = triple.object_format();
    let effective_dbg = args.effective_debug_info(&triple);
    let req = CodegenRequest::new(triple, args.opt_level, artifact_kind, meta)
        .with_debug_info(effective_dbg)
        .with_lto_mode(args.lto_mode)
        .with_cpu_policy(args.cpu_policy.clone())
        .with_pgo_mode(args.pgo_mode.clone());
    let mock_fallback = VerifiedMlirText::new(String::new());
    let ext_str = artifact_kind.file_extension_for_format(obj_fmt);
    let dest = match &args.output_path {
        Some(op)
            if op.extension().is_some_and(|e| {
                e.eq_ignore_ascii_case("cmx") || e.eq_ignore_ascii_case("ocmx")
            }) =>
        {
            op.with_extension(ext_str)
        }
        Some(op) => op.clone(),
        None => logical_src_path.with_extension(ext_str),
    };
    if args.output_kind == DriverOutputKind::NativeObject
        && args.keep_asm == KeepAsmMode::EmitAssemblyAlongsideObject
    {
        let (emitted_obj, emitted_asm) = ports
            .llvm_target
            .compile_in_memory_mlir_module_object_and_asm(
                raw_mlir_module(final_mod),
                MlirDialectPurity::PureLlvmDialect,
                Some(&mock_fallback),
                &req,
            )?;
        ports.fs.write_bytes(&dest, emitted_obj.as_bytes())?;
        let asm_ext = CodegenArtifactKind::TargetAssembly.file_extension_for_format(obj_fmt);
        ports
            .fs
            .write_bytes(&dest.with_extension(asm_ext), emitted_asm.as_bytes())?;
    } else {
        let emitted = ports.llvm_target.compile_in_memory_mlir_module(
            raw_mlir_module(final_mod),
            MlirDialectPurity::PureLlvmDialect,
            Some(&mock_fallback),
            &req,
        )?;
        ports.fs.write_bytes(&dest, emitted.as_bytes())?;
    }
    Ok(())
}
