// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Multi-unit dependency partitioning, interface staging, C stub compilation, and DAG wave scheduling.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use olang_codegen::{
    DebugInfoMode, LlvmTargetPort, LtoMode, OcmxArtifactCache, OcmxSummary, StartupRuntimeMode,
};
use olang_error::{OlangError, OlangResult};
use olang_lower_hloml::wasm_ffi::WasmModuleBindingsSpec;
use olang_mlir::PersistentMlirSession;
use olang_ports::{
    fs::FsPort,
    process::{CommandSpec, ProcessPort},
};
use olang_sema::{SemaConfig, check_implementation, check_interface, emit_verified_cmi};
use olang_types::{
    WasmFeatureFlag, WasmFeatureSet,
    compiler::{ArtifactNamingConvention, CCompilerFlavor, OptimizationLevel, TargetTriple},
    modes::TimeoutMillis,
};

use crate::{
    BinAnnotMode, CmxaArchiveManifest, CompiledMlUnit, DriverExecution, DriverInput, DriverPorts,
    DriverToolchainPaths, EffectRuntimeUsage, LinkAllMode, LinkArtifactMode, LinkedUnitSpec,
    OcmtSummary, OlangDriverArgs, PreparedStdlib, UnitCodegenConfig, UnitDepNode, UnitLinkRole,
    archive_and_shared::{dispatch_workdir_packaging, required_optional_subsystems},
    compile_ml_unit_with_config_and_cache, dep_graph,
    early_phases::{
        SourceFlavor, insert_opened_module_roots, sema_alias_mode, with_implicit_stdlib_open,
    },
    find_companion_ocaml_metadata, host_toolchain_env, load_source_with_filters,
    native_linker::FinalLinkPlan,
    process_unit_warnings, resolve_compiled_unit_object, resolve_effective_triple,
    resolve_include_dirs_and_stdlib, resolve_plus_include_dir, resolve_user_cmxa_path,
    stdlib_cache, toposort_unit_waves, toposort_units, unit_name_from_path,
};

/// Compiles a `.c` FFI stub file into `out_obj` via POSIX `cc` or Windows `cl.exe` / `clang-cl.exe`.
///
/// # Arguments
/// * `c_path` - Input `.c` source path.
/// * `out_obj` - Destination `.o` / `.obj` object path.
/// * `args` - Driver CLI configuration (`opt_level`, `debug_info`, `lto_mode`, `msvc_crt`).
/// * `triple` - Resolved target [`TargetTriple`].
/// * `toolchain` - Optional [`DriverToolchainPaths`] providing C compiler and `include/` paths.
/// * `runner` - [`ProcessPort`].
///
/// # Errors
/// Returns [`OlangError::NativeLink`] if C stub compilation exits non-zero.
pub fn compile_c_stub_to_object(
    c_path: &Path,
    out_obj: &Path,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    toolchain: Option<&DriverToolchainPaths>,
    runner: &dyn ProcessPort,
) -> OlangResult<()> {
    let spec = build_c_stub_compile_spec(c_path, out_obj, args, triple, toolchain);
    let out = runner.run_command(&spec)?;
    if !out.exit_code.is_success() {
        return Err(OlangError::NativeLink {
            executable: out_obj.to_path_buf(),
            reason: format!(
                "C stub compilation failed for '{}' (exit {}): {}",
                c_path.display(),
                out.exit_code.raw_code(),
                out.stderr_utf8()?
            ),
        });
    }
    Ok(())
}

/// Builds the [`CommandSpec`] compiling `c_path` into `out_obj` for `PosixCc`, `MsvcCl`, or `ClangCl`.
///
/// # Arguments
/// * `c_path` - Input `.c` source path.
/// * `out_obj` - Destination `.o` / `.obj` object path.
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
/// * `toolchain` - Optional [`DriverToolchainPaths`].
///
/// # Returns
/// Configured C compiler [`CommandSpec`].
#[must_use]
pub fn build_c_stub_compile_spec(
    c_path: &Path,
    out_obj: &Path,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    toolchain: Option<&DriverToolchainPaths>,
) -> CommandSpec {
    let (cc_bin, cc_args) = toolchain.map_or_else(
        || {
            let mut base = vec![
                OsString::from("-c"),
                OsString::from("-fPIC"),
                OsString::from(args.opt_level.as_cli_flag()),
            ];
            for opt in &args.ccopts {
                base.push(OsString::from(opt));
            }
            base.push(c_path.as_os_str().to_owned());
            base.push(OsString::from("-o"));
            base.push(out_obj.as_os_str().to_owned());
            (PathBuf::from("cc"), base)
        },
        |tc| {
            let (flavor, bin) = if tc.c_compiler.0 == CCompilerFlavor::PosixCc {
                (CCompilerFlavor::PosixCc, tc.cc_bin.clone())
            } else {
                tc.c_compiler.clone()
            };
            let v = match flavor {
                CCompilerFlavor::MsvcCl | CCompilerFlavor::ClangCl => {
                    build_msvc_cl_args(c_path, out_obj, flavor, args, triple, tc)
                }
                CCompilerFlavor::WasiClang | CCompilerFlavor::FreestandingWasmClang => {
                    build_wasm_clang_args(c_path, out_obj, flavor, args, triple, tc)
                }
                CCompilerFlavor::PosixCc => {
                    let mut posix = vec![
                        OsString::from("-c"),
                        OsString::from("-fPIC"),
                        OsString::from(args.opt_level.as_cli_flag()),
                        OsString::from("-I"),
                        tc.rt_include_dir.as_os_str().to_owned(),
                    ];
                    for opt in &args.ccopts {
                        posix.push(OsString::from(opt));
                    }
                    posix.push(c_path.as_os_str().to_owned());
                    posix.push(OsString::from("-o"));
                    posix.push(out_obj.as_os_str().to_owned());
                    posix
                }
            };
            (bin, v)
        },
    );
    CommandSpec {
        binary: cc_bin,
        args: cc_args,
        working_dir: None,
        env: host_toolchain_env(),
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    }
}

/// Builds `cl.exe` / `clang-cl.exe` flags (`/nologo /c /TC /std:c17 /utf-8 /MD /O2 /Oi /Ot /Gy /Gw /Zc:inline /Z7 /Fo`).
///
/// # Arguments
/// * `c_path` - Input `.c` source path.
/// * `out_obj` - Destination `.obj` path.
/// * `flavor` - [`CCompilerFlavor`] (`MsvcCl` or `ClangCl`).
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
/// * `tc` - Resolved [`DriverToolchainPaths`].
///
/// # Returns
/// Ordered `OsString` argument vector.
fn build_msvc_cl_args(
    c_path: &Path,
    out_obj: &Path,
    flavor: CCompilerFlavor,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    tc: &DriverToolchainPaths,
) -> Vec<OsString> {
    let mut v = vec![
        OsString::from("/nologo"),
        OsString::from("/c"),
        OsString::from("/TC"),
        OsString::from("/std:c17"),
        OsString::from("/utf-8"),
        OsString::from(args.msvc_crt.cl_flag()),
    ];
    match args.opt_level {
        OptimizationLevel::O0 => v.push(OsString::from("/Od")),
        OptimizationLevel::O1 => v.push(OsString::from("/O1")),
        OptimizationLevel::O2 | OptimizationLevel::O3 => {
            for flag in ["/O2", "/Oi", "/Ot", "/Gy", "/Gw", "/Zc:inline"] {
                v.push(OsString::from(flag));
            }
        }
    }
    if args.effective_debug_info(triple) == DebugInfoMode::CodeViewPdb {
        v.push(OsString::from("/Z7"));
    }
    if flavor == CCompilerFlavor::ClangCl {
        match args.lto_mode {
            LtoMode::Disabled => {}
            LtoMode::ThinLto => v.push(OsString::from("/clang:-flto=thin")),
            LtoMode::FullLto => v.push(OsString::from("/clang:-flto=full")),
        }
    }
    let mut rt_inc = OsString::from("/I");
    rt_inc.push(tc.rt_include_dir.as_os_str());
    v.push(rt_inc);
    for inc in &tc.msvc_include_dirs {
        let mut flag = OsString::from("/I");
        flag.push(inc.as_os_str());
        v.push(flag);
    }
    for opt in &args.ccopts {
        v.push(OsString::from(opt));
    }
    v.push(c_path.as_os_str().to_owned());
    let mut fo = OsString::from("/Fo");
    fo.push(out_obj.as_os_str());
    v.push(fo);
    v
}

/// Builds LLVM `clang` cross-compilation flags for `WasiClang` and `FreestandingWasmClang` `.c` FFI stubs.
///
/// # Arguments
/// * `c_path` - Input `.c` source path.
/// * `out_obj` - Destination `.o` object path.
/// * `flavor` - [`CCompilerFlavor`] (`WasiClang` or `FreestandingWasmClang`).
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
/// * `tc` - Resolved [`DriverToolchainPaths`].
///
/// # Returns
/// Ordered `OsString` argument vector for `clang`.
fn build_wasm_clang_args(
    c_path: &Path,
    out_obj: &Path,
    flavor: CCompilerFlavor,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    tc: &DriverToolchainPaths,
) -> Vec<OsString> {
    let mut v = vec![
        OsString::from("-c"),
        OsString::from(format!("--target={}", triple.as_str())),
        OsString::from(args.opt_level.as_cli_flag()),
        OsString::from("-msimd128"),
        OsString::from("-mtail-call"),
        OsString::from("-mbulk-memory"),
    ];
    let features = WasmFeatureSet::for_target_and_cpu(triple, &args.cpu_policy);
    if features.contains(WasmFeatureFlag::RelaxedSimd) {
        v.push(OsString::from("-mrelaxed-simd"));
    }
    if features.contains(WasmFeatureFlag::Atomics) {
        v.push(OsString::from("-matomics"));
    }
    if args.effective_debug_info(triple) == DebugInfoMode::DwarfLineTables {
        v.push(OsString::from("-gdwarf-4"));
    }
    match args.lto_mode {
        LtoMode::Disabled => {}
        LtoMode::ThinLto => v.push(OsString::from("-flto=thin")),
        LtoMode::FullLto => v.push(OsString::from("-flto=full")),
    }
    if flavor == CCompilerFlavor::WasiClang {
        if let Some(sr) = tc.wasi_crt.wasi_sysroot_dir.as_deref() {
            v.push(OsString::from(format!("--sysroot={}", sr.display())));
        }
    } else {
        v.push(OsString::from("-ffreestanding"));
        v.push(OsString::from("-nostdlib"));
        if let Some(res_inc) = tc.clang_resource_include_dir.as_deref() {
            v.push(OsString::from("-isystem"));
            v.push(res_inc.as_os_str().to_owned());
        }
    }
    v.push(OsString::from("-I"));
    v.push(tc.rt_include_dir.as_os_str().to_owned());
    for opt in &args.ccopts {
        v.push(OsString::from(opt));
    }
    v.push(c_path.as_os_str().to_owned());
    v.push(OsString::from("-o"));
    v.push(out_obj.as_os_str().to_owned());
    v
}

/// Computes the default output path when `-o` is omitted for `args.link_artifact_mode`.
///
/// # Arguments
/// * `mode` - Active [`LinkArtifactMode`].
/// * `naming` - Target [`ArtifactNamingConvention`].
///
/// # Returns
/// Default output filename [`PathBuf`].
fn default_link_output_path(mode: LinkArtifactMode, naming: ArtifactNamingConvention) -> PathBuf {
    match mode {
        LinkArtifactMode::Executable | LinkArtifactMode::OutputCompleteExe => {
            PathBuf::from(naming.default_executable_name())
        }
        LinkArtifactMode::LibraryArchive => PathBuf::from("library.cmxa"),
        LinkArtifactMode::SharedPlugin => PathBuf::from("plugin.cmxs"),
        LinkArtifactMode::PackedModule => {
            PathBuf::from(format!("pack.{}", naming.object_extension()))
        }
        LinkArtifactMode::OutputObj | LinkArtifactMode::OutputCompleteObj => {
            PathBuf::from(format!("camlprog.{}", naming.object_extension()))
        }
    }
}

/// Compiles `.mli`, topologically sorted `.ml`, `.c` stubs, and dispatches executable, `.cmxa` (`-a`),
/// `.cmxs` (`-shared`), `-pack`, or `-output-obj` / `-output-complete-obj` packaging.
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
/// Returns [`OlangError`] on cycle, frontend, codegen, or `OlangError::NativeLink` failure.
pub(crate) fn run_native_link_pipeline(
    args: &OlangDriverArgs,
    toolchain: Option<&DriverToolchainPaths>,
    ports: &DriverPorts<'_>,
) -> OlangResult<DriverExecution> {
    let naming = resolve_effective_triple(args, ports.llvm_target)
        .map_or(ArtifactNamingConvention::Posix, |t| {
            ArtifactNamingConvention::for_object_format(t.object_format())
        });
    let exe_out = args
        .output_path
        .clone()
        .unwrap_or_else(|| default_link_output_path(args.link_artifact_mode, naming));
    let Some(tc) = toolchain else {
        return Err(OlangError::NativeLink {
            executable: exe_out,
            reason: String::from("native executable linking requires DriverToolchainPaths"),
        });
    };

    let dot_dir = Path::new(".");
    let work_dir = exe_out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(dot_dir)
        .join(format!(
            ".olang_build_{}",
            exe_out
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("exe")
        ));
    ports.fs.create_dir_all(&work_dir)?;

    let result = build_and_link_in_workdir(args, tc, &exe_out, &work_dir, ports);
    let _ = ports.fs.remove_dir_all(&work_dir);
    result
}

/// Partitioned inputs collected before native build, archive creation, or linking.
struct PartitionedLinkInputs {
    /// Loaded `(path, source)` `.mli` units.
    mli_inputs: Vec<(PathBuf, String)>,
    /// Dependency nodes for `.ml` units.
    ml_nodes: Vec<UnitDepNode>,
    /// Loaded `.ml` source strings parallel to `ml_nodes`.
    ml_sources: Vec<String>,
    /// `.c` FFI stub paths.
    c_inputs: Vec<PathBuf>,
    /// Precompiled `.o`/`.a` paths.
    precompiled_objs: Vec<PathBuf>,
    /// Startup specs inferred from precompiled OCaml `.o`, `.cmx`, `.ocmx`, and `.cmxa` units.
    precompiled_units: Vec<LinkedUnitSpec>,
    /// Additional `.ocmi`/`.ocmx` include directories discovered from user `.cmxa` archives.
    archive_inc_dirs: Vec<PathBuf>,
    /// Forwarded `-ccopt` flags inherited from user `.cmxa` archives.
    manifest_ccopts: Vec<String>,
    /// Forwarded `-cclib` flags inherited from user `.cmxa` archives.
    manifest_cclibs: Vec<String>,
    /// Union of external module references across all `.mli`/`.ml` units.
    all_ext_refs: BTreeSet<String>,
}

/// Loads and partitions positional `args.inputs` for [`build_and_link_in_workdir`].
///
/// # Arguments
/// * `args` - Driver CLI configuration.
/// * `tc` - Resolved [`DriverToolchainPaths`].
/// * `triple` - Target [`TargetTriple`].
/// * `obj_ext` - Target object extension (`"o"` or `"obj"`).
/// * `ports` - [`DriverPorts`].
///
/// # Returns
/// [`PartitionedLinkInputs`].
///
/// # Errors
/// Returns [`OlangError`] on source load, `.cmxa` decode, missing `.o` companion, or dependency scan failure.
fn collect_link_inputs(
    args: &OlangDriverArgs,
    tc: &DriverToolchainPaths,
    triple: &TargetTriple,
    obj_ext: &str,
    ports: &DriverPorts<'_>,
) -> OlangResult<PartitionedLinkInputs> {
    let search_dirs: Vec<PathBuf> = args
        .include_dirs
        .iter()
        .chain(&args.hidden_include_dirs)
        .map(|d| resolve_plus_include_dir(d, Some(&tc.stdlib_src_dir)))
        .collect();
    let mut part = PartitionedLinkInputs {
        mli_inputs: Vec::new(),
        ml_nodes: Vec::new(),
        ml_sources: Vec::new(),
        c_inputs: Vec::new(),
        precompiled_objs: Vec::new(),
        precompiled_units: Vec::new(),
        archive_inc_dirs: Vec::new(),
        manifest_ccopts: Vec::new(),
        manifest_cclibs: Vec::new(),
        all_ext_refs: BTreeSet::new(),
    };
    for inp in &args.inputs {
        collect_single_link_input(inp, args, &search_dirs, triple, obj_ext, ports, &mut part)?;
    }
    Ok(part)
}

/// Folds one positional [`DriverInput`] into `part`.
///
/// # Arguments
/// * `inp` - Positional [`DriverInput`].
/// * `args` - Driver CLI configuration.
/// * `search_dirs` - Expanded `-I` and `-H` search paths.
/// * `triple` - Target [`TargetTriple`].
/// * `obj_ext` - Target object extension (`"o"` or `"obj"`).
/// * `ports` - [`DriverPorts`].
/// * `part` - Mutable [`PartitionedLinkInputs`] accumulator.
///
/// # Errors
/// Returns [`OlangError`] on I/O, preprocess, `.cmxa` decode, or dependency extraction failure.
fn collect_single_link_input(
    inp: &DriverInput,
    args: &OlangDriverArgs,
    search_dirs: &[PathBuf],
    triple: &TargetTriple,
    obj_ext: &str,
    ports: &DriverPorts<'_>,
    part: &mut PartitionedLinkInputs,
) -> OlangResult<()> {
    match inp {
        DriverInput::Interface(p) => {
            let s = load_source_with_filters(p, SourceFlavor::Intf, args, ports.fs, ports.runner)?;
            let uname = unit_name_from_path(p)?;
            part.all_ext_refs
                .extend(stdlib_cache::extract_unit_stdlib_refs_mli_with_mode(
                    p,
                    &s,
                    args.alias_deps,
                )?);
            insert_opened_module_roots(&uname, args, &mut part.all_ext_refs);
            part.mli_inputs.push((p.clone(), s));
        }
        DriverInput::Implementation(p) => {
            let s = load_source_with_filters(p, SourceFlavor::Impl, args, ports.fs, ports.runner)?;
            let uname = unit_name_from_path(p)?;
            let mut deps =
                dep_graph::extract_free_module_refs_ml_with_mode(p, &s, args.alias_deps)?;
            insert_opened_module_roots(&uname, args, &mut deps);
            part.all_ext_refs
                .extend(stdlib_cache::extract_unit_stdlib_refs_ml_with_mode(
                    p,
                    &s,
                    args.alias_deps,
                )?);
            insert_opened_module_roots(&uname, args, &mut part.all_ext_refs);
            part.ml_nodes.push(UnitDepNode {
                unit_name: uname,
                path: p.clone(),
                deps,
            });
            part.ml_sources.push(s);
        }
        DriverInput::CSource(c) => part.c_inputs.push(c.clone()),
        DriverInput::NativeObject(o) => {
            let is_reloc_obj = o.extension().is_some_and(|ext| {
                ext.eq_ignore_ascii_case("o") || ext.eq_ignore_ascii_case("obj")
            });
            if is_reloc_obj
                && let Some(meta_cand) = find_companion_ocaml_metadata(o, search_dirs, ports.fs)
                && let Ok(uname) = unit_name_from_path(o)
            {
                part.precompiled_units.push(linked_unit_spec_from_metadata(
                    &uname, &meta_cand, triple, ports.fs,
                ));
            }
            part.precompiled_objs.push(o.clone());
        }
        DriverInput::OcamlCompiledUnit(meta_p) => {
            let obj_p = resolve_compiled_unit_object(meta_p, obj_ext, ports.fs)?;
            let uname = unit_name_from_path(meta_p)?;
            part.precompiled_units.push(linked_unit_spec_from_metadata(
                &uname, meta_p, triple, ports.fs,
            ));
            part.precompiled_objs.push(obj_p);
        }
        DriverInput::LibraryArchive(cmxa_raw) => {
            let cmxa_p = resolve_user_cmxa_path(cmxa_raw, search_dirs, ports.fs)?;
            let manifest = CmxaArchiveManifest::read_from_fs(ports.fs, &cmxa_p)?;
            let dot_dir = Path::new(".");
            let cmxa_dir = cmxa_p
                .parent()
                .filter(|d| !d.as_os_str().is_empty())
                .unwrap_or(dot_dir);
            part.archive_inc_dirs.push(cmxa_dir.to_path_buf());
            part.precompiled_objs
                .push(cmxa_dir.join(&manifest.archive_filename));
            for u in &manifest.units {
                part.precompiled_units
                    .push(LinkedUnitSpec::from_unit_name_for_target(
                        &u.unit_name,
                        triple,
                    ));
            }
            part.manifest_ccopts.extend(manifest.ccopts);
            part.manifest_cclibs.extend(manifest.cclibs);
        }
        DriverInput::WitInterface(_) | DriverInput::CompanionArchive(_) => {}
    }
    Ok(())
}

/// Builds a [`LinkedUnitSpec`] preserving logical `unit_name` while adopting `-for-pack` mangled
/// `unit_sym` / `frametable_sym` when `meta_path` is a `.cmx`/`.ocmx` recording `<Pack>__<Unit>`.
///
/// # Arguments
/// * `logical_unit_name` - Capitalized unit name derived from filename stem.
/// * `meta_path` - Companion `.cmx`, `.ocmx`, `.cmi`, or `.ocmi` path.
/// * `triple` - Target [`TargetTriple`].
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Resolved [`LinkedUnitSpec`].
fn linked_unit_spec_from_metadata(
    logical_unit_name: &str,
    meta_path: &Path,
    triple: &TargetTriple,
    fs: &dyn FsPort,
) -> LinkedUnitSpec {
    if let Ok(sum) = OcmxSummary::read_from_fs(fs, meta_path) {
        let mut spec = LinkedUnitSpec::from_unit_name_for_target(sum.unit_name.as_str(), triple);
        logical_unit_name.clone_into(&mut spec.unit_name);
        return spec;
    }
    LinkedUnitSpec::from_unit_name_for_target(logical_unit_name, triple)
}

/// Staged `.ocmi`/`.cmi` `(unit_name, path, source)` backing one node in [`typecheck_mli_link_inputs`].
#[derive(Clone)]
enum StagedInterfaceSource<'a> {
    /// Explicit `.mli` interface unit.
    Mli(String, PathBuf, &'a str),
    /// `.ml` unit without an explicit `.mli` whose signature is referenced by a `.mli` unit.
    MlWithoutMli(String, PathBuf, &'a str),
}

/// Orders `.mli` units and any transitively referenced `.ml`-without-`.mli` units in Kahn dependency
/// order while propagating `.mli` dependencies onto matching `.ml` nodes.
///
/// # Arguments
/// * `mli_inputs` - Loaded `(path, source)` `.mli` units.
/// * `ml_nodes` - Mutable `.ml` [`UnitDepNode`] slice receiving propagated `.mli` dependencies.
/// * `ml_sources` - `.ml` UTF-8 source slice parallel to `ml_nodes`.
/// * `args` - Driver CLI configuration.
///
/// # Returns
/// Topologically ordered [`StagedInterfaceSource`] sequence.
///
/// # Errors
/// Returns [`OlangError`] on `.mli` syntax scan or interface cycle failure.
fn build_interface_staging_plan<'a>(
    mli_inputs: &'a [(PathBuf, String)],
    ml_nodes: &mut [UnitDepNode],
    ml_sources: &'a [String],
    args: &OlangDriverArgs,
) -> OlangResult<Vec<StagedInterfaceSource<'a>>> {
    if mli_inputs.is_empty() {
        return Ok(Vec::new());
    }
    let mut mli_unit_names = BTreeSet::new();
    let mut queue = Vec::new();
    let mut dag_nodes = Vec::with_capacity(mli_inputs.len());
    let mut dag_sources = Vec::with_capacity(mli_inputs.len());
    for (mli_path, mli_src) in mli_inputs {
        let uname = unit_name_from_path(mli_path).unwrap_or_default();
        let mut deps =
            dep_graph::extract_free_module_refs_mli_with_mode(mli_path, mli_src, args.alias_deps)?;
        insert_opened_module_roots(&uname, args, &mut deps);
        for node in ml_nodes.iter_mut().filter(|n| n.unit_name == uname) {
            node.deps.extend(deps.iter().cloned());
        }
        mli_unit_names.insert(uname.clone());
        queue.extend(deps.iter().cloned());
        dag_nodes.push(UnitDepNode {
            unit_name: uname.clone(),
            path: mli_path.clone(),
            deps,
        });
        dag_sources.push(StagedInterfaceSource::Mli(
            uname,
            mli_path.clone(),
            mli_src.as_str(),
        ));
    }
    let mut visited_ml_only = BTreeSet::new();
    while let Some(dep_name) = queue.pop() {
        if mli_unit_names.contains(&dep_name) || !visited_ml_only.insert(dep_name.clone()) {
            continue;
        }
        if let Some((node, ml_src)) = ml_nodes
            .iter()
            .zip(ml_sources.iter())
            .find(|(n, _)| n.unit_name == dep_name)
        {
            queue.extend(node.deps.iter().cloned());
            dag_nodes.push(node.clone());
            dag_sources.push(StagedInterfaceSource::MlWithoutMli(
                node.unit_name.clone(),
                node.path.clone(),
                ml_src.as_str(),
            ));
        }
    }
    let sorted = toposort_units(&dag_nodes)?;
    Ok(sorted
        .into_iter()
        .filter_map(|idx| dag_sources.get(idx).cloned())
        .collect())
}

/// Type-checks staged `.mli` (and interface-referenced `.ml`-without-`.mli`) inputs in `work_dir`
/// and emits `.ocmi`/`.cmi` interfaces prior to `.ml` wave compilation.
///
/// # Arguments
/// * `staged_sources` - Topologically ordered [`StagedInterfaceSource`] units.
/// * `args` - Driver CLI configuration.
/// * `inc_dirs` - Resolved `-I` search directories.
/// * `work_dir` - Ephemeral build directory.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Accumulated formatted warning output.
///
/// # Errors
/// Returns [`OlangError`] on semantic or `.ocmi` emission failure.
fn typecheck_mli_link_inputs(
    staged_sources: &[StagedInterfaceSource<'_>],
    args: &OlangDriverArgs,
    inc_dirs: &[PathBuf],
    work_dir: &Path,
    fs: &dyn FsPort,
) -> OlangResult<String> {
    let mut stderr_acc = String::new();
    for item in staged_sources {
        match item {
            StagedInterfaceSource::Mli(cap, mli_path, mli_src) => {
                let eff_mli = with_implicit_stdlib_open(
                    mli_path,
                    mli_src,
                    SourceFlavor::Intf,
                    args,
                    inc_dirs,
                    fs,
                );
                let cmi_dest = work_dir.join(format!(
                    "{}.{}",
                    cap.to_ascii_lowercase(),
                    args.artifact_ext_style.cmi_ext()
                ));
                let cfg = SemaConfig {
                    include_dirs: inc_dirs.to_vec(),
                    emit_ocmi_output: Some(cmi_dest.clone()),
                    alias_deps: sema_alias_mode(args.alias_deps),
                    ..SemaConfig::default()
                };
                let typed = check_interface(mli_path, &eff_mli, &cfg, Some(fs))?;
                stderr_acc.push_str(&process_unit_warnings(&typed.warnings, args, mli_path)?);
                let _ = emit_verified_cmi(&typed, mli_path, &cfg, Some(fs))?;
                if args.bin_annot == BinAnnotMode::EmitOcmt {
                    OcmtSummary::from_typed_module(&typed, mli_path).write_to_fs(
                        fs,
                        &cmi_dest.with_extension(args.artifact_ext_style.cmt_intf_ext()),
                    )?;
                }
            }
            StagedInterfaceSource::MlWithoutMli(cap, ml_path, ml_src) => {
                let eff_ml = with_implicit_stdlib_open(
                    ml_path,
                    ml_src,
                    SourceFlavor::Impl,
                    args,
                    inc_dirs,
                    fs,
                );
                let cmi_dest = work_dir.join(format!(
                    "{}.{}",
                    cap.to_ascii_lowercase(),
                    args.artifact_ext_style.cmi_ext()
                ));
                let cfg = SemaConfig {
                    include_dirs: inc_dirs.to_vec(),
                    emit_ocmi_output: Some(cmi_dest),
                    alias_deps: sema_alias_mode(args.alias_deps),
                    ..SemaConfig::default()
                };
                let typed = check_implementation(ml_path, &eff_ml, &cfg, Some(fs))?;
                let _ = emit_verified_cmi(&typed, ml_path, &cfg, Some(fs))?;
            }
        }
    }
    Ok(stderr_acc)
}

/// Extracts the core `Stdlib` runtime units (`Effect`, `Unix`, `Domain`) seeded into executable startup.
///
/// # Arguments
/// * `prepared_stdlib` - Optional prepared `Stdlib` archive metadata.
///
/// # Returns
/// Vector of [`LinkedUnitSpec`] entries for startup ordering.
pub(crate) fn initial_stdlib_linked_units(
    prepared_stdlib: Option<&PreparedStdlib>,
) -> Vec<LinkedUnitSpec> {
    prepared_stdlib.map_or_else(Vec::new, |ps| {
        ps.linked_units
            .iter()
            .filter(|u| {
                matches!(
                    u.unit_name.as_str(),
                    "Effect" | "Unix" | "Domain" | "Thread"
                )
            })
            .cloned()
            .collect()
    })
}

/// Executes the staged build, archive creation, or link steps inside `work_dir`.
///
/// # Arguments
/// * `args` - Driver CLI configuration.
/// * `tc` - Resolved [`DriverToolchainPaths`].
/// * `exe_out` - Target output executable, `.cmxa`, `.cmxs`, or `.o` path.
/// * `work_dir` - Ephemeral build directory for `.ocmi` and `.o` intermediates.
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Returns
/// [`DriverExecution`].
///
/// # Errors
/// Returns [`OlangError`] on frontend, dependency cycle, C compile, codegen, or link failure.
fn build_and_link_in_workdir(
    args: &OlangDriverArgs,
    tc: &DriverToolchainPaths,
    exe_out: &Path,
    work_dir: &Path,
    ports: &DriverPorts<'_>,
) -> OlangResult<DriverExecution> {
    let triple = resolve_effective_triple(args, ports.llvm_target)?;
    let obj_ext =
        ArtifactNamingConvention::for_object_format(triple.object_format()).object_extension();
    let mut part = collect_link_inputs(args, tc, &triple, obj_ext, ports)?;
    let intf_plan =
        build_interface_staging_plan(&part.mli_inputs, &mut part.ml_nodes, &part.ml_sources, args)?;
    let sorted_ml_indices = toposort_units(&part.ml_nodes)?;
    let ml_waves = toposort_unit_waves(&part.ml_nodes)?;
    let (mut inc_dirs, prepared_stdlib) =
        resolve_include_dirs_and_stdlib(args, &part.all_ext_refs, Some(tc), ports)?;
    for arch_dir in &part.archive_inc_dirs {
        if !inc_dirs.contains(arch_dir) {
            inc_dirs.push(arch_dir.clone());
        }
    }
    inc_dirs.insert(0, work_dir.to_path_buf());

    let mut stderr_acc =
        typecheck_mli_link_inputs(&intf_plan, args, &inc_dirs, work_dir, ports.fs)?;

    let effective_dbg = args.effective_debug_info(&triple);
    let mut any_unit_retains_effects = !part.precompiled_units.is_empty();
    let mut all_units_runtime_free = !triple.is_wasm()
        && effective_dbg == DebugInfoMode::Disabled
        && args.link_all == LinkAllMode::DefaultDeadStrip
        && part.precompiled_units.is_empty()
        && part.precompiled_objs.is_empty()
        && part.c_inputs.is_empty();
    let mut user_units = part.precompiled_units;
    let mut link_objects: Vec<PathBuf> = part.precompiled_objs;
    let mut wasm_unit_bindings: Vec<WasmModuleBindingsSpec> = Vec::new();
    let compiled_by_idx = compile_ml_link_waves_parallel(
        (
            &part.ml_nodes,
            &part.ml_sources,
            &ml_waves,
            &sorted_ml_indices,
        ),
        (args, &triple, effective_dbg, obj_ext),
        (&inc_dirs, work_dir),
        ports,
    )?;
    for (compiled, warn_text, obj_path) in sorted_ml_indices
        .into_iter()
        .filter_map(|idx| compiled_by_idx.get(&idx))
    {
        if compiled.effect_usage == EffectRuntimeUsage::RetainsEffectRuntime {
            any_unit_retains_effects = true;
        }
        if compiled.startup_runtime_mode != StartupRuntimeMode::LeafBootstrap {
            all_units_runtime_free = false;
        }
        stderr_acc.push_str(warn_text);
        wasm_unit_bindings.push(compiled.wasm_bindings.clone());
        user_units.push(compiled.unit_spec.clone());
        link_objects.push(obj_path.clone());
    }

    let mut merged_args = args.clone();
    merged_args.ccopts.extend(part.manifest_ccopts);
    merged_args.cclibs.extend(part.manifest_cclibs);
    let enabled_subsystems = required_optional_subsystems(
        &merged_args,
        prepared_stdlib.as_ref(),
        &user_units,
        &part.ml_sources,
    );
    let mut startup_stdlib_units = initial_stdlib_linked_units(prepared_stdlib.as_ref());
    if !any_unit_retains_effects {
        startup_stdlib_units.retain(|u| u.unit_name != "Effect");
    }
    let runtime_mode = if all_units_runtime_free
        && enabled_subsystems.is_empty()
        && startup_stdlib_units.is_empty()
    {
        StartupRuntimeMode::LeafBootstrap
    } else {
        StartupRuntimeMode::FullRuntime
    };

    dispatch_workdir_packaging(
        (&part.c_inputs, &user_units, &mut link_objects),
        &FinalLinkPlan {
            prepared_stdlib: prepared_stdlib.as_ref(),
            exe_out,
            work_dir,
            obj_ext,
            wasm_unit_bindings: &wasm_unit_bindings,
            any_unit_retains_effects,
            enabled_subsystems: &enabled_subsystems,
            runtime_mode,
        },
        &merged_args,
        &triple,
        tc,
        ports,
    )?;

    Ok(DriverExecution {
        stdout: String::new(),
        stderr: stderr_acc,
    })
}

/// Compiled `(CompiledMlUnit, warnings_stderr, object_path)` payload for one `.ml` wave node.
type CompiledWaveUnitTriple = (CompiledMlUnit, String, PathBuf);

/// Indexed `(node_idx, CompiledWaveUnitTriple)` pair produced by a parallel wave worker.
type IndexedCompiledWaveUnit = (usize, CompiledWaveUnitTriple);

/// Map from `.ml` input index to [`CompiledWaveUnitTriple`].
type CompiledWaveUnitMap = BTreeMap<usize, CompiledWaveUnitTriple>;

/// Borrowed `(ml_nodes, ml_sources, ml_waves, sorted_ml_indices)` Kahn dependency wave schedule.
type WaveDagSchedule<'a> = (
    &'a [UnitDepNode],
    &'a [String],
    &'a [Vec<usize>],
    &'a [usize],
);

/// Compiles `.ml` Kahn dependency waves in parallel across `std::thread::scope` worker threads,
/// each worker owning a thread-local [`PersistentMlirSession`] and sharing [`OcmxArtifactCache`].
///
/// # Arguments
/// * `dag` - `(ml_nodes, ml_sources, ml_waves, sorted_ml_indices)` DAG schedule.
/// * `target_cfg` - `(args, triple, effective_dbg, obj_ext)` configuration tuple.
/// * `dirs` - `(inc_dirs, work_dir)` search and output directories.
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Returns
/// [`CompiledWaveUnitMap`] indexed by original `.ml` node index.
///
/// # Errors
/// Returns [`OlangError`] on semantic, lowering, codegen, or fatal-warning failure in any unit.
fn compile_ml_link_waves_parallel(
    dag: WaveDagSchedule<'_>,
    target_cfg: (&OlangDriverArgs, &TargetTriple, DebugInfoMode, &str),
    dirs: (&[PathBuf], &Path),
    ports: &DriverPorts<'_>,
) -> OlangResult<CompiledWaveUnitMap> {
    let (ml_nodes, ml_sources, ml_waves, sorted_ml_indices) = dag;
    let args = target_cfg.0;
    let is_exe_mode = matches!(
        args.link_artifact_mode,
        LinkArtifactMode::Executable | LinkArtifactMode::OutputCompleteExe
    );
    let leaf_node_idx = is_exe_mode
        .then(|| sorted_ml_indices.last().copied())
        .flatten();
    let mut ord_by_idx: BTreeMap<usize, usize> = BTreeMap::new();
    for (ord, &idx) in sorted_ml_indices.iter().enumerate() {
        let _ = ord_by_idx.insert(idx, ord);
    }
    let ocmx_cache = Arc::new(OcmxArtifactCache::new());
    let mut results: CompiledWaveUnitMap = BTreeMap::new();
    let max_threads = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);

    for wave in ml_waves {
        if wave.len() <= 1 {
            for (idx, (node, src)) in wave.iter().copied().filter_map(|idx| {
                ml_nodes
                    .get(idx)
                    .zip(ml_sources.get(idx))
                    .map(|pair| (idx, pair))
            }) {
                let ord = ord_by_idx.get(&idx).copied().unwrap_or(idx);
                let role = if Some(idx) == leaf_node_idx {
                    UnitLinkRole::ExecutableLeaf
                } else {
                    UnitLinkRole::LibraryOrIntermediate
                };
                let triple_out = compile_ordered_ml_link_unit(
                    (ord, node, src, role),
                    target_cfg,
                    dirs,
                    &ocmx_cache,
                    (ports.fs, ports.mlir_session, ports.llvm_target),
                )?;
                let _ = results.insert(idx, triple_out);
            }
            continue;
        }
        let chunk_size = wave.len().div_ceil(max_threads.max(1)).max(1);
        let fs_ref = ports.fs;
        let llvm_ref = ports.llvm_target;
        let ord_map_ref = &ord_by_idx;
        let wave_pairs =
            std::thread::scope(|scope| -> OlangResult<Vec<IndexedCompiledWaveUnit>> {
                let mut handles = Vec::new();
                for chunk in wave.chunks(chunk_size) {
                    let cache_ref = Arc::clone(&ocmx_cache);
                    handles.push(scope.spawn(
                        move || -> OlangResult<Vec<IndexedCompiledWaveUnit>> {
                            let worker_session = PersistentMlirSession::new();
                            let mut local_out = Vec::with_capacity(chunk.len());
                            for (idx, (node, src)) in chunk.iter().copied().filter_map(|idx| {
                                ml_nodes
                                    .get(idx)
                                    .zip(ml_sources.get(idx))
                                    .map(|pair| (idx, pair))
                            }) {
                                let ord = ord_map_ref.get(&idx).copied().unwrap_or(idx);
                                let role = if Some(idx) == leaf_node_idx {
                                    UnitLinkRole::ExecutableLeaf
                                } else {
                                    UnitLinkRole::LibraryOrIntermediate
                                };
                                let out = compile_ordered_ml_link_unit(
                                    (ord, node, src, role),
                                    target_cfg,
                                    dirs,
                                    &cache_ref,
                                    (fs_ref, &worker_session, llvm_ref),
                                )?;
                                local_out.push((idx, out));
                            }
                            Ok(local_out)
                        },
                    ));
                }
                let mut merged = Vec::with_capacity(wave.len());
                for handle in handles {
                    let chunk_res = handle.join().unwrap_or(Ok(Vec::new()))?;
                    merged.extend(chunk_res);
                }
                Ok(merged)
            })?;
        for (idx, item) in wave_pairs {
            let _ = results.insert(idx, item);
        }
    }
    Ok(results)
}

/// Compiles one topologically ordered `.ml` unit into `work_dir`, writing `.ocmi`/`.cmi`, `.ocmx`/`.cmx`, and `.o`.
///
/// # Arguments
/// * `unit` - `(ord, node, src, role)` tuple for the ordered `.ml` compilation unit.
/// * `target_cfg` - `(args, triple, effective_dbg, obj_ext)` compiler configuration tuple.
/// * `dirs` - `(inc_dirs, work_dir)` include directories and scratch directory.
/// * `ocmx_cache` - Shared thread-safe [`OcmxArtifactCache`].
/// * `ports` - `(fs, mlir_session, llvm_target)` thread-safe compilation ports.
///
/// # Returns
/// `(compiled, warn_text, obj_path)` containing the [`CompiledMlUnit`], rendered warnings, and `.o` path.
///
/// # Errors
/// Returns [`OlangError`] on semantic, lowering, codegen, warning-as-error, or filesystem write failure.
fn compile_ordered_ml_link_unit(
    unit: (usize, &UnitDepNode, &str, UnitLinkRole),
    target_cfg: (&OlangDriverArgs, &TargetTriple, DebugInfoMode, &str),
    dirs: (&[PathBuf], &Path),
    ocmx_cache: &OcmxArtifactCache,
    ports: (&dyn FsPort, &PersistentMlirSession, &dyn LlvmTargetPort),
) -> OlangResult<(CompiledMlUnit, String, PathBuf)> {
    let (ord, node, src, role) = unit;
    let (args, triple, effective_dbg, obj_ext) = target_cfg;
    let (inc_dirs, work_dir) = dirs;
    let (fs, mlir_session, llvm_target) = ports;
    let is_leaf = role == UnitLinkRole::ExecutableLeaf;
    let eff_ml = with_implicit_stdlib_open(&node.path, src, SourceFlavor::Impl, args, inc_dirs, fs);
    let unit_lower = node.unit_name.to_ascii_lowercase();
    let cmi_out = work_dir.join(format!(
        "{unit_lower}.{}",
        args.artifact_ext_style.cmi_ext()
    ));
    let has_cmi = fs.exists(&work_dir.join(format!("{unit_lower}.ocmi")))
        || fs.exists(&work_dir.join(format!("{unit_lower}.cmi")));
    let cfg = SemaConfig {
        include_dirs: inc_dirs.to_vec(),
        emit_ocmi_output: (!is_leaf && !has_cmi).then_some(cmi_out),
        alias_deps: sema_alias_mode(args.alias_deps),
        ..SemaConfig::default()
    };
    let unit_cfg = UnitCodegenConfig {
        opt_level: args.opt_level,
        debug_info: effective_dbg,
        lto_mode: args.lto_mode,
        cpu_policy: args.cpu_policy.clone(),
        pgo_mode: args.pgo_mode.clone(),
        role,
        opaque_mode: args.opaque_mode,
        for_pack_prefix: args.for_pack_prefix.clone(),
    };
    let compiled = compile_ml_unit_with_config_and_cache(
        &node.path,
        &eff_ml,
        &cfg,
        &unit_cfg,
        triple,
        Some(ocmx_cache),
        (fs, mlir_session, llvm_target),
    )?;
    let warn_text = process_unit_warnings(&compiled.warnings, args, &node.path)?;
    if role == UnitLinkRole::LibraryOrIntermediate {
        let ocmx_path = work_dir.join(format!(
            "{unit_lower}.{}",
            args.artifact_ext_style.cmx_ext()
        ));
        compiled.ocmx_summary.write_to_fs(fs, &ocmx_path)?;
        ocmx_cache.insert_cached(ocmx_path, Arc::new(compiled.ocmx_summary.clone()));
    }
    let obj_path = work_dir.join(format!(
        "unit_{ord}_{}.{obj_ext}",
        compiled.unit_spec.unit_sym
    ));
    fs.write_bytes(&obj_path, &compiled.object_bytes)?;
    Ok((compiled, warn_text, obj_path))
}
