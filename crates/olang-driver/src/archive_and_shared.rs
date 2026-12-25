// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `-a` `.cmxa` archives, `-shared` `.cmxs` plugins, `-pack`, `-output-obj`, and startup compilation.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use olang_codegen::{
    CodegenArtifactKind, CodegenRequest, ImportedOcmxTable, LtoMode, OcmxSummary,
    RtOptionalSubsystem, SourceUnitMetadata, StartupEntrySpec, StartupRuntimeMode,
    WasmStartupCrtMode, WasmStartupEffectsMode, compile_llvm_dialect_module, sha256_payload,
};
use olang_error::{OlangError, OlangResult};
use olang_lower_hloml::{lower_typed_module_with_ocmx, sanitize_symbol};
use olang_lower_oml::{GcRootLoweringMode, lower_hloml_spec_to_llvm_dialect_with_mode};
use olang_mlir::{MeliorBackend, VerifiedMlirText};
use olang_ports::process::{CommandSpec, ProcessPort};
use olang_sema::{SemaConfig, TypedModule, check_implementation, emit_verified_cmi};
use olang_types::{
    WasmExecModel,
    compiler::{
        ArtifactNamingConvention, ObjectContainerFormat, OptimizationLevel, TargetTriple,
        UpperIdent,
    },
    modes::TimeoutMillis,
    paths::NonEmptyText,
    span::LineNumber,
};

use crate::{
    BinAnnotMode, CmxaArchiveManifest, CmxaUnitEntry, CompanionLibrary, DriverInput, DriverPorts,
    DriverToolchainPaths, FrametableRegistrationMode, LinkAllMode, LinkArtifactMode,
    LinkedUnitSpec, OcmtSummary, OlangDriverArgs, PreparedStdlib,
    append_unit_export_wrappers_with_mode, archive_stdlib_objects, collect_nested_slot_paths,
    compile_c_stub_to_object, host_toolchain_env, inject_packed_child_inits_into_mlir,
    native_linker::{FinalLinkPlan, append_coff_import_libraries, invoke_native_linker},
    parallel_schedule::initial_stdlib_linked_units,
    requires_postlink_asyncify, resolve_plus_include_dir, rewrite_mlir_spec_for_pack,
    stackmap_symbol_for_triple, synthesize_embedded_obj_startup_llvm_mlir,
    synthesize_packed_module_ml_source, synthesize_shared_plugin_entry_llvm_mlir,
    synthesize_startup_llvm_mlir_for_target_with_subsystems,
    synthesize_wasi_crt_reactor_startup_llvm_mlir_with_subsystems, unit_name_from_path,
    wasm_postlink::WasmEffectRetention,
};

/// Declarative `(subsystem, unit_names, companion_archives, source_substrings)` activation rule.
type SubsystemRule = (
    RtOptionalSubsystem,
    &'static [&'static str],
    &'static [CompanionLibrary],
    &'static [&'static str],
);

/// Ordered optional `olang-rt` subsystem activation rules evaluated by [`required_optional_subsystems`].
const SUBSYSTEM_RULES: &[SubsystemRule] = &[
    (
        RtOptionalSubsystem::Unix,
        &["Unix", "UnixLabels", "Thread", "Event"],
        &[CompanionLibrary::Unix, CompanionLibrary::Threads],
        &["caml_unix_", "unix_", "caml_thread_"],
    ),
    (
        RtOptionalSubsystem::Dynlink,
        &["Dynlink"],
        &[CompanionLibrary::Dynlink],
        &["caml_dynlink_"],
    ),
    (
        RtOptionalSubsystem::ModOo,
        &["CamlinternalMod", "CamlinternalOO", "Oo"],
        &[],
        &[
            "caml_oo_",
            "caml_mod_",
            "caml_alloc_dummy",
            "caml_update_dummy",
            "class ",
            "object",
            "module rec ",
        ],
    ),
    (
        RtOptionalSubsystem::Bigarray,
        &[
            "Unix",
            "UnixLabels",
            "Thread",
            "Event",
            "Bigarray",
            "Stdlib__Bigarray",
        ],
        &[CompanionLibrary::Unix, CompanionLibrary::Threads],
        &["caml_unix_", "unix_", "caml_thread_", "caml_ba_", ".{"],
    ),
    (
        RtOptionalSubsystem::Marshal,
        &["Marshal", "Stdlib__Marshal"],
        &[],
        &["caml_marshal_", "caml_output_value", "caml_input_value"],
    ),
    (
        RtOptionalSubsystem::RuntimeEvents,
        &["Runtime_events"],
        &[CompanionLibrary::RuntimeEvents],
        &["caml_runtime_events_", "caml_eventlog_"],
    ),
];

/// Computes the minimal set of [`RtOptionalSubsystem`] hooks required by an executable link.
///
/// Allows unused `olang-rt` subsystems (`Unix`, `Dynlink`, `Bigarray`, `Marshal`, `Runtime_events`, `ModOo`)
/// to dead-strip cleanly under `-Wl,-dead_strip` / `-Wl,--gc-sections`.
///
/// # Arguments
/// * `args` - Driver CLI configuration (`-linkall`, companion archives, precompiled inputs).
/// * `prepared_stdlib` - Optional [`PreparedStdlib`] carrying the transitive `stdlib` unit closure.
/// * `user_units` - Linked user compilation units.
/// * `ml_sources` - Loaded user `.ml` source texts inspected for direct `external` primitives and `.{...}` indexing.
///
/// # Returns
/// Deduplicated [`RtOptionalSubsystem`] vector in canonical startup order.
pub(crate) fn required_optional_subsystems(
    args: &OlangDriverArgs,
    prepared_stdlib: Option<&PreparedStdlib>,
    user_units: &[LinkedUnitSpec],
    ml_sources: &[String],
) -> Vec<RtOptionalSubsystem> {
    let has_opaque_binary_inputs = args.inputs.iter().any(|inp| match inp {
        DriverInput::CSource(_)
        | DriverInput::NativeObject(_)
        | DriverInput::OcamlCompiledUnit(_)
        | DriverInput::LibraryArchive(_) => true,
        DriverInput::Interface(_)
        | DriverInput::Implementation(_)
        | DriverInput::WitInterface(_)
        | DriverInput::CompanionArchive(_) => false,
    });
    if args.link_all == LinkAllMode::LinkAll || has_opaque_binary_inputs {
        return RtOptionalSubsystem::ALL.to_vec();
    }

    let mut unit_names: BTreeSet<&str> = user_units.iter().map(|u| u.unit_name.as_str()).collect();
    if let Some(ps) = prepared_stdlib {
        for u in &ps.linked_units {
            unit_names.insert(u.unit_name.as_str());
        }
    }
    let mut out = Vec::new();
    for &(subsys, units, companions, patterns) in SUBSYSTEM_RULES {
        let unit_hit = units.iter().any(|u| unit_names.contains(u));
        let comp_hit = args
            .inputs
            .iter()
            .any(|inp| matches!(inp, DriverInput::CompanionArchive(c) if companions.contains(c)));
        let src_hit = ml_sources
            .iter()
            .any(|s| patterns.iter().any(|p| s.contains(p)));
        if (unit_hit, comp_hit, src_hit) != (false, false, false) {
            out.push(subsys);
        }
    }
    out
}

/// Dispatches `.c` compilation and final packaging across `Executable`, `LibraryArchive` (`-a`),
/// `SharedPlugin` (`-shared`), `PackedModule` (`-pack`), and `OutputObj` / `OutputCompleteObj`.
///
/// # Arguments
/// * `inputs` - `(c_inputs, user_units, link_objects)` tuple.
/// * `plan` - [`FinalLinkPlan`] describing output paths, `Stdlib`, and `WebAssembly` metadata.
/// * `args` - Driver CLI configuration (including inherited `.cmxa` `-ccopt` / `-cclib` flags).
/// * `triple` - Target triple.
/// * `tc` - Resolved [`DriverToolchainPaths`].
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Errors
/// Returns [`OlangError`] on C stub compile, archive build, startup synthesis, or linker failure.
pub(crate) fn dispatch_workdir_packaging(
    inputs: (&[PathBuf], &[LinkedUnitSpec], &mut Vec<PathBuf>),
    plan: &FinalLinkPlan<'_>,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    tc: &DriverToolchainPaths,
    ports: &DriverPorts<'_>,
) -> OlangResult<()> {
    let (c_inputs, user_units, link_objects) = inputs;
    for (c_idx, c_path) in c_inputs.iter().enumerate() {
        let c_obj = plan
            .work_dir
            .join(format!("cstub_{c_idx}.{}", plan.obj_ext));
        compile_c_stub_to_object(c_path, &c_obj, args, triple, Some(tc), ports.runner)?;
        link_objects.push(c_obj);
    }
    match args.link_artifact_mode {
        LinkArtifactMode::Executable | LinkArtifactMode::OutputCompleteExe => {
            let mut linked_units = initial_stdlib_linked_units(plan.prepared_stdlib);
            linked_units.extend(user_units.iter().cloned());
            if !plan.any_unit_retains_effects {
                linked_units.retain(|u| u.unit_name != "Effect");
            }
            finalize_executable_link(&linked_units, link_objects, plan, args, triple, tc, ports)
        }
        LinkArtifactMode::LibraryArchive => {
            finalize_library_archive_mode(user_units, link_objects, plan, args, triple, tc, ports)
        }
        LinkArtifactMode::SharedPlugin => {
            finalize_shared_plugin_mode(user_units, link_objects, plan, args, triple, tc, ports)
        }
        LinkArtifactMode::PackedModule => {
            finalize_packed_module_mode(user_units, link_objects, plan, args, triple, tc, ports)
        }
        LinkArtifactMode::OutputObj | LinkArtifactMode::OutputCompleteObj => {
            finalize_output_obj_mode(user_units, link_objects, plan, args, triple, tc, ports)
        }
    }
}

/// Synthesizes executable startup and invokes the native or `WebAssembly` linker.
///
/// # Arguments
/// * `linked_units` - Ordered stdlib and user OCaml units to initialize.
/// * `link_objects` - Mutable object and archive path vector.
/// * `plan` - [`FinalLinkPlan`].
/// * `args` - Driver CLI configuration.
/// * `triple` - Target triple.
/// * `tc` - Resolved [`DriverToolchainPaths`].
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Errors
/// Returns [`OlangError`] on startup synthesis, native link, `wasm-opt`, or bindings failure.
fn finalize_executable_link(
    linked_units: &[LinkedUnitSpec],
    link_objects: &mut Vec<PathBuf>,
    plan: &FinalLinkPlan<'_>,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    tc: &DriverToolchainPaths,
    ports: &DriverPorts<'_>,
) -> OlangResult<()> {
    let wasm_effects_mode = if requires_postlink_asyncify(
        args,
        WasmEffectRetention::from_bool(plan.any_unit_retains_effects),
    )
    .is_asyncify_required()
    {
        WasmStartupEffectsMode::DirectFiberDriver
    } else {
        WasmStartupEffectsMode::ElidedNoop
    };
    let startup_obj = compile_startup_object_with_wasm_effects(
        linked_units,
        args,
        plan.work_dir,
        triple,
        Some(tc),
        (
            wasm_effects_mode,
            plan.enabled_subsystems,
            plan.runtime_mode,
        ),
        ports,
    )?;
    link_objects.insert(0, startup_obj);
    if triple.object_format() == ObjectContainerFormat::Wasm {
        let exec_model = args.effective_wasm_exec_model(triple);
        if let Some((crt1_obj, _)) = tc.wasi_crt.crt1_for_exec_model(exec_model)
            && ports.fs.exists(crt1_obj)
        {
            link_objects.insert(0, crt1_obj.to_path_buf());
        }
    }
    invoke_native_linker(tc, link_objects, plan, args, triple, ports)
}

/// Builds a `<out>.cmxa` library manifest alongside static archive `<dir>/lib<stem>.a` (or `.lib`) for `-a`.
///
/// # Arguments
/// * `user_units` - Ordered OCaml units packaged into the library archive.
/// * `link_objects` - Compiled `.o`/`.obj` files to archive.
/// * `plan` - [`FinalLinkPlan`] carrying `exe_out` (the `.cmxa` path) and `work_dir`.
/// * `args` - Driver CLI configuration (`-ccopt`, `-cclib`).
/// * `triple` - Target [`TargetTriple`].
/// * `tc` - [`DriverToolchainPaths`] providing `ar` / `llvm-ar` / `llvm-lib`.
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Errors
/// Returns [`OlangError`] on archiver failure or filesystem write failure.
fn finalize_library_archive_mode(
    user_units: &[LinkedUnitSpec],
    link_objects: &[PathBuf],
    plan: &FinalLinkPlan<'_>,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    tc: &DriverToolchainPaths,
    ports: &DriverPorts<'_>,
) -> OlangResult<()> {
    let cmxa_out = plan.exe_out;
    let dot_dir = Path::new(".");
    let out_dir = cmxa_out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(dot_dir);
    ports.fs.create_dir_all(out_dir)?;
    let naming = ArtifactNamingConvention::for_object_format(triple.object_format());
    let archive_filename = CmxaArchiveManifest::companion_static_archive_filename(cmxa_out, naming);
    let archive_path = out_dir.join(&archive_filename);
    if !link_objects.is_empty() {
        let effective_ar = if tc.archiver.0 == olang_types::compiler::StaticArchiverFlavor::PosixAr
        {
            (
                olang_types::compiler::StaticArchiverFlavor::PosixAr,
                tc.ar_bin.as_path(),
            )
        } else {
            (tc.archiver.0, tc.archiver.1.as_path())
        };
        archive_stdlib_objects(
            effective_ar,
            &archive_path,
            link_objects,
            ports.fs,
            ports.runner,
        )?;
    }

    let intf_cmi_ext = args.artifact_ext_style.cmi_ext();
    let native_cmx_ext = args.artifact_ext_style.cmx_ext();
    let mut manifest_units = Vec::with_capacity(user_units.len());
    for u in user_units {
        let lower = u.unit_name.to_ascii_lowercase();
        for ext in [intf_cmi_ext, native_cmx_ext, "ocmi", "ocmx"] {
            let staged = plan.work_dir.join(format!("{lower}.{ext}"));
            let pub_dest = out_dir.join(format!("{lower}.{ext}"));
            if ports.fs.exists(&staged) {
                let bytes = ports.fs.read_bytes(&staged)?;
                ports.fs.write_bytes(&pub_dest, &bytes)?;
            }
        }
        let ocmx_fname = format!("{lower}.{native_cmx_ext}");
        let ocmx_cand = out_dir.join(&ocmx_fname);
        let (rec_fname, rec_sha) = if ports.fs.exists(&ocmx_cand) {
            let raw = ports.fs.read_bytes(&ocmx_cand)?;
            (ocmx_fname, sha256_payload(&raw).to_hex_string())
        } else {
            (String::new(), String::new())
        };
        manifest_units.push(CmxaUnitEntry {
            unit_name: u.unit_name.clone(),
            init_symbol: format!("{}__init", u.unit_sym),
            ocmx_filename: rec_fname,
            ocmx_sha256_hex: rec_sha,
        });
    }

    CmxaArchiveManifest {
        archive_filename,
        units: manifest_units,
        ccopts: args.ccopts.clone(),
        cclibs: args.cclibs.clone(),
    }
    .write_to_fs(ports.fs, cmxa_out)
}

/// Compiles textual `llvm`-dialect `mlir_text` into `dest_obj` via `ports.llvm_target`.
///
/// # Arguments
/// * `unit_label` - Logical unit identifier for codegen metadata.
/// * `mlir_text` - Textual MLIR `llvm`-dialect module source.
/// * `dest_obj` - Destination `.o`/`.obj` file path.
/// * `work_dir` - Build working directory.
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Errors
/// Returns [`OlangError`] on LLVM codegen or I/O failure.
fn compile_synthetic_mlir_stub_object(
    unit_label: &str,
    mlir_text: String,
    dest_obj: &Path,
    work_dir: &Path,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    ports: &DriverPorts<'_>,
) -> OlangResult<()> {
    let meta = SourceUnitMetadata::new(
        NonEmptyText::new(unit_label)?,
        NonEmptyText::new(format!("{unit_label}.ml"))?,
        work_dir,
        LineNumber::ONE,
    );
    let opt = match args.lto_mode {
        LtoMode::Disabled => OptimizationLevel::O0,
        LtoMode::ThinLto | LtoMode::FullLto => args.opt_level,
    };
    let req = CodegenRequest::new(triple.clone(), opt, CodegenArtifactKind::NativeObject, meta)
        .with_lto_mode(args.lto_mode);
    let out =
        compile_llvm_dialect_module(ports.llvm_target, &VerifiedMlirText::new(mlir_text), &req)?;
    ports.fs.write_bytes(dest_obj, out.as_bytes())
}

/// Invokes a shared/relocatable linker command (`cc -shared` / `cc -r -nostdlib` / `lld-link /DLL`).
///
/// # Arguments
/// * `spec` - Prepared [`CommandSpec`].
/// * `out_path` - Target artifact path for error reporting.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Errors
/// Returns [`OlangError::NativeLink`] if `spec` exits non-zero.
fn run_checked_link_command(
    spec: &CommandSpec,
    out_path: &Path,
    runner: &dyn ProcessPort,
) -> OlangResult<()> {
    let res = runner.run_command(spec)?;
    if !res.exit_code.is_success() {
        return Err(OlangError::NativeLink {
            executable: out_path.to_path_buf(),
            reason: format!(
                "linker exited with code {}: {}",
                res.exit_code.raw_code(),
                res.stderr_utf8()?
            ),
        });
    }
    Ok(())
}

/// Links a native `.cmxs` shared plugin (`-shared`) exporting `@olang_plugin_init`.
///
/// # Arguments
/// * `user_units` - Ordered plugin OCaml units.
/// * `link_objects` - Compiled unit and C stub `.o`/`.obj` paths.
/// * `plan` - [`FinalLinkPlan`].
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
/// * `tc` - [`DriverToolchainPaths`].
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Errors
/// Returns [`OlangError`] on plugin entry codegen or shared-library link failure.
fn finalize_shared_plugin_mode(
    user_units: &[LinkedUnitSpec],
    link_objects: &[PathBuf],
    plan: &FinalLinkPlan<'_>,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    tc: &DriverToolchainPaths,
    ports: &DriverPorts<'_>,
) -> OlangResult<()> {
    let entry_obj = plan
        .work_dir
        .join(format!("olang_plugin_entry.{}", plan.obj_ext));
    let stub_mlir = synthesize_shared_plugin_entry_llvm_mlir(user_units, triple);
    compile_synthetic_mlir_stub_object(
        "olang_plugin_entry",
        stub_mlir,
        &entry_obj,
        plan.work_dir,
        args,
        triple,
        ports,
    )?;

    let mut cmd_args = Vec::new();
    let binary = if triple.object_format() == ObjectContainerFormat::CoffPe {
        cmd_args.push(OsString::from("/NOLOGO"));
        cmd_args.push(OsString::from("/DLL"));
        cmd_args.push(OsString::from("/EXPORT:olang_plugin_init"));
        let mut out_flag = OsString::from("/OUT:");
        out_flag.push(plan.exe_out.as_os_str());
        cmd_args.push(out_flag);
        let mut implib_flag = OsString::from("/IMPLIB:");
        implib_flag.push(plan.exe_out.with_extension("lib").as_os_str());
        cmd_args.push(implib_flag);
        for lib_dir in &tc.msvc_lib_dirs {
            let mut lp = OsString::from("/LIBPATH:");
            lp.push(lib_dir.as_os_str());
            cmd_args.push(lp);
        }
        cmd_args.push(entry_obj.as_os_str().to_owned());
        for obj in link_objects {
            cmd_args.push(obj.as_os_str().to_owned());
        }
        if let Some(ps) = plan.prepared_stdlib
            && ports.fs.exists(&ps.archive_path)
        {
            cmd_args.push(ps.archive_path.as_os_str().to_owned());
        }
        if ports.fs.exists(&tc.libolang_rt_path) {
            cmd_args.push(tc.libolang_rt_path.as_os_str().to_owned());
        }
        for extra in args.ccopts.iter().chain(&args.cclibs) {
            cmd_args.push(OsString::from(extra));
        }
        append_coff_import_libraries(&mut cmd_args, tc, args, triple);
        tc.linker.1.clone()
    } else {
        cmd_args.push(OsString::from("-shared"));
        if triple.object_format() == ObjectContainerFormat::MachO {
            cmd_args.push(OsString::from("-Wl,-undefined,dynamic_lookup"));
        } else {
            cmd_args.push(OsString::from("-Wl,-z,notext"));
        }
        cmd_args.push(entry_obj.as_os_str().to_owned());
        for obj in link_objects {
            cmd_args.push(obj.as_os_str().to_owned());
        }
        for extra in args.ccopts.iter().chain(&args.cclibs) {
            cmd_args.push(OsString::from(extra));
        }
        cmd_args.push(OsString::from("-o"));
        cmd_args.push(plan.exe_out.as_os_str().to_owned());
        tc.cc_bin.clone()
    };
    let spec = CommandSpec {
        binary,
        args: cmd_args,
        working_dir: None,
        env: host_toolchain_env(),
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    };
    run_checked_link_command(&spec, plan.exe_out, ports.runner)
}

/// Type-checks the synthesized `-pack` wrapper module and writes its `.cmi`/`.ocmi`, `.cmt`/`.ocmt`,
/// and `.cmx`/`.ocmx` sidecars.
///
/// # Arguments
/// * `user_units` - Ordered packed child units.
/// * `plan` - [`FinalLinkPlan`].
/// * `args` - [`OlangDriverArgs`].
/// * `triple` - Target [`TargetTriple`].
/// * `tc` - [`DriverToolchainPaths`].
/// * `ports` - [`DriverPorts`].
///
/// # Returns
/// Tuple `(pack_lower, typed, out_is_cmx)`.
///
/// # Errors
/// Returns [`OlangError`] on semantic or filesystem write failure.
fn emit_packed_module_sidecars_and_typecheck(
    user_units: &[LinkedUnitSpec],
    plan: &FinalLinkPlan<'_>,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    tc: &DriverToolchainPaths,
    ports: &DriverPorts<'_>,
) -> OlangResult<(String, TypedModule, bool)> {
    let pack_cap = unit_name_from_path(plan.exe_out)?;
    let pack_lower = pack_cap.to_ascii_lowercase();
    let dot_dir = Path::new(".");
    let out_dir = plan
        .exe_out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(dot_dir);
    ports.fs.create_dir_all(out_dir)?;

    let mut search_dirs: Vec<PathBuf> = vec![plan.work_dir.to_path_buf(), out_dir.to_path_buf()];
    for inp in &args.inputs {
        if let DriverInput::OcamlCompiledUnit(p)
        | DriverInput::NativeObject(p)
        | DriverInput::Implementation(p)
        | DriverInput::Interface(p) = inp
            && let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty())
        {
            let dir_buf = parent.to_path_buf();
            if !search_dirs.contains(&dir_buf) {
                search_dirs.push(dir_buf);
            }
        }
    }
    for d in args.include_dirs.iter().chain(&args.hidden_include_dirs) {
        search_dirs.push(resolve_plus_include_dir(d, Some(&tc.stdlib_src_dir)));
    }
    if let Some(ps) = plan.prepared_stdlib {
        search_dirs.push(ps.cmi_dir.clone());
    }
    let pack_cmi = out_dir.join(format!(
        "{pack_lower}.{}",
        args.artifact_ext_style.cmi_ext()
    ));
    let pack_ml_path = out_dir.join(format!("{pack_lower}.ml"));
    let pack_src = synthesize_packed_module_ml_source(user_units);
    let sema_cfg = SemaConfig {
        include_dirs: search_dirs,
        emit_ocmi_output: Some(pack_cmi.clone()),
        ..SemaConfig::default()
    };
    let typed = check_implementation(&pack_ml_path, &pack_src, &sema_cfg, Some(ports.fs))?;
    let _ = emit_verified_cmi(&typed, &pack_ml_path, &sema_cfg, Some(ports.fs))?;
    if args.bin_annot == BinAnnotMode::EmitOcmt {
        OcmtSummary::from_typed_module(&typed, &pack_ml_path).write_to_fs(
            ports.fs,
            &pack_cmi.with_extension(args.artifact_ext_style.cmt_impl_ext()),
        )?;
    }
    let summary = OcmxSummary {
        unit_name: UpperIdent::new(typed.unit_name.clone())?,
        target_triple: triple.clone(),
        opt_level: args.opt_level,
        exported_symbols: Vec::new(),
        constant_closures: Vec::new(),
        inlineable_functions: Vec::new(),
    };
    summary.write_to_fs(
        ports.fs,
        &pack_cmi.with_extension(args.artifact_ext_style.cmx_ext()),
    )?;
    let out_is_cmx = plan
        .exe_out
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("cmx") || e.eq_ignore_ascii_case("ocmx"));
    if out_is_cmx {
        summary.write_to_fs(ports.fs, plan.exe_out)?;
    }
    Ok((pack_lower, typed, out_is_cmx))
}

/// Builds a packed composite OCaml module (`-pack`) emitting `<out>.ocmi`/`.cmi`, `<out>.ocmx`/`.cmx`, and merged `<out>.o`.
///
/// # Arguments
/// * `user_units` - Ordered child units packed into the composite module.
/// * `link_objects` - Child `.o`/`.obj` object paths.
/// * `plan` - [`FinalLinkPlan`].
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
/// * `tc` - [`DriverToolchainPaths`].
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Errors
/// Returns [`OlangError`] on packed wrapper compilation or relocatable object merge failure.
fn finalize_packed_module_mode(
    user_units: &[LinkedUnitSpec],
    link_objects: &[PathBuf],
    plan: &FinalLinkPlan<'_>,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    tc: &DriverToolchainPaths,
    ports: &DriverPorts<'_>,
) -> OlangResult<()> {
    let (pack_lower, typed, out_is_cmx) =
        emit_packed_module_sidecars_and_typecheck(user_units, plan, args, triple, tc, ports)?;
    let (mut hloml_spec, _) = lower_typed_module_with_ocmx(&typed, &ImportedOcmxTable::default())?;
    let child_rewrites: Vec<(String, String)> = user_units
        .iter()
        .filter(|u| u.unit_sym != sanitize_symbol(&u.unit_name))
        .map(|u| (u.unit_name.clone(), u.unit_sym.clone()))
        .collect();
    if !child_rewrites.is_empty() {
        rewrite_mlir_spec_for_pack(
            &mut hloml_spec,
            &typed.unit_name,
            &typed.unit_name,
            &child_rewrites,
        );
    }
    let gc_mode = GcRootLoweringMode::default_for_target(triple);
    let mut mlir_be = MeliorBackend::new();
    let base_mlir = lower_hloml_spec_to_llvm_dialect_with_mode(
        &typed.unit_name,
        &hloml_spec,
        gc_mode,
        &mut mlir_be,
    )?;
    let slot_paths = collect_nested_slot_paths(&typed.sig_body, &typed.arena);
    let wrapped = append_unit_export_wrappers_with_mode(
        base_mlir.as_str(),
        &typed.unit_name,
        &slot_paths,
        gc_mode,
        stackmap_symbol_for_triple(triple),
    );
    let pack_sym = LinkedUnitSpec::from_unit_name(&typed.unit_name).unit_sym;
    let augmented = inject_packed_child_inits_into_mlir(&wrapped, &pack_sym, user_units);
    let wrapper_obj = plan
        .work_dir
        .join(format!("pack_wrapper_{pack_lower}.{}", plan.obj_ext));
    compile_synthetic_mlir_stub_object(
        &typed.unit_name,
        augmented,
        &wrapper_obj,
        plan.work_dir,
        args,
        triple,
        ports,
    )?;

    let mut all_objs = vec![wrapper_obj];
    all_objs.extend(link_objects.iter().cloned());
    let obj_dest = if out_is_cmx {
        plan.exe_out.with_extension(plan.obj_ext)
    } else {
        plan.exe_out.to_path_buf()
    };
    merge_relocatable_objects(&all_objs, &obj_dest, triple, tc, ports)
}

/// Merges `objs` into a single relocatable object `dest` via `cc -r -nostdlib` (or COFF static archiver).
///
/// # Arguments
/// * `objs` - Member `.o`/`.obj` paths.
/// * `dest` - Destination relocatable `.o`/`.obj` path.
/// * `triple` - Target [`TargetTriple`].
/// * `tc` - [`DriverToolchainPaths`].
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Errors
/// Returns [`OlangError`] if merging fails.
fn merge_relocatable_objects(
    objs: &[PathBuf],
    dest: &Path,
    triple: &TargetTriple,
    tc: &DriverToolchainPaths,
    ports: &DriverPorts<'_>,
) -> OlangResult<()> {
    if triple.object_format() == ObjectContainerFormat::CoffPe {
        return archive_stdlib_objects(
            (tc.archiver.0, tc.archiver.1.as_path()),
            dest,
            objs,
            ports.fs,
            ports.runner,
        );
    }
    let mut cmd_args = vec![OsString::from("-r"), OsString::from("-nostdlib")];
    for o in objs {
        cmd_args.push(o.as_os_str().to_owned());
    }
    cmd_args.push(OsString::from("-o"));
    cmd_args.push(dest.as_os_str().to_owned());
    let spec = CommandSpec {
        binary: tc.cc_bin.clone(),
        args: cmd_args,
        working_dir: None,
        env: host_toolchain_env(),
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    };
    run_checked_link_command(&spec, dest, ports.runner)
}

/// Packages C-embeddable OCaml objects or libraries for `-output-obj` and `-output-complete-obj`.
///
/// # Arguments
/// * `user_units` - Ordered user and precompiled OCaml units.
/// * `link_objects` - Compiled unit and C stub `.o`/`.obj` paths.
/// * `plan` - [`FinalLinkPlan`].
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
/// * `tc` - [`DriverToolchainPaths`].
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Errors
/// Returns [`OlangError`] on embedded startup codegen, archiving, or linker failure.
fn finalize_output_obj_mode(
    user_units: &[LinkedUnitSpec],
    link_objects: &[PathBuf],
    plan: &FinalLinkPlan<'_>,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    tc: &DriverToolchainPaths,
    ports: &DriverPorts<'_>,
) -> OlangResult<()> {
    let is_complete = args.link_artifact_mode == LinkArtifactMode::OutputCompleteObj;
    let mut all_units = initial_stdlib_linked_units(plan.prepared_stdlib);
    all_units.extend(user_units.iter().cloned());
    if !plan.any_unit_retains_effects {
        all_units.retain(|u| u.unit_name != "Effect");
    }
    let startup_obj = plan
        .work_dir
        .join(format!("olang_embedded_startup.{}", plan.obj_ext));
    let stub_mlir = synthesize_embedded_obj_startup_llvm_mlir(&all_units, args.stdlib_mode, triple);
    compile_synthetic_mlir_stub_object(
        "olang_embedded_init",
        stub_mlir,
        &startup_obj,
        plan.work_dir,
        args,
        triple,
        ports,
    )?;

    let mut inputs = vec![startup_obj];
    inputs.extend(link_objects.iter().cloned());
    if is_complete {
        if let Some(ps) = plan.prepared_stdlib
            && ports.fs.exists(&ps.archive_path)
        {
            inputs.push(ps.archive_path.clone());
        }
        inputs.push(tc.libolang_rt_path.clone());
    }

    let is_static_lib = plan
        .exe_out
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("a") || e.eq_ignore_ascii_case("lib"));
    if is_static_lib {
        let effective_ar = if tc.archiver.0 == olang_types::compiler::StaticArchiverFlavor::PosixAr
        {
            (
                olang_types::compiler::StaticArchiverFlavor::PosixAr,
                tc.ar_bin.as_path(),
            )
        } else {
            (tc.archiver.0, tc.archiver.1.as_path())
        };
        return archive_stdlib_objects(effective_ar, plan.exe_out, &inputs, ports.fs, ports.runner);
    }
    let is_shared_lib = plan.exe_out.extension().is_some_and(|e| {
        e.eq_ignore_ascii_case("so")
            || e.eq_ignore_ascii_case("dylib")
            || e.eq_ignore_ascii_case("dll")
            || e.eq_ignore_ascii_case("cmxs")
    });
    if is_shared_lib {
        let mut cmd_args = vec![OsString::from("-shared")];
        if !is_complete && triple.object_format() == ObjectContainerFormat::MachO {
            cmd_args.push(OsString::from("-Wl,-undefined,dynamic_lookup"));
        }
        for p in &inputs {
            cmd_args.push(p.as_os_str().to_owned());
        }
        if is_complete {
            cmd_args.push(OsString::from("-lm"));
            cmd_args.push(OsString::from("-lpthread"));
        }
        for extra in args.ccopts.iter().chain(&args.cclibs) {
            cmd_args.push(OsString::from(extra));
        }
        cmd_args.push(OsString::from("-o"));
        cmd_args.push(plan.exe_out.as_os_str().to_owned());
        let spec = CommandSpec {
            binary: tc.cc_bin.clone(),
            args: cmd_args,
            working_dir: None,
            env: host_toolchain_env(),
            timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
        };
        return run_checked_link_command(&spec, plan.exe_out, ports.runner);
    }
    merge_relocatable_objects(&inputs, plan.exe_out, triple, tc, ports)
}

/// Synthesizes and emits `@olang_program_entry` (`main`) into `olang_startup.o` without an explicit toolchain.
///
/// # Arguments
/// * `linked_units` - Ordered linked OCaml compilation units.
/// * `args` - Driver CLI configuration.
/// * `work_dir` - Ephemeral build directory.
/// * `triple` - Target [`TargetTriple`].
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Returns
/// Path to written `olang_startup.o`.
///
/// # Errors
/// Returns [`OlangError`] on LLVM codegen or I/O failure.
pub fn compile_startup_object(
    linked_units: &[LinkedUnitSpec],
    args: &OlangDriverArgs,
    work_dir: &Path,
    triple: &TargetTriple,
    ports: &DriverPorts<'_>,
) -> OlangResult<PathBuf> {
    compile_startup_object_with_toolchain(linked_units, args, work_dir, triple, None, ports)
}

/// Synthesizes `olang_startup.o`, adapting `WebAssembly` startup generation to discovered WASI `crt1` objects.
///
/// # Arguments
/// * `linked_units` - Ordered linked OCaml compilation units.
/// * `args` - Driver CLI configuration.
/// * `work_dir` - Ephemeral build directory.
/// * `triple` - Target [`TargetTriple`].
/// * `tc` - Optional [`DriverToolchainPaths`] inspected for WASI `crt1` / `libc.a`.
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Returns
/// Path to written `olang_startup.o`.
///
/// # Errors
/// Returns [`OlangError`] on LLVM codegen or I/O failure.
pub fn compile_startup_object_with_toolchain(
    linked_units: &[LinkedUnitSpec],
    args: &OlangDriverArgs,
    work_dir: &Path,
    triple: &TargetTriple,
    tc: Option<&DriverToolchainPaths>,
    ports: &DriverPorts<'_>,
) -> OlangResult<PathBuf> {
    compile_startup_object_with_wasm_effects(
        linked_units,
        args,
        work_dir,
        triple,
        tc,
        (
            WasmStartupEffectsMode::ElidedNoop,
            &RtOptionalSubsystem::ALL,
            StartupRuntimeMode::FullRuntime,
        ),
        ports,
    )
}

/// Synthesizes `olang_startup.o` with an explicit [`WasmStartupEffectsMode`], [`RtOptionalSubsystem`] slice, and [`StartupRuntimeMode`].
///
/// # Arguments
/// * `linked_units` - Ordered linked OCaml compilation units.
/// * `args` - Driver CLI configuration.
/// * `work_dir` - Ephemeral build directory.
/// * `triple` - Target [`TargetTriple`].
/// * `tc` - Optional [`DriverToolchainPaths`] inspected for WASI `crt1` / `libc.a`.
/// * `startup_opts` - `(wasm_effects_mode, enabled_subsystems, runtime_mode)` startup options tuple.
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Returns
/// Path to written `olang_startup.o`.
///
/// # Errors
/// Returns [`OlangError`] on LLVM codegen or I/O failure.
fn compile_startup_object_with_wasm_effects(
    linked_units: &[LinkedUnitSpec],
    args: &OlangDriverArgs,
    work_dir: &Path,
    triple: &TargetTriple,
    tc: Option<&DriverToolchainPaths>,
    startup_opts: (
        WasmStartupEffectsMode,
        &[RtOptionalSubsystem],
        StartupRuntimeMode,
    ),
    ports: &DriverPorts<'_>,
) -> OlangResult<PathBuf> {
    let (wasm_effects_mode, enabled_subsystems, runtime_mode) = startup_opts;
    let naming = ArtifactNamingConvention::for_object_format(triple.object_format());
    let startup_obj = work_dir.join(format!("olang_startup.{}", naming.object_extension()));
    let exec_model = args.effective_wasm_exec_model(triple);
    let has_wasi_crt = triple.object_format() == ObjectContainerFormat::Wasm
        && tc
            .and_then(|t| t.wasi_crt.crt1_for_exec_model(exec_model))
            .is_some_and(|(crt1, libc)| ports.fs.exists(crt1) && ports.fs.exists(libc));
    let requires_shadow_stack_fallback = linked_units
        .iter()
        .any(|u| u.frametable_mode == FrametableRegistrationMode::ShadowStackTable);
    let use_wasi_crt_reactor_ctors = has_wasi_crt && exec_model == WasmExecModel::Reactor;

    if requires_shadow_stack_fallback || use_wasi_crt_reactor_ctors {
        let startup_mlir = if use_wasi_crt_reactor_ctors {
            synthesize_wasi_crt_reactor_startup_llvm_mlir_with_subsystems(
                linked_units,
                enabled_subsystems,
            )
        } else {
            synthesize_startup_llvm_mlir_for_target_with_subsystems(
                linked_units,
                args.stdlib_mode,
                triple,
                enabled_subsystems,
            )
        };
        let verified_startup = VerifiedMlirText::new(startup_mlir);
        let startup_meta = SourceUnitMetadata::new(
            NonEmptyText::new("olang_program_entry")?,
            NonEmptyText::new("olang_startup.ml")?,
            work_dir,
            LineNumber::ONE,
        );
        let entry_opt_level = match args.lto_mode {
            LtoMode::Disabled => OptimizationLevel::O0,
            LtoMode::ThinLto | LtoMode::FullLto => args.opt_level,
        };
        let startup_req = CodegenRequest::new(
            triple.clone(),
            entry_opt_level,
            CodegenArtifactKind::NativeObject,
            startup_meta,
        )
        .with_lto_mode(args.lto_mode);
        let startup_out =
            compile_llvm_dialect_module(ports.llvm_target, &verified_startup, &startup_req)?;
        ports.fs.write_bytes(&startup_obj, startup_out.as_bytes())?;
        return Ok(startup_obj);
    }

    let startup_stackmap_symbol = match triple.object_format() {
        ObjectContainerFormat::MachO
        | ObjectContainerFormat::CoffPe
        | ObjectContainerFormat::Wasm => None,
        ObjectContainerFormat::Elf => {
            let sym = stackmap_symbol_for_triple(triple);
            (!sym.is_empty()).then(|| sym.to_owned())
        }
    };
    let wasm_crt_mode = if has_wasi_crt {
        WasmStartupCrtMode::ExternalCrtMain
    } else {
        WasmStartupCrtMode::StandaloneWasiStart
    };
    let startup_lto_mode = if triple.is_wasm() {
        LtoMode::Disabled
    } else {
        args.lto_mode
    };
    let mut startup_spec = StartupEntrySpec::new(
        triple.clone(),
        startup_lto_mode,
        startup_stackmap_symbol,
        linked_units
            .iter()
            .map(|u| format!("{}__init", u.unit_sym))
            .collect(),
    )
    .with_wasm_crt_mode(wasm_crt_mode)
    .with_wasm_effects_mode(wasm_effects_mode)
    .with_enabled_subsystems(enabled_subsystems.to_vec())
    .with_runtime_mode(runtime_mode);
    if triple.object_format() == ObjectContainerFormat::Wasm {
        startup_spec = startup_spec.with_wasm_exec_model(exec_model);
    }
    let startup_out = ports.llvm_target.emit_startup_entry_object(&startup_spec)?;
    ports.fs.write_bytes(&startup_obj, startup_out.as_bytes())?;
    Ok(startup_obj)
}
