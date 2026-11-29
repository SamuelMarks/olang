// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Relocatable toolchain discovery and cached `stdlib` `.ocmi` + `.o`/`.a` archive builder.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use olang_codegen::{
    CodegenArtifactKind, CodegenRequest, DebugInfoMode, LlvmTargetPort, SourceUnitMetadata,
    compile_llvm_dialect_module,
};
use olang_error::{OlangError, OlangResult};
use olang_lower_hloml::lower_typed_module_to_spec;
use olang_lower_oml::{
    hloml_passes::optimize_hloml, hloml_to_oml::convert_hloml_to_oml, oml_passes::optimize_oml,
    oml_to_llvm::convert_oml_to_llvm_text,
};
use olang_mlir::{MlirBackendPort, MlirEngine, Unregistered};
use olang_ports::{
    fs::FsPort,
    process::{CommandSpec, ProcessPort},
};
use olang_sema::{SemaConfig, check_implementation, check_interface, emit_verified_cmi};
use olang_types::{
    compiler::{OptimizationLevel, TargetTriple},
    modes::TimeoutMillis,
    paths::{MlirSourcePath, NonEmptyText},
    span::LineNumber,
};

use crate::{
    cli::CompanionLibrary,
    dep_graph::{STDLIB_BUILD_ORDER, extract_free_module_refs_ml, unit_name_from_path},
    startup::{LinkedUnitSpec, append_unit_export_wrappers_nested, collect_nested_slot_paths},
};

/// Resolved filesystem paths to `stdlib/`, `<caml/*.h>`, `libolang_rt.a`, cache dir, `cc`, and `ar`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriverToolchainPaths {
    /// Directory containing clean-room `stdlib/*.{mli,ml}` sources.
    pub stdlib_src_dir: PathBuf,
    /// Directory containing clean-room `<caml/*.h>` C FFI headers (`crates/olang-rt/include`).
    pub rt_include_dir: PathBuf,
    /// Path to static runtime archive `libolang_rt.a` (never `libasmrun.a`).
    pub libolang_rt_path: PathBuf,
    /// Persistent cache directory storing precompiled `stdlib` `.ocmi`, `.o`, and `libolang_stdlib.a`.
    pub cache_root_dir: PathBuf,
    /// System C compiler / linker driver (`cc`).
    pub cc_bin: PathBuf,
    /// Static archive indexer (`ar`).
    pub ar_bin: PathBuf,
}

impl DriverToolchainPaths {
    /// Relocatably discovers repository/installed `stdlib/` and `libolang_rt.a` relative to `exe_hint`.
    ///
    /// # Arguments
    /// * `exe_hint` - Optional path to the running `olang` binary (`std::env::current_exe()`).
    /// * `fs` - [`FsPort`] used to probe candidate directories and archives.
    ///
    /// # Returns
    /// Validated [`DriverToolchainPaths`].
    ///
    /// # Errors
    /// Returns [`OlangError::NativeLink`] if `stdlib/` or `libolang_rt.a` cannot be located.
    pub fn discover(exe_hint: Option<&Path>, fs: &dyn FsPort) -> OlangResult<Self> {
        let mut candidate_roots = Vec::new();
        if let Some(exe) = exe_hint {
            let mut cur = exe.parent();
            while let Some(dir) = cur {
                candidate_roots.push(dir.to_path_buf());
                cur = dir.parent();
            }
        }
        let manifest_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent);
        candidate_roots.extend(manifest_root.map(Path::to_path_buf));

        let (repo_root, stdlib_src_dir) = candidate_roots
            .iter()
            .find_map(|r| {
                let repo_stdlib = r.join("stdlib");
                if fs.exists(&repo_stdlib.join("stdlib.ml")) {
                    return Some((r.clone(), repo_stdlib));
                }
                let installed_stdlib = r.join("share").join("olang").join("stdlib");
                fs.exists(&installed_stdlib.join("stdlib.ml"))
                    .then(|| (r.clone(), installed_stdlib))
            })
            .ok_or_else(|| OlangError::NativeLink {
                executable: PathBuf::from("olang"),
                reason: String::from("could not locate clean-room stdlib/ directory"),
            })?;

        let mut rt_candidates = Vec::new();
        if let Some(exe_dir) = exe_hint.and_then(Path::parent) {
            rt_candidates.push(exe_dir.join("libolang_rt.a"));
            rt_candidates.extend(exe_dir.parent().into_iter().flat_map(|parent_dir| {
                [
                    parent_dir.join("libolang_rt.a"),
                    parent_dir.join("lib").join("libolang_rt.a"),
                ]
            }));
        }
        rt_candidates.push(repo_root.join("lib").join("libolang_rt.a"));
        rt_candidates.push(repo_root.join("target").join("debug").join("libolang_rt.a"));
        rt_candidates.push(
            repo_root
                .join("target")
                .join("release")
                .join("libolang_rt.a"),
        );

        let libolang_rt_path = rt_candidates
            .into_iter()
            .find(|p| fs.exists(p))
            .ok_or_else(|| OlangError::NativeLink {
                executable: PathBuf::from("olang"),
                reason: String::from("could not locate clean-room libolang_rt.a static library"),
            })?;

        let installed_inc = repo_root.join("include");
        let rt_include_dir = if fs.exists(&installed_inc.join("caml")) {
            installed_inc
        } else {
            repo_root.join("crates").join("olang-rt").join("include")
        };

        let default_cache_base = Path::new("target");
        let cache_base = libolang_rt_path.parent().unwrap_or(default_cache_base);
        Ok(Self {
            stdlib_src_dir,
            rt_include_dir,
            cache_root_dir: cache_base.join("olang-stdlib-cache"),
            libolang_rt_path,
            cc_bin: PathBuf::from("cc"),
            ar_bin: PathBuf::from("ar"),
        })
    }
}

/// Output of [`ensure_stdlib_artifacts`] providing `.ocmi` search dir, `.a` archive, and startup units.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedStdlib {
    /// Cache directory containing compiled `.ocmi` interface files.
    pub cmi_dir: PathBuf,
    /// Static archive `libolang_stdlib.a` bundling all required `stdlib` `.o` objects.
    pub archive_path: PathBuf,
    /// Ordered `stdlib` [`LinkedUnitSpec`]s to initialize before user units.
    pub linked_units: Vec<LinkedUnitSpec>,
}

/// Compiles a single `.ml` implementation into native `.o` object bytes (with unit export wrappers).
///
/// # Arguments
/// * `ml_path` - Source `.ml` path.
/// * `source_text` - UTF-8 OCaml implementation text.
/// * `sema_cfg` - [`SemaConfig`] supplying `-I` search directories and optional `.ocmi` output.
/// * `opt_level` - [`OptimizationLevel`].
/// * `debug_info` - [`DebugInfoMode`].
/// * `triple` - Target [`TargetTriple`].
/// * `ports` - `(fs, mlir_backend, llvm_target)` ports.
///
/// # Returns
/// Pair `(LinkedUnitSpec, object_bytes, warnings)`.
///
/// # Errors
/// Returns [`OlangError`] on frontend, lowering, verification, or codegen failure.
pub fn compile_ml_unit_to_object(
    ml_path: &Path,
    source_text: &str,
    sema_cfg: &SemaConfig,
    opt_level: OptimizationLevel,
    debug_info: DebugInfoMode,
    triple: &TargetTriple,
    ports: (&dyn FsPort, &mut dyn MlirBackendPort, &dyn LlvmTargetPort),
) -> OlangResult<(
    LinkedUnitSpec,
    Vec<u8>,
    Vec<olang_sema::checker::SemaDiagnostic>,
)> {
    let (fs, mlir_backend, llvm_target) = ports;
    let typed = check_implementation(ml_path, source_text, sema_cfg, Some(fs))?;
    if sema_cfg.emit_ocmi_output.is_some() {
        let _ = emit_verified_cmi(&typed, ml_path, sema_cfg, Some(fs))?;
    }
    let raw_hloml = lower_typed_module_to_spec(&typed)?;
    let hloml_spec = if opt_level == OptimizationLevel::O0 {
        raw_hloml
    } else {
        optimize_hloml(&raw_hloml)
    };
    let raw_oml = convert_hloml_to_oml(&hloml_spec)?;
    let oml_spec = if opt_level == OptimizationLevel::O0 {
        raw_oml
    } else {
        optimize_oml(&raw_oml)
    };
    let (raw_llvm_mlir, _) = convert_oml_to_llvm_text(&typed.unit_name, &oml_spec);
    let slot_paths = collect_nested_slot_paths(&typed.sig_body, &typed.arena);
    let wrapped_llvm_mlir =
        append_unit_export_wrappers_nested(&raw_llvm_mlir, &typed.unit_name, &slot_paths);

    let verified_llvm = {
        let engine = MlirEngine::<Unregistered>::new(mlir_backend).register_olang_dialects()?;
        let label = MlirSourcePath::new(format!("{}.mlir", typed.unit_name))?;
        engine.parse_and_verify_module(&label, &wrapped_llvm_mlir)?
    };

    let src_name = ml_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("unit.ml");
    let dot_dir = Path::new(".");
    let src_dir = ml_path.parent().unwrap_or(dot_dir);
    let meta = SourceUnitMetadata::new(
        NonEmptyText::new(typed.unit_name.clone())?,
        NonEmptyText::new(src_name)?,
        src_dir,
        LineNumber::ONE,
    );
    let req = CodegenRequest::new(
        triple.clone(),
        opt_level,
        CodegenArtifactKind::NativeObject,
        meta,
    )
    .with_debug_info(debug_info);
    let out = compile_llvm_dialect_module(llvm_target, &verified_llvm, &req)?;
    let spec = LinkedUnitSpec::from_unit_name(&typed.unit_name);
    Ok((spec, out.as_bytes().to_vec(), typed.warnings))
}

/// Resolves the transitive closure of `stdlib` unit stems required by `seed_refs` and `companions`.
///
/// # Arguments
/// * `stdlib_dir` - `stdlib/` source directory.
/// * `seed_refs` - External module names referenced by user units.
/// * `companions` - Explicitly linked [`CompanionLibrary`] archives.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Ordered vector of `stdlib/` stems following [`STDLIB_BUILD_ORDER`].
///
/// # Errors
/// Returns [`OlangError`] if a present `stdlib/*.ml` file fails dependency scanning.
fn compute_required_stdlib_stems(
    stdlib_dir: &Path,
    seed_refs: &BTreeSet<String>,
    companions: &[CompanionLibrary],
    fs: &dyn FsPort,
) -> OlangResult<Vec<String>> {
    let mut cap_to_stem: BTreeMap<String, String> = BTreeMap::new();
    for &stem in &STDLIB_BUILD_ORDER {
        let fake_path = PathBuf::from(format!("{stem}.ml"));
        if fs.exists(&stdlib_dir.join(&fake_path)) {
            cap_to_stem.insert(
                unit_name_from_path(&fake_path).unwrap_or_default(),
                stem.to_owned(),
            );
        }
    }

    let mut needed_stems: BTreeSet<String> = BTreeSet::new();
    let mut worklist: Vec<String> = Vec::new();
    if cap_to_stem.contains_key("Stdlib") {
        needed_stems.insert(String::from("stdlib"));
        worklist.push(String::from("stdlib"));
    }
    for comp in companions {
        for &st in comp.unit_stems() {
            if fs.exists(&stdlib_dir.join(format!("{st}.ml"))) && needed_stems.insert(st.to_owned())
            {
                worklist.push(st.to_owned());
            }
        }
    }
    for r in seed_refs {
        if let Some(stem) = cap_to_stem.get(r)
            && needed_stems.insert(stem.clone())
        {
            worklist.push(stem.clone());
        }
    }

    while let Some(stem) = worklist.pop() {
        if stem == "stdlib" {
            continue;
        }
        let ml_path = stdlib_dir.join(format!("{stem}.ml"));
        let ml_src = fs.read_to_string(&ml_path)?;
        let refs = extract_free_module_refs_ml(&ml_path, &ml_src)?;
        for dep_cap in refs {
            if let Some(dep_stem) = cap_to_stem.get(&dep_cap)
                && needed_stems.insert(dep_stem.clone())
            {
                worklist.push(dep_stem.clone());
            }
        }
    }

    let mut ordered = Vec::new();
    for &stem in &STDLIB_BUILD_ORDER {
        if needed_stems.contains(stem) {
            ordered.push(stem.to_owned());
        }
    }
    Ok(ordered)
}

/// Computes a 64-bit FNV-1a content fingerprint across all present `stdlib/*.{mli,ml}` sources.
///
/// # Arguments
/// * `stdlib_dir` - `stdlib/` source directory.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Deterministic 64-bit FNV-1a hash invalidating cached `.ocmi`/`.o` artifacts on any `stdlib` edit.
fn compute_stdlib_tree_digest(stdlib_dir: &Path, fs: &dyn FsPort) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &stem in &STDLIB_BUILD_ORDER {
        for ext in ["mli", "ml"] {
            if let Ok(bytes) = fs.read_bytes(&stdlib_dir.join(format!("{stem}.{ext}"))) {
                for &b in &bytes {
                    hash ^= u64::from(b);
                    hash = hash.wrapping_mul(0x0100_0000_01b3);
                }
            }
        }
    }
    hash
}

/// Builds and caches `.ocmi` interfaces, `.o` objects, and `libolang_stdlib.a` for required `stdlib` units.
///
/// # Arguments
/// * `toolchain` - Resolved [`DriverToolchainPaths`].
/// * `seed_refs` - External module names referenced by user units.
/// * `companions` - Requested [`CompanionLibrary`] archives.
/// * `opt_level` - [`OptimizationLevel`].
/// * `triple` - Target [`TargetTriple`].
/// * `ports` - `(fs, runner, mlir_backend, llvm_target)` ports.
///
/// # Returns
/// [`PreparedStdlib`] ready for typechecking and native linking.
///
/// # Errors
/// Returns [`OlangError`] on `stdlib` compilation or `ar` archiving failure.
pub fn ensure_stdlib_artifacts(
    toolchain: &DriverToolchainPaths,
    seed_refs: &BTreeSet<String>,
    companions: &[CompanionLibrary],
    opt_level: OptimizationLevel,
    triple: &TargetTriple,
    ports: (
        &dyn FsPort,
        &dyn ProcessPort,
        &mut dyn MlirBackendPort,
        &dyn LlvmTargetPort,
    ),
) -> OlangResult<PreparedStdlib> {
    let (fs, runner, mlir_backend, llvm_target) = ports;
    let tree_digest = compute_stdlib_tree_digest(&toolchain.stdlib_src_dir, fs);
    let profile_dir = toolchain.cache_root_dir.join(format!(
        "{}-{}-{tree_digest:016x}",
        opt_level.as_cli_flag().trim_start_matches('-'),
        triple.as_str()
    ));
    let cmi_pool_dir = profile_dir.join("cmi");
    let obj_dir = profile_dir.join("obj");
    fs.create_dir_all(&cmi_pool_dir)?;
    fs.create_dir_all(&obj_dir)?;

    let required_stems =
        compute_required_stdlib_stems(&toolchain.stdlib_src_dir, seed_refs, companions, fs)?;

    let mut stem_mask = 0_u128;
    for &known in &STDLIB_BUILD_ORDER {
        stem_mask = stem_mask.wrapping_shl(1);
        if required_stems.iter().any(|s| s == known) {
            stem_mask |= 1;
        }
    }
    let mask_cmi_dir = profile_dir.join(format!("cmi_{stem_mask:018x}"));
    fs.create_dir_all(&mask_cmi_dir)?;

    let mut obj_paths = Vec::with_capacity(required_stems.len());
    let mut linked_units = Vec::with_capacity(required_stems.len());
    for stem in &required_stems {
        let mli_path = toolchain.stdlib_src_dir.join(format!("{stem}.mli"));
        let ml_path = toolchain.stdlib_src_dir.join(format!("{stem}.ml"));
        let cap_name = unit_name_from_path(&ml_path)?;
        let cmi_fname = format!("{}.ocmi", cap_name.to_ascii_lowercase());
        let pool_cmi = cmi_pool_dir.join(&cmi_fname);
        if fs.exists(&mli_path) && !fs.exists(&pool_cmi) {
            let mli_src = fs.read_to_string(&mli_path)?;
            let cfg = SemaConfig {
                include_dirs: vec![mask_cmi_dir.clone()],
                emit_ocmi_output: Some(pool_cmi.clone()),
            };
            let typed_mli = check_interface(&mli_path, &mli_src, &cfg, Some(fs))?;
            let _ = emit_verified_cmi(&typed_mli, &mli_path, &cfg, Some(fs))?;
        }

        let obj_path = obj_dir.join(format!("{stem}.o"));
        if !fs.exists(&obj_path) {
            let ml_src = fs.read_to_string(&ml_path)?;
            let cfg = SemaConfig {
                include_dirs: vec![mask_cmi_dir.clone()],
                emit_ocmi_output: None,
            };
            let (_, obj_bytes, _) = compile_ml_unit_to_object(
                &ml_path,
                &ml_src,
                &cfg,
                opt_level,
                DebugInfoMode::Disabled,
                triple,
                (fs, mlir_backend, llvm_target),
            )?;
            fs.write_bytes(&obj_path, &obj_bytes)?;
        }

        if fs.exists(&pool_cmi) {
            let staged_cmi = mask_cmi_dir.join(&cmi_fname);
            if !fs.exists(&staged_cmi) {
                let raw_cmi = fs.read_bytes(&pool_cmi)?;
                fs.write_bytes(&staged_cmi, &raw_cmi)?;
            }
        }
        obj_paths.push(obj_path);
        linked_units.push(LinkedUnitSpec::from_unit_name(&cap_name));
    }

    let archive_tag = format!("libolang_stdlib_{stem_mask:018x}.a");
    let archive_path = profile_dir.join(archive_tag);
    if !fs.exists(&archive_path) && !obj_paths.is_empty() {
        archive_stdlib_objects(&toolchain.ar_bin, &archive_path, &obj_paths, fs, runner)?;
    }

    Ok(PreparedStdlib {
        cmi_dir: mask_cmi_dir,
        archive_path,
        linked_units,
    })
}

/// Archives `obj_paths` into `archive_path` atomically via `ar rcs` on a process-unique staging file.
///
/// # Arguments
/// * `ar_bin` - `ar` executable path.
/// * `archive_path` - Destination `.a` archive path.
/// * `obj_paths` - Member `.o` object paths.
/// * `fs` - [`FsPort`] used for atomic staging publication.
/// * `runner` - [`ProcessPort`].
///
/// # Errors
/// Returns [`OlangError::NativeLink`] if `ar` exits non-zero.
fn archive_stdlib_objects(
    ar_bin: &Path,
    archive_path: &Path,
    obj_paths: &[PathBuf],
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<()> {
    let fname = archive_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("libolang_stdlib.a");
    let tmp_archive = archive_path.with_file_name(format!(".{fname}.tmp.{}.a", std::process::id()));
    let mut ar_args = vec![OsString::from("rcs"), tmp_archive.as_os_str().to_owned()];
    for op in obj_paths {
        ar_args.push(op.as_os_str().to_owned());
    }
    let mut env = BTreeMap::new();
    env.extend(
        std::env::var("PATH")
            .ok()
            .map(|p| (String::from("PATH"), p)),
    );
    let spec = CommandSpec {
        binary: ar_bin.to_path_buf(),
        args: ar_args,
        working_dir: None,
        env,
        timeout: TimeoutMillis::THIRTY_SECONDS,
    };
    let out = runner.run_command(&spec)?;
    if !out.exit_code.is_success() {
        let _ = std::fs::remove_file(&tmp_archive);
        return Err(OlangError::NativeLink {
            executable: archive_path.to_path_buf(),
            reason: format!(
                "ar failed (exit {}): {}",
                out.exit_code.raw_code(),
                out.stderr_utf8()?
            ),
        });
    }
    if fs.exists(&tmp_archive) {
        let ar_bytes = fs.read_bytes(&tmp_archive)?;
        fs.write_bytes(archive_path, &ar_bytes)?;
        let _ = std::fs::remove_file(&tmp_archive);
    }
    Ok(())
}
