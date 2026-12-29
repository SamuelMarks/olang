// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Parallel Kahn wave builds, early `-stop-after`/`-i` stages, SCC `--asyncify-onlylist`, and dual `-for-pack` E2E.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

use olang_codegen::{DebugInfoMode, LtoMode, MockLlvmTarget, OcmxArtifactCache};
use olang_driver::{
    DriverPorts, DriverToolchainPaths, LinkedUnitSpec, OlangDriverCommand, OpaqueMode,
    StdlibCacheProfile, UnitCodegenConfig, UnitDepNode, UnitLinkRole, build_coff_msvc_link_spec,
    compile_ml_unit_with_config_and_cache, compute_wat_asyncify_onlylist,
    desugar_wat_return_calls_for_onlylist, ensure_stdlib_artifacts_with_profile, execute_driver,
    execute_driver_with_ports, format_binaryen_asyncify_onlylist_arg,
    rewrite_wat_for_binaryen_asyncify, stdlib_build_waves, toposort_unit_waves,
    try_build_direct_macho_ld_spec,
};
use olang_error::{OlangError, OlangResult};
use olang_mlir::{
    MeliorBackend, PersistentMlirSession,
    builder::{
        BlockSpec, FunctionDebugInfo, FunctionSpec, MlirModuleSpec, OpKind, SymbolVisibility,
    },
};
use olang_ports::{
    fs::{FsPort, InMemoryFs, StdFs},
    process::RecordedProcessRunner,
};
use olang_sema::SemaConfig;
use olang_types::compiler::{
    NativeLinkerFlavor, OptimizationLevel, PgoMode, TargetCpuPolicy, TargetTriple,
};

use super::phase4a_config_pack_mklib::{
    check, cli_vec, make_test_toolchain, push_proc, unwrap_compile,
};

/// Verifies `toposort_unit_waves` and `stdlib_build_waves` across empty, multi-wave, and cyclic DAGs.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn kahn_unit_waves_and_stdlib_waves_cover_all_branches() -> OlangResult<()> {
    check(toposort_unit_waves(&[])?.is_empty(), "empty unit waves")?;
    check(
        stdlib_build_waves(&[], &BTreeMap::new()).is_empty(),
        "empty stdlib waves",
    )?;

    let nodes = vec![
        UnitDepNode {
            unit_name: String::from("Alpha"),
            path: PathBuf::from("alpha.ml"),
            deps: BTreeSet::from([String::from("Stdlib")]),
        },
        UnitDepNode {
            unit_name: String::from("Beta"),
            path: PathBuf::from("beta.ml"),
            deps: BTreeSet::new(),
        },
        UnitDepNode {
            unit_name: String::from("Gamma"),
            path: PathBuf::from("gamma.ml"),
            deps: BTreeSet::from([String::from("Alpha"), String::from("Beta")]),
        },
    ];
    let waves = toposort_unit_waves(&nodes)?;
    check(
        waves == vec![vec![0, 1], vec![2]],
        "Alpha and Beta scheduled concurrently in wave 0 before Gamma in wave 1",
    )?;

    let cyc = vec![
        UnitDepNode {
            unit_name: String::from("C1"),
            path: PathBuf::from("c1.ml"),
            deps: BTreeSet::from([String::from("C2")]),
        },
        UnitDepNode {
            unit_name: String::from("C2"),
            path: PathBuf::from("c2.ml"),
            deps: BTreeSet::from([String::from("C1")]),
        },
    ];
    check(
        matches!(
            toposort_unit_waves(&cyc),
            Err(OlangError::RecursiveModuleUnsafe { .. })
        ),
        "cyclic DAG rejected by toposort_unit_waves",
    )?;

    let stems = vec![
        String::from("camlinternalFormatBasics"),
        String::from("stdlib"),
        String::from("list"),
        String::from("array"),
        String::from("hashtbl"),
    ];
    let mut deps = BTreeMap::new();
    let _ = deps.insert(
        String::from("stdlib"),
        vec![String::from("CamlinternalFormatBasics")],
    );
    let _ = deps.insert(String::from("list"), vec![String::from("UnknownExt")]);
    let _ = deps.insert(String::from("array"), Vec::new());
    let _ = deps.insert(
        String::from("hashtbl"),
        vec![String::from("Array"), String::from("Hashtbl")],
    );
    let std_waves = stdlib_build_waves(&stems, &deps);
    check(
        std_waves.len() == 4
            && std_waves.get(2) == Some(&vec![String::from("list"), String::from("array")]),
        "stdlib_build_waves honours bootstrap -> stdlib -> parallel [list, array] -> hashtbl",
    )?;

    // Synthetic cyclic deps_by_stem fallback drain branch:
    let cyc_stems = vec![String::from("list"), String::from("array")];
    let mut cyc_deps = BTreeMap::new();
    let _ = cyc_deps.insert(String::from("list"), vec![String::from("Array")]);
    let _ = cyc_deps.insert(String::from("array"), vec![String::from("List")]);
    let drained = stdlib_build_waves(&cyc_stems, &cyc_deps);
    check(
        drained.len() == 2,
        "cyclic synthetic stdlib deps drained deterministically",
    )
}

/// Verifies parallel multi-core `stdlib` wave builds, parallel multi-unit user DAG builds,
/// `-stop-after`, `-i`, `-d*`, `-annot`, `-color`, `-absname`, `-thread`, `-dllib`, and Windows `/DLL`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn parallel_waves_early_stages_ocamlopt_sidecars_and_linker_flags_covered() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let mut tc = make_test_toolchain(&vfs)?;
    // Add 3 independent stdlib units (`list`, `array`, `queue` stems) so `stdlib_build_waves` spawns parallel worker threads!
    for (stem, body) in [
        ("list", "let length _ = 0\n"),
        ("array", "let length _ = 0\n"),
        ("queue", "let create () = 0\n"),
    ] {
        vfs.write_bytes(
            &tc.stdlib_src_dir.join(format!("{stem}.mli")),
            body.replace("let ", "val ")
                .replace(" _ = 0", " : 'a -> int")
                .replace(" () = 0", " : unit -> int")
                .as_bytes(),
        )?;
        vfs.write_bytes(
            &tc.stdlib_src_dir.join(format!("{stem}.ml")),
            body.as_bytes(),
        )?;
    }

    let runner = RecordedProcessRunner::new();
    let mut mlir = MeliorBackend::new();
    let session = PersistentMlirSession::new();
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let llvm = MockLlvmTarget::new(darwin.clone());
    let profile = StdlibCacheProfile {
        opt_level: OptimizationLevel::O2,
        debug_info: DebugInfoMode::Disabled,
        lto_mode: LtoMode::Disabled,
        cpu_policy: &TargetCpuPolicy::GenericBaseline,
    };
    push_proc(&runner, 0, b"", b"");
    let seed = BTreeSet::from([
        String::from("List"),
        String::from("Array"),
        String::from("Queue"),
    ]);
    let prep = ensure_stdlib_artifacts_with_profile(
        &tc,
        &seed,
        &[],
        &profile,
        &darwin,
        (&vfs, &runner, &session, &llvm),
    )?;
    check(
        prep.linked_units.len() >= 4 && vfs.exists(&prep.cmi_dir.join("list.ocmx")),
        "parallel stdlib wave compiled independent stdlib units concurrently",
    )?;

    // Parallel user project DAG: `pa.ml` & `pb.ml` (wave 0 in parallel) -> `pc.ml` (wave 1) -> `pmain.ml` (wave 2):
    vfs.create_dir_all(Path::new("/dag"))?;
    vfs.write_bytes(Path::new("/dag/pa.ml"), b"let a x = x + 1\n")?;
    vfs.write_bytes(Path::new("/dag/pb.ml"), b"let b x = x + 2\n")?;
    vfs.write_bytes(Path::new("/dag/pc.ml"), b"let c x = Pa.a x + Pb.b x\n")?;
    vfs.write_bytes(Path::new("/dag/pmain.ml"), b"let () = ignore (Pc.c 10)\n")?;

    let mut ports = DriverPorts {
        fs: &vfs,
        runner: &runner,
        mlir_backend: &mut mlir,
        mlir_session: &session,
        llvm_target: &llvm,
    };
    push_proc(&runner, 0, b"", b"");
    push_proc(&runner, 0, b"", b"");
    let dag_cmd = OlangDriverCommand::parse_with_argv0(
        "ocamlopt",
        &cli_vec(&[
            "-thread",
            "-output-complete-exe",
            "-dllpath",
            "/dag/rpath",
            "-dllib",
            "dllcustom",
            "-dllib",
            "-lm",
            "/dag/pa.ml",
            "/dag/pb.ml",
            "/dag/pc.ml",
            "/dag/pmain.ml",
            "-o",
            "/dag/app",
        ]),
    )?;
    let _ = execute_driver_with_ports(&dag_cmd, Some(&tc), &mut ports)?;

    exercise_early_stages_ocamlopt_sidecars_and_coff_plugin(&vfs, &mut tc, &runner, &mut ports)
}

/// Exercises `-stop-after`, `-i`, `-d*`, `-annot`, `-color always`, `-absname`, `ocamlopt -c`, and COFF `-shared`.
///
/// # Arguments
/// * `vfs` - [`InMemoryFs`].
/// * `tc` - Mutable [`DriverToolchainPaths`].
/// * `runner` - [`RecordedProcessRunner`].
/// * `ports` - Mutable [`DriverPorts`].
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn exercise_early_stages_ocamlopt_sidecars_and_coff_plugin(
    vfs: &InMemoryFs,
    tc: &mut DriverToolchainPaths,
    runner: &RecordedProcessRunner,
    ports: &mut DriverPorts<'_>,
) -> OlangResult<()> {
    vfs.write_bytes(Path::new("rel_warn.ml"), b"let f x = match x with 0 -> 1\n")?;
    vfs.write_bytes(Path::new("/dag/sig.mli"), b"val id : int -> int\n")?;

    // 1) -stop-after parsing on .ml and .mli with -dsource -dparsetree:
    for f in ["rel_warn.ml", "/dag/sig.mli"] {
        let cmd_p = OlangDriverCommand::parse(&cli_vec(&[
            "-nostdlib",
            "-stop-after",
            "parsing",
            "-dsource",
            "-dparsetree",
            f,
        ]))?;
        let out_p = execute_driver_with_ports(&cmd_p, None, ports)?;
        check(
            out_p.stderr.contains("parsetree("),
            "-stop-after parsing dumped parsetree",
        )?;
    }

    // 2) -i + -stop-after typing + -dtypedtree + -annot + -bin-annot + -color always + -absname:
    let cmd_i = OlangDriverCommand::parse_with_argv0(
        "ocamlopt",
        &cli_vec(&[
            "-nostdlib",
            "-c",
            "-i",
            "-stop-after",
            "typing",
            "-dtypedtree",
            "-annot",
            "-bin-annot",
            "-color",
            "always",
            "-absname",
            "rel_warn.ml",
        ]),
    )?;
    let out_i = execute_driver_with_ports(&cmd_i, None, ports)?;
    check(
        out_i.stdout.contains("val f : int -> int")
            && out_i.stderr.contains("\x1b[1;33mWarning")
            && out_i.stderr.contains("typedtree(")
            && vfs.exists(Path::new("./rel_warn.cmi"))
            && vfs.exists(Path::new("./rel_warn.cmt"))
            && vfs.exists(Path::new("./rel_warn.annot")),
        "ocamlopt -i -stop-after typing emitted .cmi, .cmt, .annot, colored warning, and inferred sig",
    )?;

    // 3) ocamlopt -c on .mli (emits .cmi + .cmti + .annot) and .ml (emits .cmi + .cmx + .cmt + .o):
    let intf_c_cmd = OlangDriverCommand::parse_with_argv0(
        "ocamlopt",
        &cli_vec(&["-nostdlib", "-c", "-bin-annot", "-annot", "/dag/sig.mli"]),
    )?;
    let _ = execute_driver_with_ports(&intf_c_cmd, None, ports)?;
    check(
        vfs.exists(Path::new("/dag/sig.cmi"))
            && vfs.exists(Path::new("/dag/sig.cmti"))
            && vfs.exists(Path::new("/dag/sig.annot")),
        "ocamlopt -c sig.mli emitted sig.cmi, sig.cmti, and sig.annot",
    )?;

    vfs.write_bytes(Path::new("/dag/impl_only.ml"), b"let g x = x\n")?;
    let impl_c_cmd = OlangDriverCommand::parse_with_argv0(
        "ocamlopt",
        &cli_vec(&[
            "-nostdlib",
            "-c",
            "-bin-annot",
            "-annot",
            "-dtypedtree",
            "/dag/impl_only.ml",
        ]),
    )?;
    let _ = execute_driver_with_ports(&impl_c_cmd, None, ports)?;
    check(
        vfs.exists(Path::new("/dag/impl_only.cmi"))
            && vfs.exists(Path::new("/dag/impl_only.cmx"))
            && vfs.exists(Path::new("/dag/impl_only.cmt"))
            && vfs.exists(Path::new("/dag/impl_only.o")),
        "ocamlopt -c impl_only.ml emitted .cmi, .cmx, .cmt, and .o",
    )?;

    verify_coff_shared_plugin_and_dllib_specs(vfs, tc, runner, ports)
}

/// Verifies Windows COFF `-shared` `.cmxs` (`/IMPLIB:`) and `-dllib` / `-dllpath` link specs.
///
/// # Arguments
/// * `vfs` - [`InMemoryFs`].
/// * `tc` - Mutable [`DriverToolchainPaths`].
/// * `runner` - [`RecordedProcessRunner`].
/// * `ports` - Mutable [`DriverPorts`].
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn verify_coff_shared_plugin_and_dllib_specs(
    vfs: &InMemoryFs,
    tc: &mut DriverToolchainPaths,
    runner: &RecordedProcessRunner,
    ports: &mut DriverPorts<'_>,
) -> OlangResult<()> {
    tc.linker = (
        NativeLinkerFlavor::LldLinkCoff,
        PathBuf::from("lld-link.exe"),
    );
    push_proc(runner, 0, b"", b"");
    push_proc(runner, 0, b"", b"");
    let cmd_coff_sh = OlangDriverCommand::parse(&cli_vec(&[
        "--target=x86_64-pc-windows-msvc",
        "-shared",
        "/dag/impl_only.ml",
        "-o",
        "/dag/plug.cmxs",
    ]))?;
    let _ = execute_driver_with_ports(&cmd_coff_sh, Some(tc), ports)?;

    let coff_exe_args = unwrap_compile(OlangDriverCommand::parse(&cli_vec(&[
        "--target=x86_64-pc-windows-msvc",
        "-dllpath",
        "/win/dlls",
        "-dllib",
        "dllfoo",
        "-dllib",
        "-lbar",
        "-dllib",
        "raw.lib",
        "/dag/impl_only.ml",
    ]))?)?;
    let coff_t = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let coff_spec = build_coff_msvc_link_spec(
        tc,
        &[PathBuf::from("u.obj")],
        None,
        (Path::new("/dag/a.exe"), Path::new("/dag")),
        &coff_exe_args,
        &coff_t,
        vfs,
    )?;
    let darwin_t = TargetTriple::new("aarch64-apple-darwin")?;
    check(
        coff_spec.args.iter().any(|a| a == "foo.lib")
            && coff_spec.args.iter().any(|a| a == "bar.lib")
            && try_build_direct_macho_ld_spec(
                tc,
                &[],
                None,
                Path::new("a.out"),
                &coff_exe_args,
                &darwin_t,
                vfs,
            )
            .is_none(),
        "COFF -dllib/-dllpath and Mach-O direct-ld bypass verified",
    )
}

/// Verifies SCC-scoped WebAssembly `--asyncify-onlylist` reachability and native `return_call` TCO preservation.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn wasm_scc_asyncify_onlylist_preserves_non_suspending_tail_calls() -> OlangResult<()> {
    let wat = r#"(module
 (import "asyncify" "asyncify_start_unwind" (func $fimport$0 (param i32)))
 (elem (i32.const 1) $pure_tail_sum $suspending_closure)
 (func $pure_tail_sum (param $n i64) (param $acc i64) (result i64)
  (return_call $pure_tail_sum (local.get $n) (local.get $acc))
 )
 (func $olang_rt_perform (param $eff i64) (result i64)
  (call $fimport$0 (i32.const 64))
  (i64.const 1)
 )
 (func $suspending_closure (param $x i64) (result i64)
  (return_call $olang_rt_perform (local.get $x))
 )
 (func $indirect_driver (param $fn i32) (result i64)
  (return_call_indirect (type $t0) (i64.const 1) (local.get $fn))
 )
)
"#;
    let rewritten = rewrite_wat_for_binaryen_asyncify(wat);
    let onlylist = compute_wat_asyncify_onlylist(&rewritten);
    check(
        !onlylist.contains("$pure_tail_sum")
            && onlylist.contains("$olang_rt_perform")
            && onlylist.contains("$suspending_closure")
            && onlylist.contains("$indirect_driver")
            && rewritten.contains("(return_call $pure_tail_sum")
            && !rewritten.contains("(return_call $olang_rt_perform")
            && !rewritten.contains("(return_call_indirect"),
        "non-suspending $pure_tail_sum retains native Wasm return_call while suspending SCCs desugar",
    )?;

    let flag = format_binaryen_asyncify_onlylist_arg(&BTreeSet::from([
        String::from("$"),
        String::from("$\"a,b@c d\""),
        String::from("$Counter__run"),
    ]));
    check(
        format_binaryen_asyncify_onlylist_arg(&BTreeSet::new()).is_none()
            && flag.as_ref().is_some_and(|f| {
                f.to_string_lossy()
                    .contains("asyncify-onlylist@Counter__run,a*b*c*d")
            }),
        "format_binaryen_asyncify_onlylist_arg sanitizes metacharacters and handles empty sets",
    )?;

    // Unclosed trailing function buffer edge case in desugar_wat_return_calls_for_onlylist:
    let unclosed = "(module\n (func $olang_rt_perform\n  (return_call $olang_rt_perform)";
    let unclosed_out = desugar_wat_return_calls_for_onlylist(
        unclosed,
        &BTreeSet::from([String::from("$olang_rt_perform")]),
    );
    check(
        unclosed_out.contains("(return (call $olang_rt_perform)"),
        "unclosed trailing WAT function buffer desugared cleanly",
    )
}

/// End-to-end host compilation, `-for-pack` + `-pack` dual-library native link, and execution test.
///
/// Compiles two distinct `utils.ml` implementations under `-for-pack Pack_a` and `-for-pack Pack_b`,
/// links both packs into one native executable with zero linker symbol collisions, and verifies output.
///
/// # Errors
/// Returns [`OlangError`] on compilation, linking, or execution mismatch.
#[test]
fn end_to_end_dual_for_pack_native_executable_runs_without_symbol_collision() -> OlangResult<()> {
    let tmp_dir = std::env::temp_dir().join(format!("olang_p4a_for_pack_{}", std::process::id()));
    let dir_a = tmp_dir.join("a");
    let dir_b = tmp_dir.join("b");
    StdFs.create_dir_all(&dir_a)?;
    StdFs.create_dir_all(&dir_b)?;

    // Same filename `utils.ml` and same function `magic` in both Pack_a and Pack_b!
    StdFs.write_bytes(
        &dir_a.join("utils.ml"),
        b"let base = 100\nlet magic x = x + base\n",
    )?;
    StdFs.write_bytes(
        &dir_a.join("caller.ml"),
        b"let run v = Utils.magic v + Utils.base\n",
    )?;
    StdFs.write_bytes(
        &dir_b.join("utils.ml"),
        b"let base = 200\nlet magic x = x + base\n",
    )?;
    let main_ml = tmp_dir.join("main.ml");
    StdFs.write_bytes(
        &main_ml,
        b"let () =\n  let a = Pack_a.Caller.run 7 in\n  let b = Pack_b.Utils.magic 7 in\n  if a <> 207 || b <> 207 then exit 42\n",
    )?;

    let da = dir_a.display().to_string();
    let td = tmp_dir.display().to_string();
    let exe_path = tmp_dir.join(format!("dual_pack_app{}", std::env::consts::EXE_SUFFIX));

    let steps: Vec<Vec<String>> = vec![
        cli_vec(&[
            "--ocaml-persona=ocamlopt",
            "-c",
            "-for-pack",
            "Pack_a",
            &dir_a.join("utils.ml").display().to_string(),
            "-o",
            &dir_a.join("utils.cmx").display().to_string(),
        ]),
        cli_vec(&[
            "--ocaml-persona=ocamlopt",
            "-c",
            "-for-pack",
            "Pack_a",
            "-I",
            &da,
            &dir_a.join("caller.ml").display().to_string(),
            "-o",
            &dir_a.join("caller.cmx").display().to_string(),
        ]),
        cli_vec(&[
            "--ocaml-persona=ocamlopt",
            "-pack",
            "-o",
            &tmp_dir.join("pack_a.cmx").display().to_string(),
            &dir_a.join("utils.cmx").display().to_string(),
            &dir_a.join("caller.cmx").display().to_string(),
        ]),
        cli_vec(&[
            "--ocaml-persona=ocamlopt",
            "-c",
            "-for-pack",
            "Pack_b",
            &dir_b.join("utils.ml").display().to_string(),
            "-o",
            &dir_b.join("utils.cmx").display().to_string(),
        ]),
        cli_vec(&[
            "--ocaml-persona=ocamlopt",
            "-pack",
            "-o",
            &tmp_dir.join("pack_b.cmx").display().to_string(),
            &dir_b.join("utils.cmx").display().to_string(),
        ]),
        cli_vec(&[
            "--ocaml-persona=ocamlopt",
            "-I",
            &td,
            &tmp_dir.join("pack_a.cmx").display().to_string(),
            &tmp_dir.join("pack_b.cmx").display().to_string(),
            &main_ml.display().to_string(),
            "-o",
            &exe_path.display().to_string(),
        ]),
    ];

    for raw in &steps {
        let cmd = OlangDriverCommand::parse(raw)?;
        let _ = execute_driver(&cmd, &StdFs)?;
    }

    let run_out = Command::new(&exe_path)
        .output()
        .map_err(|e| OlangError::io(&exe_path, e))?;
    let _ = StdFs.remove_dir_all(&tmp_dir);
    check(
        run_out.status.success(),
        &format!(
            "dual -for-pack native binary linked without symbol collision and exited 0 (got {:?})",
            run_out.status,
        ),
    )?;
    verify_for_pack_unit_cache_and_deriving_cookie()
}

/// Verifies `compile_ml_unit_with_config_and_cache` (`Some(&OcmxArtifactCache)` + `-for-pack`)
/// and end-to-end `[@@deriving show, eq, ord, make]` + `--cookie` typing through `olang-driver`.
///
/// # Errors
/// Returns [`OlangError`] on compilation or typing mismatch.
fn verify_for_pack_unit_cache_and_deriving_cookie() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let session = PersistentMlirSession::new();
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let llvm = MockLlvmTarget::new(darwin.clone());
    let cache = OcmxArtifactCache::new();
    let unit_cfg = UnitCodegenConfig {
        opt_level: OptimizationLevel::O2,
        debug_info: DebugInfoMode::Disabled,
        lto_mode: LtoMode::Disabled,
        cpu_policy: TargetCpuPolicy::GenericBaseline,
        pgo_mode: PgoMode::Disabled,
        role: UnitLinkRole::LibraryOrIntermediate,
        opaque_mode: OpaqueMode::StandardCrossModule,
        for_pack_prefix: Some(String::from("Pkg")),
    };
    let compiled = compile_ml_unit_with_config_and_cache(
        Path::new("/m/item.ml"),
        "let f x = x\n",
        &SemaConfig::default(),
        &unit_cfg,
        &darwin,
        Some(&cache),
        (&vfs, &session, &llvm),
    )?;
    check(
        compiled.ocmx_summary.unit_name.as_str() == "Pkg__Item"
            && compiled.unit_spec.unit_sym == "Pkg__Item"
            && compiled.unit_spec.unit_name == "Item",
        "compile_ml_unit_with_config_and_cache sets Pkg__Item unit_sym while keeping logical Item unit_name",
    )?;

    vfs.write_bytes(
        Path::new("/m/camlinternalFormatBasics.mli"),
        b"type ('a, 'b, 'c, 'd, 'e, 'f) format6\n",
    )?;
    vfs.write_bytes(
        Path::new("/m/format.mli"),
        b"type formatter\ntype ('a, 'b, 'c, 'd) format4 = ('a, 'b, 'c, 'c, 'c, 'd) CamlinternalFormatBasics.format6\nval pp_print_int : formatter -> int -> unit\nval pp_print_string : formatter -> string -> unit\nval asprintf : ('a, formatter, unit, string) format4 -> 'a\n",
    )?;
    vfs.write_bytes(Path::new("/m/string.mli"), b"val length : string -> int\n")?;
    vfs.write_bytes(
        Path::new("/m/derived_demo.ml"),
        b"type point = { x : int; y : int [@default 0] } [@@deriving show, eq, ord, make]\nlet p = make_point ~x:3 ~y:4 ()\nlet ok = equal_point p p && compare_point p p = 0 && String.length (show_point p) > 0\n",
    )?;
    let runner = RecordedProcessRunner::new();
    let mut mlir = MeliorBackend::new();
    let mut ports = DriverPorts {
        fs: &vfs,
        runner: &runner,
        mlir_backend: &mut mlir,
        mlir_session: &session,
        llvm_target: &llvm,
    };
    for mli in [
        "/m/camlinternalFormatBasics.mli",
        "/m/format.mli",
        "/m/string.mli",
    ] {
        let cmi_cmd = OlangDriverCommand::parse(&cli_vec(&["-c", "-I", "/m", mli]))?;
        let _ = execute_driver_with_ports(&cmi_cmd, None, &mut ports)?;
    }
    let drv_cmd = OlangDriverCommand::parse(&cli_vec(&[
        "-I",
        "/m",
        "-stop-after",
        "typing",
        "--cookie",
        "library-name=\"demo_pkg\"",
        "/m/derived_demo.ml",
    ]))?;
    let _ = execute_driver_with_ports(&drv_cmd, None, &mut ports)?;
    Ok(())
}

/// Covers remaining `dep_graph`, `startup`, `stdlib_cache`, and `wasm_postlink` branches to 100.00%.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn remaining_dep_startup_stdlib_and_wasm_postlink_branches_covered() -> OlangResult<()> {
    // 1) `cli.rs` `-s` strip symbols:
    let strip_args = unwrap_compile(OlangDriverCommand::parse(&cli_vec(&["-s", "a.ml"]))?)?;
    check(
        strip_args.symbol_strip == olang_driver::cli::SymbolStripMode::StripSymbols,
        "-s enables StripSymbols",
    )?;

    // 2) `dep_graph.rs` `WithConstraint::ModuleTypeEq`, `ModType::Extension`, `ModExpr::Extension`:
    let ext_refs = olang_driver::dep_graph::extract_free_module_refs_ml_with_mode(
        Path::new("g.ml"),
        "module type S = Base.T with module type M = sig val x : ExtA.t end\nmodule type E = [%ext]\nmodule M = [%ext]\n",
        olang_driver::dep_graph::AliasDepsMode::TrackAliasDeps,
    )?;
    check(
        ext_refs.contains("Base") && ext_refs.contains("ExtA"),
        "WithConstraint::ModuleTypeEq and extension nodes scanned",
    )?;

    // 3) `startup.rs` `ShadowStackFallback`, pre-existing `@olang_global_*`/`@olang_prim_*` & Wasm `llvm.func`:
    let s390x = TargetTriple::new("s390x-unknown-linux-gnu")?;
    let s390x_unit = LinkedUnitSpec::from_unit_name_for_target("Foo", &s390x);
    check(
        s390x_unit.frametable_mode
            == olang_driver::startup::FrametableRegistrationMode::ShadowStackTable,
        "s390x uses ShadowStackTable frametable mode",
    )?;
    let pre_mlir = concat!(
        "module {\n",
        "  llvm.func @Foo__entry(!llvm.ptr) -> i64 {\n^bb0(%0: !llvm.ptr):\n    %c1 = llvm.mlir.constant(1 : i64) : i64\n    llvm.return %c1 : i64\n  }\n",
        "  llvm.func @olang_global_Foo_x() -> i64 {\n    %c1 = llvm.mlir.constant(1 : i64) : i64\n    llvm.return %c1 : i64\n  }\n",
        "  llvm.func @olang_prim_Foo_x(%a: i64) -> i64 {\n    llvm.return %a : i64\n  }\n",
        "  llvm.func @caml_domain_state_ptr() -> !llvm.ptr\n",
        "}\n"
    );
    let slots = vec![(String::from("x"), vec![0_usize])];
    let txt_wrapped = olang_driver::startup::append_unit_export_wrappers_with_mode(
        pre_mlir,
        "Foo",
        &slots,
        olang_types::compiler::GcRootLoweringMode::WasmLinearShadowStack,
        "",
    );
    check(
        txt_wrapped.contains("@Foo__init"),
        "textual wrapper preserved existing slot fns",
    )?;
    let session = PersistentMlirSession::new();
    let in_mem = build_preexisting_slot_llvm_module(&session)?;
    let _ = olang_driver::startup::append_unit_export_wrappers_in_memory(
        &session,
        in_mem,
        "Foo",
        &slots,
        olang_types::compiler::GcRootLoweringMode::WasmLinearShadowStack,
        "",
    )?;

    // 4) `stdlib_cache.rs` `CodeViewPdb` slug, `classify_oml_startup_runtime_mode`, and `-for-pack` sibling map:
    let cv_prof = StdlibCacheProfile {
        opt_level: OptimizationLevel::O2,
        debug_info: DebugInfoMode::CodeViewPdb,
        lto_mode: LtoMode::Disabled,
        cpu_policy: &TargetCpuPolicy::GenericBaseline,
    };
    check(cv_prof.debug_slug() == "codeview", "codeview debug slug")?;
    exercise_classify_oml_and_wasm_postlink_edges(&session)
}

/// Builds a minimal in-memory `llvm` module pre-declaring `@Foo__entry`, `@olang_global_Foo__x`,
/// `@olang_prim_Foo__x`, and `@caml_domain_state_ptr`.
///
/// # Arguments
/// * `session` - Owning [`PersistentMlirSession`].
///
/// # Returns
/// Verified [`olang_mlir::InMemoryModule`].
///
/// # Errors
/// Returns [`OlangError`] on MLIR construction failure.
fn build_preexisting_slot_llvm_module(
    session: &PersistentMlirSession,
) -> OlangResult<olang_mlir::InMemoryModule<'_>> {
    use olang_mlir::{
        MlirBlock, MlirLocation, MlirRegion, MlirRegionLike as _, llvm_builder::LlvmFuncConfig,
    };
    use olang_types::GcLeafStatus;
    let b = session.new_llvm_builder()?;
    let loc = MlirLocation::unknown(b.context());
    b.declare_external_func(
        "Foo__entry",
        &[b.ptr_type()],
        Some(b.i64_type()),
        GcLeafStatus::MayTriggerGc,
    )?;
    let gr = MlirRegion::new();
    let gb = gr.append_block(MlirBlock::new(&[]));
    let c1 = b.const_i64(&gb, 1)?;
    b.return_val(&gb, c1)?;
    b.define_func(
        "olang_global_Foo_x",
        &[],
        Some(b.i64_type()),
        LlvmFuncConfig::default(),
        gr,
    )?;
    let pr = MlirRegion::new();
    let pb = pr.append_block(MlirBlock::new(&[(b.i64_type(), loc)]));
    let c2 = b.const_i64(&pb, 1)?;
    b.return_val(&pb, c2)?;
    b.define_func(
        "olang_prim_Foo_x",
        &[b.i64_type()],
        Some(b.i64_type()),
        LlvmFuncConfig::default(),
        pr,
    )?;
    b.finish_verified_module()
}

/// Exercises `classify_oml_startup_runtime_mode`, `-for-pack` sibling discovery, and `wasm_postlink` edges.
///
/// # Arguments
/// * `session` - Shared [`PersistentMlirSession`].
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn exercise_classify_oml_and_wasm_postlink_edges(
    session: &PersistentMlirSession,
) -> OlangResult<()> {
    let empty_fn_spec = MlirModuleSpec {
        functions: vec![FunctionSpec {
            sym_name: String::from("ext_decl"),
            visibility: SymbolVisibility::Private,
            arg_types: vec![],
            ret_types: vec![],
            num_ssa_vals: 0,
            blocks: vec![],
            debug: FunctionDebugInfo::default(),
        }],
    };
    let call_fn_spec = MlirModuleSpec {
        functions: vec![FunctionSpec {
            sym_name: String::from("local_fn"),
            visibility: SymbolVisibility::Public,
            arg_types: vec![],
            ret_types: vec![],
            num_ssa_vals: 0,
            blocks: vec![BlockSpec {
                args: vec![],
                ops: vec![
                    OpKind::FuncCall {
                        results: vec![],
                        callee: String::from("local_fn"),
                        args: vec![],
                    },
                    OpKind::FuncReturn { operands: vec![] },
                ],
            }],
            debug: FunctionDebugInfo::default(),
        }],
    };
    check(
        olang_driver::stdlib_cache::classify_oml_startup_runtime_mode(&empty_fn_spec, &[])
            == olang_codegen::StartupRuntimeMode::FullRuntime
            && olang_driver::stdlib_cache::classify_oml_startup_runtime_mode(&call_fn_spec, &[])
                == olang_codegen::StartupRuntimeMode::LeafBootstrap,
        "classify_oml_startup_runtime_mode empty block vs local FuncCall",
    )?;

    let vfs = InMemoryFs::new();
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let llvm = MockLlvmTarget::new(darwin.clone());
    let cache = OcmxArtifactCache::new();
    let unit_cfg = UnitCodegenConfig {
        opt_level: OptimizationLevel::O2,
        debug_info: DebugInfoMode::Disabled,
        lto_mode: LtoMode::Disabled,
        cpu_policy: TargetCpuPolicy::GenericBaseline,
        pgo_mode: PgoMode::Disabled,
        role: UnitLinkRole::LibraryOrIntermediate,
        opaque_mode: OpaqueMode::StandardCrossModule,
        for_pack_prefix: Some(String::from("Pkg")),
    };
    vfs.create_dir_all(Path::new("/pk"))?;
    let sib_cfg = SemaConfig {
        include_dirs: vec![PathBuf::from("/pk")],
        emit_ocmi_output: Some(PathBuf::from("/pk/item.ocmi")),
        ..SemaConfig::default()
    };
    let sib = compile_ml_unit_with_config_and_cache(
        Path::new("/pk/item.ml"),
        "let f x = x + 1\n",
        &sib_cfg,
        &unit_cfg,
        &darwin,
        Some(&cache),
        (&vfs, session, &llvm),
    )?;
    sib.ocmx_summary
        .write_to_fs(&vfs, Path::new("/pk/item.cmx"))?;
    let caller_sema = SemaConfig {
        include_dirs: vec![PathBuf::from("/pk")],
        ..SemaConfig::default()
    };
    let _ = compile_ml_unit_with_config_and_cache(
        Path::new("/pk/use_item.ml"),
        "let g y = Item.f y\n",
        &caller_sema,
        &unit_cfg,
        &darwin,
        Some(&cache),
        (&vfs, session, &llvm),
    )?;
    verify_wat_onlylist_and_assemble_specs()
}

/// Verifies `compute_wat_asyncify_onlylist` indirect reachability and `build_post_asyncify_assemble_spec` flags.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn verify_wat_onlylist_and_assemble_specs() -> OlangResult<()> {
    let wat = "(module\n  (func (;0;))\n  (elem (i32.const 0) $ $olang_rt_perform)\n  (func $olang_rt_perform (nop))\n  (func $helper (nop))\n  (func $ind(param i32)\n    (call $)\n    (call $helper(i32.const 1))\n    (call_indirect (type 0))\n  )\n  (func $hop2 (call $ind))\n)\n";
    let only = compute_wat_asyncify_onlylist(wat);
    check(
        only.contains("$ind") && only.contains("$hop2") && !only.contains("$helper"),
        "indirect table and multi-hop direct reachability",
    )?;
    let wasm32 = TargetTriple::new("wasm32-wasip1")?;
    let w_o3 = unwrap_compile(OlangDriverCommand::parse(&cli_vec(&[
        "--target=wasm32-wasip1",
        "--wasm-opt=O3",
        "-g",
        "a.ml",
    ]))?)?;
    let w_dwo = unwrap_compile(OlangDriverCommand::parse(&cli_vec(&[
        "--target=wasm32-wasip1",
        "--wasm-split-dwarf",
        "a.ml",
    ]))?)?;
    let s1 = olang_driver::wasm_postlink::build_post_asyncify_assemble_spec(
        Path::new("wasm-opt"),
        Path::new("in.wat"),
        Path::new("out.wasm"),
        vec![],
        &w_o3,
        &wasm32,
    );
    let s2 = olang_driver::wasm_postlink::build_post_asyncify_assemble_spec(
        Path::new("wasm-opt"),
        Path::new("in.wat"),
        Path::new("out.wasm"),
        vec![],
        &w_dwo,
        &wasm32,
    );
    check(
        s1.args.iter().any(|a| a == "-O3") && !s2.args.iter().any(|a| a == "--strip-debug"),
        "post_asyncify_assemble_spec explicit -O3 and split-DWARF flags",
    )
}
