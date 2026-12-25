// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Single-unit Dune modes, `-ppx`, `.cmxa`/`.cmxs`/`-pack`/`-output-obj`, scoped `let module`, and linker tails.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use olang_codegen::{MockLlvmTarget, OcmxSummary};
use olang_driver::{
    AliasDepsMode, CmxaArchiveManifest, DriverPorts, DriverToolchainPaths, OlangDriverCommand,
    build_c_stub_compile_spec, build_coff_msvc_link_spec,
    dep_graph::{
        extract_free_module_refs_ml, extract_free_module_refs_ml_with_mode,
        extract_free_module_refs_mli_with_mode,
    },
    discover_stdlib_dir_fallback, execute_driver_with_ports, resolve_virtual_mli_overlay,
    stdlib_cache::{
        STDLIB_READY_STAMP_FILENAME, ensure_stdlib_artifacts, extract_unit_stdlib_refs_ml_with_mode,
    },
    try_build_direct_macho_ld_spec, unit_name_from_path,
};
use olang_error::OlangResult;
use olang_mlir::{MeliorBackend, PersistentMlirSession};
use olang_ports::{
    fs::{FsPort, InMemoryFs},
    process::RecordedProcessRunner,
};
use olang_sema::cmi::CompiledInterface;
use olang_types::compiler::{
    CCompilerFlavor, NativeLinkerFlavor, OptimizationLevel, StaticArchiverFlavor, TargetTriple,
    UpperIdent,
};

use super::dune_probes_flags_and_codecs::{
    check, cli_vec, make_synthetic_toolchain, parse_compile_args, push_proc,
};

/// Covers single-unit `-c -S`, `-bin-annot`, `-opaque`, `-open`, `-impl`/`-intf`, `-cmi-file`, `-intf-suffix`, and `-ppx`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn single_unit_dune_modes_and_ppx_pipelines_covered() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let tc = make_synthetic_toolchain(&vfs)?;
    let runner = RecordedProcessRunner::new();
    let mut mlir = MeliorBackend::new();
    let session = PersistentMlirSession::new();
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let llvm = MockLlvmTarget::new(darwin);

    vfs.write_bytes(Path::new("/su/helper.mli"), b"val hv : int\n")?;
    vfs.write_bytes(Path::new("/su/helper.ml"), b"let hv = 10\n")?;
    vfs.write_bytes(Path::new("/su/custom_intf.src"), b"val cv : int\n")?;
    vfs.write_bytes(Path::new("/su/custom_impl.src"), b"let cv = hv + 1\n")?;

    let mut ports = DriverPorts {
        fs: &vfs,
        runner: &runner,
        mlir_backend: &mut mlir,
        mlir_session: &session,
        llvm_target: &llvm,
    };

    // `-c -bin-annot` on `.mli`, `-emit-cmi -bin-annot`, `-c -S -bin-annot -opaque -O0 -o out.cmx` on `.ml`:
    let cmd_mli = OlangDriverCommand::parse(&cli_vec(&[
        "-c",
        "-nostdlib",
        "-bin-annot",
        "/su/helper.mli",
    ]))?;
    let _ = execute_driver_with_ports(&cmd_mli, Some(&tc), &mut ports)?;
    check(
        vfs.exists(Path::new("/su/helper.ocmi")) && vfs.exists(Path::new("/su/helper.ocmt")),
        "-c -bin-annot on .mli emitted .ocmi and .ocmt",
    )?;

    let cmd_emit_cmi = OlangDriverCommand::parse(&cli_vec(&[
        "-emit-cmi",
        "-nostdlib",
        "-bin-annot",
        "-o",
        "/su/ec.ocmi",
        "/su/helper.ml",
    ]))?;
    let _ = execute_driver_with_ports(&cmd_emit_cmi, Some(&tc), &mut ports)?;
    check(
        vfs.exists(Path::new("/su/ec.ocmt")),
        "-emit-cmi -bin-annot emitted .ocmt",
    )?;

    let cmd_cs = OlangDriverCommand::parse(&cli_vec(&[
        "-c",
        "-S",
        "-O0",
        "-nostdlib",
        "-opaque",
        "-bin-annot",
        "-I",
        "/su",
        "-o",
        "/su/helper.cmx",
        "/su/helper.ml",
    ]))?;
    let _ = execute_driver_with_ports(&cmd_cs, Some(&tc), &mut ports)?;
    check(
        vfs.exists(Path::new("/su/helper.o"))
            && vfs.exists(Path::new("/su/helper.s"))
            && vfs.exists(Path::new("/su/helper.cmx"))
            && vfs.exists(Path::new("/su/helper.ocmx")),
        "-c -S -o helper.cmx retained .o, .s, .cmx, and .ocmx",
    )?;

    // `-intf` and `-impl` with `-open Helper`, `-cmi-file`, `-ppx`, and `-emit-oml -opaque`:
    let cmd_intf = OlangDriverCommand::parse(&cli_vec(&[
        "-c",
        "-nostdlib",
        "-o",
        "/su/custom.ocmi",
        "-intf",
        "/su/custom_intf.src",
    ]))?;
    let _ = execute_driver_with_ports(&cmd_intf, Some(&tc), &mut ports)?;
    let cmd_impl_no_o =
        OlangDriverCommand::parse(&cli_vec(&["-c", "-nostdlib", "-impl", "/su/helper.ml"]))?;
    let _ = execute_driver_with_ports(&cmd_impl_no_o, Some(&tc), &mut ports)?;

    push_proc(&runner, 0, b"let cv = hv + 2\n", b"");
    let cmd_impl = OlangDriverCommand::parse(&cli_vec(&[
        "-c",
        "-nostdlib",
        "-H",
        "/su",
        "-open",
        "Helper",
        "-cmi-file",
        "/su/custom.ocmi",
        "-ppx",
        "ppx_custom",
        "-o",
        "/su/custom.o",
        "-impl",
        "/su/custom_impl.src",
    ]))?;
    let _ = execute_driver_with_ports(&cmd_impl, Some(&tc), &mut ports)?;
    check(
        vfs.exists(Path::new("/su/custom.o")),
        "-impl + -open + -cmi-file + -ppx succeeded",
    )?;

    verify_custom_cmi_file_and_opaque_oml(&vfs, &mut ports)
}

/// Verifies `-cmi-file` signature enforcement without `-I` and `-emit-oml -opaque`.
///
/// # Arguments
/// * `vfs` - [`InMemoryFs`].
/// * `ports` - Mutable [`DriverPorts`].
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn verify_custom_cmi_file_and_opaque_oml(
    vfs: &InMemoryFs,
    ports: &mut DriverPorts<'_>,
) -> OlangResult<()> {
    vfs.write_bytes(Path::new("/su/bad_impl.ml"), b"let wrong_name = 1\n")?;
    let cmd_bad_cmi = OlangDriverCommand::parse(&cli_vec(&[
        "-c",
        "-nostdlib",
        "-cmi-file",
        "/su/custom.ocmi",
        "/su/bad_impl.ml",
    ]))?;
    check(
        execute_driver_with_ports(&cmd_bad_cmi, None, ports).is_err(),
        "-cmi-file rejects non-conforming implementation even with empty -I",
    )?;

    let cmd_oml_opaque = OlangDriverCommand::parse(&cli_vec(&[
        "-emit-oml",
        "-nostdlib",
        "-opaque",
        "-I",
        "+sub",
        "/su/helper.ml",
    ]))?;
    let oml_out = execute_driver_with_ports(&cmd_oml_opaque, None, ports)?;
    check(
        oml_out.stdout.contains("func.func"),
        "-emit-oml -opaque without toolchain",
    )
}

/// Covers `-a` (`.cmxa`), consuming `.cmxa`/`.cmx`, C `.o` vs OCaml `.o` startup fix, `-shared`, `-pack`, and `-output-obj`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn multi_unit_archives_shared_pack_output_obj_and_c_stub_init_fix_covered() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let tc = make_synthetic_toolchain(&vfs)?;
    let runner = RecordedProcessRunner::new();
    let mut mlir = MeliorBackend::new();
    let session = PersistentMlirSession::new();
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let llvm = MockLlvmTarget::new(darwin.clone());

    vfs.write_bytes(Path::new("/ar/lib_u.mli"), b"val lv : int\n")?;
    vfs.write_bytes(Path::new("/ar/lib_u.ml"), b"let lv = 21\n")?;
    vfs.write_bytes(
        Path::new("/ar/c_helper.c"),
        b"int c_h(void) { return 0; }\n",
    )?;
    vfs.write_bytes(Path::new("/ar/raw_c_stub.o"), b"ELF_C_STUB")?;
    vfs.write_bytes(Path::new("/ar/pre_ml.o"), b"ELF_OCAML_OBJ")?;
    vfs.write_bytes(
        Path::new("/ar/pre_ml.ocmi"),
        &CompiledInterface {
            module_name: String::from("Pre_ml"),
            canonical_signature: String::from("val pv : int\n"),
        }
        .encode_bytes(),
    )?;
    vfs.write_bytes(Path::new("/ar/unit_cmx.o"), b"ELF_CMX_OBJ")?;
    OcmxSummary {
        unit_name: UpperIdent::new("Unit_cmx")?,
        target_triple: darwin,
        opt_level: OptimizationLevel::O2,
        exported_symbols: Vec::new(),
        constant_closures: Vec::new(),
        inlineable_functions: Vec::new(),
    }
    .write_to_fs(&vfs, Path::new("/ar/unit_cmx.cmx"))?;
    vfs.write_bytes(Path::new("/ar/app.ml"), b"let res = Lib_u.lv * 2\n")?;

    let mut ports = DriverPorts {
        fs: &vfs,
        runner: &runner,
        mlir_backend: &mut mlir,
        mlir_session: &session,
        llvm_target: &llvm,
    };

    // 1. Build `-a -o /ar/out/foo.cmxa` (compiles `.c` + `.mli -bin-annot` + `.ml` and runs `ar`):
    push_proc(&runner, 0, b"", b""); // cc -c c_helper.c
    push_proc(&runner, 0, b"", b""); // ar rcs libfoo.a
    let cmd_a = OlangDriverCommand::parse(&cli_vec(&[
        "-a",
        "-nostdlib",
        "-bin-annot",
        "-ccopt",
        "-DLIB=1",
        "-cclib",
        "-lm",
        "-o",
        "/ar/out/foo.cmxa",
        "/ar/lib_u.mli",
        "/ar/lib_u.ml",
        "/ar/c_helper.c",
    ]))?;
    let _ = execute_driver_with_ports(&cmd_a, Some(&tc), &mut ports)?;
    let built_manifest = CmxaArchiveManifest::read_from_fs(&vfs, Path::new("/ar/out/foo.cmxa"))?;
    check(
        built_manifest.archive_filename == "libfoo.a"
            && built_manifest.units.len() == 1
            && built_manifest.ccopts == vec![String::from("-DLIB=1")]
            && built_manifest.cclibs == vec![String::from("-lm")]
            && vfs.exists(Path::new("/ar/out/lib_u.ocmi"))
            && vfs.exists(Path::new("/ar/out/lib_u.ocmx")),
        "-a emitted verified .cmxa manifest and published .ocmi/.ocmx",
    )?;

    // Also test `-a` with `LlvmAr` archiver flavor, precompiled C `.o` (no init!), and default `-o` (`library.cmxa`):
    let mut llvm_ar_tc = tc.clone();
    llvm_ar_tc.archiver = (StaticArchiverFlavor::LlvmAr, PathBuf::from("llvm-ar"));
    push_proc(&runner, 0, b"", b""); // llvm-ar rcs
    let cmd_a_default = OlangDriverCommand::parse(&cli_vec(&[
        "-a",
        "-nostdlib",
        "/ar/raw_c_stub.o",
        "/ar/pre_ml.o",
    ]))?;
    let _ = execute_driver_with_ports(&cmd_a_default, Some(&llvm_ar_tc), &mut ports)?;
    let def_manifest = CmxaArchiveManifest::read_from_fs(&vfs, Path::new("library.cmxa"))?;
    check(
        def_manifest.units.len() == 1
            && def_manifest
                .units
                .first()
                .is_some_and(|u| u.unit_name == "Pre_ml"),
        "C stub .o excluded from OCaml __init units while OCaml .o with .ocmi is initialized!",
    )?;

    // 2. Link executable consuming `foo.cmxa` via `-I /ar/out`, `unit_cmx.cmx`, and `raw_c_stub.o`:
    link_cmxa_consumer_exe(&runner, &tc, &mut ports)?;
    exercise_shared_pack_and_output_obj_modes(&vfs, &tc, &runner, &mut mlir, &session, &llvm)
}

/// Links a test executable consuming `foo.cmxa`, `unit_cmx.cmx`, and `raw_c_stub.o`.
///
/// # Arguments
/// * `runner` - [`RecordedProcessRunner`].
/// * `tc` - [`DriverToolchainPaths`].
/// * `ports` - Mutable [`DriverPorts`].
///
/// # Errors
/// Returns [`OlangError`] on link failure.
fn link_cmxa_consumer_exe(
    runner: &RecordedProcessRunner,
    tc: &DriverToolchainPaths,
    ports: &mut DriverPorts<'_>,
) -> OlangResult<()> {
    push_proc(runner, 0, b"", b"");
    let cmd_exe = OlangDriverCommand::parse(&cli_vec(&[
        "-nostdlib",
        "-I",
        "/ar/out",
        "foo.cmxa",
        "/ar/unit_cmx.cmx",
        "/ar/raw_c_stub.o",
        "/ar/app.ml",
        "-o",
        "/ar/app_bin",
    ]))?;
    let _ = execute_driver_with_ports(&cmd_exe, Some(tc), ports)?;
    Ok(())
}

/// Exercises `-shared`, `-pack`, `-output-obj`, and `-output-complete-obj` across Mach-O, ELF, and COFF.
///
/// # Arguments
/// * `vfs` - [`InMemoryFs`].
/// * `tc` - Base [`DriverToolchainPaths`].
/// * `runner` - [`RecordedProcessRunner`].
/// * `mlir` - [`MeliorBackend`].
/// * `session` - [`PersistentMlirSession`].
/// * `llvm` - [`MockLlvmTarget`].
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn exercise_shared_pack_and_output_obj_modes(
    vfs: &InMemoryFs,
    tc: &DriverToolchainPaths,
    runner: &RecordedProcessRunner,
    mlir: &mut MeliorBackend,
    session: &PersistentMlirSession,
    llvm: &MockLlvmTarget,
) -> OlangResult<()> {
    vfs.write_bytes(Path::new("/pkg/child_a.ml"), b"let a = 1\n")?;
    vfs.write_bytes(Path::new("/pkg/child_b.ml"), b"let b = Child_a.a + 1\n")?;
    let mut coff_tc = tc.clone();
    coff_tc.archiver = (StaticArchiverFlavor::LlvmLib, PathBuf::from("llvm-lib.exe"));
    coff_tc.linker = (
        NativeLinkerFlavor::LldLinkCoff,
        PathBuf::from("lld-link.exe"),
    );

    let mut ports = DriverPorts {
        fs: vfs,
        runner,
        mlir_backend: mlir,
        mlir_session: session,
        llvm_target: llvm,
    };

    // `-shared`: Mach-O default `plugin.cmxs`, ELF `.cmxs`, COFF `.cmxs`, and link failure:
    push_proc(runner, 0, b"", b"");
    let sh_macho = OlangDriverCommand::parse(&cli_vec(&[
        "-shared",
        "-nostdlib",
        "-flto=thin",
        "-ccopt",
        "-Wl,-x",
        "/pkg/child_a.ml",
    ]))?;
    let _ = execute_driver_with_ports(&sh_macho, Some(tc), &mut ports)?;
    push_proc(runner, 0, b"", b"");
    let sh_coff = OlangDriverCommand::parse(&cli_vec(&[
        "-shared",
        "-nostdlib",
        "--target=x86_64-pc-windows-msvc",
        "-ccopt",
        "/OPT:REF",
        "-o",
        "/pkg/plug.cmxs",
        "/pkg/child_a.ml",
    ]))?;
    let _ = execute_driver_with_ports(&sh_coff, Some(&coff_tc), &mut ports)?;
    push_proc(runner, 1, b"", b"ld shared boom");
    let sh_fail = OlangDriverCommand::parse(&cli_vec(&[
        "-shared",
        "-nostdlib",
        "--target=x86_64-unknown-linux-gnu",
        "/pkg/child_a.ml",
    ]))?;
    check(
        execute_driver_with_ports(&sh_fail, Some(tc), &mut ports).is_err(),
        "-shared non-zero linker exit returns NativeLink error",
    )?;

    // `-pack`: POSIX `-o /pkg/packed.cmx -bin-annot`, default `pack.o` with `LinkStdlib`, and COFF merge:
    push_proc(runner, 0, b"", b""); // cc -r
    let pack_cmx = OlangDriverCommand::parse(&cli_vec(&[
        "-pack",
        "-nostdlib",
        "-bin-annot",
        "-I",
        "/pkg",
        "-o",
        "/pkg/bundle.cmx",
        "/pkg/child_a.ml",
        "/pkg/child_b.ml",
    ]))?;
    let _ = execute_driver_with_ports(&pack_cmx, Some(tc), &mut ports)?;
    check(
        vfs.exists(Path::new("/pkg/bundle.ocmi"))
            && vfs.exists(Path::new("/pkg/bundle.ocmt"))
            && vfs.exists(Path::new("/pkg/bundle.ocmx"))
            && vfs.exists(Path::new("/pkg/bundle.cmx")),
        "-pack -bin-annot -o bundle.cmx emitted all composite artifacts",
    )?;
    push_proc(runner, 0, b"", b""); // stdlib ar (warm or cold)
    push_proc(runner, 0, b"", b""); // cc -r
    let pack_std = OlangDriverCommand::parse(&cli_vec(&["-pack", "/pkg/child_a.ml"]))?;
    let _ = execute_driver_with_ports(&pack_std, Some(tc), &mut ports)?;
    push_proc(runner, 0, b"", b""); // llvm-lib
    let pack_coff = OlangDriverCommand::parse(&cli_vec(&[
        "-pack",
        "-nostdlib",
        "--target=x86_64-pc-windows-msvc",
        "-o",
        "/pkg/wpack.obj",
        "/pkg/child_a.ml",
    ]))?;
    let _ = execute_driver_with_ports(&pack_coff, Some(&coff_tc), &mut ports)?;

    exercise_output_obj_matrix(runner, tc, &coff_tc, &mut ports)
}

/// Exercises `-output-obj` and `-output-complete-obj` across `.o`, `.dylib`, `.a`, `.lib`, and `.so`.
///
/// # Arguments
/// * `runner` - [`RecordedProcessRunner`].
/// * `tc` - POSIX [`DriverToolchainPaths`].
/// * `coff_tc` - Windows COFF [`DriverToolchainPaths`].
/// * `ports` - Mutable [`DriverPorts`].
///
/// # Errors
/// Returns [`OlangError`] on driver execution failure.
fn exercise_output_obj_matrix(
    runner: &RecordedProcessRunner,
    tc: &DriverToolchainPaths,
    coff_tc: &DriverToolchainPaths,
    ports: &mut DriverPorts<'_>,
) -> OlangResult<()> {
    for (flag, extra_target, out_args, use_coff, proc_count) in [
        ("-output-obj", None, &[][..], false, 1_usize),
        (
            "-output-obj",
            None,
            &["-o", "/pkg/emb.dylib", "-ccopt", "-Wl,-x"],
            false,
            1,
        ),
        (
            "-output-complete-obj",
            None,
            &["-o", "/pkg/emb_full.a"],
            false,
            2,
        ),
        (
            "-output-complete-obj",
            Some("--target=x86_64-pc-windows-msvc"),
            &["-o", "/pkg/emb_full.lib"],
            true,
            2,
        ),
        (
            "-output-complete-obj",
            Some("--target=x86_64-unknown-linux-gnu"),
            &["-o", "/pkg/emb_full.so"],
            false,
            2,
        ),
    ] {
        for _ in 0..proc_count {
            push_proc(runner, 0, b"", b"");
        }
        let mut raw = vec![flag];
        if flag == "-output-obj" {
            raw.push("-nostdlib");
        }
        if let Some(t_arg) = extra_target {
            raw.push(t_arg);
        }
        raw.extend_from_slice(out_args);
        raw.push("/pkg/child_a.ml");
        let cmd = OlangDriverCommand::parse(&cli_vec(&raw))?;
        let chosen_tc = if use_coff { coff_tc } else { tc };
        let _ = execute_driver_with_ports(&cmd, Some(chosen_tc), ports)?;
    }
    Ok(())
}

/// Covers AST-scoped `let module M = ... in`, `-no-alias-deps`, first-class module scopes, and `unit_name_from_path` normalization.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn ast_scoped_let_module_and_no_alias_deps_cover_all_branches() -> OlangResult<()> {
    check(
        unit_name_from_path(Path::new("my-hyphen.unit.ml"))? == "My_hyphen_unit",
        "non-ident characters in stem normalized to underscores",
    )?;

    // CRITICAL regression check: local `let module M = ... in` MUST NOT shadow external `M` before or after its `in` body!
    let scoped_and_external = r"
let before_res = Shadowed.pre_fn 0
let local_res =
  let module Shadowed = struct
    let inner = 1
  end in
  Shadowed.inner
let ext_res = Shadowed.outer_fn (before_res + local_res)
";
    let refs_both = extract_free_module_refs_ml(Path::new("s.ml"), scoped_and_external)?;
    check(
        refs_both.contains("Shadowed"),
        "local `let module Shadowed` must not mask external `Shadowed` before or after its scope!",
    )?;

    let purely_local = r"
let only_local =
  let module LocalOnly = struct
    let inner = 42
  end in
  LocalOnly.inner
";
    let refs_local = extract_free_module_refs_ml(Path::new("l.ml"), purely_local)?;
    check(
        !refs_local.contains("LocalOnly"),
        "purely in-scope `let module LocalOnly` must not leak as an external dependency",
    )?;

    // `-no-alias-deps` vs `TrackAliasDeps` across `.ml`, `.mli`, and `let module` (pure vs functor/ascribed):
    let alias_ml = "module A = PureTarget\nmodule F (X : TopFunS) = struct end\nmodule B : TopConS = TopCTarget\nlet v = RealDep.x + (let module LA = LocalTarget in let module LFn (X : LFunS) = struct end in let module LC : LConS = LCTarget in 1)\n";
    let alias_mli = "module A = PureIntfTarget\nmodule F (X : IntfFunS) : IntfResS\nmodule M : NonAliasIntfS\nval v : RealIntfDep.t\n";
    let tracked_ml = extract_unit_stdlib_refs_ml_with_mode(
        Path::new("a.ml"),
        alias_ml,
        AliasDepsMode::TrackAliasDeps,
    )?;
    let no_alias_ml = extract_free_module_refs_ml_with_mode(
        Path::new("a.ml"),
        alias_ml,
        AliasDepsMode::NoAliasDeps,
    )?;
    let no_alias_mli = extract_free_module_refs_mli_with_mode(
        Path::new("a.mli"),
        alias_mli,
        AliasDepsMode::NoAliasDeps,
    )?;
    check(
        tracked_ml.contains("PureTarget")
            && tracked_ml.contains("LocalTarget")
            && !no_alias_ml.contains("PureTarget")
            && !no_alias_ml.contains("LocalTarget")
            && no_alias_ml.contains("TopFunS")
            && no_alias_ml.contains("TopCTarget")
            && no_alias_ml.contains("LFunS")
            && no_alias_ml.contains("LCTarget")
            && no_alias_ml.contains("RealDep")
            && !no_alias_mli.contains("PureIntfTarget")
            && no_alias_mli.contains("IntfFunS")
            && no_alias_mli.contains("NonAliasIntfS")
            && no_alias_mli.contains("RealIntfDep"),
        "-no-alias-deps omits pure module aliases while keeping functor, constrained, and real dependencies",
    )?;

    exercise_rich_local_module_scopes()
}

/// Exercises generative `()` functor params, anonymous `let module _`, and unqualified package types in `dep_graph`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn exercise_rich_local_module_scopes() -> OlangResult<()> {
    let rich_scopes_ml = r"
module type S = sig val k : int end
let (module TopUnpacked : TopPkg.S) = top_pkg
let use_top = TopUnpacked.k
let rich x =
  let open LocalOpenMod in
  let module type LocalMT = LocalMtTarget.S in
  let module type AbstractMT in
  let exception LocalExn in
  let module _ = LocalAnonMod in
  let module LF (FP : LocalFpSig) (_ : LocalWildSig) () : LocalResSig = struct
    let z = FP.v
  end in
  let f1 = fun (module FM : FunModSig) (module _ : AnonFunSig) -> FM.k in
  let f2 (module LM : LetModSig) = LM.k in
  let (module BodyUnpacked) = some_pkg in
  let packed = (module PackedImpl : PackSigMod.S) in
  let packed_unqual = (module PackedImpl : S) in
  let packed_plain = (module PackedPlain) in
  match x with
  | PatOpenMod.(Some y) -> BodyUnpacked.k + f1 packed + f2 packed_unqual + y
  | None -> 0
type mod_arrow_t = (module MA : ArrowSig) -> MA.t * (module PkgTypeMod.S) * (module S)
";
    let rich_refs = extract_free_module_refs_ml(Path::new("rich.ml"), rich_scopes_ml)?;
    for expected in [
        "LocalOpenMod",
        "LocalMtTarget",
        "LocalAnonMod",
        "LocalFpSig",
        "LocalWildSig",
        "LocalResSig",
        "FunModSig",
        "AnonFunSig",
        "LetModSig",
        "PackedImpl",
        "PackSigMod",
        "PackedPlain",
        "PatOpenMod",
        "ArrowSig",
        "PkgTypeMod",
    ] {
        check(rich_refs.contains(expected), expected)?;
    }
    for bound_only in ["TopUnpacked", "FP", "FM", "LM", "BodyUnpacked", "MA"] {
        check(!rich_refs.contains(bound_only), bound_only)?;
    }
    Ok(())
}

/// Covers remaining edge branches across `archive.rs`, `stdlib_cache.rs`, and `lib.rs` to reach 100.00% branch coverage.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn remaining_archive_stdlib_and_linker_edge_branches_covered() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let tc = make_synthetic_toolchain(&vfs)?;
    let runner = RecordedProcessRunner::new();
    let mut mlir = MeliorBackend::new();
    let session = PersistentMlirSession::new();
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let wasm = TargetTriple::new("wasm32-wasip1")?;
    let win = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let llvm = MockLlvmTarget::new(darwin.clone());

    // 1. `archive.rs:746` (`!fs.exists(target_mli) && !fs.exists(custom_intf)`) & `discover_stdlib_dir_fallback`:
    let sfx_args = parse_compile_args(&["-intf-suffix", ".sig", "/none/absent.ml"])?;
    check(
        resolve_virtual_mli_overlay(
            Path::new("/none/absent.ml"),
            Path::new("/none/absent.ml"),
            &sfx_args,
            "",
            &vfs,
        )?
        .is_none()
            && discover_stdlib_dir_fallback(Some(Path::new("/sdk/bin/olang")), &vfs)
                == Path::new("/sdk/share/olang/stdlib")
            && discover_stdlib_dir_fallback(None, &InMemoryFs::new()).ends_with("stdlib"),
        "absent custom intf overlay and discover_stdlib_dir_fallback Ok/Err arms",
    )?;

    // 2. Wasm C stub `-ccopt`, COFF `-linkall -ccopt -cclib`, and Mach-O `try_build_direct_macho_ld_spec` individual guards:
    let mut wasm_tc = tc.clone();
    wasm_tc.c_compiler = (CCompilerFlavor::WasiClang, PathBuf::from("clang"));
    let ccopt_only = parse_compile_args(&["-ccopt", "-DWASM_EXTRA=1", "a.ml"])?;
    let wasm_c_spec = build_c_stub_compile_spec(
        Path::new("w.c"),
        Path::new("w.o"),
        &ccopt_only,
        &wasm,
        Some(&wasm_tc),
    );
    let cclib_only = parse_compile_args(&["-cclib", "-lz", "a.ml"])?;
    let dynlink_only = parse_compile_args(&["dynlink.cmxa", "a.ml"])?;
    let coff_linkall = parse_compile_args(&[
        "-linkall",
        "-ccopt",
        "/VERBOSE",
        "-cclib",
        "user32.lib",
        "a.ml",
    ])?;
    let coff_spec = build_coff_msvc_link_spec(
        &tc,
        &[],
        None,
        (Path::new("/w/out.exe"), Path::new("/w")),
        &coff_linkall,
        &win,
        &vfs,
    )?;
    check(
        wasm_c_spec.args.contains(&OsString::from("-DWASM_EXTRA=1"))
            && try_build_direct_macho_ld_spec(
                &tc,
                &[],
                None,
                Path::new("a.out"),
                &cclib_only,
                &darwin,
                &vfs,
            )
            .is_none()
            && try_build_direct_macho_ld_spec(
                &tc,
                &[],
                None,
                Path::new("a.out"),
                &dynlink_only,
                &darwin,
                &vfs,
            )
            .is_none()
            && coff_spec.args.contains(&OsString::from("/OPT:NOREF"))
            && coff_spec.args.contains(&OsString::from("/VERBOSE"))
            && coff_spec.args.contains(&OsString::from("user32.lib")),
        "Wasm -ccopt, Mach-O cclib/dynlink guards, and COFF /OPT:NOREF + -ccopt/-cclib",
    )?;

    exercise_remaining_driver_execution_branches(
        (&vfs, &tc, &runner),
        (&mut mlir, &session, &llvm),
        &darwin,
    )
}

/// Exercises self-`-open`, `-emit-cmi -bin-annot` without `-o`, `-S -bin-annot`, `-opaque` multi-unit, and `-output-obj` variants.
///
/// # Arguments
/// * `env_ports` - `(vfs, tc, runner)` test filesystem, toolchain, and process mock.
/// * `backends` - `(mlir, session, llvm)` MLIR and LLVM target ports.
/// * `darwin` - Darwin [`TargetTriple`].
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn exercise_remaining_driver_execution_branches(
    env_ports: (&InMemoryFs, &DriverToolchainPaths, &RecordedProcessRunner),
    backends: (&mut MeliorBackend, &PersistentMlirSession, &MockLlvmTarget),
    darwin: &TargetTriple,
) -> OlangResult<()> {
    let (vfs, tc, runner) = env_ports;
    let (mlir, session, llvm) = backends;
    vfs.write_bytes(Path::new("/ed/selfm.ml"), b"let v = 1\n")?;
    vfs.write_bytes(Path::new("/ed/only_i.mli"), b"val k : int\n")?;
    vfs.write_bytes(Path::new("rel_self.ml"), b"let v = 2\n")?;
    vfs.write_bytes(
        Path::new("/ed/selfm_cmi.ocmi"),
        &CompiledInterface {
            module_name: String::from("Rel_self"),
            canonical_signature: String::from("val v : int\n"),
        }
        .encode_bytes(),
    )?;
    vfs.write_bytes(Path::new("/ed/123_nonunit.o"), b"OBJ")?;
    vfs.write_bytes(Path::new("/ed/123_nonunit.ocmi"), b"CMI")?;
    vfs.write_bytes(Path::new("/ed/pre_u.o"), b"OBJ")?;
    vfs.write_bytes(Path::new("/ed/pre_u.ocmx"), b"OCMX")?;

    // Pre-stage warm `PreparedStdlib` archive on `vfs` so `-output-complete-obj` finds `ps.archive_path`!
    push_proc(runner, 0, b"", b"");
    let prep = ensure_stdlib_artifacts(
        tc,
        &BTreeSet::new(),
        &[],
        OptimizationLevel::O2,
        darwin,
        (vfs, runner, session, llvm),
    )?;
    vfs.write_bytes(&prep.archive_path, b"!<arch>\n")?;
    vfs.write_bytes(&prep.cmi_dir.join(STDLIB_READY_STAMP_FILENAME), b"ready\n")?;

    let mut ports = DriverPorts {
        fs: vfs,
        runner,
        mlir_backend: mlir,
        mlir_session: session,
        llvm_target: llvm,
    };

    // Self `-open Selfm`, `-emit-cmi -bin-annot` without `-o`, `-S -bin-annot`, and relative `-cmi-file`:
    for single_raw in [
        &[
            "-emit-cmi",
            "-nostdlib",
            "-bin-annot",
            "-open",
            "Selfm",
            "/ed/selfm.ml",
        ][..],
        &["-S", "-nostdlib", "-bin-annot", "/ed/selfm.ml"],
        &[
            "-c",
            "-nostdlib",
            "-cmi-file",
            "/ed/selfm_cmi.ocmi",
            "rel_self.ml",
        ],
    ] {
        let cmd = OlangDriverCommand::parse(&cli_vec(single_raw))?;
        let _ = execute_driver_with_ports(&cmd, Some(tc), &mut ports)?;
    }

    // Interface-only `-a` (`link_objects.is_empty()`), non-unit `123_nonunit.o`, `-a` + consume `.cmxa` without `-I` + `-opaque`:
    let cmd_empty_a = OlangDriverCommand::parse(&cli_vec(&[
        "-a",
        "-nostdlib",
        "-o",
        "/ed/iface.cmxa",
        "/ed/only_i.mli",
    ]))?;
    let _ = execute_driver_with_ports(&cmd_empty_a, Some(tc), &mut ports)?;
    push_proc(runner, 0, b"", b""); // ar
    let cmd_real_a = OlangDriverCommand::parse(&cli_vec(&[
        "-a",
        "-nostdlib",
        "-opaque",
        "-o",
        "/ed/lib/mylib.cmxa",
        "/ed/123_nonunit.o",
        "/ed/selfm.ml",
    ]))?;
    let _ = execute_driver_with_ports(&cmd_real_a, Some(tc), &mut ports)?;

    // Link executable with `/ed/lib/mylib.cmxa` (no `-I`), `-opaque`, and `dynlink.cmxa` on Mach-O and ELF:
    for tgt in ["aarch64-apple-darwin", "x86_64-unknown-linux-gnu"] {
        push_proc(runner, 0, b"", b"");
        let cmd = OlangDriverCommand::parse(&cli_vec(&[
            "-nostdlib",
            "-opaque",
            "--target",
            tgt,
            "-open",
            "Selfm",
            "dynlink.cmxa",
            "/ed/lib/mylib.cmxa",
            "/ed/selfm.ml",
            "-o",
            "/ed/app",
        ]))?;
        let _ = execute_driver_with_ports(&cmd, Some(tc), &mut ports)?;
    }

    exercise_warm_output_obj_tails(runner, tc, &mut ports)
}

/// Exercises `-output-obj` and `-output-complete-obj` across warm stdlib archives, `-nostdlib`, `.so`, `.dll`, and `.cmxs`.
///
/// # Arguments
/// * `runner` - [`RecordedProcessRunner`].
/// * `tc` - [`DriverToolchainPaths`].
/// * `ports` - Mutable [`DriverPorts`].
///
/// # Errors
/// Returns [`OlangError`] on driver execution failure.
fn exercise_warm_output_obj_tails(
    runner: &RecordedProcessRunner,
    tc: &DriverToolchainPaths,
    ports: &mut DriverPorts<'_>,
) -> OlangResult<()> {
    for out_raw in [
        &[
            "-output-complete-obj",
            "-o",
            "/ed/warm_full.a",
            "/ed/pre_u.o",
            "/ed/selfm.ml",
        ][..],
        &[
            "-output-complete-obj",
            "-nostdlib",
            "-o",
            "/ed/nostd_full.a",
            "/ed/selfm.ml",
        ],
        &[
            "-output-obj",
            "-nostdlib",
            "--target=x86_64-unknown-linux-gnu",
            "-o",
            "/ed/p.so",
            "/ed/selfm.ml",
        ],
        &[
            "-output-obj",
            "-nostdlib",
            "-o",
            "/ed/p.dll",
            "/ed/selfm.ml",
        ],
        &[
            "-output-obj",
            "-nostdlib",
            "-o",
            "/ed/p.cmxs",
            "/ed/selfm.ml",
        ],
    ] {
        push_proc(runner, 0, b"", b"");
        let cmd = OlangDriverCommand::parse(&cli_vec(out_raw))?;
        let _ = execute_driver_with_ports(&cmd, Some(tc), ports)?;
    }
    Ok(())
}
