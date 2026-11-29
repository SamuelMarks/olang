// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration and CLI binary tests achieving 100% function, line, and branch coverage for `olang-driver`.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use olang_codegen::{MockCodegenFault, MockLlvmTarget};
use olang_driver::{
    CompanionLibrary, DriverPorts, DriverToolchainPaths, LinkedUnitSpec, OlangDriverCommand,
    StdlibLinkMode, UnitDepNode, append_unit_export_wrappers, collect_nested_slot_paths, crate_id,
    dep_graph::{extract_free_module_refs_ml, extract_free_module_refs_mli},
    dynamic_slot_names, execute_driver, execute_driver_with_ports, format_driver_error,
    stdlib_cache::ensure_stdlib_artifacts,
    synthesize_startup_llvm_mlir, toposort_units, unit_name_from_path,
};
use olang_error::{OlangError, OlangResult};
use olang_mlir::MeliorBackend;
use olang_ports::{
    fs::{FsPort, InMemoryFs, StdFs},
    process::{CommandOutput, RecordedProcessRunner},
};
use olang_sema::types::{DynamicSlot, ModuleSigBody, TypeArena};
use olang_types::{
    compiler::{DriverOutputKind, OptimizationLevel, TargetTriple},
    modes::ProcessExitCode,
};

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure label.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "driver_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Converts borrowed `&str` items into owned `Vec<String>`.
///
/// # Arguments
/// * `raw` - Slice of CLI strings.
///
/// # Returns
/// Owned `Vec<String>`.
fn args(raw: &[&str]) -> Vec<String> {
    raw.iter().map(|s| (*s).to_owned()).collect()
}

/// Enqueues a process exit code and stderr onto `runner`.
///
/// # Arguments
/// * `runner` - [`RecordedProcessRunner`] queue.
/// * `code` - Exit status code.
/// * `stdout` - Raw stdout bytes.
/// * `stderr` - Raw stderr bytes.
fn push_proc(runner: &RecordedProcessRunner, code: i32, stdout: &[u8], stderr: &[u8]) {
    runner.push_response(Ok(CommandOutput {
        exit_code: ProcessExitCode::new(code),
        raw_stdout: stdout.to_vec(),
        raw_stderr: stderr.to_vec(),
        duration_ms: 1,
    }));
}

/// Exercises `crate_id`, `format_driver_error`, and all CLI parser flags and error paths.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn cli_parser_and_error_formatting_cover_all_branches() -> OlangResult<()> {
    check(crate_id() == "olang-driver", "crate_id")?;
    check(
        format_driver_error(&OlangError::CliUsage {
            tool: "olang",
            message: String::from("bad"),
        })
        .contains("olang error:"),
        "non-source driver error",
    )?;
    check(
        format_driver_error(&OlangError::Lexical {
            file: PathBuf::from("a.ml"),
            line: 1,
            column: 2,
            message: String::from("bad char"),
        })
        .contains("a.ml:1:2: error:"),
        "source diagnostic error",
    )?;

    for vflag in ["-version", "--version", "-vnum"] {
        check(
            OlangDriverCommand::parse(&args(&[vflag]))? == OlangDriverCommand::ShowVersion,
            "version flag",
        )?;
    }

    for c in [
        CompanionLibrary::Unix,
        CompanionLibrary::Str,
        CompanionLibrary::Threads,
        CompanionLibrary::RuntimeEvents,
    ] {
        check(!c.unit_stems().is_empty(), "companion stems")?;
    }

    let full = OlangDriverCommand::parse(&args(&[
        "-E",
        "-dump-tokens",
        "-fdebug-unparse",
        "-emit-cmi",
        "-emit-hloml",
        "-emit-oml",
        "-emit-llvm-dialect",
        "-emit-llvm",
        "-S",
        "-c",
        "-I",
        "/inc",
        "-nostdlib",
        "-g",
        "-O3",
        "-w",
        "-a",
        "-warn-error",
        "+a",
        "-pp",
        "cat",
        "-o",
        "out.o",
        "unix.cmxa",
        "str.cma",
        "threads.cmxa",
        "runtime_events.cma",
        "a.mli",
        "a.ml",
        "stub.c",
        "pre.o",
        "libx.a",
    ]))?;
    if let OlangDriverCommand::Compile(parsed) = full {
        check(
            parsed.output_kind == DriverOutputKind::NativeObject
                && parsed.stdlib_mode == StdlibLinkMode::NoStdlib
                && parsed.opt_level == OptimizationLevel::O3
                && parsed.inputs.len() == 9,
            "parsed all inputs and flags",
        )?;
    } else {
        return check(false, "expected Compile");
    }

    for bad in [
        &[][..],
        &["-o"],
        &["-I"],
        &["-w"],
        &["-warn-error"],
        &["-pp"],
        &["-O9", "a.ml"],
        &["-unknown", "a.ml"],
        &["unsupported.xyz"],
        &["noext"],
    ] {
        check(OlangDriverCommand::parse(&args(bad)).is_err(), "bad CLI")?;
    }
    Ok(())
}

/// Exercises `dep_graph.rs` across module AST constructs and `.mli` signatures.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn dep_graph_ast_scanner_covers_all_branches() -> OlangResult<()> {
    check(unit_name_from_path(Path::new("")).is_err(), "empty stem")?;
    check(
        unit_name_from_path(Path::new("123.ml")).is_err(),
        "digit stem",
    )?;
    check(
        unit_name_from_path(Path::new("dir/my_mod.ml"))? == "My_mod",
        "capitalized unit name",
    )?;

    let complex_ml = r"
open ExtOpen
include ExtInc
module type S_NONE
module type low_s = sig end
module type FT = functor (P : FTArg) -> functor (_ : FTWild) -> functor () -> FTRes
module type S_SOME = sig
  open SigOpen
  include ExtSig
  module Sub (P : ParamSig) (_ : WildSig) : ResSig with type t = int and module M = WithTarget and module N := SubstTarget
  module rec R1 : SigR1 and R2 : ExtRecSig.T
  module type InnerNone
  module type InnerSome = module type of ModOf
  module AliasMod = AliasTarget.Inner
  val x : int
end
module Local = struct
  let v = Local.self_ok
end
module BoundAsSig : Local = Local
module LowAscribed : low_s = Local
module GenUnit () = struct end
module Func (X : ArgSig) (_ : WildArg) : OutSig = functor (Y : YSig) -> functor (_ : WildFun) -> functor () -> struct
  module Applied = F1(ExtArg)(X)
  module GenApp = GenF()
  module Ascribed = (ExtAsc : AscSig)
  module Unpacked = (val pkg : PkgMod.S)
  module UnpackedUnqual = (val pkg : S_SOME)
  module UnpackedPlain = (val pkg)
end
module _ = ExtAnon
module rec M1 : S_SOME = M1 and M2 : S_SOME = M2
let use_dotted = DottedRoot.Sub.fn 1 + Local.v
";
    let ml_refs = extract_free_module_refs_ml(Path::new("host.ml"), complex_ml)?;
    for expected in [
        "ExtOpen",
        "ExtInc",
        "FTArg",
        "FTWild",
        "FTRes",
        "SigOpen",
        "ExtSig",
        "ParamSig",
        "WildSig",
        "WithTarget",
        "SubstTarget",
        "ExtRecSig",
        "ModOf",
        "AliasTarget",
        "ArgSig",
        "WildFun",
        "F1",
        "ExtArg",
        "ExtAsc",
        "PkgMod",
        "ExtAnon",
        "DottedRoot",
    ] {
        check(
            ml_refs.contains(expected),
            &format!("missing ml ref {expected}"),
        )?;
    }
    check(
        !ml_refs.contains("Local") && !ml_refs.contains("X"),
        "bound excluded",
    )?;

    let complex_mli = r"
open IntfOpen
open IntfF(IntfFArg)
module _ (A : IntfArg) (_ : WildI) () : LowerSig.s
module Named : IntfRes
val f : DottedIntf.t -> int
";
    let intf_refs = extract_free_module_refs_mli(Path::new("host.mli"), complex_mli)?;
    check(
        intf_refs.contains("IntfOpen")
            && intf_refs.contains("IntfF")
            && intf_refs.contains("IntfFArg")
            && intf_refs.contains("IntfArg")
            && intf_refs.contains("LowerSig")
            && intf_refs.contains("DottedIntf"),
        "mli refs extracted",
    )
}

/// Exercises `toposort_units` across valid DAGs, duplicate units, and dependency cycles.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn dep_graph_toposort_and_cycles_cover_all_branches() -> OlangResult<()> {
    let helper_node = UnitDepNode {
        unit_name: String::from("Helper"),
        path: PathBuf::from("helper.ml"),
        deps: BTreeSet::new(),
    };
    let extra_dep_node = UnitDepNode {
        unit_name: String::from("Helper2"),
        path: PathBuf::from("helper2.ml"),
        deps: BTreeSet::new(),
    };
    let nodes_ok = vec![
        UnitDepNode {
            unit_name: String::from("Main"),
            path: PathBuf::from("main.ml"),
            deps: BTreeSet::from([
                String::from("Helper"),
                String::from("Helper2"),
                String::from("External"),
            ]),
        },
        helper_node.clone(),
        extra_dep_node,
    ];
    check(
        toposort_units(&nodes_ok)? == vec![1, 2, 0],
        "Helpers before Main",
    )?;

    let dup = vec![helper_node.clone(), helper_node];
    check(toposort_units(&dup).is_err(), "duplicate unit rejected")?;

    let cyc = vec![
        UnitDepNode {
            unit_name: String::from("A"),
            path: PathBuf::from("a.ml"),
            deps: BTreeSet::from([String::from("B")]),
        },
        UnitDepNode {
            unit_name: String::from("B"),
            path: PathBuf::from("b.ml"),
            deps: BTreeSet::from([String::from("A")]),
        },
        UnitDepNode {
            unit_name: String::from("C"),
            path: PathBuf::from("c.ml"),
            deps: BTreeSet::from([String::from("A")]),
        },
    ];
    let cyc_err = toposort_units(&cyc);
    check(
        cyc_err
            .err()
            .is_some_and(|e| e.to_string().contains("cyclic module dependency")),
        "cycle rejected with summary",
    )
}

/// Exercises `startup.rs` export wrappers (`Stdlib` aliases, pre-existing symbols) and startup synthesis.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn startup_wrappers_and_program_entry_cover_all_branches() -> OlangResult<()> {
    let slot_names = dynamic_slot_names(&[
        DynamicSlot::Value(String::from("x")),
        DynamicSlot::Exception(String::from("Ex")),
        DynamicSlot::Module(String::from("Sub")),
        DynamicSlot::Class(String::from("cls")),
    ]);
    check(slot_names.len() == 4, "dynamic_slot_names")?;
    let ghost_body = ModuleSigBody {
        dynamic_slots: vec![DynamicSlot::Module(String::from("Ghost"))],
        ..ModuleSigBody::default()
    };
    let ghost_paths = collect_nested_slot_paths(&ghost_body, &TypeArena::default());
    check(ghost_paths.len() == 1, "ghost module slot path")?;
    let base_ir = "module {\n  llvm.func @Stdlib__entry(!llvm.ptr) -> i64\n}\n";
    let slots = vec![
        String::from("x"),
        String::from("x"),
        String::from("do_at_exit"),
    ];
    let wrapped = append_unit_export_wrappers(base_ir, "Stdlib", &slots);
    check(
        wrapped.contains("@Stdlib__init")
            && wrapped.contains("@olang_global_Stdlib_x")
            && wrapped.contains("@olang_global_x")
            && wrapped.contains("@olang_prim_do_at_exit"),
        "Stdlib pervasive aliases emitted",
    )?;

    // Second pass with pre-existing declarations exercises skip branches:
    let predeclared = "module {\n  llvm.func @caml_register_global_root(!llvm.ptr)\n  llvm.func @caml_domain_state_ptr() -> !llvm.ptr\n  llvm.func @olang_rt_apply1(!llvm.ptr, i64, i64) -> i64\n  llvm.func @olang_global_Foo_y() -> i64\n  llvm.func @olang_prim_Foo_y(i64) -> i64\n  llvm.func @Foo__entry(!llvm.ptr) -> i64\n}";
    let wrapped2 = append_unit_export_wrappers(predeclared, "Foo", &[String::from("y")]);
    check(wrapped2.contains("@Foo__init"), "Foo__init emitted")?;
    let wrapped_empty = append_unit_export_wrappers(
        "module {\n  llvm.func @E__entry(!llvm.ptr) -> i64\n}",
        "E",
        &[],
    );
    check(wrapped_empty.contains("@E__init"), "empty slots unit")?;

    let specs = vec![
        LinkedUnitSpec::from_unit_name("Stdlib"),
        LinkedUnitSpec::from_unit_name("User"),
    ];
    let s_with = synthesize_startup_llvm_mlir(&specs, StdlibLinkMode::LinkStdlib);
    let s_no = synthesize_startup_llvm_mlir(&specs, StdlibLinkMode::NoStdlib);
    check(
        s_with.contains("@olang_prim_Stdlib_do_at_exit")
            && !s_no.contains("@olang_prim_Stdlib_do_at_exit"),
        "Stdlib do_at_exit conditional on StdlibLinkMode",
    )
}

/// Exercises mocked textual, codegen, stdlib cache, C stub, warning, and native link pipelines in `InMemoryFs`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn driver_mocked_phases_and_link_errors_cover_all_branches() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    let mut mlir = MeliorBackend::new();
    let triple = TargetTriple::new("aarch64-apple-darwin")?;
    let llvm = MockLlvmTarget::new(triple.clone());

    // Discovery error paths in empty VFS:
    check(
        DriverToolchainPaths::discover(None, &vfs).is_err(),
        "missing stdlib discover err",
    )?;
    vfs.write_bytes(
        Path::new("/fake/stdlib/stdlib.ml"),
        b"let do_at_exit () = ()\nlet v = 1\nmodule Sub = struct let nested = 2 end\nmodule Fun (X : sig end) = struct end\n",
    )?;
    vfs.write_bytes(
        Path::new("/fake/stdlib/stdlib.mli"),
        b"val do_at_exit : unit -> unit\nval v : int\nmodule Sub : sig val nested : int end\nmodule Fun (X : sig end) : sig end\n",
    )?;
    vfs.write_bytes(Path::new("/fake/stdlib/bytes.mli"), b"val b : int\n")?;
    vfs.write_bytes(
        Path::new("/fake/stdlib/bytes.ml"),
        b"let b = UnknownMod.ext\n",
    )?;
    vfs.write_bytes(Path::new("/fake/stdlib/str.mli"), b"val r : int\n")?;
    vfs.write_bytes(
        Path::new("/fake/stdlib/str.ml"),
        b"let b_ref = Bytes.b\nlet r = Stdlib.v\n",
    )?;
    vfs.write_bytes(Path::new("/fake/stdlib/unit.ml"), b"let u = ()\n")?;
    // Replace `bytes.ml` with valid standalone implementation after seeding test:
    vfs.write_bytes(
        Path::new("/fake/stdlib/bytes.ml"),
        b"let _ = UnknownMod.x\n",
    )?;
    vfs.write_bytes(Path::new("/fake/stdlib/bytes.ml"), b"let b = 1\n")?;
    check(
        DriverToolchainPaths::discover(Some(Path::new("/fake/bin/olang")), &vfs).is_err(),
        "missing libolang_rt.a discover err",
    )?;
    vfs.write_bytes(Path::new("/fake/target/debug/libolang_rt.a"), b"!<arch>\n")?;
    let tc =
        DriverToolchainPaths::discover(Some(Path::new("/fake/target/debug/deps/olang")), &vfs)?;

    // Exercise `discover(None, ...)` via manifest_root and `discover(Some("/olang"), ...)` (`exe_dir.parent() == None`):
    let vfs_manifest = InMemoryFs::new();
    if let Some(repo_root) = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
    {
        vfs_manifest.write_bytes(&repo_root.join("stdlib/stdlib.ml"), b"let v = 1\n")?;
        vfs_manifest.write_bytes(&repo_root.join("lib/libolang_rt.a"), b"!<arch>\n")?;
        let _ = DriverToolchainPaths::discover(None, &vfs_manifest)?;
    }
    let vfs_root = InMemoryFs::new();
    vfs_root.write_bytes(Path::new("/share/olang/stdlib/stdlib.ml"), b"let v = 1\n")?;
    vfs_root.write_bytes(Path::new("/libolang_rt.a"), b"!<arch>\n")?;
    let root_tc = DriverToolchainPaths::discover(Some(Path::new("/olang")), &vfs_root)?;
    // Empty stdlib dir (`no stdlib.ml`, missing `unix.ml` companion -> `obj_paths.is_empty()`):
    let empty_std_tc = DriverToolchainPaths {
        stdlib_src_dir: PathBuf::from("/empty_stdlib"),
        ..root_tc
    };
    let _ = ensure_stdlib_artifacts(
        &empty_std_tc,
        &BTreeSet::new(),
        &[CompanionLibrary::Unix],
        OptimizationLevel::O2,
        &triple,
        (&vfs_root, &runner, &mut mlir, &llvm),
    )?;

    // Also verify installed tarball layout (`<prefix>/bin/olang`, `lib/`, `include/caml`, `share/olang/stdlib`):
    vfs.write_bytes(
        Path::new("/inst/share/olang/stdlib/stdlib.ml"),
        b"let do_at_exit () = ()\n",
    )?;
    vfs.write_bytes(Path::new("/inst/lib/libolang_rt.a"), b"!<arch>\n")?;
    vfs.write_bytes(Path::new("/inst/include/caml/mlvalues.h"), b"/* h */\n")?;
    let inst_tc = DriverToolchainPaths::discover(Some(Path::new("/inst/bin/olang")), &vfs)?;
    check(
        inst_tc.rt_include_dir == Path::new("/inst/include"),
        "installed include/caml discovered",
    )?;

    exercise_stdlib_cache_and_phases(&vfs, &runner, &mut mlir, &llvm, &tc, &triple)
}

/// Exercises `ensure_stdlib_artifacts` (`ar` failure, success, cache hit) and mocked driver phases.
///
/// # Arguments
/// * `vfs` - [`InMemoryFs`].
/// * `runner` - [`RecordedProcessRunner`].
/// * `mlir` - [`MeliorBackend`].
/// * `llvm` - [`MockLlvmTarget`].
/// * `tc` - [`DriverToolchainPaths`].
/// * `triple` - [`TargetTriple`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_stdlib_cache_and_phases(
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    mlir: &mut MeliorBackend,
    llvm: &MockLlvmTarget,
    tc: &DriverToolchainPaths,
    triple: &TargetTriple,
) -> OlangResult<()> {
    // Test `ar` failure then success in `ensure_stdlib_artifacts`:
    vfs.write_bytes(
        Path::new("/fake/stdlib/bytes.ml"),
        b"let b = 1 [@@note GhostAttr.tag]\n",
    )?;
    vfs.write_bytes(
        Path::new("/fake/stdlib/unit.ml"),
        b"let u = let _ = \"\" in ()\n",
    )?;
    push_proc(runner, 1, b"", b"ar boom");
    let seed = BTreeSet::from([
        String::from("Stdlib"),
        String::from("Str"),
        String::from("Unit"),
        String::from("NonExistentMod"),
    ]);
    check(
        ensure_stdlib_artifacts(
            tc,
            &seed,
            &[CompanionLibrary::Str, CompanionLibrary::Str],
            OptimizationLevel::O2,
            triple,
            (vfs, runner, mlir, llvm),
        )
        .is_err(),
        "ar failure returns NativeLink",
    )?;
    push_proc(runner, 0, b"", b"");
    let prep = ensure_stdlib_artifacts(
        tc,
        &seed,
        &[CompanionLibrary::Str],
        OptimizationLevel::O2,
        triple,
        (vfs, runner, mlir, llvm),
    )?;
    let fname = prep
        .archive_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("libolang_stdlib.a");
    let tmp_ar = prep
        .archive_path
        .with_file_name(format!(".{fname}.tmp.{}.a", std::process::id()));
    vfs.write_bytes(&tmp_ar, b"!<arch>\n")?;
    push_proc(runner, 0, b"", b"");
    let _ = ensure_stdlib_artifacts(
        tc,
        &seed,
        &[CompanionLibrary::Str],
        OptimizationLevel::O2,
        triple,
        (vfs, runner, mlir, llvm),
    )?;
    // Cached hit (zero `ar` invocations needed):
    let _ = ensure_stdlib_artifacts(
        tc,
        &seed,
        &[CompanionLibrary::Str],
        OptimizationLevel::O2,
        triple,
        (vfs, runner, mlir, llvm),
    )?;

    exercise_textual_and_codegen_modes(vfs, runner, mlir, llvm, tc)?;
    exercise_native_link_variants(vfs, runner, mlir, llvm, tc)
}

/// Covers `-Version`, `-E`, `-dump-tokens`, `-fdebug-unparse`, `-emit-cmi`, `-emit-hloml`, `-emit-oml`,
/// `-emit-llvm-dialect`, `-emit-llvm`, `-S`, `-c`, `-pp`, `-w`, and `-warn-error`.
///
/// # Arguments
/// * `vfs` - [`InMemoryFs`].
/// * `runner` - [`RecordedProcessRunner`].
/// * `mlir` - [`MeliorBackend`].
/// * `llvm` - [`MockLlvmTarget`].
/// * `tc` - [`DriverToolchainPaths`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_textual_and_codegen_modes(
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    mlir: &mut MeliorBackend,
    llvm: &MockLlvmTarget,
    tc: &DriverToolchainPaths,
) -> OlangResult<()> {
    vfs.write_bytes(Path::new("/src/empty.mli"), b"")?;
    vfs.write_bytes(Path::new("/src/m.mli"), b"val x : int\n")?;
    vfs.write_bytes(
        Path::new("/src/m.ml"),
        b"let f = function true -> 1\nlet x = f true\n",
    )?;
    vfs.write_bytes(Path::new("/src/s.c"), b"int stub(void) { return 0; }\n")?;

    let mut ports = DriverPorts {
        fs: vfs,
        runner,
        mlir_backend: mlir,
        llvm_target: llvm,
    };

    let ver = execute_driver_with_ports(&OlangDriverCommand::ShowVersion, None, &mut ports)?;
    check(ver.stdout.contains("olang 0.1.0"), "version banner")?;

    // Error when textual mode receives only a `.c` file:
    let bad_txt = OlangDriverCommand::parse(&args(&["-E", "/src/s.c"]))?;
    check(
        execute_driver_with_ports(&bad_txt, None, &mut ports).is_err(),
        "textual mode requires .ml/.mli",
    )?;

    for flag_set in [
        &["-E", "-nostdlib", "/src/m.ml"][..],
        &["-E", "-nostdlib", "-o", "/out/e.ml", "/src/m.ml"],
        &["-dump-tokens", "-nostdlib", "/src/m.ml"],
        &["-fdebug-unparse", "-nostdlib", "/src/m.ml"],
        &["-fdebug-unparse", "-nostdlib", "/src/m.mli"],
        &["-emit-cmi", "-nostdlib", "/src/m.mli"],
        &["-emit-cmi", "-nostdlib", "/src/empty.mli"],
        &["-emit-cmi", "-nostdlib", "-warn-error", "-a", "/src/m.ml"],
        &["-emit-hloml", "-nostdlib", "/src/m.ml"],
        &["-emit-hloml", "-nostdlib", "/src/m.mli"],
        &["-emit-oml", "-nostdlib", "/src/m.ml"],
        &["-emit-llvm-dialect", "-nostdlib", "/src/m.ml"],
        &["-emit-llvm", "-nostdlib", "/src/m.ml"],
        &["-S", "-O0", "-nostdlib", "/src/m.mli"],
        &["-c", "-nostdlib", "/src/m.mli"],
        &["-c", "-w", "-a", "-nostdlib", "/src/m.ml"],
    ] {
        let cmd = OlangDriverCommand::parse(&args(flag_set))?;
        let _ = execute_driver_with_ports(&cmd, Some(tc), &mut ports)?;
    }

    // Exercise `LinkStdlib` when `toolchain` is `None` (no `stdlib.ocmi` on `-I`):
    let cmi_no_tc = OlangDriverCommand::parse(&args(&["-emit-cmi", "/src/m.mli"]))?;
    let _ = execute_driver_with_ports(&cmi_no_tc, None, &mut ports)?;

    // `-pp` filter + `-warn-error +a`:
    push_proc(runner, 0, b"let f = function true -> 1\n", b"");
    let we_cmd = OlangDriverCommand::parse(&args(&[
        "-emit-cmi",
        "-nostdlib",
        "-pp",
        "cat",
        "-warn-error",
        "+a",
        "/src/m.ml",
    ]))?;
    check(
        execute_driver_with_ports(&we_cmd, None, &mut ports).is_err(),
        "-warn-error +a promotes non-exhaustive match warning",
    )?;
    let we_minus = OlangDriverCommand::parse(&args(&[
        "-emit-cmi",
        "-nostdlib",
        "-warn-error",
        "-a",
        "/src/m.ml",
    ]))?;
    let _ = execute_driver_with_ports(&we_minus, None, &mut ports)?;

    // `-c` on `.c` stub: failure then success (both with and without toolchain):
    push_proc(runner, 1, b"", b"cc error");
    let c_cmd = OlangDriverCommand::parse(&args(&["-c", "/src/s.c"]))?;
    check(
        execute_driver_with_ports(&c_cmd, Some(tc), &mut ports).is_err(),
        "C stub failure -> NativeLink",
    )?;
    push_proc(runner, 0, b"", b"");
    let _ = execute_driver_with_ports(&c_cmd, None, &mut ports)?;
    Ok(())
}

/// Covers `run_native_link_pipeline` across missing toolchain, multi-unit `.mli`/`.ml`/`.c`/`.o`/`.a`, and linker failure.
///
/// # Arguments
/// * `vfs` - [`InMemoryFs`].
/// * `runner` - [`RecordedProcessRunner`].
/// * `mlir` - [`MeliorBackend`].
/// * `llvm` - [`MockLlvmTarget`].
/// * `tc` - [`DriverToolchainPaths`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_native_link_variants(
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    mlir: &mut MeliorBackend,
    llvm: &MockLlvmTarget,
    tc: &DriverToolchainPaths,
) -> OlangResult<()> {
    vfs.write_bytes(Path::new("/app/a.mli"), b"val base : int\n")?;
    vfs.write_bytes(Path::new("/app/a.ml"), b"let base = 40\n")?;
    vfs.write_bytes(Path::new("/app/b.ml"), b"let res = A.base + 2\n")?;
    vfs.write_bytes(Path::new("/app/helper.c"), b"int h(void) { return 1; }\n")?;
    vfs.write_bytes(Path::new("/app/ext.o"), b"obj")?;
    vfs.write_bytes(Path::new("/app/123.o"), b"c_obj")?;
    vfs.write_bytes(Path::new("/app/libext.a"), b"arch")?;

    let mut ports = DriverPorts {
        fs: vfs,
        runner,
        mlir_backend: mlir,
        llvm_target: llvm,
    };

    let link_cmd = OlangDriverCommand::parse(&args(&[
        "str.cmxa",
        "/app/a.mli",
        "/app/b.ml",
        "/app/a.ml",
        "/app/helper.c",
        "/app/ext.o",
        "/app/123.o",
        "/app/libext.a",
        "-o",
        "/app/my_exe",
    ]))?;
    check(
        execute_driver_with_ports(&link_cmd, None, &mut ports).is_err(),
        "missing toolchain rejected",
    )?;

    // Pre-archive 2-unit (`stdlib` + `str`) archive via `ensure_stdlib_artifacts`:
    push_proc(runner, 0, b"", b"");
    let prep_link = ensure_stdlib_artifacts(
        tc,
        &BTreeSet::new(),
        &[CompanionLibrary::Str],
        OptimizationLevel::O2,
        &TargetTriple::new("aarch64-apple-darwin")?,
        (vfs, runner, ports.mlir_backend, ports.llvm_target),
    )?;

    // Archive not yet in VFS -> `ar` ok + C stub compile ok + linker non-zero exit:
    push_proc(runner, 0, b"", b"");
    push_proc(runner, 0, b"", b"");
    push_proc(runner, 1, b"", b"ld: undefined symbol");
    check(
        execute_driver_with_ports(&link_cmd, Some(tc), &mut ports).is_err(),
        "linker non-zero -> NativeLink",
    )?;

    // Populate exact `prep_link.archive_path`, then C stub compile ok + linker exit 0:
    vfs.write_bytes(&prep_link.archive_path, b"!<arch>\n")?;
    vfs.write_bytes(Path::new("/app/my_exe"), b"exe")?;
    push_proc(runner, 0, b"", b"");
    push_proc(runner, 0, b"", b"");
    let _ = execute_driver_with_ports(&link_cmd, Some(tc), &mut ports)?;
    check(vfs.is_executable(Path::new("/app/my_exe")), "exe marked +x")?;

    // Default `a.out` with `-O0 -nostdlib` when output file isn't pre-populated in VFS:
    let nostd_cmd = OlangDriverCommand::parse(&args(&["-O0", "-nostdlib", "/app/a.ml"]))?;
    push_proc(runner, 0, b"", b"");
    let _ = execute_driver_with_ports(&nostd_cmd, Some(tc), &mut ports)?;

    // Faulty codegen propagation:
    let bad_llvm = MockLlvmTarget::with_fault(
        TargetTriple::new("aarch64-apple-darwin")?,
        MockCodegenFault::HostTripleLookup,
    );
    let mut bad_ports = DriverPorts {
        fs: vfs,
        runner,
        mlir_backend: mlir,
        llvm_target: &bad_llvm,
    };
    check(
        execute_driver_with_ports(&nostd_cmd, Some(tc), &mut bad_ports).is_err(),
        "host triple fault propagated",
    )
}

/// Exercises in-process `execute_driver` across `ShowVersion`, `-nostdlib`, and `LinkStdlib`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_in_process_execute_driver() -> OlangResult<()> {
    let ver_cmd = OlangDriverCommand::ShowVersion;
    check(
        execute_driver(&ver_cmd, &StdFs)?
            .stdout
            .contains("olang 0.1.0"),
        "execute_driver ShowVersion",
    )?;
    let unit_ml = format!("{}/../../stdlib/unit.ml", env!("CARGO_MANIFEST_DIR"));
    let nostd_e = OlangDriverCommand::parse(&args(&["-E", "-nostdlib", &unit_ml]))?;
    check(
        !execute_driver(&nostd_e, &StdFs)?.stdout.is_empty(),
        "execute_driver -E -nostdlib",
    )?;
    let std_e = OlangDriverCommand::parse(&args(&["-E", &unit_ml]))?;
    check(
        !execute_driver(&std_e, &StdFs)?.stdout.is_empty(),
        "execute_driver -E with stdlib",
    )
}

/// End-to-end live compilation, execution, uncaught exception exit-code 2, and `olang` CLI binary test.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn end_to_end_native_executable_and_cli_binary_covered() -> OlangResult<()> {
    verify_in_process_execute_driver()?;

    let olang_bin = env!("CARGO_BIN_EXE_olang");
    let bad_run = Command::new(olang_bin)
        .status()
        .map_err(|e| OlangError::io("olang", e))?;
    check(!bad_run.success(), "empty args exits 1")?;

    let ver_run = Command::new(olang_bin)
        .arg("-version")
        .output()
        .map_err(|e| OlangError::io("olang", e))?;
    check(ver_run.status.success(), "olang -version exits 0")?;

    // Live multi-unit + C stub (`<caml/mlvalues.h>`) + Stdlib `at_exit` + uncaught exception test:
    let sb = std::env::temp_dir().join(format!("olang_e2e_drv_{}", std::process::id()));
    StdFs.create_dir_all(&sb)?;
    let stub_c = sb.join("c_inc.c");
    let helper_ml = sb.join("helper.ml");
    let main_ml = sb.join("main_prog.ml");
    let exn_ml = sb.join("uncaught_prog.ml");
    let ok_exe = sb.join("ok_prog");
    let exn_exe = sb.join("exn_prog");

    StdFs.write_bytes(
        &stub_c,
        b"#include <caml/mlvalues.h>\nCAMLprim value olang_test_c_inc(value x) { return Val_int(Int_val(x) + 1); }\n",
    )?;
    StdFs.write_bytes(
        &helper_ml,
        b"external c_inc : int -> int = \"olang_test_c_inc\"\nlet msg = \"olang e2e ok \" ^ string_of_int (c_inc 41)\n",
    )?;
    StdFs.write_bytes(
        &main_ml,
        b"let () = at_exit (fun () -> print_endline \"bye\"); print_endline Helper.msg\n",
    )?;
    StdFs.write_bytes(&exn_ml, b"let () = failwith \"kaboom\"\n")?;

    let build_ok = Command::new(olang_bin)
        .arg(&stub_c)
        .arg(&main_ml)
        .arg(&helper_ml)
        .arg("-o")
        .arg(&ok_exe)
        .output()
        .map_err(|e| OlangError::io("olang build ok", e))?;
    check(
        build_ok.status.success(),
        &format!(
            "olang build ok failed: {}",
            String::from_utf8_lossy(&build_ok.stderr)
        ),
    )?;
    let run_ok = Command::new(&ok_exe)
        .output()
        .map_err(|e| OlangError::io("run ok_exe", e))?;
    check(
        run_ok.status.code() == Some(0)
            && String::from_utf8_lossy(&run_ok.stdout) == "olang e2e ok 42\nbye\n",
        &format!(
            "unexpected ok_exe output: {:?}",
            String::from_utf8_lossy(&run_ok.stdout)
        ),
    )?;

    let build_exn = Command::new(olang_bin)
        .arg(&exn_ml)
        .arg("-o")
        .arg(&exn_exe)
        .output()
        .map_err(|e| OlangError::io("olang build exn", e))?;
    check(build_exn.status.success(), "olang build exn")?;
    let run_exn = Command::new(&exn_exe)
        .output()
        .map_err(|e| OlangError::io("run exn_exe", e))?;
    let exn_stderr = String::from_utf8_lossy(&run_exn.stderr);
    check(
        run_exn.status.code() == Some(2)
            && exn_stderr == "Fatal error: exception Failure(\"kaboom\")\n",
        &format!(
            "unexpected exn_exe outcome: code={:?} stderr={exn_stderr:?}",
            run_exn.status.code()
        ),
    )?;

    let _ = StdFs.remove_dir_all(&sb);
    Ok(())
}
