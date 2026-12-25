// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `ocamlopt`/`ocamlmklib` personas, Dune flags, COFF/Mach-O linker tails, and mixed `.ml`/`.mli` staging errors.

use std::path::{Path, PathBuf};

use olang_codegen::MockLlvmTarget;
use olang_driver::{
    AbsnameMode, ArtifactExtensionStyle, BinAnnotMode, ConfigMagicStyle, CustomRuntimeMode,
    DiagnosticColorMode, DiagnosticErrorStyle, DriverPersona, DriverPorts, DriverToolchainPaths,
    DumpIrFlag, FunctionSectionsMode, KeepDocsMode, KeepLocsMode, LabelsMode, LinkArtifactMode,
    OlangDriverArgs, OlangDriverCommand, OlangMklibCommand, PervasivesOpenMode,
    PrincipalTypingMode, PrintInferredIntfMode, RectypesMode, ShortPathsMode, StopAfterStage,
    StrictFormatsMode, StrictSequenceMode, TextAnnotMode, ThreadFlagMode, UnboxedTypesPolicy,
    compute_wat_asyncify_onlylist, discover_stdlib_dir_fallback_with_env, execute_driver,
    execute_driver_with_ports, execute_mklib_with_ports, format_binaryen_asyncify_onlylist_arg,
    host_toolchain_env, install_opam_aliases, resolve_driver_toolchain,
    try_build_direct_macho_ld_spec,
};
use olang_error::{OlangError, OlangResult};
use olang_mlir::{MeliorBackend, PersistentMlirSession};
use olang_ports::{
    fs::{FsPort, InMemoryFs},
    process::RecordedProcessRunner,
};
use olang_types::compiler::{NativeLinkerFlavor, OptimizationLevel, TargetTriple};

use super::phase4a_config_pack_mklib::{
    check, cli_vec, make_test_toolchain, push_proc, unwrap_compile,
};

/// Verifies `DriverPersona`, `ArtifactExtensionStyle`, all new `dune`/`opam` CLI flags, and error branches.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn personas_artifact_extensions_and_all_dune_cli_flags_covered() -> OlangResult<()> {
    check(
        DriverPersona::from_argv0("/usr/bin/ocamlopt") == DriverPersona::OcamlOpt
            && DriverPersona::from_argv0("C:\\bin\\ocamlopt.opt.EXE") == DriverPersona::OcamlOpt
            && DriverPersona::from_argv0("ocamlopt.byte.exe") == DriverPersona::OcamlOpt
            && DriverPersona::from_argv0("/bin/ocamlmklib") == DriverPersona::OcamlMklib
            && DriverPersona::from_argv0("olang-mklib") == DriverPersona::OcamlMklib
            && DriverPersona::from_argv0("olang") == DriverPersona::OlangNative,
        "DriverPersona::from_argv0 dispatches all personas",
    )?;
    check(
        DriverPersona::from_cli_value("olang")? == DriverPersona::OlangNative
            && DriverPersona::from_cli_value("ocamlopt")? == DriverPersona::OcamlOpt
            && DriverPersona::from_cli_value("ocamlmklib")? == DriverPersona::OcamlMklib
            && DriverPersona::from_cli_value("bad").is_err(),
        "DriverPersona::from_cli_value verified",
    )?;
    check(
        ArtifactExtensionStyle::OlangCleanRoom.cmi_ext() == "ocmi"
            && ArtifactExtensionStyle::OlangCleanRoom.cmx_ext() == "ocmx"
            && ArtifactExtensionStyle::OlangCleanRoom.cmt_intf_ext() == "ocmt"
            && ArtifactExtensionStyle::OlangCleanRoom.cmt_impl_ext() == "ocmt"
            && ArtifactExtensionStyle::OcamlStandard.cmi_ext() == "cmi"
            && ArtifactExtensionStyle::OcamlStandard.cmx_ext() == "cmx"
            && ArtifactExtensionStyle::OcamlStandard.cmt_intf_ext() == "cmti"
            && ArtifactExtensionStyle::OcamlStandard.cmt_impl_ext() == "cmt",
        "ArtifactExtensionStyle methods verified",
    )?;

    let opt_args = unwrap_compile(OlangDriverCommand::parse_with_argv0(
        "ocamlopt.opt",
        &cli_vec(&[
            "-strict-sequence",
            "-strict-formats",
            "-short-paths",
            "-keep-locs",
            "-keep-docs",
            "-alert",
            "++deprecated",
            "-alert",
            "-- experimental",
            "-alert",
            "+custom",
            "-color",
            "always",
            "-error-style",
            "short",
            "-absname",
            "-unboxed-types",
            "-rectypes",
            "-nolabels",
            "-principal",
            "-safe-string",
            "-thread",
            "-output-complete-exe",
            "-custom",
            "-dllib",
            "dllfoo -lbar",
            "-dllpath",
            "/usr/lib",
            "-annot",
            "-bin-annot-occurrences",
            "-stop-after",
            "parsing",
            "-dparsetree",
            "-dtypedtree",
            "-dsource",
            "-i",
            "-nopervasives",
            "-match-context-rows",
            "16",
            "-function-sections",
            "--cookie",
            "library-name=\"demo\"",
            "--cookie=inline_test=true",
            "-Oclassic",
            "app.ml",
        ]),
    )?)?;
    assert_positive_dune_cli_flags(&opt_args)?;
    exercise_negative_and_negated_dune_cli_flags()
}

/// Asserts every parsed field of `opt_args` produced by `ocamlopt.opt` positive flag parsing.
///
/// # Arguments
/// * `opt_args` - Parsed [`OlangDriverArgs`].
///
/// # Errors
/// Returns [`OlangError`] on field mismatch.
fn assert_positive_dune_cli_flags(opt_args: &OlangDriverArgs) -> OlangResult<()> {
    check(
        opt_args.persona == DriverPersona::OcamlOpt
            && opt_args.artifact_ext_style == ArtifactExtensionStyle::OcamlStandard
            && opt_args.strict_sequence == StrictSequenceMode::Strict
            && opt_args.strict_formats == StrictFormatsMode::Strict
            && opt_args.short_paths == ShortPathsMode::ShortPaths
            && opt_args.keep_locs == KeepLocsMode::KeepLocs
            && opt_args.keep_docs == KeepDocsMode::KeepDocs
            && opt_args.color_mode == DiagnosticColorMode::Always
            && opt_args.error_style == DiagnosticErrorStyle::Short
            && opt_args.absname_mode == AbsnameMode::CanonicalAbsolute
            && opt_args.unboxed_types_policy == UnboxedTypesPolicy::DefaultUnboxed
            && opt_args.rectypes_mode == RectypesMode::Equirecursive
            && opt_args.labels_mode == LabelsMode::IgnoreLabels
            && opt_args.principal_mode == PrincipalTypingMode::Principal
            && opt_args.thread_mode == ThreadFlagMode::SysthreadsEnabled
            && opt_args.link_artifact_mode == LinkArtifactMode::OutputCompleteExe
            && opt_args.custom_runtime == CustomRuntimeMode::CustomEmbedded
            && opt_args.dllibs.len() == 2
            && opt_args.dllpaths == vec![PathBuf::from("/usr/lib")]
            && opt_args.text_annot == TextAnnotMode::EmitTextAnnot
            && opt_args.bin_annot == BinAnnotMode::EmitOcmt
            && opt_args.stop_after == StopAfterStage::Parsing
            && opt_args.dump_flags.source == DumpIrFlag::Enabled
            && opt_args.dump_flags.parsetree == DumpIrFlag::Enabled
            && opt_args.dump_flags.typedtree == DumpIrFlag::Enabled
            && opt_args.print_inferred_intf == PrintInferredIntfMode::PrintMliToStdout
            && opt_args.pervasives_mode == PervasivesOpenMode::NoPervasives
            && opt_args.match_context_rows == 16
            && opt_args.function_sections == FunctionSectionsMode::Enabled
            && opt_args.ppx_cookies.len() == 2
            && opt_args.opt_level == OptimizationLevel::O1,
        "all positive dune/opam flags parsed accurately",
    )
}

/// Covers negated (`-no-*`) and malformed `dune`/`opam` CLI flag combinations.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn exercise_negative_and_negated_dune_cli_flags() -> OlangResult<()> {
    let neg_args = unwrap_compile(OlangDriverCommand::parse(&cli_vec(&[
        "--ocaml-persona=olang",
        "--ocaml-bridge",
        "-no-strict-sequence",
        "-no-strict-formats",
        "-no-keep-locs",
        "-no-keep-docs",
        "-no-absname",
        "-no-unboxed-types",
        "-no-principal",
        "-no-function-sections",
        "-color=never",
        "-color",
        "auto",
        "-error-style=contextual",
        "-stop-after",
        "typing",
        "-alert",
        "@all",
        "-alert",
        "-deprecated",
        "-vmthread",
        "-cookie",
        "k=1",
        "a.ml",
    ]))?)?;
    check(
        neg_args.config_magic_style == ConfigMagicStyle::Ocaml55Bridge
            && neg_args.artifact_ext_style == ArtifactExtensionStyle::OcamlStandard
            && neg_args.strict_sequence == StrictSequenceMode::Relaxed
            && neg_args.strict_formats == StrictFormatsMode::Legacy
            && neg_args.keep_locs == KeepLocsMode::StripLocs
            && neg_args.keep_docs == KeepDocsMode::DropDocs
            && neg_args.absname_mode == AbsnameMode::Relative
            && neg_args.unboxed_types_policy == UnboxedTypesPolicy::ExplicitAttrOnly
            && neg_args.principal_mode == PrincipalTypingMode::Standard
            && neg_args.function_sections == FunctionSectionsMode::Disabled
            && neg_args.color_mode == DiagnosticColorMode::Auto
            && neg_args.error_style == DiagnosticErrorStyle::Contextual
            && neg_args.stop_after == StopAfterStage::Typing,
        "all negated flags and --ocaml-bridge verified",
    )?;

    let inst1 = OlangDriverCommand::parse(&cli_vec(&["--install-opam-aliases", "/tmp/sw/bin"]))?;
    let inst2 = OlangDriverCommand::parse(&cli_vec(&["--install-opam-aliases=/tmp/sw/bin"]))?;
    check(
        inst1 == inst2 && matches!(inst1, OlangDriverCommand::InstallOpamAliases { .. }),
        "--install-opam-aliases parsed in both forms",
    )?;

    let mk_cmd = OlangDriverCommand::parse_with_argv0("ocamlmklib", &cli_vec(&["-version"]))?;
    check(
        matches!(mk_cmd, OlangDriverCommand::Mklib(_)),
        "ocamlmklib argv0 dispatches OlangDriverCommand::Mklib",
    )?;

    for bad in [
        &["-color", "rainbow", "a.ml"][..],
        &["-error-style", "verbose", "a.ml"],
        &["-stop-after", "codegen", "a.ml"],
        &["-match-context-rows", "0", "a.ml"],
        &["-match-context-rows", "nan", "a.ml"],
        &["--cookie", "no_equals", "a.ml"],
        &["--cookie", "=empty_key", "a.ml"],
        &["--install-opam-aliases="],
        &["--ocaml-persona=unknown", "a.ml"],
    ] {
        check(
            OlangDriverCommand::parse(&cli_vec(bad)).is_err(),
            "malformed CLI flag rejected",
        )?;
    }
    Ok(())
}

/// Covers remaining `mklib` (`Quiet`, `DynamicAndStatic` success, `.c`-only / `.ml`-only, `Wasm`, `CoffPe`,
/// `.exe` `install_opam_aliases`, `execute_driver` `InstallOpamAliases`) and `lib.rs` link/stage branches.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn remaining_mklib_and_driver_pipeline_branches_covered() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let mut tc = make_test_toolchain(&vfs)?;
    let runner = RecordedProcessRunner::new();
    let mut mlir = MeliorBackend::new();
    let session = PersistentMlirSession::new();
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let llvm = MockLlvmTarget::new(darwin);
    vfs.create_dir_all(Path::new("/rmk"))?;
    vfs.write_bytes(Path::new("/rmk/pre.o"), b"obj")?;
    vfs.write_bytes(Path::new("/rmk/only.ml"), b"let z = 9\n")?;

    // 1) Quiet C-only mklib succeeding on MachO, Elf, CoffPe (with `.a` rt), and Wasm, plus ML-only mklib (`target=None`, no `-g`):
    for (triple_s, has_dll_step) in [
        ("aarch64-apple-darwin", true),
        ("x86_64-unknown-linux-gnu", true),
        ("x86_64-pc-windows-msvc", true),
        ("wasm32-wasip1", false),
    ] {
        let mk_c = OlangMklibCommand::parse(&cli_vec(&[
            "-o",
            "/rmk/clib",
            "--target",
            triple_s,
            "/rmk/pre.o",
        ]))?;
        push_proc(&runner, 0, b"", b"");
        if has_dll_step {
            push_proc(&runner, 0, b"", b"");
        }
        let mut ports = DriverPorts {
            fs: &vfs,
            runner: &runner,
            mlir_backend: &mut mlir,
            mlir_session: &session,
            llvm_target: &llvm,
        };
        let _ = execute_mklib_with_ports(&mk_c, Some(&tc), &mut ports)?;
    }
    tc.libolang_rt_path = PathBuf::from("/p4a/lib/libolang_rt.a");
    let mk_ml_only = OlangMklibCommand::parse(&cli_vec(&["-o", "/rmk/mllib", "/rmk/only.ml"]))?;
    let _ = resolve_driver_toolchain(
        &OlangDriverCommand::Mklib(Box::new(mk_ml_only.clone())),
        None,
        &host_toolchain_env(),
        &vfs,
        &runner,
        &llvm,
    )?;
    push_proc(&runner, 0, b"", b"");
    push_proc(&runner, 0, b"", b"");
    {
        let mut ports = DriverPorts {
            fs: &vfs,
            runner: &runner,
            mlir_backend: &mut mlir,
            mlir_session: &session,
            llvm_target: &llvm,
        };
        let _ = execute_mklib_with_ports(&mk_ml_only, Some(&tc), &mut ports)?;

        // 2) `install_opam_aliases` with `.exe` hint + pre-existing cached stdlib archive + `None` toolchain with `stdlib/stdlib.mli`:
        for entry in vfs.list_files_recursive(&tc.cache_root_dir)? {
            if let Some(dir) = entry.parent().and_then(Path::parent) {
                vfs.write_bytes(&dir.join("libolang_stdlib.a"), b"!<arch>\n")?;
            }
        }
        let _ = install_opam_aliases(
            Path::new("/sw_exe/bin"),
            Some(Path::new("/cargo/bin/olang.exe")),
            Some(&tc),
            &mut ports,
        )?;
    }
    let mli_vfs = InMemoryFs::new();
    let fb_stdlib_dir = discover_stdlib_dir_fallback_with_env(None, None, &mli_vfs);
    mli_vfs.create_dir_all(&fb_stdlib_dir)?;
    mli_vfs.write_bytes(&fb_stdlib_dir.join("stdlib.mli"), b"val id : 'a -> 'a\n")?;
    {
        let mut mli_ports = DriverPorts {
            fs: &mli_vfs,
            runner: &runner,
            mlir_backend: &mut mlir,
            mlir_session: &session,
            llvm_target: &llvm,
        };
        let _ = install_opam_aliases(Path::new("/sw_mli/bin"), None, None, &mut mli_ports)?;
    }
    let _ = execute_driver(
        &OlangDriverCommand::InstallOpamAliases {
            bin_dir: PathBuf::from("/sw_exec_drv/bin"),
        },
        &mli_vfs,
    )?;
    exercise_remaining_driver_lib_branches(&vfs, &mut tc, &runner, &mut mlir, &session)
}

/// Covers remaining early-stage, `-c -S`, `-linkall`, parallel leaf-wave, COFF `-shared`, `-pack`, and Mach-O `ld` branches.
///
/// # Arguments
/// * `vfs` - Virtual [`InMemoryFs`].
/// * `tc` - Mutable [`DriverToolchainPaths`].
/// * `runner` - [`RecordedProcessRunner`].
/// * `mlir` - Mutable [`MeliorBackend`].
/// * `session` - [`PersistentMlirSession`].
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn exercise_remaining_driver_lib_branches(
    vfs: &InMemoryFs,
    tc: &mut DriverToolchainPaths,
    runner: &RecordedProcessRunner,
    mlir: &mut MeliorBackend,
    session: &PersistentMlirSession,
) -> OlangResult<()> {
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let llvm = MockLlvmTarget::new(darwin.clone());
    vfs.write_bytes(Path::new("/rmk/empty.ml"), b"")?;
    vfs.write_bytes(
        Path::new("/rmk/warn_abs.ml"),
        b"let f () = let u = 1 in 2\n",
    )?;
    vfs.write_bytes(Path::new("/rmk/iface.mli"), b"val k : int\n")?;
    vfs.write_bytes(Path::new("/rmk/p1.ml"), b"let a = 1\n")?;
    vfs.write_bytes(Path::new("/rmk/p2.ml"), b"let () = ()\n")?;
    vfs.write_bytes(
        Path::new("/rmk/p2_dom.ml"),
        b"type alias_d = Domain.t\nlet () = ()\n",
    )?;

    let mut ports = DriverPorts {
        fs: vfs,
        runner,
        mlir_backend: mlir,
        mlir_session: session,
        llvm_target: &llvm,
    };
    for flags in [
        &[
            "-stop-after",
            "parsing",
            "-dsource",
            "-dtypedtree",
            "/rmk/empty.ml",
        ][..],
        &["-i", "-nostdlib", "/rmk/empty.ml"],
        &[
            "-stop-after",
            "typing",
            "-bin-annot",
            "-nostdlib",
            "/rmk/iface.mli",
        ],
        &[
            "-stop-after",
            "typing",
            "-absname",
            "-w",
            "+26",
            "-nostdlib",
            "/rmk/warn_abs.ml",
        ],
        &[
            "-stop-after",
            "typing",
            "-no-alias-deps",
            "-nopervasives",
            "/rmk/p1.ml",
        ],
        &[
            "-stop-after",
            "typing",
            "-thread",
            "threads.cmxa",
            "/rmk/p1.ml",
        ],
        &[
            "-emit-cmi",
            "-bin-annot",
            "-nostdlib",
            "-o",
            "/rmk/iface.cmi",
            "/rmk/iface.mli",
        ],
        &[
            "-emit-llvm",
            "-annot",
            "-nostdlib",
            "-o",
            "/rmk/p1.ll",
            "/rmk/p1.ml",
        ],
        &["-c", "-S", "-nostdlib", "-o", "/rmk/p1.o", "/rmk/p1.ml"],
    ] {
        let cmd = OlangDriverCommand::parse(&cli_vec(flags))?;
        let _ = execute_driver_with_ports(&cmd, Some(tc), &mut ports)?;
    }
    exercise_parallel_exe_pack_and_coff_shared_links(&darwin, tc, runner, &mut ports)
}

/// Covers parallel 2-unit `Executable` wave, `-linkall`, `-pack`, COFF `-shared`, and Mach-O direct `ld`.
///
/// # Arguments
/// * `darwin` - `aarch64-apple-darwin` [`TargetTriple`].
/// * `tc` - Mutable [`DriverToolchainPaths`].
/// * `runner` - [`RecordedProcessRunner`].
/// * `ports` - Mutable [`DriverPorts`].
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn exercise_parallel_exe_pack_and_coff_shared_links(
    darwin: &TargetTriple,
    tc: &mut DriverToolchainPaths,
    runner: &RecordedProcessRunner,
    ports: &mut DriverPorts<'_>,
) -> OlangResult<()> {
    // Parallel 2-unit Executable wave (`p1.ml` + `p2.ml` independent -> `leaf_node_idx` hit in worker!) + `-linkall`:
    for link_flags in [
        &[
            "-nostdlib",
            "/rmk/p1.ml",
            "/rmk/p2.ml",
            "-o",
            "/rmk/par_exe",
        ][..],
        &["-linkall", "unix.cmxa", "/rmk/p2.ml", "-o", "/rmk/all_exe"],
        &[
            "-nostdlib",
            "unix.cmxa",
            "/rmk/p2.ml",
            "-o",
            "/rmk/subsys_exe",
        ],
        &["/rmk/p2.ml", "-o", "/rmk/std_exe"],
        &["/rmk/p2_dom.ml", "-o", "/rmk/std_open_exe"],
    ] {
        push_proc(runner, 0, b"", b"");
        push_proc(runner, 0, b"", b"");
        let cmd = OlangDriverCommand::parse(&cli_vec(link_flags))?;
        let _ = execute_driver_with_ports(&cmd, Some(tc), ports)?;
    }
    ports
        .fs
        .write_bytes(Path::new("/rmk/p_bad.ml"), b"let x : int = true\n")?;
    let par_fail = OlangDriverCommand::parse(&cli_vec(&[
        "-nostdlib",
        "/rmk/p1.ml",
        "/rmk/p_bad.ml",
        "-o",
        "/rmk/par_fail",
    ]))?;
    check(
        execute_driver_with_ports(&par_fail, Some(tc), ports).is_err(),
        "parallel 2-unit wave propagates worker type error cleanly",
    )?;

    // `-pack` with CompanionArchive + bare relative filename, COFF `-shared` with existing stdlib.a & missing rt:
    ports.fs.write_bytes(Path::new("bare.ml"), b"let b = 1\n")?;
    let pack_cmd = OlangDriverCommand::parse(&cli_vec(&[
        "-pack",
        "-nostdlib",
        "unix.cmxa",
        "bare.ml",
        "-o",
        "/rmk/pk.cmx",
    ]))?;
    push_proc(runner, 0, b"", b"");
    let _ = execute_driver_with_ports(&pack_cmd, Some(tc), ports)?;

    tc.libolang_rt_path = PathBuf::from("/nonexistent/olang_rt.lib");
    tc.linker = (NativeLinkerFlavor::LldLinkCoff, PathBuf::from("lld-link"));
    push_proc(runner, 0, b"", b"");
    push_proc(runner, 0, b"", b"");
    let coff_sh = OlangDriverCommand::parse(&cli_vec(&[
        "--target=x86_64-pc-windows-msvc",
        "-shared",
        "/rmk/p1.ml",
        "-o",
        "/rmk/plug.cmxs",
    ]))?;
    let _ = execute_driver_with_ports(&coff_sh, Some(tc), ports)?;
    for entry in ports.fs.list_files_recursive(&tc.cache_root_dir)? {
        if let Some(dir) = entry.parent().and_then(Path::parent) {
            ports
                .fs
                .write_bytes(&dir.join("olang_stdlib.lib"), b"!<arch>\n")?;
            ports
                .fs
                .write_bytes(&dir.join("libolang_stdlib.a"), b"!<arch>\n")?;
        }
    }
    push_proc(runner, 0, b"", b"");
    push_proc(runner, 0, b"", b"");
    push_proc(runner, 0, b"", b"");
    let _ = execute_driver_with_ports(&coff_sh, Some(tc), ports)?;
    let vfs_tmp = InMemoryFs::new();
    verify_direct_macho_ld_dllpath_and_strip(darwin, tc, &vfs_tmp)
}

/// Verifies `-dllpath` opt-out and `-s` (`-x -S`) flags on [`try_build_direct_macho_ld_spec`].
///
/// # Arguments
/// * `darwin` - `aarch64-apple-darwin` [`TargetTriple`].
/// * `tc` - Mutable [`DriverToolchainPaths`].
/// * `vfs` - Virtual [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn verify_direct_macho_ld_dllpath_and_strip(
    darwin: &TargetTriple,
    tc: &mut DriverToolchainPaths,
    vfs: &InMemoryFs,
) -> OlangResult<()> {
    vfs.create_dir_all(Path::new("/Library/Developer/CommandLineTools/usr/bin"))?;
    vfs.write_bytes(
        Path::new("/Library/Developer/CommandLineTools/usr/bin/ld"),
        b"",
    )?;
    vfs.create_dir_all(Path::new(
        "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk",
    ))?;
    vfs.write_bytes(
        Path::new("/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"),
        b"",
    )?;
    tc.cc_bin = PathBuf::from("cc");
    let dllpath_args = unwrap_compile(OlangDriverCommand::parse(&cli_vec(&[
        "-dllpath", "/d", "a.ml",
    ]))?)?;
    check(
        try_build_direct_macho_ld_spec(tc, &[], None, Path::new("out"), &dllpath_args, darwin, vfs)
            .is_none(),
        "-dllpath disables direct Mach-O ld fast path",
    )?;
    let strip_ld_args = unwrap_compile(OlangDriverCommand::parse(&cli_vec(&["-s", "a.ml"]))?)?;
    let ld_spec = try_build_direct_macho_ld_spec(
        tc,
        &[],
        None,
        Path::new("out"),
        &strip_ld_args,
        darwin,
        vfs,
    );
    check(
        ld_spec
            .is_some_and(|s| s.args.iter().any(|a| a == "-x") && s.args.iter().any(|a| a == "-S")),
        "-s appends -x -S to direct Mach-O ld spec",
    )
}

/// Covers mixed `.ml`-without-`.mli` (`monad_intf.ml`) + `.mli` topological interface staging,
/// transitive `MlWithoutMli` discovery, `.mli` cycle/syntax rejections, and `MlWithoutMli` fault propagation.
///
/// # Errors
/// Returns [`OlangError`] if valid mixed interface staging fails or malformed inputs unexpectedly pass.
#[test]
fn mixed_ml_without_mli_and_mli_interface_staging_plan_covers_all_branches() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let tc = make_test_toolchain(&vfs)?;
    vfs.create_dir_all(Path::new("/intf"))?;
    vfs.write_bytes(
        Path::new("/intf/base_intf.ml"),
        b"module type BASE = sig type t end\n",
    )?;
    vfs.write_bytes(
        Path::new("/intf/monad_intf.ml"),
        b"module type S = sig include Base_intf.BASE val id : t -> t end\n",
    )?;
    vfs.write_bytes(
        Path::new("/intf/helper.mli"),
        b"val k : int\nval dom_k : Domain.t\n",
    )?;
    vfs.write_bytes(
        Path::new("/intf/helper.ml"),
        b"let k = 7\nlet dom_k : Domain.t = 7\n",
    )?;
    vfs.write_bytes(
        Path::new("/intf/monad.mli"),
        b"module Make (M : Monad_intf.S) : sig val run : M.t -> int end\n",
    )?;
    vfs.write_bytes(
        Path::new("/intf/monad.ml"),
        b"module Make (M : Monad_intf.S) = struct let run x = let _ = M.id x in Helper.k end\n",
    )?;
    vfs.write_bytes(
        Path::new("/intf/monad2.mli"),
        b"module type S2 = Monad_intf.S\nval h : int\n",
    )?;
    vfs.write_bytes(
        Path::new("/intf/monad2.ml"),
        b"module type S2 = Monad_intf.S\nmodule Inst = Monad.Make(struct type t = int let id x = x end)\nlet h = Inst.run 1\n",
    )?;

    let runner = RecordedProcessRunner::new();
    let mut mlir = MeliorBackend::new();
    let session = PersistentMlirSession::new();
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let llvm = MockLlvmTarget::new(darwin);
    push_proc(&runner, 0, b"", b"");
    push_proc(&runner, 0, b"", b"");
    let ok_cmd = OlangDriverCommand::parse(&cli_vec(&[
        "-a",
        "-bin-annot",
        "/intf/monad2.mli",
        "/intf/monad2.ml",
        "/intf/monad.mli",
        "/intf/monad.ml",
        "/intf/helper.mli",
        "/intf/helper.ml",
        "/intf/monad_intf.ml",
        "/intf/base_intf.ml",
        "-o",
        "/intf/lib.cmxa",
    ]))?;
    let mut ports = DriverPorts {
        fs: &vfs,
        runner: &runner,
        mlir_backend: &mut mlir,
        mlir_session: &session,
        llvm_target: &llvm,
    };
    let _ = execute_driver_with_ports(&ok_cmd, Some(&tc), &mut ports)?;
    check(
        vfs.exists(Path::new("/intf/lib.cmxa")),
        "mixed monad_intf.ml + monad.mli + monad.ml archive build succeeded regardless of CLI input order",
    )?;

    exercise_interface_staging_error_paths(&vfs, &tc, &mut ports)
}

/// Verifies `.mli` syntax error, `.mli` cycle error, and `MlWithoutMli` semantic/I/O error propagation.
///
/// # Arguments
/// * `vfs` - [`InMemoryFs`] containing `/intf` test sources.
/// * `tc` - Resolved [`DriverToolchainPaths`].
/// * `ports` - Mutable [`DriverPorts`].
///
/// # Errors
/// Returns [`OlangError`] if any expected error case succeeds.
fn exercise_interface_staging_error_paths(
    vfs: &InMemoryFs,
    tc: &DriverToolchainPaths,
    ports: &mut DriverPorts<'_>,
) -> OlangResult<()> {
    vfs.write_bytes(Path::new("/intf/bad_syn.mli"), b"val :\n")?;
    vfs.write_bytes(Path::new("/intf/bad_syn.ml"), b"let x = 1\n")?;
    vfs.write_bytes(Path::new("/intf/cyc_a.mli"), b"type a = Cyc_b.b\n")?;
    vfs.write_bytes(Path::new("/intf/cyc_b.mli"), b"type b = Cyc_a.a\n")?;
    vfs.write_bytes(
        Path::new("/intf/bad_intf.ml"),
        b"let bad : int = \"nope\"\n",
    )?;
    vfs.write_bytes(
        Path::new("/intf/use_bad.mli"),
        b"val f : int -> int\nmodule type U = sig val v : int end\nlet_dummy : unit [@@ocaml.doc \"\"]\n",
    )?;
    vfs.write_bytes(
        Path::new("/intf/use_bad2.mli"),
        b"val v : int\nopen Bad_intf\n",
    )?;
    vfs.write_bytes(Path::new("/intf/use_bad2.ml"), b"let v = 0\n")?;

    vfs.inject_io_failure("/intf/.olang_build_fault.cmxa/base_intf.ocmi");
    for raw_args in [
        &[
            "-a",
            "/intf/bad_syn.mli",
            "/intf/bad_syn.ml",
            "-o",
            "/intf/e1.cmxa",
        ][..],
        &[
            "-a",
            "/intf/cyc_a.mli",
            "/intf/cyc_b.mli",
            "-o",
            "/intf/e2.cmxa",
        ][..],
        &[
            "-a",
            "/intf/use_bad2.mli",
            "/intf/use_bad2.ml",
            "/intf/bad_intf.ml",
            "-o",
            "/intf/e3.cmxa",
        ][..],
        &[
            "-a",
            "/intf/monad.mli",
            "/intf/monad.ml",
            "/intf/helper.mli",
            "/intf/helper.ml",
            "/intf/monad_intf.ml",
            "/intf/base_intf.ml",
            "-o",
            "/intf/fault.cmxa",
        ][..],
    ] {
        let cmd = OlangDriverCommand::parse(&cli_vec(raw_args))?;
        check(
            execute_driver_with_ports(&cmd, Some(tc), ports).is_err(),
            "interface staging error case propagated cleanly",
        )?;
    }
    Ok(())
}

/// Covers Mach-O `-g` DWARF path anchoring (`anchor_macho_debug_path` relative-existing,
/// relative-missing, and absolute paths), `/usr/bin/dsymutil` absent vs present invocation,
/// quoted WAT `$"-ident"` parsing (`\"`, `\\`, closing `"`, unterminated `$"...`), and
/// consecutive wildcard collapsing in [`format_binaryen_asyncify_onlylist_arg`].
///
/// # Errors
/// Returns [`OlangError`] on simulated Mach-O DWARF link or WAT Asyncify assertion failure.
#[test]
fn macho_dwarf_dsymutil_and_wat_quoted_asyncify_onlylist_covered() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let tc = make_test_toolchain(&vfs)?;
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/p4a"));
    vfs.create_dir_all(&cwd)?;
    vfs.create_dir_all(Path::new("/macho_dbg"))?;
    vfs.write_bytes(Path::new("/macho_dbg/app.ml"), b"let x = 1 + 2\n")?;
    vfs.write_bytes(&cwd.join("rel_existing_dbg.o"), b"\xcf\xfa\xed\xfe")?;
    vfs.write_bytes(Path::new("rel_unanchored_dbg.o"), b"\xcf\xfa\xed\xfe")?;

    let runner = RecordedProcessRunner::new();
    let mut mlir = MeliorBackend::new();
    let session = PersistentMlirSession::new();
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let llvm = MockLlvmTarget::new(darwin);
    let mut ports = DriverPorts {
        fs: &vfs,
        runner: &runner,
        mlir_backend: &mut mlir,
        mlir_session: &session,
        llvm_target: &llvm,
    };

    // 1. Mach-O `-g` without `/usr/bin/dsymutil` in `vfs`:
    push_proc(&runner, 0, b"", b"");
    push_proc(&runner, 0, b"", b"");
    let cmd_no_dsym = OlangDriverCommand::parse(&cli_vec(&[
        "-g",
        "--target",
        "aarch64-apple-darwin",
        "/macho_dbg/app.ml",
        "rel_existing_dbg.o",
        "rel_unanchored_dbg.o",
        "-o",
        "rel_macho_dbg_exe",
    ]))?;
    let _ = execute_driver_with_ports(&cmd_no_dsym, Some(&tc), &mut ports)?;

    // 2. Mach-O `-g` WITH `/usr/bin/dsymutil` present in `vfs`:
    vfs.create_dir_all(Path::new("/usr/bin"))?;
    vfs.write_bytes(Path::new("/usr/bin/dsymutil"), b"")?;
    push_proc(&runner, 0, b"", b"");
    push_proc(&runner, 0, b"", b"");
    let cmd_with_dsym = OlangDriverCommand::parse(&cli_vec(&[
        "-g",
        "--target",
        "aarch64-apple-darwin",
        "/macho_dbg/app.ml",
        "rel_existing_dbg.o",
        "-o",
        "/macho_dbg/abs_macho_dbg_exe2",
    ]))?;
    let _ = execute_driver_with_ports(&cmd_with_dsym, Some(&tc), &mut ports)?;
    let ran_dsymutil = runner
        .calls()
        .iter()
        .any(|spec| spec.binary == Path::new("/usr/bin/dsymutil"));
    check(ran_dsymutil, "Mach-O -g invoked /usr/bin/dsymutil")?;

    // 3. Quoted WAT `$"-ident"` escaping, unterminated `$"...`, and consecutive wildcards:
    let wat = concat!(
        "(module\n",
        "  (func $\"esc\\\"\\\\a,,b\" (param i32) (result i32)\n",
        "    (call $olang_rt_perform)\n",
        "    (call $\"unterminated\n",
        "  )\n",
        ")\n",
    );
    let onlylist = compute_wat_asyncify_onlylist(wat);
    let flag =
        format_binaryen_asyncify_onlylist_arg(&onlylist).ok_or_else(|| OlangError::CliUsage {
            tool: "phase4a_test",
            message: String::from("expected non-empty asyncify onlylist"),
        })?;
    let flag_s = flag.to_string_lossy();
    check(
        flag_s.contains("esc*a*b"),
        &format!("consecutive wildcards collapsed to single *: {flag_s}"),
    )
}
