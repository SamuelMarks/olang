// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Coverage tests for 80-unit `STDLIB_BUILD_ORDER`, Dune CLI flags/probes, ELF PIE, `.cmxa`/`.cmxs`, `-pack`, `-output-obj`, `-ppx`, and scoped deps.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use olang_codegen::{DebugInfoMode, LtoMode, MockLlvmTarget, OcmxSummary, sha256_payload};
use olang_driver::{
    AliasDepsMode, BinAnnotMode, CMXA_MAGIC, CmxaArchiveManifest, CmxaUnitEntry, CompanionLibrary,
    DriverInput, DriverPorts, DriverToolchainPaths, ExplicitSourceOverride, KeepAsmMode,
    LinkAllMode, LinkArtifactMode, LinkedUnitSpec, OCMT_MAGIC, OcmtSummary, OlangDriverArgs,
    OlangDriverCommand, OpaqueMode, PieLinkMode, StdlibLinkMode, VirtualMliOverlayFs,
    build_c_stub_compile_spec, build_coff_msvc_link_spec,
    dep_graph::{
        STDLIB_BUILD_ORDER, extract_free_module_refs_ml, extract_free_module_refs_ml_with_mode,
        extract_free_module_refs_mli_with_mode,
    },
    discover_stdlib_dir_fallback, execute_driver_with_ports, find_companion_ocaml_metadata,
    format_ocaml_config_table, host_toolchain_env, inject_packed_child_inits_into_mlir,
    lookup_ocaml_config_var, native_linker_platform_flags_with_options, process_unit_warnings,
    resolve_compiled_unit_object, resolve_driver_toolchain, resolve_plus_include_dir,
    resolve_user_cmxa_path, resolve_virtual_mli_overlay,
    stdlib_cache::{
        STDLIB_READY_STAMP_FILENAME, ensure_stdlib_artifacts, extract_unit_stdlib_refs_ml_with_mode,
    },
    synthesize_embedded_obj_startup_llvm_mlir, synthesize_packed_module_ml_source,
    synthesize_shared_plugin_entry_llvm_mlir, try_build_direct_macho_ld_spec, unit_name_from_path,
};
use olang_error::{OlangError, OlangResult};
use olang_mlir::{MeliorBackend, PersistentMlirSession};
use olang_ports::{
    fs::{FsPort, InMemoryFs},
    process::{CommandOutput, RecordedProcessRunner},
};
use olang_sema::{
    SemaConfig, check_implementation, checker::SemaDiagnostic, cmi::CompiledInterface,
};
use olang_types::{
    compiler::{
        ArtifactNamingConvention, CCompilerFlavor, NativeLinkerFlavor, OptimizationLevel,
        StaticArchiverFlavor, TargetTriple, UpperIdent,
    },
    modes::{DiagnosticKind, ProcessExitCode},
};

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Diagnostic message returned when `cond` is `false`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "dune_archives_pie_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Converts a slice of string literals into an owned `Vec<String>`.
///
/// # Arguments
/// * `raw` - Borrowed CLI argument tokens.
///
/// # Returns
/// Owned CLI argument vector.
fn cli_vec(raw: &[&str]) -> Vec<String> {
    raw.iter().map(|s| (*s).to_owned()).collect()
}

/// Enqueues a synthetic [`CommandOutput`] response onto `runner`.
///
/// # Arguments
/// * `runner` - [`RecordedProcessRunner`] queue.
/// * `code` - Process exit status code.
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

/// Creates a synthetic [`DriverToolchainPaths`] backed by `vfs` for `triple`.
///
/// # Arguments
/// * `vfs` - [`InMemoryFs`] populated with fake runtime and `stdlib` files.
///
/// # Returns
/// Configured [`DriverToolchainPaths`].
///
/// # Errors
/// Returns [`OlangError`] on filesystem setup or discovery failure.
fn make_synthetic_toolchain(vfs: &InMemoryFs) -> OlangResult<DriverToolchainPaths> {
    vfs.write_bytes(
        Path::new("/sdk/share/olang/stdlib/stdlib.mli"),
        b"val do_at_exit : unit -> unit\nval base_v : int\n",
    )?;
    vfs.write_bytes(
        Path::new("/sdk/share/olang/stdlib/stdlib.ml"),
        b"let do_at_exit () = ()\nlet base_v = 7\n",
    )?;
    vfs.write_bytes(Path::new("/sdk/lib/libolang_rt.a"), b"!<arch>\n")?;
    vfs.write_bytes(Path::new("/sdk/include/caml/mlvalues.h"), b"/* caml */\n")?;
    DriverToolchainPaths::discover(Some(Path::new("/sdk/bin/olang")), vfs)
}

/// Extracts [`OlangDriverArgs`] from a parsed [`OlangDriverCommand::Compile`].
///
/// # Arguments
/// * `raw` - CLI tokens passed to [`OlangDriverCommand::parse`].
///
/// # Returns
/// Unboxed [`OlangDriverArgs`].
///
/// # Errors
/// Returns [`OlangError`] if parsing fails or does not yield `Compile`.
fn parse_compile_args(raw: &[&str]) -> OlangResult<OlangDriverArgs> {
    match OlangDriverCommand::parse(&cli_vec(raw))? {
        OlangDriverCommand::Compile(boxed) => Ok(*boxed),
        OlangDriverCommand::ShowVersion
        | OlangDriverCommand::Probe(_)
        | OlangDriverCommand::Mklib(_)
        | OlangDriverCommand::InstallOpamAliases { .. } => Err(OlangError::CliUsage {
            tool: "test",
            message: String::from("expected OlangDriverCommand::Compile"),
        }),
    }
}

/// Verifies the 80-unit [`STDLIB_BUILD_ORDER`], companion stems, and `{stem_mask:020x}` cache directories.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn stdlib_80_unit_order_companions_and_20hex_mask_covered() -> OlangResult<()> {
    check(
        STDLIB_BUILD_ORDER.len() == 80,
        "STDLIB_BUILD_ORDER must have 80 units",
    )?;
    let pos_of = |name: &str| -> OlangResult<usize> {
        STDLIB_BUILD_ORDER
            .iter()
            .position(|&s| s == name)
            .ok_or_else(|| OlangError::CliUsage {
                tool: "test",
                message: format!("missing stdlib unit {name}"),
            })
    };
    check(
        pos_of("oo")? == pos_of("camlinternalOO")?.saturating_add(1)
            && pos_of("complex")? == pos_of("float")?.saturating_add(1)
            && pos_of("moreLabels")? == pos_of("set")?.saturating_add(1)
            && pos_of("stdLabels")? == pos_of("moreLabels")?.saturating_add(1)
            && pos_of("type")? == pos_of("atomic")?.saturating_add(1)
            && pos_of("thread")? == pos_of("runtime_events")?.saturating_add(1)
            && pos_of("event")? == pos_of("thread")?.saturating_add(1)
            && pos_of("dynlink")? == pos_of("event")?.saturating_add(1)
            && pos_of("std_exit")? == 79,
        "all 9 new stdlib units sit at their exact topological indices",
    )?;
    check(
        CompanionLibrary::Threads.unit_stems()
            == [
                "domain",
                "mutex",
                "condition",
                "semaphore",
                "thread",
                "event",
            ]
            && CompanionLibrary::Dynlink.unit_stems() == ["dynlink"],
        "threads.cmxa and dynlink.cmxa stems updated",
    )?;

    let vfs = InMemoryFs::new();
    let tc = make_synthetic_toolchain(&vfs)?;
    let runner = RecordedProcessRunner::new();
    let session = PersistentMlirSession::new();
    let triple = TargetTriple::new("aarch64-apple-darwin")?;
    let llvm = MockLlvmTarget::new(triple.clone());
    push_proc(&runner, 0, b"", b"");
    let prep = ensure_stdlib_artifacts(
        &tc,
        &BTreeSet::new(),
        &[CompanionLibrary::Threads, CompanionLibrary::Dynlink],
        OptimizationLevel::O2,
        &triple,
        (&vfs, &runner, &session, &llvm),
    )?;
    let cmi_dir_name = prep
        .cmi_dir
        .file_name()
        .map_or_default(|s| s.to_string_lossy().into_owned());
    let ar_file_name = prep
        .archive_path
        .file_name()
        .map_or_default(|s| s.to_string_lossy().into_owned());
    check(
        cmi_dir_name == "cmi" && ar_file_name == "libolang_stdlib.a",
        "shared cmi/ directory and single libolang_stdlib.a archive prepared per profile",
    )
}

/// Covers `-vnum`, `-where`, `-config`, `-config-var`, and [`build_ocaml_config_entries`] across all architectures/OSes.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn dune_probes_and_config_tables_cover_all_targets() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let tc = make_synthetic_toolchain(&vfs)?;
    let runner = RecordedProcessRunner::new();
    let mut mlir = MeliorBackend::new();
    let session = PersistentMlirSession::new();
    let host_t = TargetTriple::new("aarch64-apple-darwin")?;
    let llvm = MockLlvmTarget::new(host_t);
    let env = host_toolchain_env();

    for raw_probe in [
        &["-vnum"][..],
        &["-where"],
        &["-config"],
        &["-config", "--target", "x86_64-unknown-linux-gnu"],
        &["-config-var", "version"],
        &["-config-var", "ext_dll", "--target=x86_64-pc-windows-msvc"],
    ] {
        let cmd = OlangDriverCommand::parse(&cli_vec(raw_probe))?;
        let disc = resolve_driver_toolchain(
            &cmd,
            Some(Path::new("/sdk/bin/olang")),
            &env,
            &vfs,
            &runner,
            &llvm,
        )?;
        let mut ports = DriverPorts {
            fs: &vfs,
            runner: &runner,
            mlir_backend: &mut mlir,
            mlir_session: &session,
            llvm_target: &llvm,
        };
        let out_with_tc = execute_driver_with_ports(&cmd, disc.as_ref(), &mut ports)?;
        let out_no_tc = execute_driver_with_ports(&cmd, None, &mut ports)?;
        check(
            !out_with_tc.stdout.is_empty() && !out_no_tc.stdout.is_empty(),
            "probe output",
        )?;
    }

    let vnum_cmd = OlangDriverCommand::parse(&cli_vec(&["-vnum"]))?;
    let mut ports = DriverPorts {
        fs: &vfs,
        runner: &runner,
        mlir_backend: &mut mlir,
        mlir_session: &session,
        llvm_target: &llvm,
    };
    check(
        execute_driver_with_ports(&vnum_cmd, Some(&tc), &mut ports)?.stdout == "5.5.2\n",
        "-vnum prints exact 5.5.2\\n",
    )?;
    let bad_var = OlangDriverCommand::parse(&cli_vec(&["-config-var", "nonexistent_key"]))?;
    check(
        execute_driver_with_ports(&bad_var, Some(&tc), &mut ports).is_err(),
        "unknown -config-var fails",
    )?;

    for (triple_s, exp_arch, exp_sys) in [
        ("aarch64-apple-darwin", "arm64", "macosx"),
        ("x86_64-unknown-linux-gnu", "amd64", "linux"),
        ("riscv64gc-unknown-freebsd", "riscv", "freebsd"),
        ("x86_64-unknown-openbsd", "amd64", "openbsd"),
        ("x86_64-unknown-netbsd", "amd64", "netbsd"),
        ("x86_64-unknown-dragonfly", "amd64", "dragonfly"),
        ("x86_64-pc-solaris", "amd64", "solaris"),
        ("x86_64-unknown-illumos", "amd64", "solaris"),
        ("x86_64-pc-windows-msvc", "amd64", "msvc64"),
        ("x86_64-pc-windows-gnu", "amd64", "mingw64"),
        ("wasm32-wasip1", "wasm32", "wasi"),
        ("wasm32-wasip1-threads", "wasm32", "wasi"),
        ("wasm32-wasip2", "wasm32", "wasi"),
        ("wasm32-unknown-unknown", "wasm32", "wasi"),
        ("wasm64-unknown-unknown", "wasm64", "wasi"),
        ("s390x-unknown-linux-gnu", "generic", "linux"),
    ] {
        let t = TargetTriple::new(triple_s)?;
        let tbl = format_ocaml_config_table(Path::new("/std"), &t);
        let exp_dynlink = if t.is_wasm() { "false\n" } else { "true\n" };
        check(
            tbl.contains(&format!("architecture: {exp_arch}\n"))
                && tbl.contains(&format!("system: {exp_sys}\n"))
                && lookup_ocaml_config_var("natdynlink", Path::new("/std"), &t)? == exp_dynlink,
            triple_s,
        )?;
    }
    Ok(())
}

/// Covers Dune build-system CLI parsing, warning dispositions, `resolve_plus_include_dir`, and `VirtualMliOverlayFs`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn dune_cli_flags_warnings_and_virtual_mli_overlay_covered() -> OlangResult<()> {
    let c_then_s = parse_compile_args(&[
        "-c",
        "-S",
        "-open",
        "Foo.Bar",
        "-no-alias-deps",
        "-opaque",
        "-H",
        "+threads",
        "-I",
        "+",
        "-intf-suffix",
        ".eliomi",
        "-cmi-file",
        "pre.ocmi",
        "-bin-annot",
        "-linkall",
        "-no-pie",
        "-pie",
        "-no-pie",
        "-for-pack",
        "Pkg.Sub",
        "-ccopt",
        "-DFOO=1 -O2",
        "-cclib",
        "-lz -lm",
        "-ppx",
        "my_ppx --as-ppx",
        "-w",
        "+8-26",
        "-warn-error",
        "+8",
        "mod_custom.eliomi",
        "-impl",
        "body.src",
        "-intf",
        "sig.src",
        "dynlink.cmxa",
        "dynlink.cma",
        "threads.cma",
        "user.cmxa",
        "unit_a.cmx",
        "unit_b.ocmx",
    ])?;
    let s_then_c = parse_compile_args(&["-S", "-c", "a.ml"])?;
    let pie_reset = parse_compile_args(&["-no-pie", "-pie", "a.ml"])?;
    check(
        c_then_s.keep_asm == KeepAsmMode::EmitAssemblyAlongsideObject
            && s_then_c.keep_asm == KeepAsmMode::EmitAssemblyAlongsideObject
            && c_then_s.opened_modules == vec![String::from("Foo.Bar")]
            && c_then_s.alias_deps == AliasDepsMode::NoAliasDeps
            && c_then_s.opaque_mode == OpaqueMode::Opaque
            && c_then_s.bin_annot == BinAnnotMode::EmitOcmt
            && c_then_s.link_all == LinkAllMode::LinkAll
            && c_then_s.pie_mode == PieLinkMode::ExplicitNoPie
            && pie_reset.pie_mode == PieLinkMode::DefaultPie
            && c_then_s.explicit_source_override == ExplicitSourceOverride::ExplicitImplOrIntf
            && c_then_s.for_pack_prefix.as_deref() == Some("Pkg.Sub")
            && c_then_s.ccopts == vec![String::from("-DFOO=1"), String::from("-O2")]
            && c_then_s.cclibs == vec![String::from("-lz"), String::from("-lm")],
        "all Dune CLI flags parsed accurately",
    )?;
    for mode_pair in [
        ("-a", LinkArtifactMode::LibraryArchive),
        ("-shared", LinkArtifactMode::SharedPlugin),
        ("-pack", LinkArtifactMode::PackedModule),
        ("-output-obj", LinkArtifactMode::OutputObj),
        ("-output-complete-obj", LinkArtifactMode::OutputCompleteObj),
    ] {
        let parsed = parse_compile_args(&[mode_pair.0, "a.ml"])?;
        check(parsed.link_artifact_mode == mode_pair.1, mode_pair.0)?;
    }

    exercise_bad_cli_and_warning_filters(&c_then_s)?;
    exercise_virtual_mli_overlay_and_plus_dirs()
}

/// Exercises negative CLI flag errors, [`DriverInput::parse_with_intf_suffix`] edges, and [`process_unit_warnings`].
///
/// # Arguments
/// * `fatal_args` - [`OlangDriverArgs`] configured with `-warn-error +8`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn exercise_bad_cli_and_warning_filters(fatal_args: &OlangDriverArgs) -> OlangResult<()> {
    check(
        DriverInput::parse_with_intf_suffix("x.bad", Some(".")).is_err()
            && DriverInput::parse_with_intf_suffix(".eliomi", Some(".eliomi")).is_err()
            && DriverInput::parse("a.cmxa")?
                == DriverInput::LibraryArchive(PathBuf::from("a.cmxa")),
        "DriverInput suffix edge cases",
    )?;
    for bad in [
        &["-config-var"][..],
        &["-open"],
        &["-open", "   ", "a.ml"],
        &["-open", "lower", "a.ml"],
        &["-H"],
        &["-impl"],
        &["-impl", "  "],
        &["-intf"],
        &["-intf", ""],
        &["-intf-suffix"],
        &["-intf-suffix", " "],
        &["-cmi-file"],
        &["-cmi-file", ""],
        &["-for-pack"],
        &["-for-pack", "bad_lower", "a.ml"],
        &["-ccopt"],
        &["-ccopt", "'unclosed", "a.ml"],
        &["-cclib"],
        &["-cclib", "'unclosed", "a.ml"],
        &["-ppx"],
        &["-ppx", "'unclosed", "a.ml"],
        &["-pp", "'unclosed", "a.ml"],
        &["-w", "+999", "a.ml"],
        &["-warn-error", "+999", "a.ml"],
    ] {
        check(
            OlangDriverCommand::parse(&cli_vec(bad)).is_err(),
            "bad CLI flag rejected",
        )?;
    }

    let diag_w8 = SemaDiagnostic {
        file: PathBuf::from("m.ml"),
        line: 3,
        column: 5,
        kind: DiagnosticKind::Warning,
        message: String::from("[W8] this pattern-matching is not exhaustive"),
    };
    let diag_plain = SemaDiagnostic {
        file: PathBuf::from("m.ml"),
        line: 4,
        column: 1,
        kind: DiagnosticKind::Warning,
        message: String::from("unnumbered fallback warning"),
    };
    let suppressed_args = parse_compile_args(&["-w", "-a", "m.ml"])?;
    let default_args = parse_compile_args(&["m.ml"])?;
    check(
        process_unit_warnings(
            std::slice::from_ref(&diag_w8),
            &suppressed_args,
            Path::new("m.ml"),
        )?
        .is_empty(),
        "suppressed warning yields empty stderr",
    )?;
    let emitted = process_unit_warnings(
        &[diag_w8.clone(), diag_plain],
        &default_args,
        Path::new("m.ml"),
    )?;
    check(
        emitted.contains("m.ml:3:5: Warning 8: this pattern-matching is not exhaustive")
            && emitted.contains("m.ml:4:1: Warning 8: unnumbered fallback warning"),
        "OCaml Warning <code>: format",
    )?;
    check(
        process_unit_warnings(&[diag_w8], fatal_args, Path::new("m.ml")).is_err(),
        "FatalError warning disposition returns Err",
    )
}

/// Exercises [`resolve_plus_include_dir`], [`VirtualMliOverlayFs`], and [`resolve_virtual_mli_overlay`].
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn exercise_virtual_mli_overlay_and_plus_dirs() -> OlangResult<()> {
    check(
        resolve_plus_include_dir(Path::new("+threads"), Some(Path::new("/std")))
            == Path::new("/std/threads")
            && resolve_plus_include_dir(Path::new("+"), Some(Path::new("/std")))
                == Path::new("/std")
            && resolve_plus_include_dir(Path::new("+threads"), None) == Path::new("+threads")
            && resolve_plus_include_dir(Path::new("/abs"), Some(Path::new("/std")))
                == Path::new("/abs"),
        "resolve_plus_include_dir all branches",
    )?;

    let vfs = InMemoryFs::new();
    vfs.create_dir_all(Path::new("/ov"))?;
    vfs.write_bytes(Path::new("/ov/real.txt"), b"hello")?;
    let overlay = VirtualMliOverlayFs::new(
        &vfs,
        PathBuf::from("/ov/virt.mli"),
        String::from("val x : int\n"),
    );
    overlay.create_dir_all(Path::new("/ov/sub"))?;
    overlay.write_bytes(Path::new("/ov/sub/f.bin"), b"12")?;
    overlay.set_executable(Path::new("/ov/sub/f.bin"))?;
    check(
        !format!("{overlay:?}").is_empty()
            && overlay.exists(Path::new("/ov/virt.mli"))
            && overlay.exists(Path::new("/ov/real.txt"))
            && !overlay.exists(Path::new("/ov/missing"))
            && overlay.read_to_string(Path::new("/ov/virt.mli"))? == "val x : int\n"
            && overlay.read_to_string(Path::new("/ov/real.txt"))? == "hello"
            && overlay.read_bytes(Path::new("/ov/sub/f.bin"))? == b"12"
            && overlay.is_executable(Path::new("/ov/sub/f.bin"))
            && overlay.file_stat(Path::new("/ov/real.txt"))?.byte_len == 5
            && !overlay.list_files_recursive(Path::new("/ov"))?.is_empty(),
        "VirtualMliOverlayFs delegation",
    )?;
    overlay.remove_file(Path::new("/ov/sub/f.bin"))?;
    overlay.remove_dir_all(Path::new("/ov/sub"))?;

    let cmi_bytes = CompiledInterface {
        module_name: String::from("Virt"),
        canonical_signature: String::from("val k : int\n"),
    }
    .encode_bytes();
    vfs.write_bytes(Path::new("/ov/pre.ocmi"), &cmi_bytes)?;
    vfs.write_bytes(Path::new("/ov/mod.sig"), b"val s : int\n")?;
    let args_cmi = parse_compile_args(&["-cmi-file", "/ov/pre.ocmi", "/ov/mod.ml"])?;
    let args_sfx = parse_compile_args(&["-intf-suffix", ".sig", "/ov/mod.ml"])?;
    let args_plain = parse_compile_args(&["/ov/mod.ml"])?;
    check(
        resolve_virtual_mli_overlay(
            Path::new("/ov/mod.ml"),
            Path::new("/ov/mod.ml"),
            &args_cmi,
            "",
            &vfs,
        )?
        .is_some()
            && resolve_virtual_mli_overlay(
                Path::new("/ov/mod.ml"),
                Path::new("/ov/mod.ml"),
                &args_sfx,
                "",
                &vfs,
            )?
            .is_some()
            && resolve_virtual_mli_overlay(
                Path::new("/ov/mod.ml"),
                Path::new("/ov/mod.ml"),
                &args_sfx,
                "open Stdlib\n",
                &vfs,
            )?
            .is_some_and(|(_, txt)| txt.contains("# 1 "))
            && resolve_virtual_mli_overlay(
                Path::new("/ov/mod.ml"),
                Path::new("/ov/mod.ml"),
                &args_plain,
                "",
                &vfs,
            )?
            .is_none(),
        "resolve_virtual_mli_overlay -cmi-file and -intf-suffix",
    )?;
    vfs.write_bytes(Path::new("/ov/mod.mli"), b"val s : int\n")?;
    check(
        resolve_virtual_mli_overlay(
            Path::new("/ov/mod.ml"),
            Path::new("/ov/mod.ml"),
            &args_sfx,
            "",
            &vfs,
        )?
        .is_none(),
        "existing .mli takes precedence over -intf-suffix",
    )
}

/// Covers default ELF PIE vs `-no-pie`, all 7 ELF OS names, `-linkall`, `-ccopt`/`-cclib`, and `dynlink.cmxa` flags.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn elf_default_pie_bsd_triples_and_linkall_ccopt_covered() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    for elf_triple_s in [
        "x86_64-unknown-linux-gnu",
        "x86_64-unknown-freebsd",
        "x86_64-unknown-openbsd",
        "x86_64-unknown-netbsd",
        "x86_64-unknown-dragonfly",
        "x86_64-unknown-illumos",
        "x86_64-pc-solaris",
    ] {
        let t = TargetTriple::new(elf_triple_s)?;
        let default_pie = native_linker_platform_flags_with_options(
            &t,
            DebugInfoMode::Disabled,
            LtoMode::Disabled,
            (LinkAllMode::DefaultDeadStrip, PieLinkMode::DefaultPie),
            &[],
            &vfs,
        );
        let explicit_no_pie_linkall = native_linker_platform_flags_with_options(
            &t,
            DebugInfoMode::Disabled,
            LtoMode::FullLto,
            (LinkAllMode::LinkAll, PieLinkMode::ExplicitNoPie),
            &[],
            &vfs,
        );
        check(
            !default_pie.contains(&OsString::from("-no-pie"))
                && default_pie.contains(&OsString::from("-Wl,-z,notext"))
                && default_pie.contains(&OsString::from("-Wl,--gc-sections"))
                && explicit_no_pie_linkall.contains(&OsString::from("-no-pie"))
                && !explicit_no_pie_linkall.contains(&OsString::from("-Wl,-z,notext"))
                && !explicit_no_pie_linkall.contains(&OsString::from("-Wl,--gc-sections")),
            elf_triple_s,
        )?;
    }

    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let macho_linkall = native_linker_platform_flags_with_options(
        &darwin,
        DebugInfoMode::Disabled,
        LtoMode::Disabled,
        (LinkAllMode::LinkAll, PieLinkMode::DefaultPie),
        &[],
        &vfs,
    );
    check(
        !macho_linkall.contains(&OsString::from("-Wl,-dead_strip")),
        "Mach-O -linkall omits -Wl,-dead_strip",
    )?;

    let tc = make_synthetic_toolchain(&vfs)?;
    let linkall_args = parse_compile_args(&["-linkall", "a.ml"])?;
    let ccopt_args = parse_compile_args(&[
        "-ccopt",
        "-DTEST=1",
        "-cclib",
        "-lz",
        "dynlink.cmxa",
        "a.ml",
    ])?;
    check(
        try_build_direct_macho_ld_spec(
            &tc,
            &[],
            None,
            Path::new("a.out"),
            &linkall_args,
            &darwin,
            &vfs,
        )
        .is_none()
            && try_build_direct_macho_ld_spec(
                &tc,
                &[],
                None,
                Path::new("a.out"),
                &ccopt_args,
                &darwin,
                &vfs,
            )
            .is_none(),
        "direct Mach-O ld bypassed for -linkall, -ccopt/-cclib, and dynlink.cmxa",
    )?;

    verify_c_stub_ccopt_forwarding(&darwin, &ccopt_args, tc)
}

/// Verifies `-ccopt` forwarding across `PosixCc` (with and without toolchain) and MSVC `cl.exe`.
///
/// # Arguments
/// * `darwin` - Darwin [`TargetTriple`].
/// * `ccopt_args` - Parsed [`OlangDriverArgs`] containing `-ccopt`.
/// * `tc` - Synthetic [`DriverToolchainPaths`].
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn verify_c_stub_ccopt_forwarding(
    darwin: &TargetTriple,
    ccopt_args: &OlangDriverArgs,
    tc: DriverToolchainPaths,
) -> OlangResult<()> {
    let c_no_tc =
        build_c_stub_compile_spec(Path::new("s.c"), Path::new("s.o"), ccopt_args, darwin, None);
    let c_posix = build_c_stub_compile_spec(
        Path::new("s.c"),
        Path::new("s.o"),
        ccopt_args,
        darwin,
        Some(&tc),
    );
    let mut msvc_tc = tc;
    msvc_tc.c_compiler = (CCompilerFlavor::MsvcCl, PathBuf::from("cl.exe"));
    let win_t = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let c_msvc = build_c_stub_compile_spec(
        Path::new("s.c"),
        Path::new("s.obj"),
        ccopt_args,
        &win_t,
        Some(&msvc_tc),
    );
    check(
        c_no_tc.args.contains(&OsString::from("-DTEST=1"))
            && c_posix.args.contains(&OsString::from("-DTEST=1"))
            && c_msvc.args.contains(&OsString::from("-DTEST=1")),
        "-ccopt forwarded to PosixCc (with/without toolchain) and MSVC cl.exe",
    )
}

/// Covers [`CmxaArchiveManifest`], [`OcmtSummary`], helper resolvers, and packaging MLIR synthesizers across all branches.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn cmxa_and_ocmt_codecs_and_mlir_synthesizers_cover_all_branches() -> OlangResult<()> {
    let cmxa = CmxaArchiveManifest {
        archive_filename: String::from("libdemo.a"),
        units: vec![CmxaUnitEntry {
            unit_name: String::from("Demo"),
            init_symbol: String::from("Demo__init"),
            ocmx_filename: String::from("demo.ocmx"),
            ocmx_sha256_hex: String::from("abcd"),
        }],
        ccopts: vec![String::from("-L/opt/lib")],
        cclibs: vec![String::from("-ldemo")],
    };
    let vfs = InMemoryFs::new();
    let cmxa_p = Path::new("/codecs/libdemo.cmxa");
    cmxa.write_to_fs(&vfs, cmxa_p)?;
    let round_cmxa = CmxaArchiveManifest::read_from_fs(&vfs, cmxa_p)?;
    check(
        round_cmxa == cmxa
            && !format!("{cmxa:?}").is_empty()
            && CmxaArchiveManifest::read_from_fs(&vfs, Path::new("/nope.cmxa")).is_err(),
        "CmxaArchiveManifest roundtrip",
    )?;
    exercise_binary_envelope_corruption_branches(&cmxa)?;

    let typed = check_implementation(
        Path::new("m.ml"),
        "let x = 1\n",
        &SemaConfig::default(),
        None,
    )?;
    let ocmt = OcmtSummary::from_typed_module(&typed, Path::new("m.ml"));
    let ocmt_p = Path::new("/codecs/m.ocmt");
    ocmt.write_to_fs(&vfs, ocmt_p)?;
    let ocmt_bytes = vfs.read_bytes(ocmt_p)?;
    check(
        OcmtSummary::decode_bytes(ocmt_p, &ocmt_bytes)? == ocmt && !format!("{ocmt:?}").is_empty(),
        "OcmtSummary roundtrip",
    )?;
    exercise_ocmt_corruption_branches(&ocmt)?;
    exercise_archive_path_resolvers_and_mlir_stubs(&vfs)
}

/// Tests every truncation, bad-magic, bad-SHA, invalid-UTF-8, and trailing-byte branch of [`CmxaArchiveManifest`].
///
/// # Arguments
/// * `cmxa` - Valid [`CmxaArchiveManifest`] specimen.
///
/// # Errors
/// Returns [`OlangError`] if any corrupted input unexpectedly decodes.
fn exercise_binary_envelope_corruption_branches(cmxa: &CmxaArchiveManifest) -> OlangResult<()> {
    let p = Path::new("t.cmxa");
    let full = cmxa.encode_bytes();
    let header_len = CMXA_MAGIC.len().saturating_add(32);
    let payload = full.get(header_len..).unwrap_or(&[]);

    check(
        CmxaArchiveManifest::decode_bytes(p, b"SHORT").is_err()
            && CmxaArchiveManifest::decode_bytes(p, b"BADMAGIC!!\x00\x00").is_err()
            && CmxaArchiveManifest::decode_bytes(p, b"OLANGCMXA\x01short_sha").is_err(),
        "cmxa magic and sha header errors",
    )?;
    let mut bad_sha = full.clone();
    if let Some(slot) = bad_sha.get_mut(CMXA_MAGIC.len()) {
        *slot ^= 0xFF;
    }
    check(
        CmxaArchiveManifest::decode_bytes(p, &bad_sha).is_err(),
        "cmxa sha mismatch",
    )?;

    for cut in 0..payload.len() {
        let prefix = payload.get(..cut).unwrap_or(&[]);
        let sha = sha256_payload(prefix);
        let mut framed = Vec::new();
        framed.extend_from_slice(CMXA_MAGIC);
        framed.extend_from_slice(sha.as_bytes());
        framed.extend_from_slice(prefix);
        check(
            CmxaArchiveManifest::decode_bytes(p, &framed).is_err(),
            "truncated cmxa payload rejected",
        )?;
    }

    let mut trailing_payload = payload.to_vec();
    trailing_payload.push(0);
    let trail_sha = sha256_payload(&trailing_payload);
    let mut trail_framed = Vec::new();
    trail_framed.extend_from_slice(CMXA_MAGIC);
    trail_framed.extend_from_slice(trail_sha.as_bytes());
    trail_framed.extend_from_slice(&trailing_payload);
    check(
        CmxaArchiveManifest::decode_bytes(p, &trail_framed).is_err(),
        "trailing bytes in cmxa rejected",
    )?;

    let bad_utf8_payload = vec![1, 0, 0, 0, 0xFF];
    let utf8_sha = sha256_payload(&bad_utf8_payload);
    let mut utf8_framed = Vec::new();
    utf8_framed.extend_from_slice(CMXA_MAGIC);
    utf8_framed.extend_from_slice(utf8_sha.as_bytes());
    utf8_framed.extend_from_slice(&bad_utf8_payload);
    check(
        CmxaArchiveManifest::decode_bytes(p, &utf8_framed).is_err(),
        "invalid utf8 in cmxa rejected",
    )
}

/// Tests every truncation, bad-magic, bad-SHA, and trailing-byte branch of [`OcmtSummary`].
///
/// # Arguments
/// * `ocmt` - Valid [`OcmtSummary`] specimen.
///
/// # Errors
/// Returns [`OlangError`] if any corrupted input unexpectedly decodes.
fn exercise_ocmt_corruption_branches(ocmt: &OcmtSummary) -> OlangResult<()> {
    let p = Path::new("t.ocmt");
    let full = ocmt.encode_bytes();
    let header_len = OCMT_MAGIC.len().saturating_add(32);
    let payload = full.get(header_len..).unwrap_or(&[]);

    check(
        OcmtSummary::decode_bytes(p, b"SHORT").is_err()
            && OcmtSummary::decode_bytes(p, b"BADMAGIC!").is_err()
            && OcmtSummary::decode_bytes(p, b"OLANGCMT\x01short").is_err(),
        "ocmt magic and sha header errors",
    )?;
    let mut bad_sha = full.clone();
    if let Some(slot) = bad_sha.get_mut(OCMT_MAGIC.len()) {
        *slot ^= 0xFF;
    }
    check(
        OcmtSummary::decode_bytes(p, &bad_sha).is_err(),
        "ocmt sha mismatch",
    )?;

    for cut in 0..payload.len() {
        let prefix = payload.get(..cut).unwrap_or(&[]);
        let sha = sha256_payload(prefix);
        let mut framed = Vec::new();
        framed.extend_from_slice(OCMT_MAGIC);
        framed.extend_from_slice(sha.as_bytes());
        framed.extend_from_slice(prefix);
        check(
            OcmtSummary::decode_bytes(p, &framed).is_err(),
            "truncated ocmt rejected",
        )?;
    }

    let mut trailing = payload.to_vec();
    trailing.push(0xAA);
    let sha = sha256_payload(&trailing);
    let mut framed = Vec::new();
    framed.extend_from_slice(OCMT_MAGIC);
    framed.extend_from_slice(sha.as_bytes());
    framed.extend_from_slice(&trailing);
    check(
        OcmtSummary::decode_bytes(p, &framed).is_err(),
        "trailing ocmt rejected",
    )
}

/// Exercises companion archive naming, metadata/object/cmxa resolvers, and MLIR stub synthesizers.
///
/// # Arguments
/// * `vfs` - [`InMemoryFs`] scratch filesystem.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn exercise_archive_path_resolvers_and_mlir_stubs(vfs: &InMemoryFs) -> OlangResult<()> {
    check(
        CmxaArchiveManifest::companion_static_archive_filename(
            Path::new("foo.cmxa"),
            ArtifactNamingConvention::Posix,
        ) == "libfoo.a"
            && CmxaArchiveManifest::companion_static_archive_filename(
                Path::new("libfoo.cmxa"),
                ArtifactNamingConvention::Wasm,
            ) == "libfoo.a"
            && CmxaArchiveManifest::companion_static_archive_filename(
                Path::new("lib.cmxa"),
                ArtifactNamingConvention::Posix,
            ) == "liblib.a"
            && CmxaArchiveManifest::companion_static_archive_filename(
                Path::new("/"),
                ArtifactNamingConvention::WindowsMsvc,
            ) == "library.lib",
        "companion_static_archive_filename branches",
    )?;

    vfs.write_bytes(Path::new("rel_meta.ocmi"), b"cmi")?;
    vfs.write_bytes(Path::new("/inc_m/ext_u.ocmx"), b"ocmx")?;
    vfs.write_bytes(Path::new("/objs/u_win.obj"), b"obj")?;
    vfs.write_bytes(Path::new("/inc_m/sub.cmxa"), b"cmxa")?;
    let inc = vec![PathBuf::from("/inc_m")];
    check(
        find_companion_ocaml_metadata(Path::new("/"), &inc, vfs).is_none()
            && find_companion_ocaml_metadata(Path::new("rel_meta.o"), &inc, vfs).is_some()
            && find_companion_ocaml_metadata(Path::new("/tmp/Ext_u.o"), &inc, vfs).is_some()
            && find_companion_ocaml_metadata(Path::new("/tmp/c_stub.o"), &inc, vfs).is_none()
            && resolve_compiled_unit_object(Path::new("/objs/u_win.cmx"), "o", vfs)?
                == Path::new("/objs/u_win.obj")
            && resolve_compiled_unit_object(Path::new("/objs/missing.cmx"), "o", vfs).is_err()
            && resolve_user_cmxa_path(Path::new("/inc_m/sub.cmxa"), &inc, vfs)?
                == Path::new("/inc_m/sub.cmxa")
            && resolve_user_cmxa_path(Path::new("sub.cmxa"), &inc, vfs)?
                == Path::new("/inc_m/sub.cmxa")
            && resolve_user_cmxa_path(Path::new("missing.cmxa"), &inc, vfs).is_err()
            && resolve_user_cmxa_path(Path::new("/abs/missing.cmxa"), &inc, vfs).is_err(),
        "companion metadata, compiled unit object, and user .cmxa lookup",
    )?;

    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let linux = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let units = vec![
        LinkedUnitSpec::from_unit_name("Stdlib"),
        LinkedUnitSpec::from_unit_name("Alpha"),
    ];
    let sh_macho = synthesize_shared_plugin_entry_llvm_mlir(&units, &darwin);
    let sh_elf = synthesize_shared_plugin_entry_llvm_mlir(&units, &linux);
    let emb_elf =
        synthesize_embedded_obj_startup_llvm_mlir(&units, StdlibLinkMode::LinkStdlib, &linux);
    let emb_nostd =
        synthesize_embedded_obj_startup_llvm_mlir(&units, StdlibLinkMode::NoStdlib, &darwin);
    let pack_ml = synthesize_packed_module_ml_source(&units);
    let base_pack_mlir = "module {\n  llvm.func @Stdlib__init(!llvm.ptr) -> i64\n  llvm.func @M__init(%ds: !llvm.ptr) -> i64 {\n    llvm.return %c : i64\n  }\n}\n";
    let aug_pack = inject_packed_child_inits_into_mlir(base_pack_mlir, "M", &units);
    check(
        sh_macho.contains("@olang_plugin_init")
            && !sh_macho.contains("olang_rt_register_llvm_stackmaps")
            && sh_elf.contains("olang_rt_register_llvm_stackmaps")
            && emb_elf.contains("@olang_prim_Stdlib_do_at_exit")
            && emb_elf.contains("@olang_embedded_init")
            && !emb_nostd.contains("@olang_prim_Stdlib_do_at_exit")
            && pack_ml.contains("module Alpha = Alpha")
            && aug_pack.contains("llvm.func @Alpha__init(!llvm.ptr) -> i64")
            && aug_pack.contains("llvm.call @Alpha__init(%ds)"),
        "shared plugin, embedded obj, and packed module MLIR synthesizers",
    )
}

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
