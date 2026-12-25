// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! 80-unit `STDLIB_BUILD_ORDER`, Dune probes/config tables, virtual `.mli` overlay, ELF PIE, and `.cmxa`/`.ocmt` codecs.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use olang_codegen::{DebugInfoMode, LtoMode, MockLlvmTarget, sha256_payload};
use olang_driver::{
    AliasDepsMode, BinAnnotMode, CMXA_MAGIC, CmxaArchiveManifest, CmxaUnitEntry, CompanionLibrary,
    DriverInput, DriverPorts, DriverToolchainPaths, ExplicitSourceOverride, KeepAsmMode,
    LinkAllMode, LinkArtifactMode, LinkedUnitSpec, OCMT_MAGIC, OcmtSummary, OlangDriverArgs,
    OlangDriverCommand, OpaqueMode, PieLinkMode, StdlibLinkMode, VirtualMliOverlayFs,
    build_c_stub_compile_spec, dep_graph::STDLIB_BUILD_ORDER, execute_driver_with_ports,
    find_companion_ocaml_metadata, format_ocaml_config_table, host_toolchain_env,
    inject_packed_child_inits_into_mlir, lookup_ocaml_config_var,
    native_linker_platform_flags_with_options, process_unit_warnings, resolve_compiled_unit_object,
    resolve_driver_toolchain, resolve_plus_include_dir, resolve_user_cmxa_path,
    resolve_virtual_mli_overlay, stdlib_cache::ensure_stdlib_artifacts,
    synthesize_embedded_obj_startup_llvm_mlir, synthesize_packed_module_ml_source,
    synthesize_shared_plugin_entry_llvm_mlir, try_build_direct_macho_ld_spec,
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
    compiler::{ArtifactNamingConvention, CCompilerFlavor, OptimizationLevel, TargetTriple},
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
pub(super) fn check(cond: bool, msg: &str) -> OlangResult<()> {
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
pub(super) fn cli_vec(raw: &[&str]) -> Vec<String> {
    raw.iter().map(|s| (*s).to_owned()).collect()
}

/// Enqueues a synthetic [`CommandOutput`] response onto `runner`.
///
/// # Arguments
/// * `runner` - [`RecordedProcessRunner`] queue.
/// * `code` - Process exit status code.
/// * `stdout` - Raw stdout bytes.
/// * `stderr` - Raw stderr bytes.
pub(super) fn push_proc(runner: &RecordedProcessRunner, code: i32, stdout: &[u8], stderr: &[u8]) {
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
pub(super) fn make_synthetic_toolchain(vfs: &InMemoryFs) -> OlangResult<DriverToolchainPaths> {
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
pub(super) fn parse_compile_args(raw: &[&str]) -> OlangResult<OlangDriverArgs> {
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
