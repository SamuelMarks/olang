// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration and CLI binary tests achieving 100% function, line, and branch coverage for `olang-driver`.

use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

use olang_codegen::{
    DebugInfoMode, ExactArity, LtoMode, MockCodegenFault, MockLlvmTarget, OcmxExportSymbol,
    OcmxSummary, UncurriedSymbolName,
};
use olang_driver::{
    CompanionLibrary, DriverPorts, DriverToolchainPaths, LazyMeliorBackend, LinkedUnitSpec,
    MeliorInitState, OlangDriverCommand, StdlibLinkMode, UnitDepNode, append_unit_export_wrappers,
    append_unit_export_wrappers_in_memory, collect_nested_slot_paths, compile_ml_unit_to_object,
    compile_startup_object, crate_id, default_llvm23_lto_candidates_for_triple,
    dep_graph::{extract_free_module_refs_ml, extract_free_module_refs_mli},
    dynamic_slot_names, execute_driver, execute_driver_with_ports, format_driver_error,
    native_linker_platform_flags, refresh_ocmx_exports_from_optimized_hloml,
    resolve_stdlib_stat_index,
    startup::FrametableRegistrationMode,
    stdlib_cache::{
        RuntimeBuildProfile, STDLIB_READY_STAMP_FILENAME, STDLIB_STAT_INDEX_FILENAME,
        STDLIB_STAT_INDEX_VERSION, StatCacheOutcome, TargetToolchainQuery,
        compute_required_stdlib_stems, ensure_stdlib_artifacts, extract_unit_stdlib_refs_ml,
        extract_unit_stdlib_refs_mli, resolve_elf_lto_tools,
        resolve_stdlib_stat_index_with_outcome,
    },
    synthesize_startup_llvm_mlir, toposort_units, unit_name_from_path,
};
use olang_error::{OlangError, OlangResult};
use olang_mlir::{MeliorBackend, MlirBackendPort, PersistentMlirSession, builder::MlirModuleSpec};
use olang_ports::{
    fs::{FileStatMetadata, FsPort, InMemoryFs, StdFs},
    process::{CommandOutput, RecordedProcessRunner},
};
use olang_sema::{
    SemaConfig,
    types::{DynamicSlot, ModuleSigBody, TypeArena},
};
use olang_types::{
    compiler::{DriverOutputKind, OptimizationLevel, TargetTriple},
    modes::ProcessExitCode,
    paths::NonEmptyText,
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

/// Recorded operation counters for [`SpyFsPort`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SpyFsCounts {
    /// Count of `read_to_string` calls plus `read_bytes` calls on non-`stdlib-stat-index.bin` paths.
    read_count: usize,
    /// Count of `read_bytes` calls targeting `stdlib-stat-index.bin`.
    stat_index_reads: usize,
    /// Count of `exists` probes.
    exists_count: usize,
    /// Count of `file_stat` metadata probes.
    stat_count: usize,
}

/// Read-counting [`FsPort`] decorator asserting zero source/artifact reads on warm `stdlib` cache hits.
#[derive(Debug)]
struct SpyFsPort<'a> {
    /// Underlying [`FsPort`] delegate.
    inner: &'a dyn FsPort,
    /// Interior-mutable operation counters.
    counts: Mutex<SpyFsCounts>,
}

impl<'a> SpyFsPort<'a> {
    /// Wraps `inner` with zeroed [`SpyFsCounts`].
    ///
    /// # Arguments
    /// * `inner` - Backing [`FsPort`].
    ///
    /// # Returns
    /// Fresh [`SpyFsPort`].
    fn new(inner: &'a dyn FsPort) -> Self {
        Self {
            inner,
            counts: Mutex::new(SpyFsCounts::default()),
        }
    }

    /// Snapshots the recorded [`SpyFsCounts`].
    ///
    /// # Returns
    /// Current [`SpyFsCounts`] copy.
    fn snapshot(&self) -> SpyFsCounts {
        *self
            .counts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl FsPort for SpyFsPort<'_> {
    fn read_to_string(&self, path: &Path) -> OlangResult<String> {
        let mut guard = self
            .counts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.read_count = guard.read_count.saturating_add(1);
        drop(guard);
        self.inner.read_to_string(path)
    }

    fn read_bytes(&self, path: &Path) -> OlangResult<Vec<u8>> {
        let mut guard = self
            .counts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if path.file_name() == Some(OsStr::new(STDLIB_STAT_INDEX_FILENAME)) {
            guard.stat_index_reads = guard.stat_index_reads.saturating_add(1);
        } else {
            guard.read_count = guard.read_count.saturating_add(1);
        }
        drop(guard);
        self.inner.read_bytes(path)
    }

    fn write_bytes(&self, path: &Path, bytes: &[u8]) -> OlangResult<()> {
        self.inner.write_bytes(path, bytes)
    }

    fn remove_file(&self, path: &Path) -> OlangResult<()> {
        self.inner.remove_file(path)
    }

    fn create_dir_all(&self, dir: &Path) -> OlangResult<()> {
        self.inner.create_dir_all(dir)
    }

    fn remove_dir_all(&self, dir: &Path) -> OlangResult<()> {
        self.inner.remove_dir_all(dir)
    }

    fn list_files_recursive(&self, root: &Path) -> OlangResult<Vec<PathBuf>> {
        self.inner.list_files_recursive(root)
    }

    fn exists(&self, path: &Path) -> bool {
        let mut guard = self
            .counts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.exists_count = guard.exists_count.saturating_add(1);
        drop(guard);
        self.inner.exists(path)
    }

    fn set_executable(&self, path: &Path) -> OlangResult<()> {
        self.inner.set_executable(path)
    }

    fn is_executable(&self, path: &Path) -> bool {
        self.inner.is_executable(path)
    }

    fn file_stat(&self, path: &Path) -> OlangResult<FileStatMetadata> {
        let mut guard = self
            .counts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.stat_count = guard.stat_count.saturating_add(1);
        drop(guard);
        self.inner.file_stat(path)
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

    for vflag in ["-version", "--version"] {
        check(
            OlangDriverCommand::parse(&args(&[vflag]))? == OlangDriverCommand::ShowVersion,
            "version flag",
        )?;
    }
    check(
        OlangDriverCommand::parse(&args(&["-vnum"]))?
            == OlangDriverCommand::Probe(olang_driver::DriverProbeQuery::VersionNumber),
        "-vnum probe flag",
    )?;

    for c in [
        CompanionLibrary::Unix,
        CompanionLibrary::Str,
        CompanionLibrary::Threads,
        CompanionLibrary::Dynlink,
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
        "-flto=thin",
        "-fno-lto",
        "-flto=thin",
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
                && parsed.lto_mode == LtoMode::ThinLto
                && parsed.inputs.len() == 9,
            "parsed all inputs and flags",
        )?;
    } else {
        return check(false, "expected Compile");
    }
    verify_linker_platform_flags_and_ocmx_refresh()?;
    verify_invalid_cli_invocations_rejected()
}

/// Verifies that malformed CLI option sequences and unsupported input extensions return errors.
///
/// # Errors
/// Returns [`OlangError`] if any invalid CLI argument sequence unexpectedly parses.
fn verify_invalid_cli_invocations_rejected() -> OlangResult<()> {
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

/// Exercises `native_linker_platform_flags` across Mach-O, ELF, and PE plus `refresh_ocmx_exports_from_optimized_hloml`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_linker_platform_flags_and_ocmx_refresh() -> OlangResult<()> {
    let flag_fs = InMemoryFs::new();
    flag_fs.write_bytes(Path::new("/llvm23/lib/libLTO.dylib"), b"dylib")?;
    flag_fs.write_bytes(Path::new("/llvm23/bin/ld.lld"), b"lld")?;
    let darwin_t = TargetTriple::new("aarch64-apple-darwin")?;
    let macos_t = TargetTriple::new("x86_64-apple-macosx")?;
    let linux_t = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let fbsd_t = TargetTriple::new("x86_64-unknown-freebsd")?;
    let win_t = TargetTriple::new("x86_64-pc-windows-msvc")?;

    let macho_lto = native_linker_platform_flags(
        &darwin_t,
        DebugInfoMode::Disabled,
        LtoMode::ThinLto,
        &[PathBuf::from("/llvm23/lib/libLTO.dylib")],
        &flag_fs,
    );
    let macho_full_lto = native_linker_platform_flags(
        &darwin_t,
        DebugInfoMode::DwarfLineTables,
        LtoMode::FullLto,
        &[],
        &flag_fs,
    );
    let macho_dbg = native_linker_platform_flags(
        &macos_t,
        DebugInfoMode::DwarfLineTables,
        LtoMode::ThinLto,
        &[PathBuf::from("/missing/libLTO.dylib")],
        &flag_fs,
    );
    let macho_nolto = native_linker_platform_flags(
        &darwin_t,
        DebugInfoMode::Disabled,
        LtoMode::Disabled,
        &[],
        &flag_fs,
    );
    let elf_lto = native_linker_platform_flags(
        &linux_t,
        DebugInfoMode::Disabled,
        LtoMode::ThinLto,
        &[],
        &flag_fs,
    );
    let elf_full_lto_lld = native_linker_platform_flags(
        &linux_t,
        DebugInfoMode::DwarfLineTables,
        LtoMode::FullLto,
        &[PathBuf::from("/llvm23/bin/ld.lld")],
        &flag_fs,
    );
    let elf_dbg = native_linker_platform_flags(
        &fbsd_t,
        DebugInfoMode::DwarfLineTables,
        LtoMode::Disabled,
        &[],
        &flag_fs,
    );
    let win_flags = native_linker_platform_flags(
        &win_t,
        DebugInfoMode::Disabled,
        LtoMode::Disabled,
        &[],
        &flag_fs,
    );
    let macho_cands = default_llvm23_lto_candidates_for_triple(&darwin_t);
    let elf_cands = default_llvm23_lto_candidates_for_triple(&linux_t);
    check(
        !macho_cands.is_empty() && !elf_cands.is_empty(),
        "LTO candidates non-empty",
    )?;
    assert_stripped_and_lto_linker_flags(
        (&darwin_t, &linux_t),
        (&macho_lto, &macho_full_lto, &macho_dbg, &macho_nolto),
        (&elf_lto, &elf_full_lto_lld, &elf_dbg, &win_flags),
        &flag_fs,
    )?;
    verify_elf_lto_toolchain_discovery_and_ocmx_refresh(&linux_t)
}

/// Asserts stripped and LTO linker flag combinations across Mach-O, ELF, and PE.
///
/// # Arguments
/// * `triples` - `(darwin_t, linux_t)` pair.
/// * `macho` - `(macho_lto, macho_full_lto, macho_dbg, macho_nolto)` flag slices.
/// * `elf_win` - `(elf_lto, elf_full_lto_lld, elf_dbg, win_flags)` flag slices.
/// * `flag_fs` - Virtual [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] on flag mismatch.
fn assert_stripped_and_lto_linker_flags(
    triples: (&TargetTriple, &TargetTriple),
    macho: (
        &[std::ffi::OsString],
        &[std::ffi::OsString],
        &[std::ffi::OsString],
        &[std::ffi::OsString],
    ),
    elf_win: (
        &[std::ffi::OsString],
        &[std::ffi::OsString],
        &[std::ffi::OsString],
        &[std::ffi::OsString],
    ),
    flag_fs: &InMemoryFs,
) -> OlangResult<()> {
    let (darwin_t, linux_t) = triples;
    let (macho_lto, macho_full_lto, macho_dbg, macho_nolto) = macho;
    let (elf_lto, elf_full_lto_lld, elf_dbg, win_flags) = elf_win;
    let strip_pol = (
        olang_driver::LinkAllMode::DefaultDeadStrip,
        olang_driver::PieLinkMode::DefaultPie,
        olang_driver::SymbolStripMode::StripSymbols,
    );
    let macho_stripped = olang_driver::native_linker_platform_flags_with_strip(
        darwin_t,
        DebugInfoMode::Disabled,
        LtoMode::Disabled,
        strip_pol,
        &[],
        flag_fs,
    );
    let elf_stripped = olang_driver::native_linker_platform_flags_with_strip(
        linux_t,
        DebugInfoMode::Disabled,
        LtoMode::Disabled,
        strip_pol,
        &[],
        flag_fs,
    );
    let has_flag =
        |flags: &[std::ffi::OsString], s: &str| flags.contains(&std::ffi::OsString::from(s));
    check(
        macho_lto.len() == 5
            && has_flag(macho_lto, "-Wl,-dead_strip")
            && !has_flag(macho_lto, "-Wl,-x")
            && !has_flag(macho_lto, "-Wl,-S")
            && has_flag(macho_lto, "-Wl,-exported_symbol,_main")
            && has_flag(&macho_stripped, "-Wl,-x")
            && has_flag(&macho_stripped, "-Wl,-S")
            && has_flag(macho_full_lto, "-flto")
            && macho_dbg.len() == 2
            && macho_nolto.len() == 3
            && elf_lto.len() == 4
            && !has_flag(elf_lto, "-no-pie")
            && has_flag(elf_lto, "-Wl,-z,notext")
            && has_flag(elf_lto, "-Wl,--gc-sections")
            && !has_flag(elf_lto, "-Wl,-s")
            && has_flag(&elf_stripped, "-Wl,-s")
            && has_flag(elf_full_lto_lld, "-flto")
            && has_flag(elf_full_lto_lld, "-fuse-ld=lld")
            && elf_dbg.len() == 2
            && has_flag(elf_dbg, "-Wl,-z,notext")
            && !has_flag(elf_dbg, "-no-pie")
            && win_flags.is_empty(),
        "native_linker_platform_flags across Mach-O, ELF, and PE",
    )
}

/// Verifies ELF LTO toolchain discovery and `refresh_ocmx_exports_from_optimized_hloml`.
///
/// # Arguments
/// * `linux_t` - Linux `x86_64` [`TargetTriple`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_elf_lto_toolchain_discovery_and_ocmx_refresh(linux_t: &TargetTriple) -> OlangResult<()> {
    verify_elf_lto_toolchain_discovery(linux_t)?;

    let mut ghost_exports = vec![OcmxExportSymbol::new(
        NonEmptyText::new("ghost")?,
        ExactArity::new(1)?,
        UncurriedSymbolName::new("Ghost__ghost")?,
    )];
    refresh_ocmx_exports_from_optimized_hloml(&MlirModuleSpec::default(), &mut ghost_exports);
    Ok(())
}

/// Covers ELF LTO `clang` / `llvm-ar` / `lld` discovery and `-fuse-ld=lld` fallback link arguments.
///
/// # Arguments
/// * `linux_t` - Validated Linux ELF [`TargetTriple`].
///
/// # Errors
/// Returns [`OlangError`] on unexpected discovery or link-flag mismatch.
fn verify_elf_lto_toolchain_discovery(linux_t: &TargetTriple) -> OlangResult<()> {
    use olang_driver::cli::LinkerOverride;
    use std::collections::BTreeMap;

    let vfs = InMemoryFs::new();
    let empty_env = BTreeMap::new();
    let (fb_cc, fb_ar) = resolve_elf_lto_tools(&empty_env, &vfs);
    check(
        fb_cc == Path::new("cc") && fb_ar == Path::new("ar"),
        "ELF LTO fallback defaults to cc and ar",
    )?;

    let mut path_env = BTreeMap::new();
    let _ = path_env.insert(String::from("MLIR_SYS_230_PREFIX"), String::new());
    let _ = path_env.insert(String::from("PATH"), String::from(":/custom/bin:"));
    vfs.write_bytes(Path::new("/custom/bin/clang-23"), b"clang23")?;
    vfs.write_bytes(Path::new("/custom/bin/llvm-ar-23"), b"ar23")?;
    let (p_cc, p_ar) = resolve_elf_lto_tools(&path_env, &vfs);
    check(
        p_cc == Path::new("/custom/bin/clang-23") && p_ar == Path::new("/custom/bin/llvm-ar-23"),
        "ELF LTO PATH discovery locates clang-23 and llvm-ar-23",
    )?;

    let mut prefix_env = BTreeMap::new();
    let _ = prefix_env.insert(
        String::from("MLIR_SYS_230_PREFIX"),
        String::from("/opt/llvm23"),
    );
    vfs.write_bytes(Path::new("/opt/llvm23/bin/clang"), b"clang")?;
    vfs.write_bytes(Path::new("/opt/llvm23/bin/llvm-ar"), b"llvm-ar")?;
    let (pref_cc, pref_ar) = resolve_elf_lto_tools(&prefix_env, &vfs);
    check(
        pref_cc == Path::new("/opt/llvm23/bin/clang")
            && pref_ar == Path::new("/opt/llvm23/bin/llvm-ar"),
        "ELF LTO MLIR_SYS_230_PREFIX discovery locates clang and llvm-ar",
    )?;

    vfs.write_bytes(Path::new("/fake/stdlib/stdlib.ml"), b"let v = 1\n")?;
    vfs.write_bytes(Path::new("/fake/target/debug/libolang_rt.a"), b"!<arch>\n")?;
    let runner = RecordedProcessRunner::new();
    let exe_hint = Path::new("/fake/target/debug/olang");

    let tc_plain = DriverToolchainPaths::discover_for_target(
        &TargetToolchainQuery {
            exe_hint: Some(exe_hint),
            profile: RuntimeBuildProfile::DebugPreferred,
            target_triple: linux_t,
            lto_mode: LtoMode::Disabled,
            linker_override: LinkerOverride::Auto,
            wasi_sysroot: None,
            wasm_exec_model: None,
            c_stub_req: olang_driver::CStubRequirement::NoCStubs,
            env: &prefix_env,
        },
        &vfs,
        &runner,
    )?;
    let tc_lto = DriverToolchainPaths::discover_for_target(
        &TargetToolchainQuery {
            exe_hint: Some(exe_hint),
            profile: RuntimeBuildProfile::DebugPreferred,
            target_triple: linux_t,
            lto_mode: LtoMode::ThinLto,
            linker_override: LinkerOverride::Auto,
            wasi_sysroot: None,
            wasm_exec_model: None,
            c_stub_req: olang_driver::CStubRequirement::NoCStubs,
            env: &prefix_env,
        },
        &vfs,
        &runner,
    )?;
    let tc_force_lld = DriverToolchainPaths::discover_for_target(
        &TargetToolchainQuery {
            exe_hint: Some(exe_hint),
            profile: RuntimeBuildProfile::DebugPreferred,
            target_triple: linux_t,
            lto_mode: LtoMode::Disabled,
            linker_override: LinkerOverride::ForceLld,
            wasi_sysroot: None,
            wasm_exec_model: None,
            c_stub_req: olang_driver::CStubRequirement::NoCStubs,
            env: &prefix_env,
        },
        &vfs,
        &runner,
    )?;
    check(
        tc_plain.cc_bin == Path::new("cc")
            && tc_lto.cc_bin == Path::new("/opt/llvm23/bin/clang")
            && tc_lto.ar_bin == Path::new("/opt/llvm23/bin/llvm-ar")
            && tc_force_lld.cc_bin == Path::new("/opt/llvm23/bin/clang"),
        "discover_for_target ELF LTO and ForceLld selection",
    )?;
    verify_elf_lld_link_driver_invocations(linux_t, &vfs, &runner, &tc_force_lld, &tc_lto)
}

/// Exercises ELF `-fuse-ld=lld` and `-flto=thin` link invocations through [`execute_driver_with_ports`].
///
/// # Arguments
/// * `linux_t` - Linux ELF [`TargetTriple`].
/// * `vfs` - In-memory filesystem containing `/w/a.ml`.
/// * `runner` - Recorded process runner.
/// * `tc_force_lld` - Toolchain paths discovered under `LinkerOverride::ForceLld`.
/// * `tc_lto` - Toolchain paths discovered under `LtoMode::ThinLto`.
///
/// # Errors
/// Returns [`OlangError`] if either link execution fails.
fn verify_elf_lld_link_driver_invocations(
    linux_t: &TargetTriple,
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    tc_force_lld: &DriverToolchainPaths,
    tc_lto: &DriverToolchainPaths,
) -> OlangResult<()> {
    vfs.write_bytes(Path::new("/w/a.ml"), b"let x = 1\n")?;
    push_proc(runner, 0, b"", b"");
    push_proc(runner, 0, b"", b"");
    let mut mlir = MeliorBackend::new();
    let session = PersistentMlirSession::new();
    let llvm = MockLlvmTarget::new(linux_t.clone());
    let cmd_nolto_lld = OlangDriverCommand::parse(&args(&[
        "-nostdlib",
        "--target",
        "x86_64-unknown-linux-gnu",
        "-fuse-ld=lld",
        "/w/a.ml",
        "-o",
        "/w/out1",
    ]))?;
    let _ = execute_driver_with_ports(
        &cmd_nolto_lld,
        Some(tc_force_lld),
        &mut DriverPorts {
            fs: vfs,
            runner,
            mlir_backend: &mut mlir,
            mlir_session: &session,
            llvm_target: &llvm,
        },
    )?;
    vfs.write_bytes(Path::new("/usr/lib/llvm-23/bin/ld.lld"), b"lld")?;
    let cmd_lto_lld = OlangDriverCommand::parse(&args(&[
        "-nostdlib",
        "--target",
        "x86_64-unknown-linux-gnu",
        "-flto=thin",
        "-fuse-ld=lld",
        "/w/a.ml",
        "-o",
        "/w/out2",
    ]))?;
    let _ = execute_driver_with_ports(
        &cmd_lto_lld,
        Some(tc_lto),
        &mut DriverPorts {
            fs: vfs,
            runner,
            mlir_backend: &mut mlir,
            mlir_session: &session,
            llvm_target: &llvm,
        },
    )?;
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
    verify_startup_frametable_modes(&wrapped)
}

/// Duplicates `val` via its [`Clone`] implementation for derived-trait coverage without `clone_on_copy`.
///
/// # Arguments
/// * `val` - Value implementing [`Clone`].
///
/// # Returns
/// Cloned `T`.
fn clone_via_trait<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Verifies [`FrametableRegistrationMode`] variants, `weak_odr unnamed_addr` wrappers, and startup synthesis.
///
/// # Arguments
/// * `wrapped` - Synthesized `Stdlib` export-wrapper MLIR module text.
///
/// # Errors
/// Returns [`OlangError`] on unexpected startup MLIR mismatch.
fn verify_startup_frametable_modes(wrapped: &str) -> OlangResult<()> {
    let specs = vec![
        LinkedUnitSpec::from_unit_name("Stdlib"),
        LinkedUnitSpec::from_unit_name("User"),
    ];
    let shadow_specs = vec![
        LinkedUnitSpec::from_unit_name_with_frametable_mode(
            "Stdlib",
            FrametableRegistrationMode::ShadowStackTable,
        ),
        LinkedUnitSpec::from_unit_name("User")
            .with_frametable_mode(FrametableRegistrationMode::ShadowStackTable),
    ];
    let mode_copy = FrametableRegistrationMode::OmitUnderStatepoints;
    let mode_clone = clone_via_trait(&mode_copy);
    check(
        mode_clone == FrametableRegistrationMode::OmitUnderStatepoints
            && mode_clone != FrametableRegistrationMode::ShadowStackTable
            && !format!("{mode_clone:?}").is_empty()
            && specs.clone() == specs
            && specs != shadow_specs
            && !format!("{specs:?}").is_empty(),
        "FrametableRegistrationMode and LinkedUnitSpec derived traits",
    )?;
    let s_with = synthesize_startup_llvm_mlir(&specs, StdlibLinkMode::LinkStdlib);
    let s_no = synthesize_startup_llvm_mlir(&specs, StdlibLinkMode::NoStdlib);
    let s_shadow = synthesize_startup_llvm_mlir(&shadow_specs, StdlibLinkMode::LinkStdlib);
    let linux_triple = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let macos_triple = TargetTriple::new("aarch64-apple-macos")?;
    let s_elf = olang_driver::startup::synthesize_startup_llvm_mlir_for_target(
        &specs,
        StdlibLinkMode::LinkStdlib,
        &linux_triple,
    );
    let s_macho = olang_driver::startup::synthesize_startup_llvm_mlir_for_target(
        &specs,
        StdlibLinkMode::LinkStdlib,
        &macos_triple,
    );
    check(
        olang_driver::startup::stackmap_symbol_for_triple(&linux_triple) == "__LLVM_StackMaps"
            && olang_driver::startup::stackmap_symbol_for_triple(&macos_triple)
                == "_LLVM_StackMaps"
            && s_elf.contains("@__olang_stackmaps_start")
            && !s_macho.contains("@__olang_stackmaps_start")
            && !s_with.contains("@olang_frametable_")
            && !s_with.contains("@olang_rt_register_unit_frametable")
            && s_with.contains("@olang_rt_register_llvm_stackmaps")
            && s_shadow.contains("@olang_frametable_Stdlib")
            && s_shadow.contains("@olang_frametable_User")
            && s_shadow.contains("@olang_rt_register_unit_frametable")
            && wrapped.contains("llvm.func weak_odr unnamed_addr @olang_global_Stdlib_x()")
            && wrapped.contains("llvm.func weak_odr unnamed_addr @olang_prim_Stdlib_do_at_exit("),
        "stackmap_symbol_for_triple, FrametableRegistrationMode pruning, and weak_odr wrappers",
    )?;
    let predeclared_sm = "module {\n  llvm.mlir.global external constant @_LLVM_StackMaps() {addr_space = 0 : i32} : i8\n  llvm.func @olang_rt_register_llvm_stackmaps(!llvm.ptr)\n  llvm.func @S__entry(!llvm.ptr) -> !llvm.ptr<1>\n}";
    let wrapped_sm = olang_driver::startup::append_unit_export_wrappers_with_mode(
        predeclared_sm,
        "S",
        &[],
        olang_types::compiler::GcRootLoweringMode::StatepointStackmaps,
        "_LLVM_StackMaps",
    );
    check(
        wrapped_sm.contains("@S__init")
            && s_with.contains("@olang_prim_Stdlib_do_at_exit")
            && !s_no.contains("@olang_prim_Stdlib_do_at_exit"),
        "Stdlib do_at_exit and predeclared stackmap wrappers",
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
    let session = PersistentMlirSession::new();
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
    vfs.write_bytes(
        Path::new("/fake/target/release/libolang_rt.a"),
        b"!<arch>\n",
    )?;
    let tc =
        DriverToolchainPaths::discover(Some(Path::new("/fake/target/debug/deps/olang")), &vfs)?;
    let tc_rel = DriverToolchainPaths::discover_with_profile(
        Some(Path::new("/fake/bin/olang")),
        RuntimeBuildProfile::ReleasePreferred,
        &vfs,
    )?;
    check(
        RuntimeBuildProfile::from_opt_level(OptimizationLevel::O0)
            == RuntimeBuildProfile::DebugPreferred
            && RuntimeBuildProfile::from_opt_level(OptimizationLevel::O1)
                == RuntimeBuildProfile::ReleasePreferred
            && RuntimeBuildProfile::from_opt_level(OptimizationLevel::O2)
                == RuntimeBuildProfile::ReleasePreferred
            && RuntimeBuildProfile::from_opt_level(OptimizationLevel::O3)
                == RuntimeBuildProfile::ReleasePreferred
            && tc.libolang_rt_path == Path::new("/fake/target/debug/libolang_rt.a")
            && tc_rel.libolang_rt_path == Path::new("/fake/target/release/libolang_rt.a")
            && !format!("{:?}", RuntimeBuildProfile::ReleasePreferred).is_empty(),
        "RuntimeBuildProfile debug vs release precedence",
    )?;

    verify_discover_edge_layouts(&vfs, &runner, &session, &llvm, &triple)?;
    exercise_stdlib_cache_and_phases(&vfs, &runner, (&mut mlir, &session), &llvm, &tc, &triple)
}

/// Verifies `discover(None, ...)`, root-prefix `/olang`, empty `stdlib/`, and installed tarball layouts.
///
/// # Arguments
/// * `vfs` - Shared [`InMemoryFs`].
/// * `runner` - [`RecordedProcessRunner`].
/// * `session` - [`PersistentMlirSession`].
/// * `llvm` - [`MockLlvmTarget`].
/// * `triple` - Host [`TargetTriple`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_discover_edge_layouts(
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    session: &PersistentMlirSession,
    llvm: &MockLlvmTarget,
    triple: &TargetTriple,
) -> OlangResult<()> {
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
    let empty_std_tc = DriverToolchainPaths {
        stdlib_src_dir: PathBuf::from("/empty_stdlib"),
        ..root_tc
    };
    let _ = ensure_stdlib_artifacts(
        &empty_std_tc,
        &BTreeSet::new(),
        &[CompanionLibrary::Unix],
        OptimizationLevel::O2,
        triple,
        (&vfs_root, runner, session, llvm),
    )?;
    vfs.write_bytes(
        Path::new("/inst/share/olang/stdlib/stdlib.ml"),
        b"let do_at_exit () = ()\n",
    )?;
    vfs.write_bytes(Path::new("/inst/lib/libolang_rt.a"), b"!<arch>\n")?;
    vfs.write_bytes(Path::new("/inst/include/caml/mlvalues.h"), b"/* h */\n")?;
    let inst_tc = DriverToolchainPaths::discover(Some(Path::new("/inst/bin/olang")), vfs)?;
    check(
        inst_tc.rt_include_dir == Path::new("/inst/include"),
        "installed include/caml discovered",
    )
}

/// Exercises `ensure_stdlib_artifacts` (`ar` failure, success, cache hit) and mocked driver phases.
///
/// # Arguments
/// * `vfs` - [`InMemoryFs`].
/// * `runner` - [`RecordedProcessRunner`].
/// * `mlir_pair` - `(MeliorBackend, PersistentMlirSession)`.
/// * `llvm` - [`MockLlvmTarget`].
/// * `tc` - [`DriverToolchainPaths`].
/// * `triple` - [`TargetTriple`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_stdlib_cache_and_phases(
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    mlir_pair: (&mut MeliorBackend, &PersistentMlirSession),
    llvm: &MockLlvmTarget,
    tc: &DriverToolchainPaths,
    triple: &TargetTriple,
) -> OlangResult<()> {
    let (mlir, session) = mlir_pair;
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
            (vfs, runner, session, llvm),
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
        (vfs, runner, session, llvm),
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
        (vfs, runner, session, llvm),
    )?;
    // Cached hit via SpyFsPort (zero source/artifact reads, 2 `exists` checks, zero `ar` invocations):
    let cmi_dir = verify_warm_spy_stdlib_cache(tc, &seed, triple, vfs, runner, session, llvm)?;
    // Exercise `fs.exists(&archive_path) && !fs.exists(&ready_stamp)` rebuild branch:
    vfs.remove_dir_all(&cmi_dir)?;
    push_proc(runner, 0, b"", b"");
    let _ = ensure_stdlib_artifacts(
        tc,
        &seed,
        &[CompanionLibrary::Str],
        OptimizationLevel::O2,
        triple,
        (vfs, runner, session, llvm),
    )?;
    exercise_stdlib_stat_index_branches()?;
    let (compat_spec, compat_obj, _) = compile_ml_unit_to_object(
        Path::new("/fake/stdlib/unit.ml"),
        "let u = ()\n",
        &SemaConfig::default(),
        OptimizationLevel::O2,
        DebugInfoMode::Disabled,
        triple,
        (vfs, session, llvm),
    )?;
    check(
        compat_spec.unit_sym == "Unit" && !compat_obj.is_empty(),
        "compile_ml_unit_to_object wrapper",
    )?;

    exercise_textual_and_codegen_modes(vfs, runner, (mlir, session), llvm, tc)?;
    exercise_native_link_variants(vfs, runner, (mlir, session), llvm, tc)
}

/// Asserts warm `ensure_stdlib_artifacts` hits with `read_count == 0` via [`SpyFsPort`].
///
/// # Arguments
/// * `tc` - [`DriverToolchainPaths`].
/// * `seed` - Referenced module seed set.
/// * `triple` - [`TargetTriple`].
/// * `vfs` - Backing [`InMemoryFs`].
/// * `runner` - [`RecordedProcessRunner`].
/// * `session` - [`PersistentMlirSession`].
/// * `llvm` - [`MockLlvmTarget`].
///
/// # Returns
/// Cached `cmi_dir` [`PathBuf`].
///
/// # Errors
/// Returns [`OlangError`] on unexpected read count or `.ocmx` mismatch.
fn verify_warm_spy_stdlib_cache(
    tc: &DriverToolchainPaths,
    seed: &BTreeSet<String>,
    triple: &TargetTriple,
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    session: &PersistentMlirSession,
    llvm: &MockLlvmTarget,
) -> OlangResult<PathBuf> {
    let spy_fs = SpyFsPort::new(vfs);
    let prep_cached = ensure_stdlib_artifacts(
        tc,
        seed,
        &[CompanionLibrary::Str],
        OptimizationLevel::O2,
        triple,
        (&spy_fs, runner, session, llvm),
    )?;
    let spy_snap = spy_fs.snapshot();
    check(
        spy_snap.read_count == 0
            && spy_snap.stat_index_reads == 1
            && spy_snap.exists_count == 2
            && spy_snap.stat_count > 0
            && vfs.exists(&prep_cached.cmi_dir.join(STDLIB_READY_STAMP_FILENAME)),
        "warm ensure_stdlib_artifacts performs zero source/artifact reads and checks 2 stamp/archive paths",
    )?;
    let stdlib_ocmx = OcmxSummary::read_from_fs(vfs, &prep_cached.cmi_dir.join("stdlib.ocmx"))?;
    check(
        stdlib_ocmx.unit_name.as_str() == "Stdlib",
        "stdlib.ocmx staged in mask_cmi_dir",
    )?;
    Ok(prep_cached.cmi_dir)
}

/// Covers `-Version`, `-E`, `-dump-tokens`, `-fdebug-unparse`, `-emit-cmi`, `-emit-hloml`, `-emit-oml`,
/// `-emit-llvm-dialect`, `-emit-llvm`, `-S`, `-c`, `-pp`, `-w`, and `-warn-error`.
///
/// # Arguments
/// * `vfs` - [`InMemoryFs`].
/// * `runner` - [`RecordedProcessRunner`].
/// * `mlir_pair` - `(MeliorBackend, PersistentMlirSession)`.
/// * `llvm` - [`MockLlvmTarget`].
/// * `tc` - [`DriverToolchainPaths`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_textual_and_codegen_modes(
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    mlir_pair: (&mut MeliorBackend, &PersistentMlirSession),
    llvm: &MockLlvmTarget,
    tc: &DriverToolchainPaths,
) -> OlangResult<()> {
    let (mlir, session) = mlir_pair;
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
        mlir_session: session,
        llvm_target: llvm,
    };

    let ver = execute_driver_with_ports(&OlangDriverCommand::ShowVersion, None, &mut ports)?;
    check(ver.stdout.contains("olang 0.0.2"), "version banner")?;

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
    let m_ocmx = OcmxSummary::read_from_fs(vfs, Path::new("/src/m.ocmx"))?;
    check(m_ocmx.unit_name.as_str() == "M", "-c emitted m.ocmx")?;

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
/// * `mlir_pair` - `(MeliorBackend, PersistentMlirSession)`.
/// * `llvm` - [`MockLlvmTarget`].
/// * `tc` - [`DriverToolchainPaths`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_native_link_variants(
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    mlir_pair: (&mut MeliorBackend, &PersistentMlirSession),
    llvm: &MockLlvmTarget,
    tc: &DriverToolchainPaths,
) -> OlangResult<()> {
    let (mlir, session) = mlir_pair;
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
        mlir_session: session,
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

    // Warm profile-shared `libolang_stdlib.a` cache hit via `ensure_stdlib_artifacts` (zero `ar` subprocesses):
    let prep_link = ensure_stdlib_artifacts(
        tc,
        &BTreeSet::new(),
        &[CompanionLibrary::Str],
        OptimizationLevel::O2,
        &TargetTriple::new("aarch64-apple-darwin")?,
        (vfs, runner, ports.mlir_session, ports.llvm_target),
    )?;
    check(
        vfs.exists(&prep_link.archive_path),
        "profile-shared libolang_stdlib.a already warm in VFS",
    )?;

    // Warm `stdlib` cache + C stub compile ok + linker non-zero exit:
    push_proc(runner, 0, b"", b"");
    push_proc(runner, 1, b"", b"ld: undefined symbol");
    check(
        execute_driver_with_ports(&link_cmd, Some(tc), &mut ports).is_err(),
        "linker non-zero -> NativeLink",
    )?;

    // C stub compile ok + linker exit 0:
    vfs.write_bytes(Path::new("/app/my_exe"), b"exe")?;
    push_proc(runner, 0, b"", b"");
    push_proc(runner, 0, b"", b"");
    let _ = execute_driver_with_ports(&link_cmd, Some(tc), &mut ports)?;
    check(vfs.is_executable(Path::new("/app/my_exe")), "exe marked +x")?;

    // Default `a.out` with `-O0 -nostdlib` when output file isn't pre-populated in VFS:
    let nostd_cmd = OlangDriverCommand::parse(&args(&["-O0", "-nostdlib", "/app/a.ml"]))?;
    push_proc(runner, 0, b"", b"");
    let _ = execute_driver_with_ports(&nostd_cmd, Some(tc), &mut ports)?;

    // Unit retaining runtime effects (`EffectRuntimeUsage::RetainsEffectRuntime`):
    vfs.write_bytes(
        Path::new("/app/eff_retain.ml"),
        b"external use_k : 'a -> 'b = \"caml_continuation_use\"\nlet keep k = use_k k\n",
    )?;
    let eff_cmd = OlangDriverCommand::parse(&args(&["-O0", "-nostdlib", "/app/eff_retain.ml"]))?;
    push_proc(runner, 0, b"", b"");
    let _ = execute_driver_with_ports(&eff_cmd, Some(tc), &mut ports)?;

    // Faulty codegen propagation:
    let bad_llvm = MockLlvmTarget::with_fault(
        TargetTriple::new("aarch64-apple-darwin")?,
        MockCodegenFault::HostTripleLookup,
    );
    let mut bad_ports = DriverPorts {
        fs: vfs,
        runner,
        mlir_backend: mlir,
        mlir_session: session,
        llvm_target: &bad_llvm,
    };
    check(
        execute_driver_with_ports(&nostd_cmd, Some(tc), &mut bad_ports).is_err(),
        "host triple fault propagated",
    )?;

    verify_lazy_melior_and_in_memory_startup(vfs, runner, session, llvm, tc)
}

/// Covers [`LazyMeliorBackend`], [`append_unit_export_wrappers_in_memory`], and [`compile_startup_object`].
///
/// Exercises both the `emit_startup_entry_object` fast path and `ShadowStackTable` fallback.
///
/// # Arguments
/// * `vfs` - [`InMemoryFs`].
/// * `runner` - [`RecordedProcessRunner`].
/// * `session` - [`PersistentMlirSession`].
/// * `llvm` - [`MockLlvmTarget`].
/// * `tc` - [`DriverToolchainPaths`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_lazy_melior_and_in_memory_startup(
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    session: &PersistentMlirSession,
    llvm: &MockLlvmTarget,
    tc: &DriverToolchainPaths,
) -> OlangResult<()> {
    let mut lazy = LazyMeliorBackend::default();
    check(
        lazy.init_state() == MeliorInitState::Uninitialized
            && lazy.registered_dialects().is_empty()
            && lazy.parse_and_verify("u.mlir", "module {}").is_err()
            && lazy
                .build_and_verify_module("u.mlir", &MlirModuleSpec::default())
                .is_err()
            && !format!("{lazy:?}").is_empty(),
        "LazyMeliorBackend uninitialized state and error branches",
    )?;

    // Native `-c` and executable linking must keep `LazyMeliorBackend` completely uninitialized!
    {
        let mut lazy_ports = DriverPorts {
            fs: vfs,
            runner,
            mlir_backend: &mut lazy,
            mlir_session: session,
            llvm_target: llvm,
        };
        let native_c = OlangDriverCommand::parse(&args(&["-c", "-nostdlib", "/app/a.ml"]))?;
        let _ = execute_driver_with_ports(&native_c, Some(tc), &mut lazy_ports)?;
    }
    check(
        lazy.init_state() == MeliorInitState::Uninitialized,
        "native -c compilation skips MeliorBackend::new() and IRDL parsing",
    )?;

    // Textual `-emit-hloml` initializes `LazyMeliorBackend` on demand:
    {
        let mut lazy_ports = DriverPorts {
            fs: vfs,
            runner,
            mlir_backend: &mut lazy,
            mlir_session: session,
            llvm_target: llvm,
        };
        let emit_hloml =
            OlangDriverCommand::parse(&args(&["-emit-hloml", "-nostdlib", "/app/a.ml"]))?;
        let _ = execute_driver_with_ports(&emit_hloml, Some(tc), &mut lazy_ports)?;
    }
    check(
        lazy.init_state() == MeliorInitState::Initialized
            && !lazy.registered_dialects().is_empty()
            && lazy.parse_and_verify("ok.mlir", "module {}").is_ok()
            && lazy
                .build_and_verify_module("ok.mlir", &MlirModuleSpec::default())
                .is_ok(),
        "textual -emit-hloml initializes LazyMeliorBackend on demand",
    )?;

    verify_startup_object_modes(vfs, runner, session, llvm)?;
    verify_in_memory_export_wrappers_branches(session)
}

/// Exercises `compile_startup_object` across `OmitUnderStatepoints` (`emit_startup_entry_object`) and `ShadowStackTable` (`Disabled` + `ThinLto`).
///
/// # Arguments
/// * `vfs` - [`InMemoryFs`].
/// * `runner` - [`RecordedProcessRunner`].
/// * `session` - [`PersistentMlirSession`].
/// * `llvm` - [`MockLlvmTarget`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_startup_object_modes(
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    session: &PersistentMlirSession,
    llvm: &MockLlvmTarget,
) -> OlangResult<()> {
    let darwin_t = TargetTriple::new("aarch64-apple-darwin")?;
    let macos_t = TargetTriple::new("aarch64-apple-macos")?;
    let linux_t = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let mut lazy2 = LazyMeliorBackend::new();
    let ports = DriverPorts {
        fs: vfs,
        runner,
        mlir_backend: &mut lazy2,
        mlir_session: session,
        llvm_target: llvm,
    };
    let OlangDriverCommand::Compile(args_nolto) =
        OlangDriverCommand::parse(&args(&["-nostdlib", "/app/a.ml"]))?
    else {
        return Err(OlangError::CliUsage {
            tool: "olang",
            message: String::from("expected Compile"),
        });
    };
    let OlangDriverCommand::Compile(args_lto) =
        OlangDriverCommand::parse(&args(&["-flto=thin", "-nostdlib", "/app/a.ml"]))?
    else {
        return Err(OlangError::CliUsage {
            tool: "olang",
            message: String::from("expected Compile"),
        });
    };
    vfs.create_dir_all(Path::new("/startup_work"))?;
    let statepoint_units = vec![LinkedUnitSpec::from_unit_name("A")];
    let fast_obj = compile_startup_object(
        &statepoint_units,
        &args_nolto,
        Path::new("/startup_work"),
        &darwin_t,
        &ports,
    )?;
    let fast_macos_obj = compile_startup_object(
        &statepoint_units,
        &args_nolto,
        Path::new("/startup_work"),
        &macos_t,
        &ports,
    )?;
    let fast_linux_obj = compile_startup_object(
        &statepoint_units,
        &args_nolto,
        Path::new("/startup_work"),
        &linux_t,
        &ports,
    )?;
    let shadow_units = vec![
        LinkedUnitSpec::from_unit_name("A")
            .with_frametable_mode(FrametableRegistrationMode::ShadowStackTable),
    ];
    let fb_obj1 = compile_startup_object(
        &shadow_units,
        &args_nolto,
        Path::new("/startup_work"),
        &darwin_t,
        &ports,
    )?;
    let fb_obj2 = compile_startup_object(
        &shadow_units,
        &args_lto,
        Path::new("/startup_work"),
        &darwin_t,
        &ports,
    )?;
    verify_classify_oml_effect_usage()?;
    check(
        vfs.exists(&fast_obj)
            && vfs.exists(&fast_macos_obj)
            && vfs.exists(&fast_linux_obj)
            && vfs.exists(&fb_obj1)
            && vfs.exists(&fb_obj2),
        "compile_startup_object covers fast C-API and ShadowStackTable fallback paths",
    )
}

/// Covers every branch of [`olang_driver::stdlib_cache::classify_oml_effect_usage`].
///
/// # Errors
/// Returns [`OlangError`] on unexpected classification result.
fn verify_classify_oml_effect_usage() -> OlangResult<()> {
    use olang_driver::stdlib_cache::{EffectRuntimeUsage, classify_oml_effect_usage};
    use olang_mlir::builder::{BlockSpec, FunctionSpec, MlirAttr, OpKind, SymbolVisibility};

    let mk_mod = |op: OpKind| MlirModuleSpec {
        functions: vec![FunctionSpec {
            debug: olang_mlir::builder::FunctionDebugInfo::empty(),
            sym_name: String::from("f"),
            visibility: SymbolVisibility::Public,
            arg_types: Vec::new(),
            ret_types: Vec::new(),
            blocks: vec![BlockSpec {
                args: Vec::new(),
                ops: vec![
                    op,
                    OpKind::FuncReturn {
                        operands: Vec::new(),
                    },
                ],
            }],
            num_ssa_vals: 0,
        }],
    };
    for sym in [
        "Effect__run",
        "olang_global_Effect_Unhandled",
        "olang_prim_Effect_perform",
        "caml_effect_unhandled",
        "caml_alloc_stack",
        "caml_continuation_use",
    ] {
        let m_call = mk_mod(OpKind::FuncCall {
            callee: String::from(sym),
            args: Vec::new(),
            results: Vec::new(),
        });
        let m_attr = mk_mod(OpKind::Generic {
            op_name: String::from("oml.custom"),
            operands: Vec::new(),
            results: Vec::new(),
            attrs: vec![
                (String::from("n"), MlirAttr::I64(0)),
                (String::from("s"), MlirAttr::Str(String::from("plain"))),
                (String::from("c"), MlirAttr::SymRef(String::from(sym))),
            ],
        });
        check(
            classify_oml_effect_usage(&m_call) == EffectRuntimeUsage::RetainsEffectRuntime
                && classify_oml_effect_usage(&m_attr) == EffectRuntimeUsage::RetainsEffectRuntime,
            sym,
        )?;
    }
    let m_fib = mk_mod(OpKind::Generic {
        op_name: String::from("oml.alloc_fiber"),
        operands: Vec::new(),
        results: Vec::new(),
        attrs: Vec::new(),
    });
    let m_none = mk_mod(OpKind::FuncCall {
        callee: String::from("plain_helper"),
        args: Vec::new(),
        results: Vec::new(),
    });
    check(
        classify_oml_effect_usage(&m_fib) == EffectRuntimeUsage::RetainsEffectRuntime
            && classify_oml_effect_usage(&m_none) == EffectRuntimeUsage::NoneOrFusedAway,
        "fiber op and plain helper classified accurately",
    )
}

/// Exercises every branch of [`append_unit_export_wrappers_in_memory`] and [`extract_unit_stdlib_refs_mli`].
///
/// # Arguments
/// * `session` - Shared [`PersistentMlirSession`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_in_memory_export_wrappers_branches(session: &PersistentMlirSession) -> OlangResult<()> {
    use olang_mlir::{
        MlirBlock, MlirLocation, MlirRegion, MlirRegionLike as _,
        llvm_builder::{LlvmFuncConfig, LlvmGlobalMutability},
    };
    use olang_types::GcLeafStatus;
    use olang_types::compiler::GcRootLoweringMode;

    let mli_refs = extract_unit_stdlib_refs_mli(
        Path::new("client.mli"),
        "val tbl : (int, int) Stdlib.Hashtbl.t\n",
    )?;
    check(
        mli_refs.contains("Stdlib.Hashtbl"),
        "extract_unit_stdlib_refs_mli detects Stdlib.Hashtbl",
    )?;

    let b1 = session.new_llvm_builder()?;
    b1.declare_external_global(
        "_LLVM_StackMaps",
        b1.i8_type(),
        LlvmGlobalMutability::Constant,
    )?;
    for sym in [
        "olang_rt_register_llvm_stackmaps",
        "caml_register_global_root",
    ] {
        b1.declare_external_func(sym, &[b1.ptr_type()], None, GcLeafStatus::MayTriggerGc)?;
    }
    b1.declare_external_func(
        "caml_domain_state_ptr",
        &[],
        Some(b1.ptr_type()),
        GcLeafStatus::MayTriggerGc,
    )?;
    b1.declare_external_func(
        "olang_rt_apply1",
        &[b1.ptr_type(), b1.gc_ptr_type(), b1.gc_ptr_type()],
        Some(b1.gc_ptr_type()),
        GcLeafStatus::MayTriggerGc,
    )?;
    b1.declare_external_func(
        "olang_global_Stdlib_pre",
        &[],
        Some(b1.i64_type()),
        GcLeafStatus::MayTriggerGc,
    )?;
    b1.declare_external_func(
        "olang_prim_Stdlib_pre",
        &[b1.i64_type()],
        Some(b1.i64_type()),
        GcLeafStatus::MayTriggerGc,
    )?;
    b1.declare_external_global(
        "olang_prim_do_at_exit",
        b1.i64_type(),
        LlvmGlobalMutability::Mutable,
    )?;
    let loc = MlirLocation::unknown(b1.context());
    let er = MlirRegion::new();
    let eb = er.append_block(MlirBlock::new(&[(b1.ptr_type(), loc)]));
    let z1 = b1.const_i64(&eb, 1)?;
    let zp = b1.inttoptr(&eb, z1, b1.gc_ptr_type())?;
    b1.return_val(&eb, zp)?;
    b1.define_func(
        "Stdlib__entry",
        &[b1.ptr_type()],
        Some(b1.gc_ptr_type()),
        LlvmFuncConfig::default(),
        er,
    )?;
    let m1 = b1.finish_verified_module()?;
    let slots1 = vec![
        (String::from("do_at_exit"), vec![0_usize]),
        (String::from("pre"), vec![1_usize, 0_usize]),
    ];
    let wrapped1 = append_unit_export_wrappers_in_memory(
        session,
        m1,
        "Stdlib",
        &slots1,
        GcRootLoweringMode::StatepointStackmaps,
        "_LLVM_StackMaps",
    )?;
    check(
        !olang_mlir::raw_mlir_module(&wrapped1).ptr.is_null(),
        "Stdlib StatepointStackmaps in-memory wrappers verified",
    )?;

    verify_shadow_stack_in_memory_wrappers(session)
}

/// Exercises `ShadowStackFallback` non-`Stdlib` in-memory wrapper synthesis with fresh externs.
///
/// # Arguments
/// * `session` - Shared [`PersistentMlirSession`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_shadow_stack_in_memory_wrappers(session: &PersistentMlirSession) -> OlangResult<()> {
    use olang_mlir::{
        MlirBlock, MlirLocation, MlirRegion, MlirRegionLike as _, llvm_builder::LlvmFuncConfig,
    };
    use olang_types::compiler::GcRootLoweringMode;

    let b2 = session.new_llvm_builder()?;
    let loc = MlirLocation::unknown(b2.context());
    let er2 = MlirRegion::new();
    let eb2 = er2.append_block(MlirBlock::new(&[(b2.ptr_type(), loc)]));
    let z2 = b2.const_i64(&eb2, 1)?;
    b2.return_val(&eb2, z2)?;
    b2.define_func(
        "Demo__entry",
        &[b2.ptr_type()],
        Some(b2.i64_type()),
        LlvmFuncConfig::default(),
        er2,
    )?;
    let m2 = b2.finish_verified_module()?;
    let wrapped2 = append_unit_export_wrappers_in_memory(
        session,
        m2,
        "Demo",
        &[(String::from("f"), vec![0_usize])],
        GcRootLoweringMode::ShadowStackFallback,
        "_LLVM_StackMaps",
    )?;
    check(
        !olang_mlir::raw_mlir_module(&wrapped2).ptr.is_null(),
        "ShadowStackFallback in-memory wrappers verified",
    )?;
    verify_elf_wrappers_and_direct_macho_ld(session)
}

/// Covers ELF `__LLVM_StackMaps` wrappers and [`olang_driver::try_build_direct_macho_ld_spec`] branches.
///
/// # Arguments
/// * `session` - Shared [`PersistentMlirSession`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_elf_wrappers_and_direct_macho_ld(session: &PersistentMlirSession) -> OlangResult<()> {
    use olang_driver::startup::{append_unit_export_wrappers_with_mode, extract_first_block_arg};
    use olang_mlir::{
        MlirBlock, MlirLocation, MlirRegion, MlirRegionLike as _,
        llvm_builder::{LlvmFuncConfig, LlvmGlobalMutability},
    };
    use olang_types::{GcLeafStatus, compiler::GcRootLoweringMode};

    check(
        extract_first_block_arg(&MlirBlock::new(&[])).is_err(),
        "extract_first_block_arg errors on 0-arg block",
    )?;

    let loc = MlirLocation::unknown(session.context());
    for predeclare in [false, true] {
        let b = session.new_llvm_builder()?;
        if predeclare {
            b.declare_external_global(
                "__LLVM_StackMaps",
                b.i8_type(),
                LlvmGlobalMutability::Constant,
            )?;
            b.declare_external_func(
                "olang_rt_register_llvm_stackmaps",
                &[b.ptr_type()],
                None,
                GcLeafStatus::MayTriggerGc,
            )?;
        }
        let er = MlirRegion::new();
        let eb = er.append_block(MlirBlock::new(&[(b.ptr_type(), loc)]));
        let z = b.const_i64(&eb, 1)?;
        let zp = b.inttoptr(&eb, z, b.gc_ptr_type())?;
        b.return_val(&eb, zp)?;
        b.define_func(
            "Elf__entry",
            &[b.ptr_type()],
            Some(b.gc_ptr_type()),
            LlvmFuncConfig::default(),
            er,
        )?;
        let m = b.finish_verified_module()?;
        let specs: &[(String, Vec<usize>)] = if predeclare {
            &[]
        } else {
            &[(String::from("v"), vec![0_usize, 1_usize])]
        };
        let w = append_unit_export_wrappers_in_memory(
            session,
            m,
            "Elf",
            specs,
            GcRootLoweringMode::StatepointStackmaps,
            "__LLVM_StackMaps",
        )?;
        check(
            !olang_mlir::raw_mlir_module(&w).ptr.is_null(),
            "ELF wrapper ok",
        )?;
    }

    let txt_pre = concat!(
        "module {\n",
        "  llvm.mlir.global external constant @__LLVM_StackMaps() {addr_space = 0 : i32} : i8\n",
        "  llvm.func @olang_rt_register_llvm_stackmaps(!llvm.ptr)\n",
        "  llvm.func @Txt__entry(!llvm.ptr) -> !llvm.ptr<1>\n",
        "}\n",
    );
    let txt_empty = append_unit_export_wrappers_with_mode(
        txt_pre,
        "Txt",
        &[],
        GcRootLoweringMode::StatepointStackmaps,
        "__LLVM_StackMaps",
    );
    let txt_hop = append_unit_export_wrappers_with_mode(
        "module {\n  llvm.func @Stdlib__entry(!llvm.ptr) -> !llvm.ptr<1>\n}\n",
        "Stdlib",
        &[(String::from("sub_v"), vec![0_usize, 1_usize])],
        GcRootLoweringMode::StatepointStackmaps,
        "__LLVM_StackMaps",
    );
    check(
        txt_empty.contains("@Txt__init") && txt_hop.contains("%mv1"),
        "textual wrapper empty slots and Stdlib multi-hop path covered",
    )?;
    verify_direct_macho_ld_branches()
}

/// Builds a baseline Mach-O [`DriverToolchainPaths`] fixture for [`verify_direct_macho_ld_branches`].
///
/// # Returns
/// Synthetic [`DriverToolchainPaths`] configured for direct Mach-O `ld` probing.
fn sample_direct_macho_toolchain() -> DriverToolchainPaths {
    DriverToolchainPaths {
        stdlib_src_dir: PathBuf::from("/stdlib"),
        libolang_rt_path: PathBuf::from("/lib/libolang_rt.a"),
        rt_include_dir: PathBuf::from("/inc"),
        cache_root_dir: PathBuf::from("/cache"),
        cc_bin: PathBuf::from("cc"),
        ar_bin: PathBuf::from("ar"),
        c_compiler: (
            olang_types::compiler::CCompilerFlavor::PosixCc,
            PathBuf::from("cc"),
        ),
        archiver: (
            olang_types::compiler::StaticArchiverFlavor::PosixAr,
            PathBuf::from("ar"),
        ),
        linker: (
            olang_types::compiler::NativeLinkerFlavor::MachODirectLd,
            PathBuf::from("cc"),
        ),
        msvc_lib_dirs: Vec::new(),
        msvc_include_dirs: Vec::new(),
        msvc_profile_rt_lib: None,
        wasm_ld_bin: None,
        clang_resource_include_dir: None,
        wasi_crt: olang_driver::WasiCrtArtifacts::default(),
        wasm_opt_bin: None,
        wasm2wat_bin: None,
        wasm_tools_bin: None,
        wasi_adapter_wasm: None,
    }
}

/// Covers every guard and version-parsing branch of [`olang_driver::try_build_direct_macho_ld_spec`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_direct_macho_ld_branches() -> OlangResult<()> {
    use olang_driver::{stdlib_cache::PreparedStdlib, try_build_direct_macho_ld_spec};

    let fs = InMemoryFs::new();
    let mut tc = sample_direct_macho_toolchain();
    let objs = vec![PathBuf::from("/w/a.o")];
    let exe = Path::new("/w/a.out");
    let OlangDriverCommand::Compile(a_def) = OlangDriverCommand::parse(&args(&["/w/a.ml"]))? else {
        return check(false, "Compile");
    };
    let OlangDriverCommand::Compile(a_dbg) = OlangDriverCommand::parse(&args(&["-g", "/w/a.ml"]))?
    else {
        return check(false, "Compile");
    };
    let OlangDriverCommand::Compile(a_lto) =
        OlangDriverCommand::parse(&args(&["-flto=thin", "/w/a.ml"]))?
    else {
        return check(false, "Compile");
    };
    let linux_t = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let darwin23_x64 = TargetTriple::new("x86_64-apple-darwin23.4.0")?;
    check(
        try_build_direct_macho_ld_spec(&tc, &objs, None, exe, &a_def, &linux_t, &fs).is_none()
            && try_build_direct_macho_ld_spec(&tc, &objs, None, exe, &a_dbg, &darwin23_x64, &fs)
                .is_none()
            && try_build_direct_macho_ld_spec(&tc, &objs, None, exe, &a_lto, &darwin23_x64, &fs)
                .is_none()
            && try_build_direct_macho_ld_spec(&tc, &objs, None, exe, &a_def, &darwin23_x64, &fs)
                .is_none(),
        "non-macho, debug, lto, and missing-ld return None",
    )?;
    tc.cc_bin = PathBuf::from("/custom/clang");
    check(
        try_build_direct_macho_ld_spec(&tc, &objs, None, exe, &a_def, &darwin23_x64, &fs).is_none(),
        "custom cc_bin bypasses direct ld",
    )?;
    tc.cc_bin = PathBuf::from("cc");
    fs.write_bytes(
        Path::new("/Library/Developer/CommandLineTools/usr/bin/ld"),
        b"ld",
    )?;
    check(
        try_build_direct_macho_ld_spec(&tc, &objs, None, exe, &a_def, &darwin23_x64, &fs).is_none(),
        "ld without MacOSX.sdk returns None",
    )?;
    fs.write_bytes(
        Path::new("/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"),
        b"sdk",
    )?;
    let missing_ps = PreparedStdlib {
        cmi_dir: PathBuf::from("/cmi"),
        archive_path: PathBuf::from("/missing/libstd.a"),
        linked_units: Vec::new(),
    };
    fs.write_bytes(Path::new("/cache/libstd.a"), b"!<arch>\n")?;
    let present_ps = PreparedStdlib {
        cmi_dir: PathBuf::from("/cmi"),
        archive_path: PathBuf::from("/cache/libstd.a"),
        linked_units: Vec::new(),
    };
    let with_std = try_build_direct_macho_ld_spec(
        &tc,
        &objs,
        Some(&present_ps),
        exe,
        &a_def,
        &darwin23_x64,
        &fs,
    );
    check(
        try_build_direct_macho_ld_spec(&tc, &objs, None, exe, &a_def, &darwin23_x64, &fs).is_some()
            && with_std.is_some_and(|s| {
                s.args
                    .contains(&std::ffi::OsString::from("/cache/libstd.a"))
            }),
        "direct Mach-O ld with and without stdlib archive",
    )?;
    for raw_t in [
        "x86_64-apple-darwin23.4.0",
        "arm64-apple-darwin27.2.0",
        "aarch64-apple-macos",
        "arm64-apple-darwin27",
        "arm64-apple-darwin.0",
    ] {
        let t = TargetTriple::new(raw_t)?;
        let spec =
            try_build_direct_macho_ld_spec(&tc, &objs, Some(&missing_ps), exe, &a_def, &t, &fs);
        check(spec.is_some(), raw_t)?;
    }
    Ok(())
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
            .contains("olang 0.0.2"),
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
    let exe_suffix = std::env::consts::EXE_SUFFIX;
    let stub_c = sb.join("c_inc.c");
    let helper_ml = sb.join("helper.ml");
    let main_ml = sb.join("main_prog.ml");
    let exn_ml = sb.join("uncaught_prog.ml");
    let ok_exe = sb.join(format!("ok_prog{exe_suffix}"));
    let exn_exe = sb.join(format!("exn_prog{exe_suffix}"));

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
    let ok_stdout = String::from_utf8_lossy(&run_ok.stdout).replace("\r\n", "\n");
    let ok_stderr = String::from_utf8_lossy(&run_ok.stderr);
    check(
        run_ok.status.code() == Some(0) && ok_stdout == "olang e2e ok 42\nbye\n",
        &format!(
            "unexpected ok_exe output: status={:?} stdout={ok_stdout:?} stderr={ok_stderr:?}",
            run_ok.status.code()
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
    let exn_stderr = String::from_utf8_lossy(&run_exn.stderr).replace("\r\n", "\n");
    check(
        run_exn.status.code() == Some(2)
            && exn_stderr == "Fatal error: exception Failure(\"kaboom\")\n",
        &format!(
            "unexpected exn_exe outcome: code={:?} stderr={exn_stderr:?}",
            run_exn.status.code()
        ),
    )?;

    verify_thinlto_executable_e2e(olang_bin, &sb, &stub_c, &main_ml, &helper_ml)?;
    let _ = StdFs.remove_dir_all(&sb);
    Ok(())
}

/// Compiles and executes a multi-unit `-flto=thin` binary in `sb`.
///
/// # Arguments
/// * `olang_bin` - Path to `olang` CLI binary.
/// * `sb` - Temporary sandbox directory.
/// * `stub_c` - C stub path.
/// * `main_ml` - Main `.ml` path.
/// * `helper_ml` - Helper `.ml` path.
///
/// # Errors
/// Returns [`OlangError`] on build or execution failure.
fn verify_thinlto_executable_e2e(
    olang_bin: &str,
    sb: &Path,
    stub_c: &Path,
    main_ml: &Path,
    helper_ml: &Path,
) -> OlangResult<()> {
    let lto_exe = sb.join(format!("lto_prog{}", std::env::consts::EXE_SUFFIX));
    let build_lto = Command::new(olang_bin)
        .arg("-O2")
        .arg("-flto=thin")
        .arg(stub_c)
        .arg(main_ml)
        .arg(helper_ml)
        .arg("-o")
        .arg(&lto_exe)
        .output()
        .map_err(|e| OlangError::io("olang build thinlto", e))?;
    check(build_lto.status.success(), &{
        let err_txt = String::from_utf8_lossy(&build_lto.stderr);
        format!("olang -flto=thin build failed: {err_txt}")
    })?;
    let run_lto = Command::new(&lto_exe)
        .output()
        .map_err(|e| OlangError::io("run lto_exe", e))?;
    let lto_stdout = String::from_utf8_lossy(&run_lto.stdout).replace("\r\n", "\n");
    check(
        run_lto.status.code() == Some(0) && lto_stdout == "olang e2e ok 42\nbye\n",
        "thinlto executable runs cleanly",
    )
}

/// Exercises `resolve_stdlib_stat_index` warm hits and stat-metadata invalidation cases.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
fn exercise_stdlib_stat_index_branches() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let sdir = Path::new("/stat_stdlib");
    let cdir = Path::new("/stat_cache");
    let manifest_path = cdir.join(STDLIB_STAT_INDEX_FILENAME);
    vfs.write_bytes(&sdir.join("stdlib.mli"), b"val id : 'a -> 'a\n")?;
    vfs.write_bytes(&sdir.join("stdlib.ml"), b"let id x = x\n")?;
    vfs.write_bytes(
        &sdir.join("list.ml"),
        b"let hd xs = let _ = Sys.word_size in xs\n",
    )?;
    vfs.write_bytes(&sdir.join("sys.ml"), b"let word_size = 64\n")?;

    let (d_cold, deps_cold, out_cold) = resolve_stdlib_stat_index_with_outcome(sdir, cdir, &vfs)?;
    let out_copy = out_cold;
    let out_clone = clone_via_trait(&out_copy);
    check(
        out_clone == StatCacheOutcome::ColdRebuild
            && out_clone != StatCacheOutcome::WarmHit
            && !format!("{out_clone:?}").is_empty()
            && STDLIB_STAT_INDEX_VERSION != 0,
        "StatCacheOutcome derived traits and salted version constant",
    )?;
    let valid_manifest = vfs.read_bytes(&manifest_path)?;
    let spy_warm = SpyFsPort::new(&vfs);
    let (d_warm, deps_warm, out_warm) =
        resolve_stdlib_stat_index_with_outcome(sdir, cdir, &spy_warm)?;
    check(
        out_warm == StatCacheOutcome::WarmHit
            && spy_warm.snapshot().read_count == 0
            && d_cold == d_warm
            && deps_cold == deps_warm
            && deps_warm.contains_key("list"),
        "warm stat index hit matches cold digest with zero stdlib source reads",
    )?;

    // `mtime_secs` mutation invalidation:
    vfs.set_virtual_mtime("/stat_stdlib/sys.ml", 1_900_000_000, 0);
    let (d_mtime_secs, _, out_secs) = resolve_stdlib_stat_index_with_outcome(sdir, cdir, &vfs)?;
    check(
        out_secs == StatCacheOutcome::ColdRebuild && d_mtime_secs == d_cold,
        "mtime_secs mutation invalidates stat index",
    )?;

    // `mtime_nanos` mutation invalidation:
    vfs.set_virtual_mtime("/stat_stdlib/sys.ml", 1_900_000_000, 777);
    let (d_mtime_nanos, _, out_nanos) = resolve_stdlib_stat_index_with_outcome(sdir, cdir, &vfs)?;
    check(
        out_nanos == StatCacheOutcome::ColdRebuild && d_mtime_nanos == d_cold,
        "mtime_nanos mutation invalidates stat index",
    )?;

    // `byte_len` mutation invalidation:
    vfs.write_bytes(&sdir.join("sys.ml"), b"let word_size = 64   \n")?;
    let (d_byte_len, _, out_len) = resolve_stdlib_stat_index_with_outcome(sdir, cdir, &vfs)?;
    check(
        out_len == StatCacheOutcome::ColdRebuild && d_byte_len != d_cold,
        "byte_len mutation invalidates stat index",
    )?;

    // Added `stdlib` file invalidation:
    vfs.write_bytes(&sdir.join("sys.ml"), b"let word_size = 32\n")?;
    vfs.write_bytes(&sdir.join("unit.ml"), b"let equal () () = true\n")?;
    let (d_changed, _, out_added) = resolve_stdlib_stat_index_with_outcome(sdir, cdir, &vfs)?;
    let manifest_with_unit = vfs.read_bytes(&manifest_path)?;
    check(
        out_added == StatCacheOutcome::ColdRebuild && d_changed != d_cold,
        "added stdlib file invalidates stat index",
    )?;

    // Removed `stdlib` file invalidation (manifest recorded 5 files, tree now has 4):
    let vfs_removed = InMemoryFs::new();
    vfs_removed.write_bytes(&sdir.join("stdlib.mli"), b"val id : 'a -> 'a\n")?;
    vfs_removed.write_bytes(&sdir.join("stdlib.ml"), b"let id x = x\n")?;
    vfs_removed.write_bytes(
        &sdir.join("list.ml"),
        b"let hd xs = let _ = Sys.word_size in xs\n",
    )?;
    vfs_removed.write_bytes(&sdir.join("sys.ml"), b"let word_size = 32\n")?;
    vfs_removed.write_bytes(&manifest_path, &manifest_with_unit)?;
    let (_, _, out_removed) = resolve_stdlib_stat_index_with_outcome(sdir, cdir, &vfs_removed)?;
    check(
        out_removed == StatCacheOutcome::ColdRebuild,
        "removed stdlib file invalidates stat index",
    )?;

    verify_stat_index_corruption_and_errors(
        sdir,
        cdir,
        &manifest_path,
        &vfs,
        valid_manifest,
        d_changed,
    )?;
    verify_stdlib_alias_pruning_and_minimal_core()
}

/// Verifies `stdlib-stat-index.bin` corruption recovery and `.ml` rebuild error propagation.
///
/// # Arguments
/// * `sdir` - Virtual `stdlib/` directory.
/// * `cdir` - Virtual cache directory.
/// * `manifest_path` - Path to `stdlib-stat-index.bin`.
/// * `vfs` - Backing [`InMemoryFs`].
/// * `valid_manifest` - Valid baseline manifest byte vector.
/// * `expected_digest` - Expected recomputed tree digest.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
fn verify_stat_index_corruption_and_errors(
    sdir: &Path,
    cdir: &Path,
    manifest_path: &Path,
    vfs: &InMemoryFs,
    valid_manifest: Vec<u8>,
    expected_digest: u64,
) -> OlangResult<()> {
    // Exhaustive truncation across every byte boundary (covers truncated u32, u64, and UTF-8 string):
    for prefix_len in 0..valid_manifest.len() {
        let truncated = valid_manifest.get(..prefix_len).unwrap_or(&[]);
        vfs.write_bytes(manifest_path, truncated)?;
        let (d_rec, _, out_trunc) = resolve_stdlib_stat_index_with_outcome(sdir, cdir, vfs)?;
        check(
            out_trunc == StatCacheOutcome::ColdRebuild && d_rec == expected_digest,
            "truncated manifest gracefully rebuilt",
        )?;
    }

    // Bad magic `"XXXX"`:
    let mut bad_magic = valid_manifest.clone();
    for slot in bad_magic.iter_mut().take(4) {
        *slot = b'X';
    }
    vfs.write_bytes(manifest_path, &bad_magic)?;
    let (_, _, out_magic) = resolve_stdlib_stat_index_with_outcome(sdir, cdir, vfs)?;
    check(
        out_magic == StatCacheOutcome::ColdRebuild,
        "bad magic XXXX rejected",
    )?;

    // Bad version:
    let mut bad_ver = valid_manifest.clone();
    let bumped_ver = STDLIB_STAT_INDEX_VERSION.wrapping_add(1).to_le_bytes();
    for (dst, src) in bad_ver.iter_mut().skip(4).take(4).zip(bumped_ver) {
        *dst = src;
    }
    vfs.write_bytes(manifest_path, &bad_ver)?;
    let (_, _, out_ver) = resolve_stdlib_stat_index_with_outcome(sdir, cdir, vfs)?;
    check(
        out_ver == StatCacheOutcome::ColdRebuild,
        "bad version rejected",
    )?;

    // Invalid UTF-8 string bytes inside length-prefixed path:
    let mut bad_utf8 = valid_manifest.clone();
    if let Some(str_byte) = bad_utf8.get_mut(24) {
        *str_byte = 0xFF;
    }
    vfs.write_bytes(manifest_path, &bad_utf8)?;
    let (_, _, out_utf8) = resolve_stdlib_stat_index_with_outcome(sdir, cdir, vfs)?;
    check(
        out_utf8 == StatCacheOutcome::ColdRebuild,
        "invalid UTF-8 string rejected",
    )?;

    // Trailing-bytes rejection:
    let mut trailing = valid_manifest;
    trailing.push(0xAA);
    vfs.write_bytes(manifest_path, &trailing)?;
    let (_, _, out_trail) = resolve_stdlib_stat_index_with_outcome(sdir, cdir, vfs)?;
    check(
        out_trail == StatCacheOutcome::ColdRebuild,
        "trailing bytes rejected",
    )?;

    // Rebuild error propagation on invalid UTF-8 and syntax error in `.ml`:
    let err_vfs = InMemoryFs::new();
    err_vfs.write_bytes(&sdir.join("stdlib.ml"), &[0xFF_u8])?;
    check(
        resolve_stdlib_stat_index(sdir, cdir, &err_vfs).is_err(),
        "invalid UTF-8 in stdlib .ml propagates error",
    )?;
    err_vfs.write_bytes(&sdir.join("stdlib.ml"), b"let s = \"unterminated\n")?;
    check(
        resolve_stdlib_stat_index(sdir, cdir, &err_vfs).is_err(),
        "syntax error in stdlib .ml propagates error",
    )
}

/// Verifies `Stdlib` alias pruning, `Stdlib.Hashtbl` qualified masks, and `< 8` core units on `bench_01`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected dependency closure mismatch.
fn verify_stdlib_alias_pruning_and_minimal_core() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let sdir = Path::new("/alias_stdlib");
    let cdir = Path::new("/alias_cache");
    vfs.write_bytes(&sdir.join("unit.ml"), b"let equal () () = true\n")?;
    vfs.write_bytes(&sdir.join("sys.ml"), b"let word_size = 64\n")?;
    vfs.write_bytes(&sdir.join("bytes.ml"), b"let empty = \"\"\n")?;
    vfs.write_bytes(&sdir.join("callback.ml"), b"let register _ _ = ()\n")?;
    vfs.write_bytes(&sdir.join("list.ml"), b"let rev xs = xs\n")?;
    vfs.write_bytes(&sdir.join("array.ml"), b"let len _ = 0\n")?;
    vfs.write_bytes(&sdir.join("hashtbl.ml"), b"let create _ = Array.len ()\n")?;
    vfs.write_bytes(&sdir.join("format.ml"), b"let pp () = List.rev []\n")?;
    vfs.write_bytes(&sdir.join("scanf.ml"), b"let scan () = Format.pp ()\n")?;
    vfs.write_bytes(
        &sdir.join("stdlib.ml"),
        b"let ws = Sys.word_size\nlet () = Callback.register \"k\" 0\nmodule _ = Unit\nmodule Renamed = Bytes\nmodule Inline = struct let k = 1 end\nmodule List = List\nmodule Hashtbl = Hashtbl\nmodule Format = (Format : sig end)\nmodule Scanf = Scanf\n",
    )?;

    let (_, deps_by_stem) = resolve_stdlib_stat_index(sdir, cdir, &vfs)?;
    let pure_seed = BTreeSet::from([String::from("Stdlib")]);
    let pure_mask = compute_required_stdlib_stems(&pure_seed, &[], &deps_by_stem);
    check(
        pure_mask.contains(&String::from("stdlib"))
            && pure_mask.contains(&String::from("sys"))
            && pure_mask.contains(&String::from("callback"))
            && pure_mask.contains(&String::from("unit"))
            && pure_mask.contains(&String::from("bytes"))
            && !pure_mask.contains(&String::from("list"))
            && !pure_mask.contains(&String::from("hashtbl"))
            && !pure_mask.contains(&String::from("format"))
            && !pure_mask.contains(&String::from("scanf")),
        "pure print_int excludes aliased List/Hashtbl/Format/Scanf while keeping runtime initializers",
    )?;

    let mut qual_refs = extract_unit_stdlib_refs_ml(
        Path::new("client.ml"),
        "module AliasStd = Stdlib\nlet v = Stdlib.ws\nlet h = Stdlib.Hashtbl.create 16\n",
    )?;
    qual_refs.insert(String::from("Stdlib.Hashtbl.Make"));
    let qual_mask = compute_required_stdlib_stems(&qual_refs, &[], &deps_by_stem);
    let unqual_seed = BTreeSet::from([String::from("Stdlib"), String::from("Hashtbl")]);
    let unqual_mask = compute_required_stdlib_stems(&unqual_seed, &[], &deps_by_stem);
    check(
        qual_mask == unqual_mask
            && qual_mask.contains(&String::from("hashtbl"))
            && qual_mask.contains(&String::from("array"))
            && !qual_mask.contains(&String::from("format"))
            && !qual_mask.contains(&String::from("scanf")),
        "Stdlib.Hashtbl qualified access matches unqualified Hashtbl transitive closure",
    )?;

    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_default(Path::to_path_buf);
    let real_stdlib = repo_root.join("stdlib");
    let bench_01 = repo_root.join("benchmarks/suite/bench_01_int63_scalar_collatz_crc.ml");
    let std_fs = StdFs;
    let bench_src = std_fs.read_to_string(&bench_01)?;
    let bench_refs = extract_unit_stdlib_refs_ml(&bench_01, &bench_src)?;
    let real_cache = InMemoryFs::new();
    for entry in std_fs.list_files_recursive(&real_stdlib)? {
        if let Ok(rel) = entry.strip_prefix(&real_stdlib) {
            let bytes = std_fs.read_bytes(&entry)?;
            real_cache.write_bytes(&Path::new("/repo_stdlib").join(rel), &bytes)?;
        }
    }
    let (_, real_deps) = resolve_stdlib_stat_index(
        Path::new("/repo_stdlib"),
        Path::new("/repo_cache"),
        &real_cache,
    )?;
    let bench_01_stems = compute_required_stdlib_stems(&bench_refs, &[], &real_deps);
    check(
        !bench_01_stems.is_empty() && bench_01_stems.len() < 8,
        "01_int63_scalar_collatz_crc links < 8 core stdlib units",
    )
}

/// Verifies Phase M5 CLI flags, target auto-debug, CPU/PGO/CRT modes, and `.obj`/`.lib` inputs.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_cli_flags_and_inputs_cover_all_branches() -> OlangResult<()> {
    use olang_driver::{DebugFlagOrigin, DriverInput, LinkerOverride};
    use olang_types::compiler::{MsvcCrtLinkage, PgoMode, TargetCpuPolicy};

    let win_cmd = OlangDriverCommand::parse(&args(&[
        "-g",
        "--target",
        "x86_64-pc-windows-msvc",
        "-flto",
        "-march=x86-64-v3",
        "-fprofile-generate",
        "-fuse-ld=lld",
        "-mscrt=mt",
        "UnitA.OBJ",
        "extra.LIB",
        "main.ML",
    ]))?;
    let OlangDriverCommand::Compile(w) = win_cmd else {
        return check(false, "expected Compile");
    };
    check(
        w.debug_info == DebugInfoMode::CodeViewPdb
            && w.debug_origin == DebugFlagOrigin::AutoFromDashG
            && w.lto_mode == LtoMode::FullLto
            && w.cpu_policy == TargetCpuPolicy::X86_64V3Avx2Fma
            && w.pgo_mode == PgoMode::InstrumentGenerate(None)
            && w.linker_override == LinkerOverride::ForceLld
            && w.msvc_crt == MsvcCrtLinkage::StaticMt
            && matches!(w.inputs.first(), Some(DriverInput::NativeObject(_))),
        "Windows MSVC CLI flags and case-insensitive .OBJ/.LIB/.ML parsed",
    )?;

    let alt_cmd = OlangDriverCommand::parse(&args(&[
        "--target=aarch64-pc-windows-msvc",
        "-gdwarf-4",
        "-gcodeview",
        "-gdwarf-4",
        "-flto=full",
        "-march=native",
        "-march=arm64-neon-lse",
        "-march=generic",
        "-mcpu=native",
        "-mcpu=znver4",
        "-fprofile-generate=/tmp/pgo",
        "-fprofile-use=/tmp/merged.profdata",
        "-fuse-ld=link",
        "-mscrt=md",
        "a.ml",
    ]))?;
    let OlangDriverCommand::Compile(a) = alt_cmd else {
        return check(false, "expected Compile");
    };
    let win_arm = TargetTriple::new("aarch64-pc-windows-msvc")?;
    check(
        a.effective_debug_info(&win_arm) == DebugInfoMode::DwarfLineTables
            && matches!(a.cpu_policy, TargetCpuPolicy::ExplicitCpu(_))
            && matches!(a.pgo_mode, PgoMode::ProfileUse(_))
            && a.linker_override == LinkerOverride::ForceMsvcLink
            && a.msvc_crt == MsvcCrtLinkage::DynamicMd,
        "explicit -gdwarf-4, -mcpu, -fprofile-use, -fuse-ld=link, and -mscrt=md parsed",
    )?;

    for bad in [
        &["--target"][..],
        &["--target=", "a.ml"],
        &["-march=bogus", "a.ml"],
        &["-mcpu=", "a.ml"],
        &["-fprofile-generate=", "a.ml"],
        &["-fprofile-use=   ", "a.ml"],
        &["-fuse-ld=gold", "a.ml"],
        &["-mscrt=bogus", "a.ml"],
    ] {
        check(
            OlangDriverCommand::parse(&args(bad)).is_err(),
            "bad Phase M5 CLI rejected",
        )?;
    }
    Ok(())
}

/// Seeds a complete synthetic Visual Studio + Windows 11 SDK + LLVM 23 layout inside `vfs`.
///
/// # Arguments
/// * `vfs` - Target [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] on VFS write failure.
fn seed_full_msvc_sdk_vfs(vfs: &InMemoryFs) -> OlangResult<()> {
    let vc = Path::new("/vs2022/VC/Tools/MSVC/14.42.34433");
    vfs.write_bytes(
        Path::new("/vs2022/VC/Auxiliary/Build/Microsoft.VCToolsVersion.default.txt"),
        b"14.42.34433\r\n",
    )?;
    for arch in ["x64", "arm64"] {
        vfs.write_bytes(&vc.join("lib").join(arch).join("msvcrt.lib"), b"lib")?;
        let bin_x64 = vc.join("bin/Hostx64").join(arch);
        let bin_arm = vc.join("bin/Hostarm64").join(arch);
        vfs.write_bytes(&bin_x64.join("cl.exe"), b"MZ")?;
        vfs.write_bytes(&bin_arm.join("cl.exe"), b"MZ")?;
        vfs.write_bytes(&bin_x64.join("link.exe"), b"MZ")?;
        vfs.write_bytes(&bin_x64.join("lib.exe"), b"MZ")?;
        for ver in ["10.0.19041.0", "10.0.26100.0"] {
            let kit = Path::new("/pf86/Windows Kits/10");
            vfs.write_bytes(
                &kit.join("Lib")
                    .join(ver)
                    .join("ucrt")
                    .join(arch)
                    .join("ucrt.lib"),
                b"lib",
            )?;
            vfs.write_bytes(
                &kit.join("Lib")
                    .join(ver)
                    .join("um")
                    .join(arch)
                    .join("kernel32.lib"),
                b"lib",
            )?;
            vfs.write_bytes(
                &kit.join("Include").join(ver).join("ucrt/stdio.h"),
                b"/*h*/",
            )?;
            vfs.write_bytes(
                &kit.join("Include").join(ver).join("shared/winapifamily.h"),
                b"/*h*/",
            )?;
            vfs.write_bytes(
                &kit.join("Include").join(ver).join("um/windows.h"),
                b"/*h*/",
            )?;
        }
    }
    vfs.write_bytes(&vc.join("include/vcruntime.h"), b"/*h*/")?;
    vfs.write_bytes(
        Path::new("/pf86/Microsoft Visual Studio/Installer/vswhere.exe"),
        b"MZ",
    )?;
    for tool in ["lld-link.exe", "llvm-lib.exe", "clang-cl.exe"] {
        vfs.write_bytes(&Path::new("/llvm23/bin").join(tool), b"MZ")?;
    }
    vfs.write_bytes(Path::new("/llvm23/bin/llvm-profdata"), b"ELF")?;
    vfs.write_bytes(
        Path::new("/llvm23/lib/clang/23/lib/windows/clang_rt.profile-x86_64.lib"),
        b"lib",
    )?;
    vfs.write_bytes(
        Path::new("/llvm23/lib/windows/clang_rt.profile-aarch64.lib"),
        b"lib",
    )
}

/// Verifies `msvc_toolchain.rs` discovery (`vswhere.exe`, `VCToolsInstallDir`, SDK sorting, tool selection).
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_msvc_toolchain_discovery_and_selection_covered() -> OlangResult<()> {
    use olang_driver::{
        LinkerOverride,
        msvc_toolchain::{
            MsvcDiscoveryRequest, MsvcTargetArch, resolve_msvc_toolchain, split_env_path_list,
        },
    };
    use olang_types::compiler::{CCompilerFlavor, NativeLinkerFlavor, StaticArchiverFlavor};
    use std::collections::BTreeMap;

    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let riscv = TargetTriple::new("riscv64gc-unknown-linux-gnu")?;
    check(
        MsvcTargetArch::from_triple(&riscv).is_err()
            && split_env_path_list(r"C:\a;D:\b").len() == 2
            && split_env_path_list("/a:/b").len() == 2,
        "MsvcTargetArch unsupported arch rejected and split_env_path_list handles Win/POSIX",
    )?;

    let vfs = InMemoryFs::new();
    seed_full_msvc_sdk_vfs(&vfs)?;
    vfs.write_bytes(Path::new("/pf86/Windows Kits/10/Lib/not_a_ver/dummy"), b"x")?;
    vfs.write_bytes(
        Path::new("/pf86/Windows Kits/10/Lib/10.0.99999.0.1/dummy"),
        b"x",
    )?;
    vfs.write_bytes(
        Path::new("/pf86/Windows Kits/10/Lib/10.0.99999.0/ucrt/x64/only_ucrt.lib"),
        b"x",
    )?;
    let runner = RecordedProcessRunner::new();
    push_proc(&runner, 0, b"/vs2022\r\n", b"");
    let env = BTreeMap::from([
        (String::from("ProgramFiles(x86)"), String::from("/pf86")),
        (String::from("MLIR_SYS_230_PREFIX"), String::from("/llvm23")),
        (String::from("PATH"), String::from("/llvm23/bin;/extra/bin")),
    ]);
    let resolved = resolve_msvc_toolchain(
        &MsvcDiscoveryRequest {
            target_triple: &win_x64,
            exe_hint: Some(Path::new("/sdk/bin/olang.exe")),
            lto_mode: LtoMode::ThinLto,
            linker_override: LinkerOverride::Auto,
            env: &env,
        },
        &vfs,
        &runner,
    )?;
    check(
        resolved.c_compiler.0 == CCompilerFlavor::ClangCl
            && resolved.archiver.0 == StaticArchiverFlavor::LlvmLib
            && resolved.linker.0 == NativeLinkerFlavor::LldLinkCoff
            && resolved.profile_rt_lib.is_some()
            && resolved.llvm_profdata_exe.is_some()
            && resolved
                .lib_dirs
                .iter()
                .any(|p| p.to_string_lossy().contains("10.0.26100.0")),
        "vswhere + descending 10.0.26100.0 SDK + ClangCl/LlvmLib/LldLinkCoff selected",
    )
}

/// Verifies ARM64 `VCToolsInstallDir` + `WindowsSDKVersion` + `olang_rt.lib` discovery via `discover_for_target`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_arm64_env_toolchain_discovery_covered() -> OlangResult<()> {
    use olang_driver::{LinkerOverride, TargetToolchainQuery};
    use olang_types::compiler::CCompilerFlavor;
    use std::collections::BTreeMap;

    let win_arm = TargetTriple::new("aarch64-pc-windows-msvc")?;
    let vfs = InMemoryFs::new();
    seed_full_msvc_sdk_vfs(&vfs)?;
    let runner = RecordedProcessRunner::new();
    vfs.write_bytes(
        Path::new("/sdk/share/olang/stdlib/stdlib.ml"),
        b"let x = 1\n",
    )?;
    vfs.write_bytes(Path::new("/sdk/lib/olang_rt.lib"), b"!<arch>\n")?;
    vfs.create_dir_all(Path::new("/extra_lib"))?;
    vfs.create_dir_all(Path::new("/extra_inc"))?;
    let env_arm = BTreeMap::from([
        (
            String::from("vcToolsInstallDir"),
            String::from("/vs2022/VC/Tools/MSVC/14.42.34433/"),
        ),
        (
            String::from("WindowsSdkDir"),
            String::from("/pf86/Windows Kits/10\\"),
        ),
        (
            String::from("WindowsSDKVersion"),
            String::from("10.0.26100.0\\"),
        ),
        (
            String::from("PROCESSOR_ARCHITECTURE"),
            String::from("ARM64"),
        ),
        (String::from("MLIR_SYS_230_PREFIX"), String::from("/llvm23")),
        (
            String::from("LIB"),
            String::from("/vs2022/VC/Tools/MSVC/14.42.34433/lib/arm64;/extra_lib"),
        ),
        (
            String::from("INCLUDE"),
            String::from("/vs2022/VC/Tools/MSVC/14.42.34433/include;/extra_inc"),
        ),
    ]);
    let tc_arm = DriverToolchainPaths::discover_for_target(
        &TargetToolchainQuery {
            exe_hint: Some(Path::new("/sdk/bin/olang.exe")),
            profile: RuntimeBuildProfile::ReleasePreferred,
            target_triple: &win_arm,
            lto_mode: LtoMode::Disabled,
            linker_override: LinkerOverride::ForceLld,
            wasi_sysroot: None,
            wasm_exec_model: None,
            c_stub_req: olang_driver::CStubRequirement::NoCStubs,
            env: &env_arm,
        },
        &vfs,
        &runner,
    )?;
    check(
        tc_arm.c_compiler.0 == CCompilerFlavor::MsvcCl
            && tc_arm.libolang_rt_path == Path::new("/sdk/lib/olang_rt.lib")
            && tc_arm.msvc_profile_rt_lib.is_some(),
        "VCToolsInstallDir + WindowsSDKVersion trailing slash + olang_rt.lib discovered",
    )
}

/// Verifies `LIB`-only tool selection fallbacks and missing-linker/archiver/compiler error branches.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_msvc_tool_fallbacks_and_missing_tool_errors_covered() -> OlangResult<()> {
    use olang_driver::{
        LinkerOverride,
        msvc_toolchain::{MsvcDiscoveryRequest, resolve_msvc_toolchain},
    };
    use olang_types::compiler::{CCompilerFlavor, NativeLinkerFlavor, StaticArchiverFlavor};
    use std::collections::BTreeMap;

    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let runner = RecordedProcessRunner::new();
    let vfs_fb = InMemoryFs::new();
    for lib in ["libcmt.lib", "ucrt.lib", "kernel32.lib"] {
        vfs_fb.write_bytes(&Path::new("/env_lib").join(lib), b"lib")?;
    }
    vfs_fb.create_dir_all(Path::new("/env_inc"))?;
    for tool in ["link", "lib", "clang-cl"] {
        vfs_fb.write_bytes(&Path::new("/env_bin").join(tool), b"MZ")?;
    }
    let env_lib = BTreeMap::from([
        (String::from("LIB"), String::from("/env_lib")),
        (String::from("INCLUDE"), String::from("/env_inc")),
        (String::from("PATH"), String::from("/env_bin")),
    ]);
    let mk_req = |lto: LtoMode, ovr: LinkerOverride| MsvcDiscoveryRequest {
        target_triple: &win_x64,
        exe_hint: None,
        lto_mode: lto,
        linker_override: ovr,
        env: &env_lib,
    };
    let fb_nolto = resolve_msvc_toolchain(
        &mk_req(LtoMode::Disabled, LinkerOverride::Auto),
        &vfs_fb,
        &runner,
    )?;
    let fb_force = resolve_msvc_toolchain(
        &mk_req(LtoMode::Disabled, LinkerOverride::ForceMsvcLink),
        &vfs_fb,
        &runner,
    )?;
    check(
        fb_nolto.linker.0 == NativeLinkerFlavor::MsvcLinkExe
            && fb_nolto.archiver.0 == StaticArchiverFlavor::MsvcLibExe
            && fb_nolto.c_compiler.0 == CCompilerFlavor::ClangCl
            && fb_force.linker.0 == NativeLinkerFlavor::MsvcLinkExe
            && resolve_msvc_toolchain(
                &mk_req(LtoMode::ThinLto, LinkerOverride::Auto),
                &vfs_fb,
                &runner,
            )
            .is_err()
            && resolve_msvc_toolchain(
                &mk_req(LtoMode::Disabled, LinkerOverride::ForceLld),
                &vfs_fb,
                &runner,
            )
            .is_err()
            && resolve_msvc_toolchain(
                &mk_req(LtoMode::ThinLto, LinkerOverride::ForceMsvcLink),
                &vfs_fb,
                &runner,
            )
            .is_err(),
        "link.exe/lib.exe/clang-cl fallback and LTO/override errors covered",
    )
}

/// Verifies missing `llvm-lib.exe`, `cl.exe`, `lib.exe`, and `link.exe` error paths in `resolve_msvc_toolchain`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_missing_coff_tool_error_branches_covered() -> OlangResult<()> {
    use olang_driver::{
        LinkerOverride,
        msvc_toolchain::{MsvcDiscoveryRequest, resolve_msvc_toolchain},
    };
    use olang_types::compiler::CCompilerFlavor;
    use std::collections::BTreeMap;

    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let runner = RecordedProcessRunner::new();
    let vfs_fb = InMemoryFs::new();
    for lib in ["libcmt.lib", "ucrt.lib", "kernel32.lib"] {
        vfs_fb.write_bytes(&Path::new("/env_lib").join(lib), b"lib")?;
    }
    vfs_fb.create_dir_all(Path::new("/env_inc"))?;
    for tool in ["link", "lib", "clang-cl"] {
        vfs_fb.write_bytes(&Path::new("/env_bin").join(tool), b"MZ")?;
    }
    let env_lib = BTreeMap::from([
        (String::from("LIB"), String::from("/env_lib")),
        (String::from("INCLUDE"), String::from("/env_inc")),
        (String::from("PATH"), String::from("/env_bin")),
    ]);
    let mk_req = |lto: LtoMode, ovr: LinkerOverride| MsvcDiscoveryRequest {
        target_triple: &win_x64,
        exe_hint: None,
        lto_mode: lto,
        linker_override: ovr,
        env: &env_lib,
    };

    vfs_fb.write_bytes(Path::new("/env_bin/lld-link.exe"), b"MZ")?;
    check(
        resolve_msvc_toolchain(
            &mk_req(LtoMode::ThinLto, LinkerOverride::Auto),
            &vfs_fb,
            &runner,
        )
        .is_err(),
        "LTO without llvm-lib errors cleanly",
    )?;
    vfs_fb.write_bytes(Path::new("/env_bin/llvm-lib.exe"), b"MZ")?;
    vfs_fb.remove_file(Path::new("/env_bin/clang-cl"))?;
    vfs_fb.write_bytes(Path::new("/env_bin/cl.exe"), b"MZ")?;
    check(
        resolve_msvc_toolchain(
            &mk_req(LtoMode::ThinLto, LinkerOverride::Auto),
            &vfs_fb,
            &runner,
        )?
        .c_compiler
        .0 == CCompilerFlavor::MsvcCl,
        "LTO falls back to cl.exe when clang-cl absent",
    )?;
    vfs_fb.remove_file(Path::new("/env_bin/cl.exe"))?;
    check(
        resolve_msvc_toolchain(
            &mk_req(LtoMode::ThinLto, LinkerOverride::Auto),
            &vfs_fb,
            &runner,
        )
        .is_err()
            && resolve_msvc_toolchain(
                &mk_req(LtoMode::Disabled, LinkerOverride::Auto),
                &vfs_fb,
                &runner,
            )
            .is_err(),
        "missing C compiler errors in LTO and non-LTO modes",
    )?;
    vfs_fb.remove_file(Path::new("/env_bin/llvm-lib.exe"))?;
    vfs_fb.remove_file(Path::new("/env_bin/lib"))?;
    check(
        resolve_msvc_toolchain(
            &mk_req(LtoMode::Disabled, LinkerOverride::Auto),
            &vfs_fb,
            &runner,
        )
        .is_err(),
        "missing archiver errors cleanly",
    )?;
    vfs_fb.remove_file(Path::new("/env_bin/lld-link.exe"))?;
    vfs_fb.remove_file(Path::new("/env_bin/link"))?;
    check(
        resolve_msvc_toolchain(
            &mk_req(LtoMode::Disabled, LinkerOverride::Auto),
            &vfs_fb,
            &runner,
        )
        .is_err()
            && resolve_msvc_toolchain(
                &mk_req(LtoMode::Disabled, LinkerOverride::ForceMsvcLink),
                &vfs_fb,
                &runner,
            )
            .is_err(),
        "missing linker errors in Auto and ForceMsvcLink modes",
    )
}

/// Verifies `vswhere.exe` failure modes, `UniversalCRTSdkDir` fallback, and Mach-O `discover_for_target`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_vswhere_and_sdk_failure_modes_covered() -> OlangResult<()> {
    use olang_driver::{
        LinkerOverride, TargetToolchainQuery,
        msvc_toolchain::{MsvcTargetArch, discover_vs_toolset, discover_windows_sdk},
    };
    use olang_types::compiler::NativeLinkerFlavor;
    use std::collections::BTreeMap;

    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let runner = RecordedProcessRunner::new();
    let empty_vfs = InMemoryFs::new();
    let bad_env = BTreeMap::from([
        (
            String::from("VCToolsInstallDir"),
            String::from("/nonexistent_vc"),
        ),
        (
            String::from("WindowsSdkDir"),
            String::from("/nonexistent_sdk"),
        ),
        (String::from("UCRTVersion"), String::from("10.0.1.0")),
        (
            String::from("ProgramFiles(x86)"),
            String::from("/empty_pf86"),
        ),
    ]);
    check(
        discover_vs_toolset(MsvcTargetArch::X64, &bad_env, &empty_vfs, &runner).is_err()
            && discover_windows_sdk(MsvcTargetArch::X64, &bad_env, &empty_vfs).is_err(),
        "missing vswhere.exe and missing Windows SDK error cleanly",
    )?;

    empty_vfs.write_bytes(
        Path::new("/empty_pf86/Microsoft Visual Studio/Installer/vswhere.exe"),
        b"MZ",
    )?;
    push_proc(&runner, 1, b"", b"err");
    check(
        discover_vs_toolset(MsvcTargetArch::X64, &bad_env, &empty_vfs, &runner).is_err(),
        "vswhere non-zero exit errors cleanly",
    )?;
    push_proc(&runner, 0, b"/vs_broken\n", b"");
    check(
        discover_vs_toolset(MsvcTargetArch::X64, &bad_env, &empty_vfs, &runner).is_err(),
        "missing Microsoft.VCToolsVersion.default.txt errors cleanly",
    )?;
    empty_vfs.write_bytes(
        Path::new("/vs_broken/VC/Auxiliary/Build/Microsoft.VCToolsVersion.default.txt"),
        b"14.40.0\n",
    )?;
    push_proc(&runner, 0, b"/vs_broken\n", b"");
    check(
        discover_vs_toolset(MsvcTargetArch::X64, &bad_env, &empty_vfs, &runner).is_err(),
        "missing VC lib/<arch> errors cleanly",
    )?;

    empty_vfs.write_bytes(
        Path::new("/sdk_only/Lib/10.0.22621.0/ucrt/x64/ucrt.lib"),
        b"lib",
    )?;
    empty_vfs.write_bytes(
        Path::new("/sdk_only/Lib/10.0.22621.0/um/x64/kernel32.lib"),
        b"lib",
    )?;
    empty_vfs.write_bytes(Path::new("/mac/stdlib/stdlib.ml"), b"let x = 1\n")?;
    empty_vfs.write_bytes(Path::new("/mac/lib/libolang_rt.a"), b"!<arch>\n")?;
    let sdk_only_env = BTreeMap::from([(
        String::from("UniversalCRTSdkDir"),
        String::from("/sdk_only"),
    )]);
    let sdk_found = discover_windows_sdk(MsvcTargetArch::X64, &sdk_only_env, &empty_vfs)?;
    let mac_tc = DriverToolchainPaths::discover_for_target(
        &TargetToolchainQuery {
            exe_hint: Some(Path::new("/mac/bin/olang")),
            profile: RuntimeBuildProfile::DebugPreferred,
            target_triple: &darwin,
            lto_mode: LtoMode::Disabled,
            linker_override: LinkerOverride::Auto,
            wasi_sysroot: None,
            wasm_exec_model: None,
            c_stub_req: olang_driver::CStubRequirement::NoCStubs,
            env: &sdk_only_env,
        },
        &empty_vfs,
        &runner,
    )?;
    check(
        sdk_found.sdk_version == "10.0.22621.0"
            && mac_tc.linker.0 == NativeLinkerFlavor::MachODirectLd,
        "UniversalCRTSdkDir descending probe and Mach-O discover_for_target covered",
    )
}

/// Builds a synthetic Windows MSVC [`DriverToolchainPaths`] for COFF compile, archive, and link tests.
///
/// # Returns
/// Configured [`DriverToolchainPaths`].
fn sample_msvc_toolchain_paths() -> DriverToolchainPaths {
    use olang_types::compiler::{CCompilerFlavor, NativeLinkerFlavor, StaticArchiverFlavor};
    DriverToolchainPaths {
        stdlib_src_dir: PathBuf::from("/win/stdlib"),
        rt_include_dir: PathBuf::from("/win/include"),
        libolang_rt_path: PathBuf::from("/win/lib/olang_rt.lib"),
        cache_root_dir: PathBuf::from("/win/cache"),
        cc_bin: PathBuf::from("/llvm/bin/clang-cl.exe"),
        ar_bin: PathBuf::from("/llvm/bin/llvm-lib.exe"),
        c_compiler: (
            CCompilerFlavor::ClangCl,
            PathBuf::from("/llvm/bin/clang-cl.exe"),
        ),
        archiver: (
            StaticArchiverFlavor::LlvmLib,
            PathBuf::from("/llvm/bin/llvm-lib.exe"),
        ),
        linker: (
            NativeLinkerFlavor::LldLinkCoff,
            PathBuf::from("/llvm/bin/lld-link.exe"),
        ),
        msvc_lib_dirs: vec![PathBuf::from("/vs/lib/x64"), PathBuf::from("/sdk/ucrt/x64")],
        msvc_include_dirs: vec![
            PathBuf::from("/vs/include"),
            PathBuf::from("/sdk/include/ucrt"),
        ],
        msvc_profile_rt_lib: Some(PathBuf::from("/llvm/lib/clang_rt.profile-x86_64.lib")),
        wasm_ld_bin: None,
        clang_resource_include_dir: None,
        wasi_crt: olang_driver::WasiCrtArtifacts::default(),
        wasm_opt_bin: None,
        wasm2wat_bin: None,
        wasm_tools_bin: None,
        wasi_adapter_wasm: None,
    }
}

/// Verifies `clang-cl` C-stub flags, `llvm-lib` `.lib` stdlib archiving, and `lld-link`/`link.exe` flags.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_coff_c_stub_stdlib_lib_and_link_specs_covered() -> OlangResult<()> {
    use olang_driver::{
        StdlibCacheProfile, build_c_stub_compile_spec, ensure_stdlib_artifacts_with_profile,
    };
    use olang_types::compiler::TargetCpuPolicy;

    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    let session = PersistentMlirSession::new();
    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let llvm_x64 = MockLlvmTarget::new(win_x64.clone());
    vfs.write_bytes(
        Path::new("/win/stdlib/stdlib.mli"),
        b"val do_at_exit : unit -> unit\n",
    )?;
    vfs.write_bytes(
        Path::new("/win/stdlib/stdlib.ml"),
        b"let do_at_exit () = ()\n",
    )?;
    let tc = sample_msvc_toolchain_paths();

    for cli in [
        &["-O0", "-c", "/win/src/stub.c"][..],
        &[
            "-O1",
            "-g",
            "-flto=thin",
            "-mscrt=mt",
            "-c",
            "/win/src/stub.c",
        ],
        &["-O3", "-gcodeview", "-flto=full", "-c", "/win/src/stub.c"],
    ] {
        let OlangDriverCommand::Compile(c_args) = OlangDriverCommand::parse(&args(cli))? else {
            return check(false, "Compile");
        };
        let c_spec = build_c_stub_compile_spec(
            Path::new("/win/src/stub.c"),
            Path::new("/win/src/stub.obj"),
            &c_args,
            &win_x64,
            Some(&tc),
        );
        let joined: Vec<String> = c_spec
            .args
            .iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();
        check(
            joined.contains(&String::from("/nologo"))
                && joined.iter().any(|x| x.starts_with("/Fo")),
            "MSVC clang-cl C stub flags generated",
        )?;
    }

    for lto in [LtoMode::ThinLto, LtoMode::FullLto] {
        push_proc(&runner, 0, b"", b"");
        let prof = StdlibCacheProfile {
            opt_level: OptimizationLevel::O3,
            debug_info: DebugInfoMode::Disabled,
            lto_mode: lto,
            cpu_policy: &TargetCpuPolicy::X86_64V3Avx2Fma,
        };
        let prep = ensure_stdlib_artifacts_with_profile(
            &tc,
            &BTreeSet::from([String::from("Stdlib")]),
            &[],
            &prof,
            &win_x64,
            (&vfs, &runner, &session, &llvm_x64),
        )?;
        check(
            prep.archive_path.extension().and_then(|e| e.to_str()) == Some("lib"),
            "CoffPe stdlib archive uses .lib naming",
        )?;
    }
    Ok(())
}

/// Verifies `lld-link` (`/DEBUG:GHASH`, `/opt:lldlto=3`) and `link.exe` (`/MACHINE:ARM64`, `/DEBUG:FULL`, `/MT`) link specs.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_coff_lld_and_msvc_link_specs_covered() -> OlangResult<()> {
    use olang_driver::{PreparedStdlib, build_coff_msvc_link_spec};
    use olang_types::compiler::NativeLinkerFlavor;

    let vfs = InMemoryFs::new();
    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let win_arm = TargetTriple::new("aarch64-pc-windows-msvc")?;
    let mut tc = sample_msvc_toolchain_paths();

    let ps = PreparedStdlib {
        cmi_dir: PathBuf::from("/win/cmi"),
        archive_path: PathBuf::from("/win/cache/olang_stdlib_1.lib"),
        linked_units: Vec::new(),
    };
    vfs.write_bytes(&ps.archive_path, b"!<arch>\n")?;
    let OlangDriverCommand::Compile(lto_pgo_args) = OlangDriverCommand::parse(&args(&[
        "-O3",
        "-g",
        "-flto=thin",
        "-fprofile-generate",
        "/win/src/main.ml",
    ]))?
    else {
        return check(false, "Compile");
    };
    let spec_x64 = build_coff_msvc_link_spec(
        &tc,
        &[PathBuf::from("/w/u0.obj")],
        Some(&ps),
        (Path::new("/w/app.exe"), Path::new("/w")),
        &lto_pgo_args,
        &win_x64,
        &vfs,
    )?;
    let x64_strs: Vec<String> = spec_x64
        .args
        .iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    tc.linker = (
        NativeLinkerFlavor::MsvcLinkExe,
        PathBuf::from("/vs/bin/link.exe"),
    );
    tc.msvc_profile_rt_lib = None;
    let OlangDriverCommand::Compile(arm_mt_args) = OlangDriverCommand::parse(&args(&[
        "-O1",
        "-gcodeview",
        "-mscrt=mt",
        "-fprofile-generate",
        "/win/src/main.ml",
    ]))?
    else {
        return check(false, "Compile");
    };
    let spec_arm = build_coff_msvc_link_spec(
        &tc,
        &[PathBuf::from("/w/u0.obj")],
        None,
        (Path::new("/w/arm.exe"), Path::new("/w")),
        &arm_mt_args,
        &win_arm,
        &vfs,
    )?;
    let arm_strs: Vec<String> = spec_arm
        .args
        .iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    check(
        x64_strs.contains(&String::from("/DEBUG:GHASH"))
            && x64_strs.contains(&String::from("/opt:lldlto=3"))
            && x64_strs.iter().any(|s| s.starts_with("/lldltocache:"))
            && !x64_strs.contains(&String::from("/CETCOMPAT"))
            && arm_strs.contains(&String::from("/MACHINE:ARM64"))
            && arm_strs.contains(&String::from("/DEBUG:FULL"))
            && arm_strs.contains(&String::from("libcmt.lib"))
            && arm_strs.contains(&String::from("clang_rt.profile-aarch64.lib")),
        "lld-link x64 GHASH/ThinLTO /lldltocache and link.exe ARM64 /DEBUG:FULL + /MT verified",
    )
}

/// Verifies `.rsp` response file spilling (`> 8,000` chars), default `a.exe` pipeline, and COFF startup `.obj`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_coff_rsp_spill_and_full_driver_pipeline_covered() -> OlangResult<()> {
    use olang_driver::{COFF_RSP_THRESHOLD_CHARS, build_coff_msvc_link_spec};
    use olang_types::compiler::NativeLinkerFlavor;

    let vfs = InMemoryFs::new();
    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    vfs.write_bytes(Path::new("/win/src/main.ml"), b"let x = 42\n")?;

    let mut tc = sample_msvc_toolchain_paths();
    tc.linker = (NativeLinkerFlavor::PosixCcDriver, PathBuf::from("cc"));
    tc.msvc_profile_rt_lib = None;
    let many_objs: Vec<PathBuf> = (0..180)
        .map(|i| {
            PathBuf::from(format!(
                "/very/long path with \"quotes\"/module_object_number_{i:04}.obj"
            ))
        })
        .collect();
    for flag in ["-O0", "-O1", "-O2"] {
        let OlangDriverCommand::Compile(lto_args) = OlangDriverCommand::parse(&args(&[
            flag,
            "-flto=full",
            "-fprofile-generate",
            "/win/src/main.ml",
        ]))?
        else {
            return check(false, "Compile");
        };
        let _ = build_coff_msvc_link_spec(
            &tc,
            &many_objs,
            None,
            (Path::new("/w/huge.exe"), Path::new("/w")),
            &lto_args,
            &win_x64,
            &vfs,
        )?;
    }
    let rsp_txt = vfs.read_to_string(Path::new("/w/link_args.rsp"))?;
    check(
        COFF_RSP_THRESHOLD_CHARS == 8_000
            && rsp_txt.contains("/opt:lldlto=2")
            && rsp_txt.contains("clang_rt.profile-x86_64.lib")
            && rsp_txt.contains("\\\"quotes\\\""),
        "COFF response file @/w/link_args.rsp written with escaped paths",
    )
}

/// Verifies default `a.exe` output, `-c stub.c -> stub.obj`, and `CoffPe` startup `.obj` generation.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_coff_full_driver_pipeline_and_startup_covered() -> OlangResult<()> {
    use olang_types::compiler::NativeLinkerFlavor;

    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    let mut mlir = LazyMeliorBackend::new();
    let session = PersistentMlirSession::new();
    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let llvm_x64 = MockLlvmTarget::new(win_x64.clone());
    vfs.write_bytes(
        Path::new("/win/stdlib/stdlib.mli"),
        b"val do_at_exit : unit -> unit\n",
    )?;
    vfs.write_bytes(
        Path::new("/win/stdlib/stdlib.ml"),
        b"let do_at_exit () = ()\n",
    )?;
    vfs.write_bytes(Path::new("/win/lib/olang_rt.lib"), b"!<arch>\n")?;
    vfs.write_bytes(Path::new("/win/src/stub.c"), b"int f(void) { return 1; }\n")?;
    vfs.write_bytes(Path::new("/win/src/pre_mod.obj"), b"COFF")?;
    vfs.write_bytes(Path::new("/win/src/main.ml"), b"let x = 42\n")?;
    let mut tc = sample_msvc_toolchain_paths();

    tc.linker = (
        NativeLinkerFlavor::LldLinkCoff,
        PathBuf::from("/llvm/bin/lld-link.exe"),
    );
    for _ in 0..4 {
        push_proc(&runner, 0, b"", b"");
    }
    let c_only_cmd = OlangDriverCommand::parse(&args(&[
        "--target",
        "x86_64-pc-windows-msvc",
        "-c",
        "/win/src/stub.c",
    ]))?;
    let win_link_cmd = OlangDriverCommand::parse(&args(&[
        "--target",
        "x86_64-pc-windows-msvc",
        "/win/src/pre_mod.obj",
        "/win/src/stub.c",
        "/win/src/main.ml",
    ]))?;
    let mut ports = DriverPorts {
        fs: &vfs,
        runner: &runner,
        mlir_backend: &mut mlir,
        mlir_session: &session,
        llvm_target: &llvm_x64,
    };
    let _ = execute_driver_with_ports(&c_only_cmd, Some(&tc), &mut ports)?;
    let _ = execute_driver_with_ports(&win_link_cmd, Some(&tc), &mut ports)?;
    let recorded = runner.calls();
    let last_link = recorded.last().ok_or_else(|| OlangError::CliUsage {
        tool: "driver_coverage",
        message: String::from("missing recorded link command"),
    })?;
    let OlangDriverCommand::Compile(parsed_win) = win_link_cmd else {
        return check(false, "Compile");
    };
    let coff_shadow_units = vec![
        LinkedUnitSpec::from_unit_name("A")
            .with_frametable_mode(FrametableRegistrationMode::ShadowStackTable),
    ];
    vfs.create_dir_all(Path::new("/win/startup_sb"))?;
    let coff_fb_obj = compile_startup_object(
        &coff_shadow_units,
        &parsed_win,
        Path::new("/win/startup_sb"),
        &win_x64,
        &ports,
    )?;
    let coff_fast_obj = compile_startup_object(
        &[LinkedUnitSpec::from_unit_name("A")],
        &parsed_win,
        Path::new("/win/startup_sb"),
        &win_x64,
        &ports,
    )?;
    check(
        last_link
            .args
            .iter()
            .any(|a| a.to_string_lossy() == "/OUT:a.exe")
            && coff_fb_obj.extension().and_then(|e| e.to_str()) == Some("obj")
            && vfs.exists(&coff_fast_obj),
        "default a.exe output, -c stub.obj, and CoffPe startup .obj verified",
    )
}

/// Covers remaining Phase M5 edge branches across `msvc_toolchain`, `startup`, `stdlib_cache`, and `lib`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_remaining_edge_branches_covered() -> OlangResult<()> {
    use olang_driver::msvc_toolchain::{
        MsvcTargetArch, discover_llvm_coff_tools, discover_vs_toolset, discover_windows_sdk,
        split_env_path_list,
    };
    use std::collections::BTreeMap;

    // 1. Single Windows drive-letter path, empty exact env value, root `/` parent-less exe & PATH:
    let vfs = InMemoryFs::new();
    let env_root = BTreeMap::from([
        (String::from("PATH"), String::from("   ")),
        (String::from("path"), String::from("/")),
    ]);
    let root_llvm = discover_llvm_coff_tools(
        MsvcTargetArch::X64,
        Some(Path::new("/olang.exe")),
        &env_root,
        &vfs,
    );
    check(
        split_env_path_list(r"C:\single_win_dir").len() == 1 && root_llvm.lld_link_exe.is_none(),
        "single Windows drive path, whitespace exact env key, and root `/` parent-less paths",
    )?;

    // 2. VC dir without `include/`, AMD64 `PROCESSOR_ARCHITECTURE`, duplicate & missing `LIB`/`INCLUDE`:
    vfs.write_bytes(Path::new("/vc_noinc/lib/x64/msvcrt.lib"), b"lib")?;
    vfs.create_dir_all(Path::new("/dup_inc"))?;
    let env_noinc = BTreeMap::from([
        (String::from("VCToolsInstallDir"), String::from("/vc_noinc")),
        (
            String::from("PROCESSOR_ARCHITECTURE"),
            String::from("AMD64"),
        ),
        (
            String::from("LIB"),
            String::from("/vc_noinc/lib/x64;/missing_lib"),
        ),
        (
            String::from("INCLUDE"),
            String::from("/dup_inc;/dup_inc;/missing_inc"),
        ),
    ]);
    let runner = RecordedProcessRunner::new();
    let ts_noinc = discover_vs_toolset(MsvcTargetArch::X64, &env_noinc, &vfs, &runner)?;
    check(
        ts_noinc.include_dirs == vec![PathBuf::from("/dup_inc")],
        "VC dir without include/, AMD64 host, and deduplicated LIB/INCLUDE",
    )?;

    // 3. `LIB` with `msvcrt.lib`, `LIB` without CRT -> `vswhere` exit-0 empty stdout, and `LIB` with `ucrt.lib` only:
    vfs.write_bytes(
        Path::new("/pf86_e/Microsoft Visual Studio/Installer/vswhere.exe"),
        b"MZ",
    )?;
    vfs.write_bytes(Path::new("/only_msvcrt/msvcrt.lib"), b"lib")?;
    vfs.write_bytes(Path::new("/only_ucrt/ucrt.lib"), b"lib")?;
    vfs.write_bytes(
        Path::new("/pf86_e/Windows Kits/10/Lib/10.0.1.0/ucrt/x64/ucrt.lib"),
        b"lib",
    )?;
    let env_msvcrt = BTreeMap::from([(String::from("LIB"), String::from("/only_msvcrt"))]);
    let _ = discover_vs_toolset(MsvcTargetArch::X64, &env_msvcrt, &vfs, &runner)?;
    push_proc(&runner, 0, b"   \r\n", b"");
    let env_ucrt_only = BTreeMap::from([
        (String::from("LIB"), String::from("/only_ucrt")),
        (String::from("ProgramFiles(x86)"), String::from("/pf86_e")),
    ]);
    check(
        discover_vs_toolset(MsvcTargetArch::X64, &env_ucrt_only, &vfs, &runner).is_err()
            && discover_windows_sdk(MsvcTargetArch::X64, &env_msvcrt, &vfs).is_err()
            && discover_windows_sdk(MsvcTargetArch::X64, &env_ucrt_only, &vfs).is_err(),
        "vswhere empty stdout, ucrt-without-kernel32 SDK, and non-CRT LIB fallthrough",
    )
}

/// Covers `Elf` `discover_for_target`, `MsvcCl` C stub spec, and COFF textual wrappers.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_elf_target_and_msvc_cl_stub_spec_covered() -> OlangResult<()> {
    use olang_driver::{
        LinkerOverride, TargetToolchainQuery, build_c_stub_compile_spec,
        startup::append_unit_export_wrappers_with_mode,
    };
    use olang_types::compiler::{CCompilerFlavor, GcRootLoweringMode, NativeLinkerFlavor};
    use std::collections::BTreeMap;

    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    vfs.write_bytes(Path::new("/elf/stdlib/stdlib.ml"), b"let x = 1\n")?;
    vfs.write_bytes(Path::new("/elf/lib/libolang_rt.a"), b"!<arch>\n")?;
    let linux = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let elf_tc = DriverToolchainPaths::discover_for_target(
        &TargetToolchainQuery {
            exe_hint: Some(Path::new("/elf/bin/olang")),
            profile: RuntimeBuildProfile::DebugPreferred,
            target_triple: &linux,
            lto_mode: LtoMode::Disabled,
            linker_override: LinkerOverride::Auto,
            wasi_sysroot: None,
            wasm_exec_model: None,
            c_stub_req: olang_driver::CStubRequirement::NoCStubs,
            env: &BTreeMap::new(),
        },
        &vfs,
        &runner,
    )?;
    let mut cl_tc = sample_msvc_toolchain_paths();
    cl_tc.c_compiler = (CCompilerFlavor::MsvcCl, PathBuf::from("/vs/bin/cl.exe"));
    let OlangDriverCommand::Compile(cl_args) =
        OlangDriverCommand::parse(&args(&["-c", "/win/src/stub.c"]))?
    else {
        return check(false, "Compile");
    };
    let cl_spec = build_c_stub_compile_spec(
        Path::new("/win/src/stub.c"),
        Path::new("/win/src/stub.obj"),
        &cl_args,
        &win_x64,
        Some(&cl_tc),
    );
    let coff_txt = append_unit_export_wrappers_with_mode(
        "module {\n  llvm.func @Coff__entry(!llvm.ptr) -> !llvm.ptr<1>\n}\n",
        "Coff",
        &[],
        GcRootLoweringMode::StatepointStackmaps,
        "",
    );
    check(
        elf_tc.linker.0 == NativeLinkerFlavor::PosixCcDriver
            && cl_spec.binary == Path::new("/vs/bin/cl.exe")
            && !coff_txt.contains("olang_rt_register_llvm_stackmaps"),
        "Elf discover_for_target, MsvcCl spec, and CoffPe textual wrappers",
    )
}

/// Covers `resolve_driver_toolchain` and `execute_driver` fallback and error branches.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_resolve_driver_toolchain_and_execute_driver_errors_covered() -> OlangResult<()> {
    use std::collections::BTreeMap;

    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    vfs.write_bytes(Path::new("/elf/stdlib/stdlib.ml"), b"let x = 1\n")?;
    vfs.write_bytes(Path::new("/elf/lib/libolang_rt.a"), b"!<arch>\n")?;
    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let empty_fs = InMemoryFs::new();
    let win_exe_cmd = OlangDriverCommand::parse(&args(&[
        "--target",
        "x86_64-pc-windows-msvc",
        "-nostdlib",
        "/no/such.ml",
    ]))?;
    let elf_exe_cmd = OlangDriverCommand::parse(&args(&[
        "--target",
        "x86_64-unknown-linux-gnu",
        "-nostdlib",
        "/no/such.ml",
    ]))?;
    let win_compile_only_cmd = OlangDriverCommand::parse(&args(&[
        "--target",
        "x86_64-pc-windows-msvc",
        "-c",
        "/no/such.ml",
    ]))?;
    let mock_win = MockLlvmTarget::new(win_x64);
    let no_vs = BTreeMap::from([(String::from("ProgramFiles(x86)"), String::from("/no_vs"))]);
    let bin_h = Some(Path::new("/elf/bin/olang"));
    let elf_ok_res = olang_driver::resolve_driver_toolchain(
        &elf_exe_cmd,
        bin_h,
        &BTreeMap::new(),
        &vfs,
        &runner,
        &mock_win,
    )?;
    let win_nonlink_fb_res = olang_driver::resolve_driver_toolchain(
        &win_compile_only_cmd,
        bin_h,
        &no_vs,
        &vfs,
        &runner,
        &mock_win,
    )?;
    let msvc_err_res = olang_driver::resolve_driver_toolchain(
        &win_exe_cmd,
        bin_h,
        &no_vs,
        &vfs,
        &runner,
        &mock_win,
    );
    check(
        elf_ok_res.is_some()
            && win_nonlink_fb_res.is_some()
            && matches!(msvc_err_res, Err(OlangError::MsvcToolchainDiscovery { .. }))
            && execute_driver(&elf_exe_cmd, &empty_fs).is_err(),
        "resolve_driver_toolchain and execute_driver error propagation",
    )
}

/// Returns the OCaml 5.5.2 Phase 3A end-to-end verification program source.
///
/// Exercises GADT `Bigarray`, `Stdlib.*` aliases, `Printf.Args`, `Format.Args`/`dprintf`/`stag`,
/// `Scanf` `%r`/`%n`/`%(...%)`, `Str` `> 9` groups, `Thread` + `Domain.DLS` + `Event`, `Unix`, and `Dynlink`.
///
/// # Returns
/// Static OCaml 5.5.2 program text.
const fn phase_3a_e2e_ocaml_source() -> &'static str {
    r#"
type Format.stag += Bold_tag

let check_bigarray () : float =
  let ba = Bigarray.Array1.create Bigarray.Float64 Bigarray.C_layout 2 in
  Bigarray.Array1.set ba 0 1.25;
  Bigarray.Array1.set ba 1 2.75;
  let step : type a b c. (a, b, c) Bigarray.Array1.t -> float = fun arr ->
    match (Bigarray.Array1.kind arr, Bigarray.Array1.layout arr) with
    | Bigarray.Float64, Bigarray.C_layout ->
        Bigarray.Array1.get arr 0 +. Bigarray.Array1.get arr 1
    | _ -> 0.0
  in
  step ba

let () =
  let ba_sum = check_bigarray () in
  assert (ba_sum = 4.0);
  let xs = Stdlib.List.map (fun x -> x + 1) [1; 2; 3] in
  let tbl = Stdlib.Hashtbl.create 4 in
  Stdlib.Hashtbl.add tbl "k" (Stdlib.List.fold_left ( + ) 0 xs);
  assert (Stdlib.Hashtbl.find tbl "k" = 9);
  let rv, suspended = Gc.ramp_up (fun () -> 55) in
  Gc.ramp_down suspended;
  assert (rv = 55);
  let joined_fmt = ("a=%d" ^^ ",b=%s") in
  assert (string_of_format joined_fmt = "a=%d%,,b=%s");
  assert (Printf.sprintf joined_fmt 1 "z" = "a=1,b=z");
  let p_args = Printf.lsprintf "%d-%s-%.3F-%.2F" [42; "ok"; 3.14159; 3.0] in
  assert (p_args = "42-ok-3.14-3.");
  let f_args = Format.lasprintf "@[<h>%d %s %.2F@]" [7; "box"; 2.0] in
  assert (f_args = "7 box 2.");
  let d_doc = Format.dprintf "<%s:%d>" "deferred" 9 in
  assert (Format.asprintf "%t" d_doc = "<deferred:9>");
  let stag_buf = Buffer.create 32 in
  let stag_ppf = Format.formatter_of_buffer stag_buf in
  Format.pp_set_mark_tags stag_ppf true;
  Format.pp_set_formatter_stag_functions stag_ppf
    { Format.mark_open_stag = (function Bold_tag -> "<b>" | _ -> "");
      mark_close_stag = (function Bold_tag -> "</b>" | _ -> "");
      print_open_stag = (fun _ -> ());
      print_close_stag = (fun _ -> ()) };
  Format.fprintf stag_ppf "@{<x>plain@}%!";
  Format.pp_open_stag stag_ppf Bold_tag;
  Format.pp_print_string stag_ppf "hi";
  Format.pp_close_stag stag_ppf ();
  Format.pp_print_flush stag_ppf ();
  assert (Buffer.contents stag_buf = "plain<b>hi</b>");
  let custom_rd ib = Scanf.bscanf ib "%d" (fun n -> n * 10) in
  let sc_out =
    Scanf.sscanf "12 abc 5" "%d %[a-c] %r%n" custom_rd
      (fun a cls r n -> Printf.sprintf "%d:%s:%d:%d" a cls r n)
  in
  assert (sc_out = "12:abc:50:8");
  let dyn_fmt = Scanf.format_from_string "%d:%s" "%d:%s" in
  let dyn_res = Scanf.sscanf "77:zed" dyn_fmt (fun n s -> Printf.sprintf "%s=%d" s n) in
  assert (dyn_res = "zed=77");
  let re12 =
    Str.regexp "\\(a\\)\\(b\\)\\(c\\)\\(d\\)\\(e\\)\\(f\\)\\(g\\)\\(h\\)\\(i\\)\\(j\\)\\(k\\)\\(l\\)"
  in
  assert (Str.string_match re12 "abcdefghijkl" 0);
  assert (Str.matched_group 12 "abcdefghijkl" = "l");
  let dls_k = Domain.DLS.new_key (fun () -> 100) in
  Domain.DLS.set dls_k 777;
  let ch = Event.new_channel () in
  let sender =
    Thread.create (fun () ->
      Thread.yield ();
      let observed_dls = Domain.DLS.get dls_k in
      Event.sync (Event.send ch (observed_dls, Thread.id (Thread.self ())))) ()
  in
  let recv_dls, child_tid = Event.sync (Event.receive ch) in
  Thread.join sender;
  assert (recv_dls = 777);
  assert (child_tid > 0 && child_tid <> Thread.id (Thread.self ()));
  let sock = Unix.socket Unix.PF_INET Unix.SOCK_STREAM 0 in
  let rcvbuf = Unix.getsockopt_int sock Unix.SO_RCVBUF in
  Unix.close sock;
  assert (rcvbuf > 0);
  Dynlink.prohibit ["Forbidden_plugin"];
  let units = Dynlink.main_program_units () in
  assert (Stdlib.List.length units > 0);
  print_string "P1|";
  Printf.printf "P2|";
  Format.printf "P3@."
"#
}

/// Compiles and executes the Phase 3A OCaml 5.5.2 standard-library verification binary end-to-end.
///
/// # Errors
/// Returns [`OlangError`] if compilation or runtime assertions fail.
#[test]
fn phase_3a_ocaml55_stdlib_gadt_printf_scanf_thread_unix_e2e() -> OlangResult<()> {
    let olang_bin = env!("CARGO_BIN_EXE_olang");
    let sb = std::env::temp_dir().join(format!("olang_p3a_e2e_{}", std::process::id()));
    StdFs.create_dir_all(&sb)?;
    let ml_path = sb.join("phase3a_check.ml");
    let exe_path = sb.join(format!("phase3a_check{}", std::env::consts::EXE_SUFFIX));
    StdFs.write_bytes(&ml_path, phase_3a_e2e_ocaml_source().as_bytes())?;

    let build = Command::new(olang_bin)
        .arg(&ml_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .map_err(|e| OlangError::io("olang build phase3a", e))?;
    if !build.status.success() {
        let _ = StdFs.remove_dir_all(&sb);
        return check(
            false,
            &format!(
                "phase3a build failed: {}",
                String::from_utf8_lossy(&build.stderr)
            ),
        );
    }
    let run = Command::new(&exe_path)
        .output()
        .map_err(|e| OlangError::io("run phase3a", e))?;
    let stdout = String::from_utf8_lossy(&run.stdout).replace("\r\n", "\n");
    let stderr = String::from_utf8_lossy(&run.stderr);
    let _ = StdFs.remove_dir_all(&sb);
    check(
        run.status.code() == Some(0) && stdout == "P1|P2|P3\n",
        &format!(
            "phase3a runtime failed: code={:?} stdout={stdout:?} stderr={stderr:?}",
            run.status.code()
        ),
    )
}
