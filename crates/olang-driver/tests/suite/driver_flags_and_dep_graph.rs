// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! CLI flag parsing, ELF LTO/platform linker flags, AST dependency scanner, and startup wrapper tests.

use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use olang_codegen::{
    DebugInfoMode, ExactArity, LtoMode, MockLlvmTarget, OcmxExportSymbol, UncurriedSymbolName,
};
use olang_driver::{
    CompanionLibrary, DriverPorts, DriverToolchainPaths, LinkedUnitSpec, OlangDriverCommand,
    StdlibLinkMode, UnitDepNode, append_unit_export_wrappers, collect_nested_slot_paths, crate_id,
    default_llvm23_lto_candidates_for_triple,
    dep_graph::{extract_free_module_refs_ml, extract_free_module_refs_mli},
    dynamic_slot_names, execute_driver_with_ports, format_driver_error,
    native_linker_platform_flags, refresh_ocmx_exports_from_optimized_hloml,
    startup::FrametableRegistrationMode,
    stdlib_cache::{
        RuntimeBuildProfile, STDLIB_STAT_INDEX_FILENAME, TargetToolchainQuery,
        resolve_elf_lto_tools,
    },
    synthesize_startup_llvm_mlir, toposort_units, unit_name_from_path,
};
use olang_error::{OlangError, OlangResult};
use olang_mlir::{MeliorBackend, PersistentMlirSession, builder::MlirModuleSpec};
use olang_ports::{
    fs::{FileStatMetadata, FsPort, InMemoryFs},
    process::{CommandOutput, RecordedProcessRunner},
};
use olang_sema::types::{DynamicSlot, ModuleSigBody, TypeArena};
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
pub(super) fn check(cond: bool, msg: &str) -> OlangResult<()> {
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
pub(super) struct SpyFsCounts {
    /// Count of `read_to_string` calls plus `read_bytes` calls on non-`stdlib-stat-index.bin` paths.
    pub(super) read_count: usize,
    /// Count of `read_bytes` calls targeting `stdlib-stat-index.bin`.
    pub(super) stat_index_reads: usize,
    /// Count of `exists` probes.
    pub(super) exists_count: usize,
    /// Count of `file_stat` metadata probes.
    pub(super) stat_count: usize,
}

/// Read-counting [`FsPort`] decorator asserting zero source/artifact reads on warm `stdlib` cache hits.
#[derive(Debug)]
pub(super) struct SpyFsPort<'a> {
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
    pub(super) fn new(inner: &'a dyn FsPort) -> Self {
        Self {
            inner,
            counts: Mutex::new(SpyFsCounts::default()),
        }
    }

    /// Snapshots the recorded [`SpyFsCounts`].
    ///
    /// # Returns
    /// Current [`SpyFsCounts`] copy.
    pub(super) fn snapshot(&self) -> SpyFsCounts {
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
pub(super) fn args(raw: &[&str]) -> Vec<String> {
    raw.iter().map(|s| (*s).to_owned()).collect()
}

/// Enqueues a process exit code and stderr onto `runner`.
///
/// # Arguments
/// * `runner` - [`RecordedProcessRunner`] queue.
/// * `code` - Exit status code.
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
pub(super) fn clone_via_trait<T: Clone>(val: &T) -> T {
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
