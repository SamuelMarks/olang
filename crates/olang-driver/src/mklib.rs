// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Mixed C/OCaml library builder (`olang-mklib` / `ocamlmklib`) and `--install-opam-aliases` switch installer.
//!
//! Implements `ocamlmklib`-compatible packaging of C stubs and OCaml units into shared C stub
//! libraries (`dll<name>.{so,dylib,dll}`), static archives (`lib<name>.{a,lib}`), native `.cmxa`
//! manifests, and bytecode `.cma` bundles, plus one-shot installation of all 14 standard OCaml
//! toolchain aliases and prebuilt `<where>/stdlib.{cmi,cmxa,a,cma}` switch artifacts.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use olang_codegen::sha256_payload;
use olang_error::{OlangError, OlangResult};
use olang_fc1::split_shell_words;
use olang_ports::{fs::FsPort, process::CommandSpec};
use olang_sema::{SemaAliasDepsMode, SemaConfig, check_interface, emit_verified_cmi};
use olang_types::{
    compiler::{
        ArtifactNamingConvention, ObjectContainerFormat, OptimizationLevel, StaticArchiverFlavor,
        TargetTriple,
    },
    modes::TimeoutMillis,
};

use crate::{
    CmxaArchiveManifest, CmxaUnitEntry, DriverExecution, DriverInput, DriverPorts,
    LinkArtifactMode, OlangDriverCommand, archive_stdlib_objects, compile_c_stub_to_object,
    discover_stdlib_dir_fallback, ensure_stdlib_artifacts_with_profile, execute_driver_with_ports,
    host_toolchain_env,
    stdlib_cache::{DriverToolchainPaths, StdlibCacheProfile},
};

/// 8-byte clean-room `OLANGBC\x01` magic header shared with `olang-bc` `.cmo`/`.cma` artifacts.
const OLANGBC_WIRE_MAGIC: &[u8; 8] = b"OLANGBC\x01";

/// Static-only vs dual dynamic+static C stub packaging policy (`-custom`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MklibCustomMode {
    /// Build both `dll<c_name>.{so,dylib,dll}` and `lib<c_name>.{a,lib}` (default).
    #[default]
    DynamicAndStatic,
    /// Build only static `lib<c_name>.{a,lib}` and omit dynamic `dll<c_name>` (`-custom`).
    StaticCustomOnly,
}

/// Shared-library failure handling policy (`-failsafe`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MklibFailsafeMode {
    /// Abort with [`OlangError::NativeLink`] if linking `dll<c_name>` fails (default).
    #[default]
    StrictShared,
    /// Fall back to static `-custom` archive packaging when linking `dll<c_name>` fails (`-failsafe`).
    FallbackToStatic,
}

/// Debug metadata retention policy for `olang-mklib` (`-g`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MklibDebugMode {
    /// Omit debug metadata when compiling `.c`/`.ml` inputs (default).
    #[default]
    Disabled,
    /// Forward `-g` debug metadata flags when compiling `.c`/`.ml` inputs.
    Enabled,
}

/// Diagnostic verbosity mode for `olang-mklib` (`-v` / `-verbose`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MklibVerboseMode {
    /// Do not echo underlying archiver/linker invocations (default).
    #[default]
    Quiet,
    /// Echo executed archiver/linker descriptions on `stderr` (`-v` / `-verbose`).
    Verbose,
}

/// Classified positional file input supplied to `olang-mklib` (`ocamlmklib`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MklibInput {
    /// C FFI source file (`.c`).
    CSource(PathBuf),
    /// Precompiled C object or static archive (`.o`, `.obj`, `.a`, `.lib`).
    CObject(PathBuf),
    /// Precompiled native OCaml compilation unit (`.cmx` or `.ocmx`).
    NativeOcamlUnit(PathBuf),
    /// Precompiled bytecode OCaml compilation unit (`.cmo` or `.ocmo`).
    BytecodeOcamlUnit(PathBuf),
    /// OCaml `.ml` or `.mli` source file.
    OcamlSource(PathBuf),
}

impl MklibInput {
    /// Classifies a positional `olang-mklib` file argument by extension.
    ///
    /// # Arguments
    /// * `raw` - Positional CLI argument string.
    ///
    /// # Returns
    /// Classified [`MklibInput`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `raw` carries an unrecognized file extension.
    pub fn parse(raw: &str) -> OlangResult<Self> {
        let path = Path::new(raw);
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase);
        match ext.as_deref() {
            Some("c") => Ok(Self::CSource(path.to_path_buf())),
            Some("o" | "obj" | "a" | "lib") => Ok(Self::CObject(path.to_path_buf())),
            Some("cmx" | "ocmx") => Ok(Self::NativeOcamlUnit(path.to_path_buf())),
            Some("cmo" | "ocmo") => Ok(Self::BytecodeOcamlUnit(path.to_path_buf())),
            Some("ml" | "mli") => Ok(Self::OcamlSource(path.to_path_buf())),
            _ => Err(OlangError::CliUsage {
                tool: "olang-mklib",
                message: format!(
                    "unsupported input file '{raw}' (expected .c, .o, .obj, .a, .lib, .cmx, .ocmx, .cmo, .ocmo, .ml, or .mli)"
                ),
            }),
        }
    }
}

/// Validated CLI configuration for `olang-mklib` (`ocamlmklib`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OlangMklibArgs {
    /// Optional `-o <prefix>` OCaml library output path/prefix (defaults to `"a"`).
    pub ml_output_prefix: Option<PathBuf>,
    /// Optional `-oc <prefix>` C stub library stem/prefix (defaults to `ml_output_prefix` stem).
    pub c_output_prefix: Option<PathBuf>,
    /// Optional `--target <triple>` target override.
    pub target_triple: Option<TargetTriple>,
    /// `-custom` static-only C library policy.
    pub custom_mode: MklibCustomMode,
    /// `-failsafe` fallback policy when dynamic shared-library linking fails.
    pub failsafe_mode: MklibFailsafeMode,
    /// `-g` debug info forwarding mode.
    pub debug_mode: MklibDebugMode,
    /// `-v` / `-verbose` logging mode.
    pub verbose_mode: MklibVerboseMode,
    /// `-I <dir>` OCaml interface search directories.
    pub include_dirs: Vec<PathBuf>,
    /// `-L<dir>` C library search directories.
    pub c_lib_dirs: Vec<PathBuf>,
    /// `-l<name>` external C library names (without leading `-l`).
    pub c_libs: Vec<String>,
    /// `-dllpath` / `-rpath` / `-R` runtime shared-library search directories.
    pub rpaths: Vec<PathBuf>,
    /// Forwarded `-ccopt <arg>` options.
    pub ccopts: Vec<String>,
    /// Forwarded `-cclib <arg>` options.
    pub cclibs: Vec<String>,
    /// Forwarded `-ldopt <arg>` dynamic linker options.
    pub ldopts: Vec<String>,
    /// Ordered positional inputs.
    pub inputs: Vec<MklibInput>,
}

/// Top-level parsed command for `olang-mklib` (`ocamlmklib`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OlangMklibCommand {
    /// Display `olang-mklib` version string (`-version` / `--version`).
    ShowVersion,
    /// Build mixed C/OCaml static/dynamic and `.cmxa`/`.cma` library artifacts.
    Build(Box<OlangMklibArgs>),
}

/// Consumes a mandatory value token following `flag` in `olang-mklib`.
///
/// # Arguments
/// * `flag` - Preceding flag string.
/// * `iter` - Remaining CLI token iterator.
///
/// # Returns
/// Next argument string.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `iter` is exhausted or the value is blank.
fn take_mklib_val<'a>(
    flag: &str,
    iter: &mut impl Iterator<Item = &'a String>,
) -> OlangResult<String> {
    let val = iter.next().cloned().ok_or_else(|| OlangError::CliUsage {
        tool: "olang-mklib",
        message: format!("missing value after '{flag}'"),
    })?;
    if val.trim().is_empty() {
        return Err(OlangError::CliUsage {
            tool: "olang-mklib",
            message: format!("empty value supplied to '{flag}'"),
        });
    }
    Ok(val)
}

/// Applies a single `olang-mklib` option flag onto `args`.
///
/// # Arguments
/// * `tok` - Current CLI token.
/// * `iter` - Remaining CLI token iterator.
/// * `args` - Mutable [`OlangMklibArgs`] accumulator.
///
/// # Returns
/// `Ok(true)` if `tok` was handled as a flag, `Ok(false)` if positional.
///
/// # Errors
/// Returns [`OlangError`] on missing values, invalid quoting, or unknown flags.
fn apply_mklib_flag<'a>(
    tok: &str,
    iter: &mut impl Iterator<Item = &'a String>,
    args: &mut OlangMklibArgs,
) -> OlangResult<bool> {
    if tok == "-o" {
        args.ml_output_prefix = Some(PathBuf::from(take_mklib_val("-o", iter)?));
    } else if tok == "-oc" {
        args.c_output_prefix = Some(PathBuf::from(take_mklib_val("-oc", iter)?));
    } else if tok == "--target" {
        args.target_triple = Some(TargetTriple::new(take_mklib_val("--target", iter)?)?);
    } else if let Some(raw_t) = tok.strip_prefix("--target=") {
        args.target_triple = Some(TargetTriple::new(raw_t)?);
    } else if tok == "-custom" {
        args.custom_mode = MklibCustomMode::StaticCustomOnly;
    } else if tok == "-failsafe" {
        args.failsafe_mode = MklibFailsafeMode::FallbackToStatic;
    } else if tok == "-g" {
        args.debug_mode = MklibDebugMode::Enabled;
    } else if matches!(tok, "-v" | "-verbose") {
        args.verbose_mode = MklibVerboseMode::Verbose;
    } else if tok == "-I" {
        args.include_dirs
            .push(PathBuf::from(take_mklib_val("-I", iter)?));
    } else if apply_mklib_linker_or_lib_flag(tok, iter, args)? {
        // Library/linker option applied.
    } else if tok.starts_with('-') {
        return Err(OlangError::CliUsage {
            tool: "olang-mklib",
            message: format!("unknown flag '{tok}'"),
        });
    } else {
        return Ok(false);
    }
    Ok(true)
}

/// Applies `-l*`, `-L*`, `-dllpath`, `-rpath`, `-R*`, `-ccopt`, `-cclib`, and `-ldopt` flags onto `args`.
///
/// # Arguments
/// * `tok` - Current CLI token.
/// * `iter` - Remaining CLI token iterator.
/// * `args` - Mutable [`OlangMklibArgs`] accumulator.
///
/// # Returns
/// `Ok(true)` if consumed, `Ok(false)` otherwise.
///
/// # Errors
/// Returns [`OlangError`] on missing values or malformed shell quoting.
fn apply_mklib_linker_or_lib_flag<'a>(
    tok: &str,
    iter: &mut impl Iterator<Item = &'a String>,
    args: &mut OlangMklibArgs,
) -> OlangResult<bool> {
    if matches!(tok, "-dllpath" | "-rpath") {
        args.rpaths.push(PathBuf::from(take_mklib_val(tok, iter)?));
    } else if let Some(rp) = tok.strip_prefix("-R").filter(|s| !s.is_empty()) {
        args.rpaths.push(PathBuf::from(rp));
    } else if tok == "-L" {
        args.c_lib_dirs
            .push(PathBuf::from(take_mklib_val("-L", iter)?));
    } else if let Some(dir) = tok.strip_prefix("-L").filter(|s| !s.is_empty()) {
        args.c_lib_dirs.push(PathBuf::from(dir));
    } else if tok == "-l" {
        args.c_libs.push(take_mklib_val("-l", iter)?);
    } else if tok == "-ldopt" {
        let raw = take_mklib_val("-ldopt", iter)?;
        args.ldopts.extend(split_shell_words("olang-mklib", &raw)?);
    } else if let Some(lib) = tok.strip_prefix("-l").filter(|s| !s.is_empty()) {
        args.c_libs.push(lib.to_owned());
    } else if tok == "-ccopt" {
        let raw = take_mklib_val("-ccopt", iter)?;
        args.ccopts.extend(split_shell_words("olang-mklib", &raw)?);
    } else if tok == "-cclib" {
        let raw = take_mklib_val("-cclib", iter)?;
        args.cclibs.extend(split_shell_words("olang-mklib", &raw)?);
    } else {
        return Ok(false);
    }
    Ok(true)
}

impl OlangMklibCommand {
    /// Parses `olang-mklib` / `ocamlmklib` CLI arguments (excluding `argv[0]`).
    ///
    /// # Arguments
    /// * `raw_args` - CLI arguments following the program name.
    ///
    /// # Returns
    /// Validated [`OlangMklibCommand`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] on unknown flags, missing flag values, or empty inputs.
    pub fn parse(raw_args: &[String]) -> OlangResult<Self> {
        if raw_args.len() == 1
            && matches!(
                raw_args.first().map(String::as_str),
                Some("-version" | "--version")
            )
        {
            return Ok(Self::ShowVersion);
        }
        let mut args = OlangMklibArgs::default();
        let mut iter = raw_args.iter();
        while let Some(tok) = iter.next() {
            if !apply_mklib_flag(tok, &mut iter, &mut args)? {
                args.inputs.push(MklibInput::parse(tok)?);
            }
        }
        if args.inputs.is_empty() {
            return Err(OlangError::CliUsage {
                tool: "olang-mklib",
                message: String::from("no input files specified"),
            });
        }
        Ok(Self::Build(Box::new(args)))
    }
}

/// Resolves `(out_dir, ml_stem, c_dir, c_stem)` from `args.ml_output_prefix` and `args.c_output_prefix`.
///
/// # Arguments
/// * `args` - [`OlangMklibArgs`].
///
/// # Returns
/// Tuple `(ml_dir, ml_stem, c_dir, c_stem)`.
fn resolve_mklib_output_stems(args: &OlangMklibArgs) -> (PathBuf, String, PathBuf, String) {
    let dot = PathBuf::from(".");
    let ml_pref = args
        .ml_output_prefix
        .clone()
        .unwrap_or_else(|| PathBuf::from("a"));
    let ml_dir = ml_pref
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map_or_else(|| dot.clone(), Path::to_path_buf);
    let ml_stem = ml_pref
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("a")
        .to_owned();
    let c_pref = args
        .c_output_prefix
        .clone()
        .unwrap_or_else(|| ml_dir.join(&ml_stem));
    let c_dir = c_pref
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map_or(dot, Path::to_path_buf);
    let c_stem = c_pref
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(&ml_stem)
        .to_owned();
    (ml_dir, ml_stem, c_dir, c_stem)
}

/// Builds the [`CommandSpec`] linking `c_objs` into `dll_path` (`dll<c_stem>.{so,dylib,dll}`).
///
/// # Arguments
/// * `c_objs` - C stub object paths.
/// * `dll_path` - Output shared-library path.
/// * `args` - [`OlangMklibArgs`].
/// * `triple` - Target [`TargetTriple`].
/// * `tc` - [`DriverToolchainPaths`].
///
/// # Returns
/// Configured shared-library linker [`CommandSpec`].
#[must_use]
pub fn build_mklib_shared_dll_spec(
    c_objs: &[PathBuf],
    dll_path: &Path,
    args: &OlangMklibArgs,
    triple: &TargetTriple,
    tc: &DriverToolchainPaths,
) -> CommandSpec {
    let mut cmd_args = Vec::new();
    let binary = if triple.object_format() == ObjectContainerFormat::CoffPe {
        cmd_args.push(OsString::from("/NOLOGO"));
        cmd_args.push(OsString::from("/DLL"));
        let mut out_arg = OsString::from("/OUT:");
        out_arg.push(dll_path.as_os_str());
        cmd_args.push(out_arg);
        for dir in &args.c_lib_dirs {
            let mut lp = OsString::from("/LIBPATH:");
            lp.push(dir.as_os_str());
            cmd_args.push(lp);
        }
        for dir in &tc.msvc_lib_dirs {
            let mut lp = OsString::from("/LIBPATH:");
            lp.push(dir.as_os_str());
            cmd_args.push(lp);
        }
        for obj in c_objs {
            cmd_args.push(obj.as_os_str().to_owned());
        }
        if tc.libolang_rt_path.extension().is_some_and(|e| e == "lib") {
            cmd_args.push(tc.libolang_rt_path.as_os_str().to_owned());
        }
        for lib in &args.c_libs {
            let fname = if Path::new(lib)
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("lib"))
            {
                lib.clone()
            } else {
                format!("{lib}.lib")
            };
            cmd_args.push(OsString::from(fname));
        }
        for opt in args.ldopts.iter().chain(&args.ccopts) {
            cmd_args.push(OsString::from(opt));
        }
        tc.linker.1.clone()
    } else {
        cmd_args.push(OsString::from("-shared"));
        if triple.object_format() == ObjectContainerFormat::MachO {
            cmd_args.push(OsString::from("-Wl,-undefined,dynamic_lookup"));
        }
        for obj in c_objs {
            cmd_args.push(obj.as_os_str().to_owned());
        }
        for dir in &args.c_lib_dirs {
            cmd_args.push(OsString::from(format!("-L{}", dir.display())));
        }
        for rp in &args.rpaths {
            cmd_args.push(OsString::from(format!("-Wl,-rpath,{}", rp.display())));
        }
        for lib in &args.c_libs {
            cmd_args.push(OsString::from(format!("-l{lib}")));
        }
        for opt in args.ldopts.iter().chain(&args.ccopts) {
            cmd_args.push(OsString::from(opt));
        }
        cmd_args.push(OsString::from("-o"));
        cmd_args.push(dll_path.as_os_str().to_owned());
        tc.cc_bin.clone()
    };
    CommandSpec {
        binary,
        args: cmd_args,
        working_dir: None,
        env: host_toolchain_env(),
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    }
}

/// Packages C stub objects into `lib<c_stem>.{a,lib}` and (unless `-custom`) `dll<c_stem>.{so,dylib,dll}`.
///
/// # Arguments
/// * `c_objs` - Compiled C stub `.o`/`.obj` paths.
/// * `c_target` - `(c_dir, c_stem)` output directory and stem.
/// * `args` - [`OlangMklibArgs`].
/// * `triple` - Target [`TargetTriple`].
/// * `tc` - [`DriverToolchainPaths`].
/// * `ports` - [`DriverPorts`].
///
/// # Returns
/// Tuple `(used_static_fallback, stderr_log)`.
///
/// # Errors
/// Returns [`OlangError`] if static archiving fails, or if shared linking fails under [`MklibFailsafeMode::StrictShared`].
fn package_mklib_c_stubs(
    c_objs: &[PathBuf],
    c_target: (&Path, &str),
    args: &OlangMklibArgs,
    triple: &TargetTriple,
    tc: &DriverToolchainPaths,
    ports: &DriverPorts<'_>,
) -> OlangResult<(MklibCustomMode, String)> {
    let (c_dir, c_stem) = c_target;
    ports.fs.create_dir_all(c_dir)?;
    let naming = ArtifactNamingConvention::for_object_format(triple.object_format());
    let base_c = c_stem.strip_prefix("lib").unwrap_or(c_stem);
    let static_fname = match naming {
        ArtifactNamingConvention::WindowsMsvc => format!("lib{base_c}.lib"),
        ArtifactNamingConvention::Posix | ArtifactNamingConvention::Wasm => {
            naming.format_static_lib_filename(base_c)
        }
    };
    let static_path = c_dir.join(static_fname);
    let effective_ar = if tc.archiver.0 == StaticArchiverFlavor::PosixAr {
        (StaticArchiverFlavor::PosixAr, tc.ar_bin.as_path())
    } else {
        (tc.archiver.0, tc.archiver.1.as_path())
    };
    archive_stdlib_objects(effective_ar, &static_path, c_objs, ports.fs, ports.runner)?;

    let mut stderr = String::new();
    if args.verbose_mode == MklibVerboseMode::Verbose {
        let _ = writeln!(stderr, "+ archived {}", static_path.display());
    }
    if args.custom_mode == MklibCustomMode::StaticCustomOnly
        || triple.object_format() == ObjectContainerFormat::Wasm
    {
        return Ok((MklibCustomMode::StaticCustomOnly, stderr));
    }

    let dll_ext = match triple.object_format() {
        ObjectContainerFormat::MachO => "dylib",
        ObjectContainerFormat::CoffPe => "dll",
        ObjectContainerFormat::Elf | ObjectContainerFormat::Wasm => "so",
    };
    let dll_path = c_dir.join(format!("dll{base_c}.{dll_ext}"));
    let dll_spec = build_mklib_shared_dll_spec(c_objs, &dll_path, args, triple, tc);
    let out = ports.runner.run_command(&dll_spec)?;
    if !out.exit_code.is_success() {
        if args.failsafe_mode == MklibFailsafeMode::FallbackToStatic {
            stderr.push_str(
                "olang-mklib: shared library link failed; falling back to static -custom archive\n",
            );
            return Ok((MklibCustomMode::StaticCustomOnly, stderr));
        }
        return Err(OlangError::NativeLink {
            executable: dll_path,
            reason: format!(
                "olang-mklib shared library link failed (exit {}): {}",
                out.exit_code.raw_code(),
                out.stderr_utf8()?
            ),
        });
    }
    Ok((MklibCustomMode::DynamicAndStatic, stderr))
}

/// Bundles verified `OLANGBC\x01` `.cmo`/`.ocmo` single-unit files into a SHA-256-protected `.cma` archive.
///
/// # Arguments
/// * `cmo_paths` - Ordered `.cmo`/`.ocmo` unit paths.
/// * `cma_dest` - Destination `.cma` archive path.
/// * `fs` - [`FsPort`] implementation.
///
/// # Errors
/// Returns [`OlangError`] if any `.cmo` cannot be read or fails `OLANGBC\x01` magic/checksum verification.
pub fn bundle_bytecode_units_to_cma(
    cmo_paths: &[PathBuf],
    cma_dest: &Path,
    fs: &dyn FsPort,
) -> OlangResult<()> {
    let mut unit_payloads: Vec<u8> = Vec::new();
    let count_u32 = u32::try_from(cmo_paths.len()).unwrap_or(u32::MAX);
    for cmo_path in cmo_paths {
        let raw = fs.read_bytes(cmo_path)?;
        let Some((magic, after_magic)) = raw.split_at_checked(OLANGBC_WIRE_MAGIC.len()) else {
            return Err(OlangError::BytecodeExecution {
                artifact: cmo_path.display().to_string(),
                reason: String::from("truncated .cmo/.ocmo magic header"),
            });
        };
        if magic != OLANGBC_WIRE_MAGIC {
            return Err(OlangError::BytecodeExecution {
                artifact: cmo_path.display().to_string(),
                reason: String::from("invalid .cmo/.ocmo magic header"),
            });
        }
        let Some((expected_sha, body)) = after_magic.split_at_checked(32) else {
            return Err(OlangError::BytecodeExecution {
                artifact: cmo_path.display().to_string(),
                reason: String::from("truncated .cmo/.ocmo SHA-256 digest"),
            });
        };
        if sha256_payload(body).as_bytes() != expected_sha {
            return Err(OlangError::BytecodeExecution {
                artifact: cmo_path.display().to_string(),
                reason: String::from(".cmo/.ocmo SHA-256 checksum mismatch"),
            });
        }
        let Some((&kind, unit_bytes)) = body.split_first() else {
            return Err(OlangError::BytecodeExecution {
                artifact: cmo_path.display().to_string(),
                reason: String::from("missing kind byte in .cmo/.ocmo"),
            });
        };
        if kind != 1 {
            return Err(OlangError::BytecodeExecution {
                artifact: cmo_path.display().to_string(),
                reason: format!("expected single-unit .cmo tag 1, got {kind}"),
            });
        }
        unit_payloads.extend_from_slice(unit_bytes);
    }
    let mut archive_body = Vec::with_capacity(unit_payloads.len().saturating_add(5));
    archive_body.push(2_u8);
    archive_body.extend_from_slice(&count_u32.to_le_bytes());
    archive_body.extend_from_slice(&unit_payloads);
    let digest = sha256_payload(&archive_body);
    let mut out = Vec::with_capacity(archive_body.len().saturating_add(40));
    out.extend_from_slice(OLANGBC_WIRE_MAGIC);
    out.extend_from_slice(digest.as_bytes());
    out.extend_from_slice(&archive_body);
    fs.write_bytes(cma_dest, &out)
}

/// Encodes an empty or 1-unit bootstrap `Stdlib` `.cma` `OLANGBC\x01` archive for `<where>/stdlib.cma`.
///
/// # Arguments
/// * `canonical_sig` - Canonical `Stdlib` signature text.
///
/// # Returns
/// Verified `OLANGBC\x01` `Archive` byte vector accepted by `olang-bc` and `olang-objinfo`.
#[must_use]
pub fn encode_prebuilt_stdlib_cma_bytes(canonical_sig: &str) -> Vec<u8> {
    let push_str = |buf: &mut Vec<u8>, text: &str| {
        let len = u32::try_from(text.len()).unwrap_or(0);
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(text.as_bytes());
    };
    let mut body = Vec::with_capacity(canonical_sig.len().saturating_add(128));
    body.push(2_u8);
    body.extend_from_slice(&1_u32.to_le_bytes());
    push_str(&mut body, "Stdlib");
    push_str(&mut body, "stdlib.ml");
    push_str(&mut body, canonical_sig);
    body.extend_from_slice(&0_u32.to_le_bytes());
    body.extend_from_slice(&0_u32.to_le_bytes());
    body.extend_from_slice(&1_u32.to_le_bytes());
    body.push(0_u8);
    body.extend_from_slice(&1_u32.to_le_bytes());
    push_str(&mut body, "__entry");
    body.extend_from_slice(&0_u16.to_le_bytes());
    body.extend_from_slice(&2_u32.to_le_bytes());
    body.push(0_u8);
    body.extend_from_slice(&0_u32.to_le_bytes());
    body.push(10_u8);
    body.extend_from_slice(&2_u32.to_le_bytes());
    body.extend_from_slice(&1_u32.to_le_bytes());
    body.extend_from_slice(&1_u32.to_le_bytes());
    body.extend_from_slice(&0_u32.to_le_bytes());
    body.extend_from_slice(&0_u32.to_le_bytes());

    let digest = sha256_payload(&body);
    let mut out = Vec::with_capacity(body.len().saturating_add(40));
    out.extend_from_slice(OLANGBC_WIRE_MAGIC);
    out.extend_from_slice(digest.as_bytes());
    out.extend_from_slice(&body);
    out
}

/// Executes a parsed [`OlangMklibCommand`] over injected [`DriverPorts`] and [`DriverToolchainPaths`].
///
/// # Arguments
/// * `cmd` - Validated [`OlangMklibCommand`].
/// * `toolchain` - Optional resolved [`DriverToolchainPaths`].
/// * `ports` - Mutable [`DriverPorts`] bundle.
///
/// # Returns
/// [`DriverExecution`] containing `stdout` and `stderr`.
///
/// # Errors
/// Returns [`OlangError`] on C stub compilation, shared/static archiving, `.cmxa`, or `.cma` failure.
pub fn execute_mklib_with_ports(
    cmd: &OlangMklibCommand,
    toolchain: Option<&DriverToolchainPaths>,
    ports: &mut DriverPorts<'_>,
) -> OlangResult<DriverExecution> {
    let args = match cmd {
        OlangMklibCommand::ShowVersion => {
            return Ok(DriverExecution {
                stdout: String::from(concat!(
                    "olang-mklib ",
                    env!("CARGO_PKG_VERSION"),
                    " (clean-room OCaml 5.5.2 ocamlmklib library packager)\n"
                )),
                stderr: String::new(),
            });
        }
        OlangMklibCommand::Build(a) => a,
    };
    let (ml_dir, ml_stem, c_dir, c_stem) = resolve_mklib_output_stems(args);
    ports.fs.create_dir_all(&ml_dir)?;
    let triple = match &args.target_triple {
        Some(t) => t.clone(),
        None => ports.llvm_target.host_target_triple()?,
    };
    let Some(tc) = toolchain else {
        return Err(OlangError::NativeLink {
            executable: ml_dir.join(&ml_stem),
            reason: String::from("olang-mklib requires DriverToolchainPaths"),
        });
    };

    let work_dir = ml_dir.join(format!(".olang_mklib_{ml_stem}"));
    ports.fs.create_dir_all(&work_dir)?;
    let result = run_mklib_in_workdir(
        args,
        (&ml_dir, &ml_stem, &c_dir, &c_stem, &work_dir),
        &triple,
        tc,
        ports,
    );
    let _ = ports.fs.remove_dir_all(&work_dir);
    result
}

/// Compiles `.c` inputs and emits C stub libraries, `<ml_stem>.cmxa`, and `<ml_stem>.cma` inside `work_dir`.
///
/// # Arguments
/// * `args` - [`OlangMklibArgs`].
/// * `paths` - `(ml_dir, ml_stem, c_dir, c_stem, work_dir)` tuple.
/// * `triple` - Target [`TargetTriple`].
/// * `tc` - [`DriverToolchainPaths`].
/// * `ports` - Mutable [`DriverPorts`].
///
/// # Returns
/// [`DriverExecution`].
///
/// # Errors
/// Returns [`OlangError`] on C compile, shared/static archiving, `.cmxa`, or `.cma` failure.
fn run_mklib_in_workdir(
    args: &OlangMklibArgs,
    paths: (&Path, &str, &Path, &str, &Path),
    triple: &TargetTriple,
    tc: &DriverToolchainPaths,
    ports: &mut DriverPorts<'_>,
) -> OlangResult<DriverExecution> {
    let (ml_dir, ml_stem, c_dir, c_stem, work_dir) = paths;
    let naming = ArtifactNamingConvention::for_object_format(triple.object_format());
    let obj_ext = naming.object_extension();
    let mut c_objs: Vec<PathBuf> = Vec::new();
    let mut native_units: Vec<DriverInput> = Vec::new();
    let mut cmo_paths: Vec<PathBuf> = Vec::new();

    let mut c_stub_args = crate::cli::default_driver_args_for_mklib(
        args.target_triple.clone(),
        args.debug_mode,
        args.ccopts.clone(),
    );
    for (idx, inp) in args.inputs.iter().enumerate() {
        match inp {
            MklibInput::CSource(c_src) => {
                let out_o = work_dir.join(format!("mklib_c_{idx}.{obj_ext}"));
                compile_c_stub_to_object(
                    c_src,
                    &out_o,
                    &c_stub_args,
                    triple,
                    Some(tc),
                    ports.runner,
                )?;
                c_objs.push(out_o);
            }
            MklibInput::CObject(c_obj) => c_objs.push(c_obj.clone()),
            MklibInput::NativeOcamlUnit(u) => {
                native_units.push(DriverInput::OcamlCompiledUnit(u.clone()));
            }
            MklibInput::BytecodeOcamlUnit(b) => cmo_paths.push(b.clone()),
            MklibInput::OcamlSource(src) => {
                let is_mli = src
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("mli"));
                if is_mli {
                    native_units.push(DriverInput::Interface(src.clone()));
                } else {
                    native_units.push(DriverInput::Implementation(src.clone()));
                }
            }
        }
    }

    let mut stderr = String::new();
    if !c_objs.is_empty() {
        let (_, log) = package_mklib_c_stubs(&c_objs, (c_dir, c_stem), args, triple, tc, ports)?;
        stderr.push_str(&log);
    }

    if !native_units.is_empty() {
        let cmxa_out = ml_dir.join(format!("{ml_stem}.cmxa"));
        c_stub_args.output_path = Some(cmxa_out);
        c_stub_args.link_artifact_mode = LinkArtifactMode::LibraryArchive;
        c_stub_args.include_dirs.clone_from(&args.include_dirs);
        let base_c = c_stem.strip_prefix("lib").unwrap_or(c_stem);
        if !c_objs.is_empty() {
            c_stub_args.cclibs.push(format!("-L{}", c_dir.display()));
            c_stub_args.cclibs.push(format!("-l{base_c}"));
        }
        for dir in &args.c_lib_dirs {
            c_stub_args.cclibs.push(format!("-L{}", dir.display()));
        }
        for lib in &args.c_libs {
            c_stub_args.cclibs.push(format!("-l{lib}"));
        }
        c_stub_args.cclibs.extend(args.cclibs.iter().cloned());
        c_stub_args.inputs = native_units;
        let sub_exec = execute_driver_with_ports(
            &OlangDriverCommand::Compile(Box::new(c_stub_args)),
            Some(tc),
            ports,
        )?;
        stderr.push_str(&sub_exec.stderr);
    }

    if !cmo_paths.is_empty() {
        let cma_out = ml_dir.join(format!("{ml_stem}.cma"));
        bundle_bytecode_units_to_cma(&cmo_paths, &cma_out, ports.fs)?;
    }

    Ok(DriverExecution {
        stdout: String::new(),
        stderr,
    })
}

/// Ordered `(alias_name, binary_kind, prefix_args)` table for `olang --install-opam-aliases <bin_dir>`.
const OPAM_ALIAS_SPECS: [(&str, OpamTargetBin, &[&str]); 14] = [
    (
        "ocamlopt",
        OpamTargetBin::Olang,
        &["--ocaml-persona=ocamlopt"],
    ),
    (
        "ocamlopt.opt",
        OpamTargetBin::Olang,
        &["--ocaml-persona=ocamlopt"],
    ),
    (
        "ocamlmklib",
        OpamTargetBin::Olang,
        &["--ocaml-persona=ocamlmklib"],
    ),
    ("ocamlc", OpamTargetBin::OlangBc, &["compile"]),
    ("ocamlc.opt", OpamTargetBin::OlangBc, &["compile"]),
    ("ocamlrun", OpamTargetBin::OlangBc, &["run"]),
    ("ocaml", OpamTargetBin::OlangBc, &["repl"]),
    ("ocamldebug", OpamTargetBin::OlangBc, &["debug"]),
    ("ocamllex", OpamTargetBin::OlangTools, &["lex"]),
    ("ocamlyacc", OpamTargetBin::OlangTools, &["yacc"]),
    ("ocamldep", OpamTargetBin::OlangTools, &["dep"]),
    ("ocamlobjinfo", OpamTargetBin::OlangTools, &["objinfo"]),
    ("ocamlformat", OpamTargetBin::OlangTools, &["fmt"]),
    ("ocamllsp", OpamTargetBin::OlangTools, &["lsp"]),
];

/// Selects which `olang` workspace binary backs an installed opam switch alias.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpamTargetBin {
    /// `olang` native compiler driver.
    Olang,
    /// `olang-bc` bytecode compiler / VM / REPL / time-travel debugger.
    OlangBc,
    /// `olang-tools` lexer/parser/dep/objinfo/formatter/LSP tool suite.
    OlangTools,
}

/// Resolves sibling `olang`, `olang-bc`, and `olang-tools` binary paths from `exe_hint`.
///
/// # Arguments
/// * `exe_hint` - Optional path to the running `olang` executable.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Tuple `(olang_bin, olang_bc_bin, olang_tools_bin)`.
fn resolve_opam_target_binaries(
    exe_hint: Option<&Path>,
    fs: &dyn FsPort,
) -> (PathBuf, PathBuf, PathBuf) {
    let olang_bin = exe_hint.map_or_else(|| PathBuf::from("olang"), Path::to_path_buf);
    let ext = olang_bin
        .extension()
        .and_then(|e| e.to_str())
        .filter(|s| !s.is_empty())
        .map_or_default(|s| format!(".{s}"));
    let sibling = |stem: &str| -> PathBuf {
        if let Some(dir) = olang_bin.parent().filter(|p| !p.as_os_str().is_empty()) {
            let cand = dir.join(format!("{stem}{ext}"));
            if fs.exists(&cand) {
                return cand;
            }
        }
        PathBuf::from(format!("{stem}{ext}"))
    };
    (
        olang_bin.clone(),
        sibling("olang-bc"),
        sibling("olang-tools"),
    )
}

/// Installs all 14 standard OCaml/opam executable wrappers into `bin_dir` plus prebuilt
/// `<where>/stdlib.cmi`, `<where>/stdlib.cmxa`, `<where>/stdlib.a`, and `<where>/stdlib.cma`.
///
/// # Arguments
/// * `bin_dir` - Target opam `bin/` directory receiving executable tool wrappers.
/// * `exe_hint` - Optional running `olang` binary path used to locate sibling `olang-bc` / `olang-tools`.
/// * `toolchain` - Optional resolved [`DriverToolchainPaths`].
/// * `ports` - Mutable [`DriverPorts`] bundle.
///
/// # Returns
/// [`DriverExecution`] summarizing the installed switch directory on `stdout`.
///
/// # Errors
/// Returns [`OlangError`] on filesystem write, permission, or prebuilt `stdlib` materialization failure.
pub fn install_opam_aliases(
    bin_dir: &Path,
    exe_hint: Option<&Path>,
    toolchain: Option<&DriverToolchainPaths>,
    ports: &mut DriverPorts<'_>,
) -> OlangResult<DriverExecution> {
    ports.fs.create_dir_all(bin_dir)?;
    let where_dir = bin_dir.join("lib").join("ocaml");
    ports.fs.create_dir_all(&where_dir)?;
    let (olang_bin, bc_bin, tools_bin) = resolve_opam_target_binaries(exe_hint, ports.fs);
    let triple = ports.llvm_target.host_target_triple()?;
    let obj_fmt = triple.object_format();

    for (alias_name, target_kind, prefix_args) in OPAM_ALIAS_SPECS {
        let target = match target_kind {
            OpamTargetBin::Olang => &olang_bin,
            OpamTargetBin::OlangBc => &bc_bin,
            OpamTargetBin::OlangTools => &tools_bin,
        };
        write_single_opam_wrapper(
            bin_dir,
            &where_dir,
            alias_name,
            target,
            prefix_args,
            obj_fmt,
            ports.fs,
        )?;
    }

    materialize_prebuilt_opam_stdlib(&where_dir, &triple, toolchain, ports)?;
    Ok(DriverExecution {
        stdout: format!(
            "installed 14 opam toolchain aliases in '{}' (where='{}')\n",
            bin_dir.display(),
            where_dir.display()
        ),
        stderr: String::new(),
    })
}

/// Writes an executable POSIX `#!/bin/sh` wrapper (and `.cmd` wrapper on Windows targets) for `alias_name`.
///
/// # Arguments
/// * `bin_dir` - Destination binary directory.
/// * `where_dir` - Prebuilt `<where>` `lib/ocaml` directory exported via `OLANG_OPAM_WHERE`.
/// * `alias_name` - Standard OCaml tool name (e.g. `"ocamlopt"`, `"ocamlc"`, `"ocamldep"`).
/// * `target_bin` - Backing `olang`, `olang-bc`, or `olang-tools` executable path.
/// * `prefix_args` - Fixed persona/subcommand prefix arguments.
/// * `obj_fmt` - Target [`ObjectContainerFormat`] (emits `.cmd` alongside `sh` on `CoffPe`).
/// * `fs` - [`FsPort`] implementation.
///
/// # Errors
/// Returns [`OlangError`] if writing or `chmod +x` fails.
fn write_single_opam_wrapper(
    bin_dir: &Path,
    where_dir: &Path,
    alias_name: &str,
    target_bin: &Path,
    prefix_args: &[&str],
    obj_fmt: ObjectContainerFormat,
    fs: &dyn FsPort,
) -> OlangResult<()> {
    let joined_prefix = prefix_args
        .iter()
        .map(|a| format!("\"{a}\""))
        .collect::<Vec<_>>()
        .join(" ");
    let sh_path = bin_dir.join(alias_name);
    let sh_body = format!(
        "#!/bin/sh\nOLANG_OPAM_WHERE=\"{}\"\nexport OLANG_OPAM_WHERE\nexec \"{}\" {joined_prefix} \"$@\"\n",
        where_dir.display(),
        target_bin.display(),
    );
    fs.write_bytes(&sh_path, sh_body.as_bytes())?;
    fs.set_executable(&sh_path)?;

    if obj_fmt == ObjectContainerFormat::CoffPe {
        let cmd_prefix = prefix_args.join(" ");
        let cmd_path = bin_dir.join(format!("{alias_name}.cmd"));
        let cmd_body = format!(
            "@echo off\r\nset \"OLANG_OPAM_WHERE={}\"\r\n\"{}\" {cmd_prefix} %*\r\n",
            where_dir.display(),
            target_bin.display(),
        );
        fs.write_bytes(&cmd_path, cmd_body.as_bytes())?;
    }
    Ok(())
}

/// Materializes prebuilt `<where>/stdlib.cmi`, `<where>/stdlib.cmxa`, `<where>/stdlib.a`, and
/// `<where>/stdlib.cma` inside `where_dir`.
///
/// # Arguments
/// * `where_dir` - Switch `lib/ocaml` directory.
/// * `triple` - Host [`TargetTriple`].
/// * `toolchain` - Optional [`DriverToolchainPaths`].
/// * `ports` - Mutable [`DriverPorts`].
///
/// # Errors
/// Returns [`OlangError`] on `stdlib` compilation or filesystem write failure.
fn materialize_prebuilt_opam_stdlib(
    where_dir: &Path,
    triple: &TargetTriple,
    toolchain: Option<&DriverToolchainPaths>,
    ports: &DriverPorts<'_>,
) -> OlangResult<()> {
    let stdlib_src_dir = toolchain.map_or_else(
        || discover_stdlib_dir_fallback(None, ports.fs),
        |tc| tc.stdlib_src_dir.clone(),
    );
    let stdlib_mli = stdlib_src_dir.join("stdlib.mli");
    let cmi_dest = where_dir.join("stdlib.cmi");
    let canonical_sig = if let Some(tc) = toolchain {
        let profile = StdlibCacheProfile {
            opt_level: OptimizationLevel::O2,
            debug_info: olang_codegen::DebugInfoMode::Disabled,
            lto_mode: olang_codegen::LtoMode::Disabled,
            cpu_policy: &olang_types::compiler::TargetCpuPolicy::GenericBaseline,
        };
        let prep = ensure_stdlib_artifacts_with_profile(
            tc,
            &BTreeSet::new(),
            &[],
            &profile,
            triple,
            (
                ports.fs,
                ports.runner,
                ports.mlir_session,
                ports.llvm_target,
            ),
        )?;
        copy_prebuilt_stdlib_from_cache(&prep, where_dir, ports.fs)?
    } else if ports.fs.exists(&stdlib_mli) {
        let mli_src = ports.fs.read_to_string(&stdlib_mli)?;
        let cfg = SemaConfig {
            include_dirs: vec![where_dir.to_path_buf()],
            emit_ocmi_output: Some(cmi_dest),
            alias_deps: SemaAliasDepsMode::NoAliasDeps,
            ..SemaConfig::default()
        };
        let typed = check_interface(&stdlib_mli, &mli_src, &cfg, Some(ports.fs))?;
        let sig_txt = emit_verified_cmi(&typed, &stdlib_mli, &cfg, Some(ports.fs))?;
        write_minimal_stdlib_native_archives(where_dir, ports.fs)?;
        sig_txt
    } else {
        let fallback_mli = Path::new("stdlib.mli");
        let cfg = SemaConfig {
            include_dirs: vec![where_dir.to_path_buf()],
            emit_ocmi_output: Some(cmi_dest),
            alias_deps: SemaAliasDepsMode::NoAliasDeps,
            ..SemaConfig::default()
        };
        let typed = check_interface(
            fallback_mli,
            "val ignore : 'a -> unit\n",
            &cfg,
            Some(ports.fs),
        )?;
        let sig_txt = emit_verified_cmi(&typed, fallback_mli, &cfg, Some(ports.fs))?;
        write_minimal_stdlib_native_archives(where_dir, ports.fs)?;
        sig_txt
    };

    let cma_bytes = encode_prebuilt_stdlib_cma_bytes(&canonical_sig);
    ports
        .fs
        .write_bytes(&where_dir.join("stdlib.cma"), &cma_bytes)
}

/// Copies cached `stdlib` `.ocmi`/`.cmi`, `.a`, and `.cmxa` artifacts from `prep` into `where_dir`.
///
/// # Arguments
/// * `prep` - [`crate::PreparedStdlib`] built by `ensure_stdlib_artifacts_with_profile`.
/// * `where_dir` - Switch `lib/ocaml` directory.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Canonical `Stdlib` signature text.
///
/// # Errors
/// Returns [`OlangError`] on file read/write failure.
fn copy_prebuilt_stdlib_from_cache(
    prep: &crate::PreparedStdlib,
    where_dir: &Path,
    fs: &dyn FsPort,
) -> OlangResult<String> {
    let src_cmi = prep.cmi_dir.join("stdlib.ocmi");
    let cmi_bytes = fs.read_bytes(&src_cmi)?;
    fs.write_bytes(&where_dir.join("stdlib.cmi"), &cmi_bytes)?;
    fs.write_bytes(&where_dir.join("stdlib.ocmi"), &cmi_bytes)?;
    let decoded = olang_sema::CompiledInterface::decode_bytes(&src_cmi, &cmi_bytes)?;

    let ar_bytes = if fs.exists(&prep.archive_path) {
        fs.read_bytes(&prep.archive_path)?
    } else {
        b"!<arch>\n".to_vec()
    };
    fs.write_bytes(&where_dir.join("stdlib.a"), &ar_bytes)?;
    fs.write_bytes(&where_dir.join("libstdlib.a"), &ar_bytes)?;

    let units: Vec<CmxaUnitEntry> = prep
        .linked_units
        .iter()
        .map(|u| CmxaUnitEntry {
            unit_name: u.unit_name.clone(),
            init_symbol: format!("{}__init", u.unit_sym),
            ocmx_filename: String::new(),
            ocmx_sha256_hex: String::new(),
        })
        .collect();
    CmxaArchiveManifest {
        archive_filename: String::from("stdlib.a"),
        units,
        ccopts: Vec::new(),
        cclibs: Vec::new(),
    }
    .write_to_fs(fs, &where_dir.join("stdlib.cmxa"))?;
    Ok(decoded.canonical_signature)
}

/// Writes minimal valid `stdlib.a` (`!<arch>\n`) and `stdlib.cmxa` (`OLANGCMXA\x01`) when no native toolchain is attached.
///
/// # Arguments
/// * `where_dir` - Switch `lib/ocaml` directory.
/// * `fs` - [`FsPort`] implementation.
///
/// # Errors
/// Returns [`OlangError`] on write failure.
fn write_minimal_stdlib_native_archives(where_dir: &Path, fs: &dyn FsPort) -> OlangResult<()> {
    fs.write_bytes(&where_dir.join("stdlib.a"), b"!<arch>\n")?;
    fs.write_bytes(&where_dir.join("libstdlib.a"), b"!<arch>\n")?;
    CmxaArchiveManifest {
        archive_filename: String::from("stdlib.a"),
        units: vec![CmxaUnitEntry {
            unit_name: String::from("Stdlib"),
            init_symbol: String::from("Stdlib__init"),
            ocmx_filename: String::new(),
            ocmx_sha256_hex: String::new(),
        }],
        ccopts: Vec::new(),
        cclibs: Vec::new(),
    }
    .write_to_fs(fs, &where_dir.join("stdlib.cmxa"))
}
