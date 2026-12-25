// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! 58+-key `-config` magic styles, `-for-pack` IR/OCMX rewriters, `olang-mklib`, `.cma` failsafe, and opam aliases.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use olang_codegen::{
    ExactArity, MockLlvmTarget, OcmxExportSymbol, OcmxSummary, UncurriedSymbolName,
};
use olang_driver::{
    ConfigMagicStyle, DriverPorts, DriverToolchainPaths, LinkedUnitSpec, MklibCustomMode,
    MklibDebugMode, MklibFailsafeMode, MklibInput, MklibVerboseMode, OlangDriverArgs,
    OlangDriverCommand, OlangMklibArgs, OlangMklibCommand, StdlibLinkMode,
    build_mklib_shared_dll_spec, build_ocaml_config_entries, build_ocaml_config_entries_with_style,
    bundle_bytecode_units_to_cma, discover_packed_siblings_in_dirs,
    discover_stdlib_dir_fallback_with_env, encode_prebuilt_stdlib_cma_bytes,
    execute_driver_with_ports, execute_mklib_with_ports, find_companion_ocaml_metadata,
    format_ocaml_config_table_with_style, host_toolchain_env, install_opam_aliases,
    lookup_ocaml_config_var_with_style, mangle_for_pack_unit_name, resolve_driver_toolchain,
    rewrite_mlir_spec_for_pack, rewrite_ocmx_exports_for_pack,
    synthesize_embedded_obj_startup_llvm_mlir, synthesize_shared_plugin_entry_llvm_mlir,
};
use olang_error::{OlangError, OlangResult};
use olang_mlir::{
    MeliorBackend, PersistentMlirSession,
    builder::{
        AttrFlag, BlockId, BlockSpec, BuiltinScalarType, FunctionDebugInfo, FunctionSpec, MlirAttr,
        MlirModuleSpec, MlirType, OpKind, SsaVal, SymbolVisibility,
    },
};
use olang_ports::{
    fs::{FsPort, InMemoryFs},
    process::{CommandOutput, RecordedProcessRunner},
};
use olang_types::{
    compiler::{
        CCompilerFlavor, NativeLinkerFlavor, OptimizationLevel, StaticArchiverFlavor, TargetTriple,
        UpperIdent,
    },
    modes::ProcessExitCode,
    paths::NonEmptyText,
};

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure message returned if `cond` is `false`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
pub(super) fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "phase4a_test",
            message: msg.to_owned(),
        })
    }
}

/// Converts a slice of `&str` CLI flags into `Vec<String>`.
///
/// # Arguments
/// * `raw` - Raw string slice.
///
/// # Returns
/// Owned `Vec<String>`.
pub(super) fn cli_vec(raw: &[&str]) -> Vec<String> {
    raw.iter().map(|s| (*s).to_owned()).collect()
}

/// Enqueues a mock subprocess response on `runner`.
///
/// # Arguments
/// * `runner` - [`RecordedProcessRunner`].
/// * `code` - Raw exit status code.
/// * `stdout` - Mock stdout bytes.
/// * `stderr` - Mock stderr bytes.
pub(super) fn push_proc(runner: &RecordedProcessRunner, code: i32, stdout: &[u8], stderr: &[u8]) {
    runner.push_response(Ok(CommandOutput {
        exit_code: ProcessExitCode::new(code),
        raw_stdout: stdout.to_vec(),
        raw_stderr: stderr.to_vec(),
        duration_ms: 1,
    }));
}

/// Extracts [`OlangDriverArgs`] from [`OlangDriverCommand::Compile`].
///
/// # Arguments
/// * `cmd` - Parsed [`OlangDriverCommand`].
///
/// # Returns
/// Unboxed [`OlangDriverArgs`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `cmd` is not `Compile`.
pub(super) fn unwrap_compile(cmd: OlangDriverCommand) -> OlangResult<OlangDriverArgs> {
    match cmd {
        OlangDriverCommand::Compile(boxed) => Ok(*boxed),
        OlangDriverCommand::ShowVersion
        | OlangDriverCommand::Probe(_)
        | OlangDriverCommand::Mklib(_)
        | OlangDriverCommand::InstallOpamAliases { .. } => Err(OlangError::CliUsage {
            tool: "phase4a_test",
            message: String::from("expected OlangDriverCommand::Compile"),
        }),
    }
}

/// Builds a synthetic [`DriverToolchainPaths`] inside `vfs` with minimal `stdlib` sources.
///
/// # Arguments
/// * `vfs` - [`InMemoryFs`] store.
///
/// # Returns
/// Populated [`DriverToolchainPaths`].
///
/// # Errors
/// Returns [`OlangError`] on `vfs` write failure.
pub(super) fn make_test_toolchain(vfs: &InMemoryFs) -> OlangResult<DriverToolchainPaths> {
    let stdlib_dir = PathBuf::from("/p4a/stdlib");
    let inc_dir = PathBuf::from("/p4a/include");
    let cache_dir = PathBuf::from("/p4a/cache");
    let rt_lib = PathBuf::from("/p4a/lib/libolang_rt.a");
    vfs.create_dir_all(&stdlib_dir)?;
    vfs.create_dir_all(&inc_dir.join("caml"))?;
    vfs.create_dir_all(&cache_dir)?;
    vfs.write_bytes(
        &stdlib_dir.join("stdlib.mli"),
        b"val ( + ) : int -> int -> int\n",
    )?;
    vfs.write_bytes(&stdlib_dir.join("stdlib.ml"), b"let ( + ) a b = a + b\n")?;
    vfs.write_bytes(
        &stdlib_dir.join("thread.mli"),
        b"val yield : unit -> unit\n",
    )?;
    vfs.write_bytes(&stdlib_dir.join("thread.ml"), b"let yield () = ()\n")?;
    vfs.write_bytes(&stdlib_dir.join("domain.mli"), b"type t = int\n")?;
    vfs.write_bytes(&stdlib_dir.join("domain.ml"), b"type t = int\n")?;
    vfs.write_bytes(&rt_lib, b"!<arch>\n")?;
    Ok(DriverToolchainPaths {
        stdlib_src_dir: stdlib_dir,
        rt_include_dir: inc_dir,
        cache_root_dir: cache_dir,
        libolang_rt_path: rt_lib,
        cc_bin: PathBuf::from("cc"),
        ar_bin: PathBuf::from("ar"),
        c_compiler: (CCompilerFlavor::PosixCc, PathBuf::from("cc")),
        archiver: (StaticArchiverFlavor::PosixAr, PathBuf::from("ar")),
        linker: (NativeLinkerFlavor::PosixCcDriver, PathBuf::from("cc")),
        msvc_lib_dirs: vec![PathBuf::from("/msvc/lib")],
        msvc_include_dirs: Vec::new(),
        msvc_profile_rt_lib: None,
        wasm_ld_bin: None,
        clang_resource_include_dir: None,
        wasi_crt: olang_driver::WasiCrtArtifacts::default(),
        wasm_opt_bin: None,
        wasm2wat_bin: None,
        wasm_tools_bin: None,
        wasi_adapter_wasm: None,
    })
}

/// Verifies 58+-key `-config` / `-config-var` across all targets and both [`ConfigMagicStyle`] modes,
/// `.cmi`/`.cmx` companion discovery, Mach-O/ELF/COFF stackmap stubs, and `-for-pack` IR rewriting.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn config_58_keys_magic_styles_macho_stackmaps_and_for_pack_rewrite_covered() -> OlangResult<()> {
    let stdlib_p = Path::new("/opt/olang/lib/ocaml");
    for raw_t in [
        "aarch64-apple-darwin",
        "x86_64-unknown-linux-gnu",
        "x86_64-pc-windows-msvc",
        "wasm32-wasip1",
        "wasm64-unknown-unknown",
    ] {
        let triple = TargetTriple::new(raw_t)?;
        let clean = build_ocaml_config_entries(stdlib_p, &triple);
        let bridge = build_ocaml_config_entries_with_style(
            stdlib_p,
            &triple,
            ConfigMagicStyle::Ocaml55Bridge,
        );
        check(
            clean.len() >= 58 && bridge.len() == clean.len(),
            "58+ dune -config keys populated",
        )?;
        for req_key in [
            "ocamlc_cflags",
            "ocamlc_cppflags",
            "ocamlopt_cflags",
            "ocamlopt_cppflags",
            "bytecomp_c_compiler",
            "bytecomp_c_libraries",
            "native_c_compiler",
            "native_c_libraries",
            "native_pack_linker",
            "ranlib",
            "ar",
            "asm",
            "asm_cfi_supported",
            "with_frame_pointers",
            "profinfo",
            "tsan",
            "mkdll",
            "mkexe",
            "mkmaindll",
            "flambda",
            "safe_string",
            "default_safe_string",
            "windows_unicode",
            "supports_shared_libraries",
            "exec_magic_number",
        ] {
            let v = lookup_ocaml_config_var_with_style(
                req_key,
                stdlib_p,
                &triple,
                ConfigMagicStyle::Ocaml55Bridge,
            )?;
            check(!v.is_empty(), "every required dune config key resolves")?;
        }
        let tbl = format_ocaml_config_table_with_style(
            stdlib_p,
            &triple,
            ConfigMagicStyle::Ocaml55Bridge,
        );
        check(
            tbl.contains("cmi_magic_number: OLANGBRI0552")
                && tbl.contains("ast_impl_magic_number: Caml1999M035"),
            "--ocaml-bridge reports clean-room dual-format OLANGBRI0552 and PPX Caml1999M035",
        )?;
    }
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    check(
        lookup_ocaml_config_var_with_style(
            "missing_key",
            stdlib_p,
            &darwin,
            ConfigMagicStyle::CleanRoomOlang,
        )
        .is_err(),
        "unknown -config-var key rejected",
    )?;

    exercise_companion_stackmaps_and_pack_rewriter(&darwin)
}

/// Exercises `.cmi`/`.cmx` companion discovery, Mach-O/ELF/COFF stackmaps, and `rewrite_mlir_spec_for_pack`.
///
/// # Arguments
/// * `darwin` - `aarch64-apple-darwin` [`TargetTriple`].
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn exercise_companion_stackmaps_and_pack_rewriter(darwin: &TargetTriple) -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    vfs.write_bytes(Path::new("/objs/foo.cmx"), b"x")?;
    vfs.write_bytes(Path::new("/inc/bar.cmi"), b"y")?;
    check(
        find_companion_ocaml_metadata(Path::new("/objs/foo.o"), &[], &vfs)
            == Some(PathBuf::from("/objs/foo.cmx"))
            && find_companion_ocaml_metadata(
                Path::new("/other/Bar.o"),
                &[PathBuf::from("/inc")],
                &vfs,
            ) == Some(PathBuf::from("/inc/bar.cmi")),
        "find_companion_ocaml_metadata recognizes .cmx and .cmi",
    )?;

    let units = vec![LinkedUnitSpec::from_unit_name("Plugin")];
    let elf = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let coff = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let m_plug = synthesize_shared_plugin_entry_llvm_mlir(&units, darwin);
    let e_plug = synthesize_shared_plugin_entry_llvm_mlir(&units, &elf);
    let c_plug = synthesize_shared_plugin_entry_llvm_mlir(&units, &coff);
    let m_emb = synthesize_embedded_obj_startup_llvm_mlir(&units, StdlibLinkMode::NoStdlib, darwin);
    check(
        m_plug.contains("section$start$__LLVM_STACKMAPS$__llvm_stackmaps")
            && m_plug.contains("olang_rt_register_llvm_stackmap_range")
            && m_emb.contains("olang_rt_register_llvm_stackmap_range")
            && e_plug.contains("olang_rt_register_llvm_stackmaps")
            && !c_plug.contains("olang_rt_register_llvm_stackmap"),
        "Mach-O, ELF, and COFF stackmap registration stubs verified",
    )?;

    check(
        mangle_for_pack_unit_name("Outer.Inner", "Utils") == "Outer__Inner__Utils",
        "dotted -for-pack mangling",
    )?;
    let sum_a = OcmxSummary::from_exports(
        UpperIdent::new("PackA__Sib")?,
        darwin.clone(),
        OptimizationLevel::O2,
        Vec::new(),
    );
    let sum_b = OcmxSummary::from_exports(
        UpperIdent::new("Other__Ignored")?,
        darwin.clone(),
        OptimizationLevel::O2,
        Vec::new(),
    );
    sum_a.write_to_fs(&vfs, Path::new("/pk/sib.cmx"))?;
    sum_b.write_to_fs(&vfs, Path::new("/pk/ignored.ocmx"))?;
    vfs.write_bytes(Path::new("/pk/corrupt.ocmx"), b"bad")?;
    let cands = BTreeSet::from([
        String::from("Sib"),
        String::from("Ignored"),
        String::from("Corrupt"),
        String::from("Absent"),
    ]);
    let found_sibs =
        discover_packed_siblings_in_dirs("PackA", &cands, &[PathBuf::from("/pk")], &vfs);
    check(
        found_sibs == BTreeSet::from([String::from("Sib")]),
        "discover_packed_siblings_in_dirs matches only PackA__* summaries",
    )?;

    exercise_pack_mlir_and_export_rewrites()
}

/// Builds the synthetic `MlirModuleSpec` input for [`exercise_pack_mlir_and_export_rewrites`].
///
/// # Returns
/// Synthetic `MlirModuleSpec` exercising all `MlirAttr` and CFG terminator variants.
fn build_synthetic_pack_rewrite_spec() -> MlirModuleSpec {
    let i1_val = SsaVal {
        id: 0,
        ty: MlirType::Builtin(BuiltinScalarType::I1),
    };
    let s = String::from;
    MlirModuleSpec {
        functions: vec![
            FunctionSpec {
                sym_name: s("Utils__helper"),
                visibility: SymbolVisibility::Public,
                arg_types: Vec::new(),
                ret_types: Vec::new(),
                blocks: vec![BlockSpec {
                    args: Vec::new(),
                    ops: vec![
                        OpKind::FuncCall {
                            callee: s("Utils__sub"),
                            args: Vec::new(),
                            results: Vec::new(),
                        },
                        OpKind::FuncCall {
                            callee: s("olang_rt_alloc"),
                            args: Vec::new(),
                            results: Vec::new(),
                        },
                        OpKind::Generic {
                            op_name: s("test.op"),
                            operands: Vec::new(),
                            results: Vec::new(),
                            attrs: vec![
                                (s("value"), MlirAttr::Str(s("Utils__literal_untouched"))),
                                (s("callee"), MlirAttr::Str(s("olang_global_Sib_val"))),
                                (s("prim"), MlirAttr::SymRef(s("olang_prim_Sib_fn"))),
                                (s("vt"), MlirAttr::SymRef(s("__olang_vtable_Utils_cls"))),
                                (s("ext"), MlirAttr::Str(s("caml_int_of_string"))),
                                (s("f"), MlirAttr::Flag(AttrFlag::Enabled)),
                                (s("b"), MlirAttr::I8(1)),
                                (s("i"), MlirAttr::I32(2)),
                                (s("l"), MlirAttr::I64(3)),
                                (s("d"), MlirAttr::F64Bits(0)),
                                (s("a"), MlirAttr::DenseI64Array(vec![1])),
                            ],
                        },
                        OpKind::CfBr {
                            dest: BlockId::ENTRY,
                            args: Vec::new(),
                        },
                        OpKind::CfCondBr {
                            cond: i1_val,
                            true_dest: BlockId::ENTRY,
                            true_args: Vec::new(),
                            false_dest: BlockId::ENTRY,
                            false_args: Vec::new(),
                        },
                        OpKind::CfSwitch {
                            flag: i1_val,
                            default_dest: BlockId::ENTRY,
                            default_args: Vec::new(),
                            cases: Vec::new(),
                        },
                        OpKind::FuncReturn {
                            operands: Vec::new(),
                        },
                    ],
                }],
                num_ssa_vals: 1,
                debug: FunctionDebugInfo::empty(),
            },
            FunctionSpec {
                sym_name: s("external_keep"),
                visibility: SymbolVisibility::Private,
                arg_types: Vec::new(),
                ret_types: Vec::new(),
                blocks: Vec::new(),
                num_ssa_vals: 0,
                debug: FunctionDebugInfo::empty(),
            },
        ],
    }
}

/// Covers every `OpKind` and `MlirAttr` arm of `rewrite_mlir_spec_for_pack` and `rewrite_ocmx_exports_for_pack`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn exercise_pack_mlir_and_export_rewrites() -> OlangResult<()> {
    let mut spec = build_synthetic_pack_rewrite_spec();
    rewrite_mlir_spec_for_pack(
        &mut spec,
        "Utils",
        "PackA__Utils",
        &[(String::from("Sib"), String::from("PackA__Sib"))],
    );
    check(
        spec.functions.first().map(|f| f.sym_name.as_str()) == Some("PackA__Utils__helper")
            && spec.functions.get(1).map(|f| f.sym_name.as_str()) == Some("external_keep"),
        "rewrite_mlir_spec_for_pack mangled unit and left external declarations intact",
    )?;
    let mut exports = vec![
        OcmxExportSymbol::new(
            NonEmptyText::new("helper")?,
            ExactArity::new(1)?,
            UncurriedSymbolName::new("Utils__helper")?,
        ),
        OcmxExportSymbol::new(
            NonEmptyText::new("ext")?,
            ExactArity::new(1)?,
            UncurriedSymbolName::new("Other__ext")?,
        ),
    ];
    rewrite_ocmx_exports_for_pack(&mut exports, "Utils", "PackA__Utils");
    check(
        exports.first().map(|e| e.direct_entry_symbol.as_str()) == Some("PackA__Utils__helper")
            && exports.get(1).map(|e| e.direct_entry_symbol.as_str()) == Some("Other__ext"),
        "rewrite_ocmx_exports_for_pack mangled matching exports only",
    )
}

/// Covers `olang-mklib` CLI, `src/bin/olang_mklib.rs` binary execution, C/OCaml/`.cma` packaging,
/// `-failsafe` fallback, and `install_opam_aliases` across POSIX and Windows targets.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn olang_mklib_binary_cma_failsafe_and_opam_aliases_covered() -> OlangResult<()> {
    let mklib_bin = env!("CARGO_BIN_EXE_olang-mklib");
    let ok_out = Command::new(mklib_bin)
        .arg("-version")
        .output()
        .map_err(|e| OlangError::io(Path::new(mklib_bin), e))?;
    let err_out = Command::new(mklib_bin)
        .arg("--bad-mklib-flag")
        .output()
        .map_err(|e| OlangError::io(Path::new(mklib_bin), e))?;
    check(
        ok_out.status.success()
            && String::from_utf8_lossy(&ok_out.stdout).contains("olang-mklib")
            && !err_out.status.success(),
        "olang-mklib binary entrypoint success and error exit codes verified",
    )?;

    check(
        OlangMklibCommand::parse(&cli_vec(&["--version"]))? == OlangMklibCommand::ShowVersion
            && MklibInput::parse("a.c").is_ok()
            && MklibInput::parse("a.o").is_ok()
            && MklibInput::parse("a.cmx").is_ok()
            && MklibInput::parse("a.cmo").is_ok()
            && MklibInput::parse("a.ml").is_ok()
            && MklibInput::parse("a.mli").is_ok()
            && MklibInput::parse("a.unknown").is_err(),
        "MklibInput extensions verified",
    )?;
    for bad_mk in [&["--unknown"][..], &["-o"], &["-o", "   "], &["-custom"]] {
        check(
            OlangMklibCommand::parse(&cli_vec(bad_mk)).is_err(),
            "invalid olang-mklib CLI rejected",
        )?;
    }

    let parsed_mk = OlangMklibCommand::parse(&cli_vec(&[
        "-o",
        "/mk/out/mylib",
        "-oc",
        "/mk/out/libstubs",
        "--target",
        "aarch64-apple-darwin",
        "--target=aarch64-apple-darwin",
        "-failsafe",
        "-g",
        "-v",
        "-I",
        "/mk/inc",
        "-dllpath",
        "/mk/r1",
        "-rpath",
        "/mk/r2",
        "-R/mk/r3",
        "-L",
        "/mk/l1",
        "-L/mk/l2",
        "-l",
        "z",
        "-lm",
        "-ldopt",
        "-Wl,-S",
        "-ccopt",
        "-O2",
        "-cclib",
        "-lpthread",
        "/mk/src/stub.c",
        "/mk/src/pre.o",
        "/mk/src/m.mli",
        "/mk/src/m.ml",
        "/mk/src/b.cmo",
    ]))?;
    let OlangMklibCommand::Build(ref mk_args) = parsed_mk else {
        return Err(OlangError::CliUsage {
            tool: "test",
            message: String::from("expected Mklib Build"),
        });
    };
    check(
        mk_args.failsafe_mode == MklibFailsafeMode::FallbackToStatic
            && mk_args.debug_mode == MklibDebugMode::Enabled
            && mk_args.verbose_mode == MklibVerboseMode::Verbose
            && mk_args.rpaths.len() == 3
            && mk_args.c_lib_dirs.len() == 2
            && mk_args.c_libs.len() == 2,
        "all olang-mklib flags parsed",
    )?;

    exercise_mklib_execution_and_cma_errors(&parsed_mk, mk_args)?;
    exercise_install_opam_aliases_all_modes()
}

/// Builds `(sample_cma, valid_cmo)` test bytecode artifacts and stages `/mk/src/*` inside `vfs`.
///
/// # Arguments
/// * `vfs` - Target [`InMemoryFs`].
///
/// # Returns
/// Pair `(sample_cma, valid_cmo)` byte vectors.
///
/// # Errors
/// Returns [`OlangError`] on virtual filesystem write failure.
fn stage_mklib_test_sources_and_cmo(vfs: &InMemoryFs) -> OlangResult<(Vec<u8>, Vec<u8>)> {
    let sample_cma = encode_prebuilt_stdlib_cma_bytes("val x : int\n");
    let unit_tail = sample_cma.get(45..).unwrap_or(&[]);
    let mut single_body = Vec::with_capacity(unit_tail.len().saturating_add(1));
    single_body.push(1_u8);
    single_body.extend_from_slice(unit_tail);
    let single_sha = olang_codegen::sha256_payload(&single_body);
    let mut valid_cmo = Vec::new();
    valid_cmo.extend_from_slice(b"OLANGBC\x01");
    valid_cmo.extend_from_slice(single_sha.as_bytes());
    valid_cmo.extend_from_slice(&single_body);

    vfs.create_dir_all(Path::new("/mk/src"))?;
    vfs.write_bytes(
        Path::new("/mk/src/stub.c"),
        b"int c_stub(void){return 1;}\n",
    )?;
    vfs.write_bytes(Path::new("/mk/src/pre.o"), b"obj")?;
    vfs.write_bytes(Path::new("/mk/src/m.mli"), b"val v : int\n")?;
    vfs.write_bytes(Path::new("/mk/src/m.ml"), b"let v = 42\n")?;
    vfs.write_bytes(Path::new("/mk/src/b.cmo"), &valid_cmo)?;
    Ok((sample_cma, valid_cmo))
}

/// Exercises `execute_mklib_with_ports` (`-failsafe`, `StrictShared`, `StaticCustomOnly`) and `.cma` rejections.
///
/// # Arguments
/// * `parsed_mk` - Parsed [`OlangMklibCommand`].
/// * `mk_args` - Parsed [`OlangMklibArgs`].
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn exercise_mklib_execution_and_cma_errors(
    parsed_mk: &OlangMklibCommand,
    mk_args: &OlangMklibArgs,
) -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let mut tc = make_test_toolchain(&vfs)?;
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

    let ver_exec = execute_driver_with_ports(
        &OlangDriverCommand::Mklib(Box::new(OlangMklibCommand::ShowVersion)),
        None,
        &mut ports,
    )?;
    check(
        ver_exec.stdout.contains("olang-mklib"),
        "Mklib ShowVersion via execute_driver_with_ports",
    )?;
    check(
        execute_mklib_with_ports(parsed_mk, None, &mut ports).is_err(),
        "Mklib Build without toolchain returns NativeLink error",
    )?;

    let (sample_cma, valid_cmo) = stage_mklib_test_sources_and_cmo(&vfs)?;

    // 1) C compile (0), ar C static (0), cc -shared fails (1 -> failsafe fallback!), stdlib ar (0), cmxa ar (0):
    push_proc(&runner, 0, b"", b"");
    push_proc(&runner, 0, b"", b"");
    push_proc(&runner, 1, b"", b"shared ld fail");
    push_proc(&runner, 0, b"", b"");
    push_proc(&runner, 0, b"", b"");
    let mk_res = execute_driver_with_ports(
        &OlangDriverCommand::Mklib(Box::new(parsed_mk.clone())),
        Some(&tc),
        &mut ports,
    )?;
    check(
        mk_res
            .stderr
            .contains("falling back to static -custom archive")
            && vfs.exists(Path::new("/mk/out/mylib.cmxa"))
            && vfs.exists(Path::new("/mk/out/mylib.cma")),
        "olang-mklib -failsafe fallback + .cmxa + .cma succeeded",
    )?;

    // 2) StrictShared failure + StaticCustomOnly + precompiled NativeOcamlUnit + Windows COFF dll spec:
    let mut strict_args = mk_args.clone();
    strict_args.failsafe_mode = MklibFailsafeMode::StrictShared;
    strict_args.inputs = vec![MklibInput::CObject(PathBuf::from("/mk/src/pre.o"))];
    push_proc(&runner, 0, b"", b"");
    push_proc(&runner, 1, b"", b"strict dll fail");
    check(
        execute_mklib_with_ports(
            &OlangMklibCommand::Build(Box::new(strict_args.clone())),
            Some(&tc),
            &mut ports,
        )
        .is_err(),
        "StrictShared dll failure returns error",
    )?;

    strict_args.custom_mode = MklibCustomMode::StaticCustomOnly;
    strict_args.ml_output_prefix = None;
    strict_args.c_output_prefix = None;
    let pre_ocmx = PathBuf::from("/mk/src/u.cmx");
    OcmxSummary::from_exports(
        UpperIdent::new("U")?,
        TargetTriple::new("aarch64-apple-darwin")?,
        OptimizationLevel::O2,
        Vec::new(),
    )
    .write_to_fs(&vfs, &pre_ocmx)?;
    vfs.write_bytes(Path::new("/mk/src/u.o"), b"obj")?;
    strict_args
        .inputs
        .push(MklibInput::NativeOcamlUnit(pre_ocmx));
    tc.archiver = (StaticArchiverFlavor::LlvmAr, PathBuf::from("llvm-ar"));
    push_proc(&runner, 0, b"", b"");
    push_proc(&runner, 0, b"", b"");
    push_proc(&runner, 0, b"", b"");
    let _ = execute_mklib_with_ports(
        &OlangMklibCommand::Build(Box::new(strict_args.clone())),
        Some(&tc),
        &mut ports,
    )?;

    // Windows COFF build_mklib_shared_dll_spec, ELF shared spec, and malformed .cmo rejections:
    verify_mklib_shared_specs_and_cma_rejections(
        &vfs,
        &mut tc,
        &mut strict_args,
        &valid_cmo,
        &sample_cma,
    )
}

/// Verifies COFF/ELF `build_mklib_shared_dll_spec` flags and `bundle_bytecode_units_to_cma` rejections.
///
/// # Arguments
/// * `vfs` - Virtual [`InMemoryFs`].
/// * `tc` - Mutable [`DriverToolchainPaths`].
/// * `strict_args` - Mutable [`OlangMklibArgs`].
/// * `valid_cmo` - Valid single-unit `.cmo` byte slice.
/// * `sample_cma` - Multi-unit `.cma` archive byte slice.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn verify_mklib_shared_specs_and_cma_rejections(
    vfs: &InMemoryFs,
    tc: &mut DriverToolchainPaths,
    strict_args: &mut OlangMklibArgs,
    valid_cmo: &[u8],
    sample_cma: &[u8],
) -> OlangResult<()> {
    let coff = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let elf = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    tc.libolang_rt_path = PathBuf::from("/p4a/lib/olang_rt.lib");
    strict_args.c_libs = vec![String::from("ws2_32.lib"), String::from("bcrypt")];
    let coff_dll = build_mklib_shared_dll_spec(
        &[PathBuf::from("s.obj")],
        Path::new("dlls.dll"),
        strict_args,
        &coff,
        tc,
    );
    let elf_dll = build_mklib_shared_dll_spec(
        &[PathBuf::from("s.o")],
        Path::new("dlls.so"),
        strict_args,
        &elf,
        tc,
    );
    check(
        coff_dll.args.iter().any(|a| a == "/DLL") && elf_dll.args.iter().any(|a| a == "-shared"),
        "COFF and ELF mklib shared library specs verified",
    )?;

    let mut bad_sha = valid_cmo.to_vec();
    if let Some(b) = bad_sha.get_mut(10) {
        *b ^= 0xFF;
    }
    let empty_kind_sha = olang_codegen::sha256_payload(&[]);
    let mut empty_kind = b"OLANGBC\x01".to_vec();
    empty_kind.extend_from_slice(empty_kind_sha.as_bytes());
    for (idx, bad_bytes) in [
        &b"short"[..],
        b"BADMAGIC012345678901234567890123456789012",
        b"OLANGBC\x01short_sha",
        &bad_sha,
        &empty_kind,
        sample_cma,
    ]
    .into_iter()
    .enumerate()
    {
        let p = PathBuf::from(format!("/mk/bad_{idx}.cmo"));
        vfs.write_bytes(&p, bad_bytes)?;
        check(
            bundle_bytecode_units_to_cma(&[p], Path::new("/mk/bad.cma"), vfs).is_err(),
            "malformed .cmo rejected by bundle_bytecode_units_to_cma",
        )?;
    }
    Ok(())
}

/// Covers `install_opam_aliases` across POSIX/Windows, present/missing toolchain, and `OLANG_OPAM_WHERE`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn exercise_install_opam_aliases_all_modes() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let tc = make_test_toolchain(&vfs)?;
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

    // 1) With toolchain + sibling binaries on disk:
    vfs.create_dir_all(Path::new("/cargo/bin"))?;
    vfs.write_bytes(Path::new("/cargo/bin/olang"), b"")?;
    vfs.write_bytes(Path::new("/cargo/bin/olang-bc"), b"")?;
    push_proc(&runner, 0, b"", b"");
    let out1 = install_opam_aliases(
        Path::new("/sw1/bin"),
        Some(Path::new("/cargo/bin/olang")),
        Some(&tc),
        &mut ports,
    )?;
    check(
        out1.stdout.contains("installed 14 opam toolchain aliases")
            && vfs.is_executable(Path::new("/sw1/bin/ocamlopt"))
            && vfs.is_executable(Path::new("/sw1/bin/ocamlc"))
            && vfs.is_executable(Path::new("/sw1/bin/ocamlmklib"))
            && vfs.is_executable(Path::new("/sw1/bin/ocamllsp"))
            && vfs.exists(Path::new("/sw1/bin/lib/ocaml/stdlib.cmi"))
            && vfs.exists(Path::new("/sw1/bin/lib/ocaml/stdlib.cmxa"))
            && vfs.exists(Path::new("/sw1/bin/lib/ocaml/stdlib.a"))
            && vfs.exists(Path::new("/sw1/bin/lib/ocaml/stdlib.cma")),
        "all 14 opam wrappers and 4 prebuilt stdlib artifacts installed",
    )?;

    // 2) Windows CoffPe target + None toolchain + empty vfs fallback:
    let empty_vfs = InMemoryFs::new();
    let coff = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let coff_llvm = MockLlvmTarget::new(coff);
    let mut coff_ports = DriverPorts {
        fs: &empty_vfs,
        runner: &runner,
        mlir_backend: &mut mlir,
        mlir_session: &session,
        llvm_target: &coff_llvm,
    };
    let _ = execute_driver_with_ports(
        &OlangDriverCommand::InstallOpamAliases {
            bin_dir: PathBuf::from("/win_sw/bin"),
        },
        None,
        &mut coff_ports,
    )?;
    check(
        empty_vfs.exists(Path::new("/win_sw/bin/ocamlopt.cmd"))
            && empty_vfs.exists(Path::new("/win_sw/bin/lib/ocaml/stdlib.cmi")),
        "Windows .cmd opam wrappers and fallback stdlib artifacts generated",
    )?;

    let mut env = host_toolchain_env();
    let _ = env.insert(
        String::from("OLANG_OPAM_WHERE"),
        String::from("/sw1/bin/lib/ocaml"),
    );
    check(
        discover_stdlib_dir_fallback_with_env(None, Some(&env), &vfs)
            == Path::new("/sw1/bin/lib/ocaml"),
        "OLANG_OPAM_WHERE resolves installed switch stdlib directory",
    )?;
    let _ = env.insert(
        String::from("OLANG_OPAM_WHERE"),
        String::from("/nonexistent/opam/where"),
    );
    let _ = discover_stdlib_dir_fallback_with_env(None, Some(&env), &vfs);
    let _ = resolve_driver_toolchain(
        &OlangDriverCommand::InstallOpamAliases {
            bin_dir: PathBuf::from("/sw1/bin"),
        },
        None,
        &env,
        &vfs,
        &runner,
        &llvm,
    )?;
    let _ = resolve_driver_toolchain(
        &OlangDriverCommand::Mklib(Box::new(OlangMklibCommand::ShowVersion)),
        None,
        &env,
        &vfs,
        &runner,
        &llvm,
    )?;
    Ok(())
}
