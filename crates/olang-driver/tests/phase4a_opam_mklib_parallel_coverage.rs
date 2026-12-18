// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: specs/08-driver-cli-and-packaging.md
//! Phase 4A (`Section 11`) integration and 100%-branch-coverage tests for `olang-driver`.
//!
//! Exercises `ocamlopt`/`ocamlmklib` `argv[0]` personas, `olang-mklib`, `--install-opam-aliases`,
//! 58+-key `-config` (`CleanRoomOlang` & `Ocaml55Bridge`), `.cmi`/`.cmx`/`.cmt`/`.cmti` interop,
//! all `dune`/`opam` CLI flags, collision-free `-for-pack` symbol mangling, `OcmxArtifactCache`
//! `O(1)` demand loading, parallel multi-core `std::thread::scope` Kahn wave compilation, and
//! SCC-scoped WebAssembly `--asyncify-onlylist` tail-call (`return_call`) preservation.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

use olang_codegen::{
    DebugInfoMode, ExactArity, LtoMode, MockLlvmTarget, OcmxArtifactCache, OcmxExportSymbol,
    OcmxSummary, UncurriedSymbolName,
};
use olang_driver::{
    AbsnameMode, ArtifactExtensionStyle, BinAnnotMode, ConfigMagicStyle, CustomRuntimeMode,
    DiagnosticColorMode, DiagnosticErrorStyle, DriverPersona, DriverPorts, DriverToolchainPaths,
    DumpIrFlag, FunctionSectionsMode, KeepDocsMode, KeepLocsMode, LabelsMode, LinkArtifactMode,
    LinkedUnitSpec, MklibCustomMode, MklibDebugMode, MklibFailsafeMode, MklibInput,
    MklibVerboseMode, OlangDriverArgs, OlangDriverCommand, OlangMklibArgs, OlangMklibCommand,
    OpaqueMode, PervasivesOpenMode, PrincipalTypingMode, PrintInferredIntfMode, RectypesMode,
    ShortPathsMode, StdlibCacheProfile, StdlibLinkMode, StopAfterStage, StrictFormatsMode,
    StrictSequenceMode, TextAnnotMode, ThreadFlagMode, UnboxedTypesPolicy, UnitCodegenConfig,
    UnitDepNode, UnitLinkRole, build_coff_msvc_link_spec, build_mklib_shared_dll_spec,
    build_ocaml_config_entries, build_ocaml_config_entries_with_style,
    bundle_bytecode_units_to_cma, compile_ml_unit_with_config_and_cache,
    compute_wat_asyncify_onlylist, desugar_wat_return_calls_for_onlylist,
    discover_packed_siblings_in_dirs, discover_stdlib_dir_fallback_with_env,
    encode_prebuilt_stdlib_cma_bytes, ensure_stdlib_artifacts_with_profile, execute_driver,
    execute_driver_with_ports, execute_mklib_with_ports, find_companion_ocaml_metadata,
    format_binaryen_asyncify_onlylist_arg, format_ocaml_config_table_with_style,
    host_toolchain_env, install_opam_aliases, lookup_ocaml_config_var_with_style,
    mangle_for_pack_unit_name, resolve_driver_toolchain, rewrite_mlir_spec_for_pack,
    rewrite_ocmx_exports_for_pack, rewrite_wat_for_binaryen_asyncify, stdlib_build_waves,
    synthesize_embedded_obj_startup_llvm_mlir, synthesize_shared_plugin_entry_llvm_mlir,
    toposort_unit_waves, try_build_direct_macho_ld_spec,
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
    fs::{FsPort, InMemoryFs, StdFs},
    process::{CommandOutput, RecordedProcessRunner},
};
use olang_sema::SemaConfig;
use olang_types::{
    compiler::{
        CCompilerFlavor, NativeLinkerFlavor, OptimizationLevel, PgoMode, StaticArchiverFlavor,
        TargetCpuPolicy, TargetTriple, UpperIdent,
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
fn check(cond: bool, msg: &str) -> OlangResult<()> {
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
fn cli_vec(raw: &[&str]) -> Vec<String> {
    raw.iter().map(|s| (*s).to_owned()).collect()
}

/// Enqueues a mock subprocess response on `runner`.
///
/// # Arguments
/// * `runner` - [`RecordedProcessRunner`].
/// * `code` - Raw exit status code.
/// * `stdout` - Mock stdout bytes.
/// * `stderr` - Mock stderr bytes.
fn push_proc(runner: &RecordedProcessRunner, code: i32, stdout: &[u8], stderr: &[u8]) {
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
fn unwrap_compile(cmd: OlangDriverCommand) -> OlangResult<OlangDriverArgs> {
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
fn make_test_toolchain(vfs: &InMemoryFs) -> OlangResult<DriverToolchainPaths> {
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
    let db = dir_b.display().to_string();
    let td = tmp_dir.display().to_string();
    let exe_path = tmp_dir.join("dual_pack_app");

    let steps: Vec<Vec<String>> = vec![
        cli_vec(&[
            "--ocaml-persona=ocamlopt",
            "-c",
            "-for-pack",
            "Pack_a",
            &format!("{da}/utils.ml"),
            "-o",
            &format!("{da}/utils.cmx"),
        ]),
        cli_vec(&[
            "--ocaml-persona=ocamlopt",
            "-c",
            "-for-pack",
            "Pack_a",
            "-I",
            &da,
            &format!("{da}/caller.ml"),
            "-o",
            &format!("{da}/caller.cmx"),
        ]),
        cli_vec(&[
            "--ocaml-persona=ocamlopt",
            "-pack",
            "-o",
            &format!("{td}/pack_a.cmx"),
            &format!("{da}/utils.cmx"),
            &format!("{da}/caller.cmx"),
        ]),
        cli_vec(&[
            "--ocaml-persona=ocamlopt",
            "-c",
            "-for-pack",
            "Pack_b",
            &format!("{db}/utils.ml"),
            "-o",
            &format!("{db}/utils.cmx"),
        ]),
        cli_vec(&[
            "--ocaml-persona=ocamlopt",
            "-pack",
            "-o",
            &format!("{td}/pack_b.cmx"),
            &format!("{db}/utils.cmx"),
        ]),
        cli_vec(&[
            "--ocaml-persona=ocamlopt",
            "-I",
            &td,
            &format!("{td}/pack_a.cmx"),
            &format!("{td}/pack_b.cmx"),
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
