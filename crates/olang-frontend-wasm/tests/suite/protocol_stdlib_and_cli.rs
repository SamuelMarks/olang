// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Protocol, 80-unit embedded `stdlib` `.ocmi` cache, linear-memory FFI, and `olang-check` CLI tests.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::NonNull;
use std::sync::Mutex;

use olang_error::{OlangError, OlangResult};
use olang_frontend_wasm::{
    CompiledCmiArtifact, FRONTEND_WASM_VERSION, FrontendWasmRequest, FrontendWasmResponse,
    MAX_FFI_ALLOC_BYTES, StdlibMode, WasmCompletionItem, WasmDiagnostic, WasmDiagnosticSeverity,
    WasmFrontendPhase, WasmHoverInfo, WasmResponseStatus,
    cli::{
        CliDiagnosticFormat, CliExitStatus, OlangCheckCommand, execute_olang_check_cli,
        execute_olang_check_command, format_cli_diagnostics, run_olang_check_main_with_io,
    },
    embedded_stdlib::{
        EmbeddedStdlibUnit, VIRTUAL_STDLIB_DIR, collect_uppercase_identifiers,
        compile_interface_to_ocmi_bytes, compile_units_with_cache, embedded_stdlib_units,
        stage_all_embedded_stdlib_ocmis, stage_all_units_ocmis, stage_referenced_stdlib_ocmis,
        stage_units_ocmis_for_sources,
    },
    execute_frontend_request,
    ffi::{olang_fe_snapshot_last_response, olang_fe_write_allocated_slice},
    olang_fe_alloc, olang_fe_free, olang_fe_response_len, olang_fe_response_ptr,
    olang_fe_run_json_ptr, olang_fe_version_len, olang_fe_version_ptr,
    protocol::{encode_hex_lowercase, strip_virtual_workspace_prefix},
};
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_sema::checker::SemaDiagnostic;
use olang_types::modes::DiagnosticKind;

use crate::{clone_val, from_bool_check, make_req};

/// Converts a slice of `&str` literals into owned `Vec<String>` CLI arguments.
///
/// # Arguments
/// * `items` - Borrowed argument strings.
///
/// # Returns
/// Owned `Vec<String>`.
fn args_vec(items: &[&str]) -> Vec<String> {
    items.iter().map(|&s| s.to_owned()).collect()
}

/// Covers all protocol structs, enums, derived traits, hex encoding, and diagnostic parsers.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
#[test]
fn protocol_types_traits_and_diagnostics_covered() -> OlangResult<()> {
    let phases = [
        ("-E", WasmFrontendPhase::Preprocess),
        ("-dump-tokens", WasmFrontendPhase::DumpTokens),
        ("-fdebug-unparse", WasmFrontendPhase::FormatUnparse),
        ("-format", WasmFrontendPhase::FormatSource),
        ("-fsyntax-only", WasmFrontendPhase::TypeAndEffectCheck),
        ("-fdebug-dump-symbols", WasmFrontendPhase::DumpSymbols),
        ("-emit-cmi", WasmFrontendPhase::EmitCmi),
        ("-complete-at", WasmFrontendPhase::CompleteAt),
        ("-hover-at", WasmFrontendPhase::HoverAt),
    ];
    for (flag, expected) in phases {
        let parsed = WasmFrontendPhase::from_cli_flag(flag)?;
        let copied = parsed;
        from_bool_check(
            parsed == expected
                && copied == clone_val(&parsed)
                && parsed.cli_flag() == flag
                && !format!("{parsed:?}").is_empty(),
            "WasmFrontendPhase roundtrip",
        )?;
    }
    from_bool_check(
        WasmFrontendPhase::default() == WasmFrontendPhase::TypeAndEffectCheck
            && WasmFrontendPhase::Preprocess != WasmFrontendPhase::EmitCmi
            && WasmFrontendPhase::from_cli_flag("-unknown").is_err(),
        "WasmFrontendPhase default and error",
    )?;

    let mode_def = StdlibMode::default();
    let mode_core = StdlibMode::CorePreludeOnly;
    let mode_copy = mode_def;
    from_bool_check(
        mode_def == StdlibMode::EmbeddedStdlib
            && mode_copy == clone_val(&mode_def)
            && mode_def != mode_core
            && !format!("{mode_def:?}{mode_core:?}").is_empty(),
        "StdlibMode traits",
    )?;

    let sev_w = WasmDiagnosticSeverity::Warning;
    let sev_e = WasmDiagnosticSeverity::Error;
    let sev_copy = sev_w;
    from_bool_check(
        sev_w.as_str() == "warning"
            && sev_e.as_str() == "error"
            && sev_copy == clone_val(&sev_w)
            && sev_w != sev_e
            && !format!("{sev_w:?}{sev_e:?}").is_empty(),
        "WasmDiagnosticSeverity traits",
    )?;

    check_protocol_diagnostics_and_serde()
}

/// Covers [`WasmDiagnostic`], [`CompiledCmiArtifact`], [`FrontendWasmRequest`], and [`FrontendWasmResponse`].
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
fn check_protocol_diagnostics_and_serde() -> OlangResult<()> {
    from_bool_check(
        strip_virtual_workspace_prefix("/workspace/sub/a.ml") == "sub/a.ml"
            && strip_virtual_workspace_prefix("plain.ml") == "plain.ml"
            && encode_hex_lowercase(&[0x00, 0xAB, 0xFF]) == "00abff",
        "prefix strip and hex",
    )?;

    let sema_warn = SemaDiagnostic {
        file: PathBuf::from("/workspace/w.ml"),
        line: 3,
        column: 5,
        kind: DiagnosticKind::Warning,
        message: String::from("non-exhaustive"),
    };
    let sema_err = SemaDiagnostic {
        file: PathBuf::from("e.ml"),
        line: 1,
        column: 2,
        kind: DiagnosticKind::Error,
        message: String::from("fatal"),
    };
    let dw = WasmDiagnostic::from_sema_diagnostic(&sema_warn);
    let de = WasmDiagnostic::from_sema_diagnostic(&sema_err);
    from_bool_check(
        dw == clone_val(&dw)
            && dw != de
            && dw.file == "w.ml"
            && dw.severity == WasmDiagnosticSeverity::Warning
            && de.severity == WasmDiagnosticSeverity::Error
            && dw.format_line() == "w.ml:3:5: warning: non-exhaustive"
            && !format!("{dw:?}").is_empty(),
        "from_sema_diagnostic",
    )?;

    let p_ok =
        WasmDiagnostic::parse_compiler_error_line("/workspace/x.ml:12:7: error: bad", "f.ml");
    let p_f1 = WasmDiagnostic::parse_compiler_error_line("plain message", "f.ml");
    let p_f2 = WasmDiagnostic::parse_compiler_error_line("nocolon: error: msg", "f.ml");
    let p_f3 = WasmDiagnostic::parse_compiler_error_line("one:7: error: msg", "f.ml");
    let p_f4 = WasmDiagnostic::parse_compiler_error_line("x.ml:nan:7: error: msg", "f.ml");
    let p_f5 = WasmDiagnostic::parse_compiler_error_line("x.ml:12:nan: error: msg", "f.ml");
    from_bool_check(
        p_ok.file == "x.ml"
            && p_ok.line == 12
            && p_ok.column == 7
            && p_f1.line == 0
            && p_f1.format_line().starts_with("olang-check error:")
            && p_f2.line == 0
            && p_f3.line == 0
            && p_f4.line == 0
            && p_f5.line == 0,
        "parse_compiler_error_line branches",
    )?;

    let syn_err = OlangError::Syntax {
        file: PathBuf::from("/workspace/s.ml"),
        line: 2,
        column: 4,
        expected: String::from("expr"),
        found: String::from(";;"),
    };
    let cli_err = OlangError::CliUsage {
        tool: "olang-check",
        message: String::from("bad arg"),
    };
    from_bool_check(
        WasmDiagnostic::from_olang_error(&syn_err, "s.ml").line == 2
            && WasmDiagnostic::from_olang_error(&cli_err, "/workspace/s.ml").line == 0,
        "from_olang_error branches",
    )?;
    check_protocol_artifacts_and_ide_serde(p_f1)
}

/// Covers [`CompiledCmiArtifact`], [`WasmCompletionItem`], [`WasmHoverInfo`], [`FrontendWasmRequest`], and [`FrontendWasmResponse`].
///
/// # Arguments
/// * `sample_diag` - Sample error [`WasmDiagnostic`].
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
fn check_protocol_artifacts_and_ide_serde(sample_diag: WasmDiagnostic) -> OlangResult<()> {
    let art =
        CompiledCmiArtifact::from_signature(String::from("Demo"), String::from("val x : int\n"));
    let req_min: FrontendWasmRequest =
        serde_json::from_str(r#"{"source":"let x = 1"}"#).map_err(|e| OlangError::JsonParse {
            context: String::from("req"),
            message: e.to_string(),
        })?;
    let resp_err =
        FrontendWasmResponse::from_error_diagnostic(WasmFrontendPhase::EmitCmi, sample_diag);
    let st_ok = WasmResponseStatus::Ok;
    let st_cp = st_ok;
    let comp_item = WasmCompletionItem {
        label: String::from("map"),
        kind: 3,
        detail: String::from("('a -> 'b) -> 'a list -> 'b list"),
    };
    let hover_item = WasmHoverInfo {
        markdown: String::from("```ocaml\nval x : int\n```"),
        inferred_type: String::from("int"),
        start_line: 0,
        start_character: 4,
        end_line: 0,
        end_character: 5,
    };
    from_bool_check(
        art == clone_val(&art)
            && comp_item == clone_val(&comp_item)
            && hover_item == clone_val(&hover_item)
            && req_min == clone_val(&req_min)
            && req_min.filename == "main.ml"
            && resp_err == clone_val(&resp_err)
            && st_cp == clone_val(&st_ok)
            && st_ok != WasmResponseStatus::Error
            && !format!("{art:?}{comp_item:?}{hover_item:?}{req_min:?}{resp_err:?}{st_ok:?}")
                .is_empty(),
        "artifact/request/response traits",
    )
}

/// Covers [`embedded_stdlib`] synthetic caching, diamond dependencies, all 80 stdlib units, and I/O faults.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
#[test]
fn embedded_stdlib_cache_and_all_80_units_covered() -> OlangResult<()> {
    let units = embedded_stdlib_units();
    let first_u = units.first().copied().ok_or_else(|| OlangError::CliUsage {
        tool: "test",
        message: String::from("empty stdlib"),
    })?;
    let second_u = units.get(1).copied().ok_or_else(|| OlangError::CliUsage {
        tool: "test",
        message: String::from("missing second stdlib"),
    })?;
    let copy_u = first_u;
    from_bool_check(
        units.len() == 80
            && copy_u == clone_val(&first_u)
            && first_u != second_u
            && !format!("{first_u:?}").is_empty(),
        "EmbeddedStdlibUnit metadata",
    )?;

    let mut ids = BTreeSet::new();
    collect_uppercase_identifiers("let a_1' = List.map + Stdlib.Hashtbl.create 16", &mut ids);
    from_bool_check(
        ids.contains("List") && ids.contains("Stdlib") && ids.contains("Hashtbl"),
        "collect_uppercase_identifiers",
    )?;

    let scratch = InMemoryFs::new();
    from_bool_check(
        compile_interface_to_ocmi_bytes(
            Path::new("/s/ok.mli"),
            "val v : int\n",
            Path::new("/s"),
            &scratch,
        )
        .is_ok()
            && compile_interface_to_ocmi_bytes(
                Path::new("/s/bad.mli"),
                "val : broken",
                Path::new("/s"),
                &scratch,
            )
            .is_err(),
        "compile_interface_to_ocmi_bytes ok and err",
    )?;

    check_custom_and_full_stdlib_staging()
}

/// Exercises partial/full cache hits, custom diamond graphs, broken `.mli` error paths, and full 80-unit staging.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
fn check_custom_and_full_stdlib_staging() -> OlangResult<()> {
    let custom_units = [
        EmbeddedStdlibUnit {
            stem: "a_root",
            module_name: "A_root",
            ocmi_filename: "a_root.ocmi",
            mli_source: "(* A_root self ref *) type t = int\n",
        },
        EmbeddedStdlibUnit {
            stem: "b_mid",
            module_name: "B_mid",
            ocmi_filename: "b_mid.ocmi",
            mli_source: "type u = A_root.t\n",
        },
        EmbeddedStdlibUnit {
            stem: "c_top",
            module_name: "C_top",
            ocmi_filename: "c_top.ocmi",
            mli_source: "val make : A_root.t -> B_mid.u\n",
        },
    ];
    let cache: Mutex<BTreeMap<String, Vec<u8>>> = Mutex::new(BTreeMap::new());
    let mut sel_a = BTreeSet::new();
    sel_a.insert(0);
    let first_hit = compile_units_with_cache(&custom_units, &sel_a, &cache)?;
    let cached_hit = compile_units_with_cache(&custom_units, &sel_a, &cache)?;
    from_bool_check(first_hit.len() == 1 && first_hit == cached_hit, "cache hit")?;

    let target_fs = InMemoryFs::new();
    let zero_staged = stage_units_ocmis_for_sources(
        &custom_units,
        &cache,
        &target_fs,
        Path::new(VIRTUAL_STDLIB_DIR),
        &["let plain = 1 + 2"],
    )?;
    let three_staged = stage_units_ocmis_for_sources(
        &custom_units,
        &cache,
        &target_fs,
        Path::new(VIRTUAL_STDLIB_DIR),
        &["let f (x : C_top.t) = x"],
    )?;
    let all_custom =
        stage_all_units_ocmis(&custom_units, &cache, &target_fs, Path::new("/custom_all"))?;
    from_bool_check(
        zero_staged == 0 && three_staged == 3 && all_custom == 3,
        "diamond transitive closure and partial cache upgrade",
    )?;

    let broken_units = [EmbeddedStdlibUnit {
        stem: "broken_u",
        module_name: "Broken_u",
        ocmi_filename: "broken_u.ocmi",
        mli_source: "val : syntax_err",
    }];
    let broken_cache: Mutex<BTreeMap<String, Vec<u8>>> = Mutex::new(BTreeMap::new());
    from_bool_check(
        stage_units_ocmis_for_sources(
            &broken_units,
            &broken_cache,
            &target_fs,
            Path::new("/b"),
            &["Broken_u.x"],
        )
        .is_err()
            && stage_all_units_ocmis(&broken_units, &broken_cache, &target_fs, Path::new("/b"))
                .is_err(),
        "broken stdlib unit errors propagated",
    )?;

    let full_fs = InMemoryFs::new();
    let count = stage_all_embedded_stdlib_ocmis(&full_fs, Path::new(VIRTUAL_STDLIB_DIR))?;
    from_bool_check(count == 80, "all 80 stdlib .mli units compile to .ocmi")?;
    verify_all_80_stdlib_ml_implementations()?;

    let fail_fs = InMemoryFs::new();
    fail_fs.inject_io_failure("/fail_std/list.ocmi");
    fail_fs.inject_io_failure("/fail_all/camlinternalformatbasics.ocmi");
    from_bool_check(
        stage_referenced_stdlib_ocmis(&fail_fs, Path::new("/fail_std"), &["List.map"]).is_err()
            && stage_all_embedded_stdlib_ocmis(&fail_fs, Path::new("/fail_all")).is_err(),
        "stdlib write fault propagation",
    )
}

/// Typechecks every `stdlib/*.ml` implementation against its paired `.mli` interface and verifies
/// that all 80 `stdlib/*.mli` stems on disk match [`embedded_stdlib_units`].
///
/// # Errors
/// Returns [`OlangError`] if any `stdlib/*.ml` unit cannot be read, mismatches stems, or fails semantic checking.
fn verify_all_80_stdlib_ml_implementations() -> OlangResult<()> {
    let stdlib_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib");
    let mut disk_stems = BTreeSet::new();
    let entries = std::fs::read_dir(&stdlib_root).map_err(|e| OlangError::CliUsage {
        tool: "stdlib_mli_scan",
        message: format!("failed to read {}: {e}", stdlib_root.display()),
    })?;
    for entry_res in entries {
        let entry = entry_res.map_err(|e| OlangError::CliUsage {
            tool: "stdlib_mli_scan",
            message: e.to_string(),
        })?;
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("mli")
            && let Some(stem) = p.file_stem().and_then(|s| s.to_str())
        {
            disk_stems.insert(stem.to_owned());
        }
    }
    let embedded_stems: BTreeSet<String> = embedded_stdlib_units()
        .iter()
        .map(|u| u.stem.to_owned())
        .collect();
    from_bool_check(
        disk_stems.len() == 80 && disk_stems == embedded_stems,
        "all 80 stdlib/*.mli stems on disk match EMBEDDED_STDLIB_UNITS",
    )?;
    for unit in embedded_stdlib_units() {
        let ml_path = stdlib_root.join(format!("{}.ml", unit.stem));
        let ml_src = std::fs::read_to_string(&ml_path).map_err(|e| OlangError::CliUsage {
            tool: "stdlib_ml_check",
            message: format!("failed to read {}: {e}", ml_path.display()),
        })?;
        let mut req = make_req(
            WasmFrontendPhase::TypeAndEffectCheck,
            &format!("{}.ml", unit.stem),
            &ml_src,
        );
        req.virtual_files
            .insert(format!("{}.mli", unit.stem), unit.mli_source.to_owned());
        let resp = execute_frontend_request(&req);
        if resp.status != WasmResponseStatus::Ok {
            let details: Vec<String> = resp
                .diagnostics
                .iter()
                .map(WasmDiagnostic::format_line)
                .collect();
            return Err(OlangError::CliUsage {
                tool: "stdlib_ml_check",
                message: format!("{}.ml failed sema: {}", unit.stem, details.join("; ")),
            });
        }
    }
    Ok(())
}

/// Covers all `extern "C"` linear-memory entrypoints and bounds/provenance checks in [`ffi`].
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
#[test]
fn ffi_linear_memory_entrypoints_and_bounds_covered() -> OlangResult<()> {
    let _ffi_guard = crate::lock_ffi_test_arena();
    let ver_ptr = olang_fe_version_ptr();
    let ver_len = olang_fe_version_len();
    // SAFETY: `olang_fe_version_ptr` and `olang_fe_version_len` point to static `FRONTEND_WASM_VERSION`.
    let ver_bytes = unsafe { std::slice::from_raw_parts(ver_ptr, ver_len) };
    from_bool_check(
        ver_bytes == FRONTEND_WASM_VERSION.as_bytes(),
        "version ptr/len match FRONTEND_WASM_VERSION",
    )?;

    from_bool_check(
        olang_fe_alloc(0).is_null()
            && olang_fe_alloc(MAX_FFI_ALLOC_BYTES.saturating_add(1)).is_null(),
        "zero and oversized allocs return null",
    )?;

    let dangling: *mut u8 = NonNull::<u8>::dangling().as_ptr();
    olang_fe_free(std::ptr::null_mut(), 0);
    olang_fe_free(dangling, 8);
    from_bool_check(
        !olang_fe_write_allocated_slice(std::ptr::null_mut(), b"x")
            && !olang_fe_write_allocated_slice(dangling, b"x"),
        "null and untracked write rejected",
    )?;

    let null_run_len = olang_fe_run_json_ptr(std::ptr::null(), 4);
    let dang_run_len = olang_fe_run_json_ptr(dangling.cast_const(), 4);
    from_bool_check(
        null_run_len > 0
            && dang_run_len > 0
            && String::from_utf8_lossy(&olang_fe_snapshot_last_response())
                .contains(r#""status":"error""#),
        "null and untracked run_json_ptr return JSON error response",
    )?;

    let payload = br#"{"phase":"format_unparse","filename":"a.ml","source":"let x=1+2"}"#;
    let buf_ptr = olang_fe_alloc(payload.len());
    from_bool_check(!buf_ptr.is_null(), "valid alloc non-null")?;
    from_bool_check(
        !olang_fe_write_allocated_slice(buf_ptr, &[0_u8; 128]),
        "over-capacity write rejected",
    )?;
    from_bool_check(
        olang_fe_write_allocated_slice(buf_ptr, payload),
        "in-bounds write succeeds",
    )?;

    let oob_len = olang_fe_run_json_ptr(buf_ptr.cast_const(), payload.len().saturating_add(1));
    from_bool_check(
        oob_len > 0
            && String::from_utf8_lossy(&olang_fe_snapshot_last_response())
                .contains(r#""status":"error""#),
        "over-length run_json_ptr rejected safely",
    )?;

    let ok_len = olang_fe_run_json_ptr(buf_ptr.cast_const(), payload.len());
    let resp_ptr = olang_fe_response_ptr();
    let resp_len = olang_fe_response_len();
    // SAFETY: `resp_ptr` and `resp_len` point to the live `last_response` buffer prior to the next FFI call.
    let raw_resp = unsafe { std::slice::from_raw_parts(resp_ptr, resp_len) };
    let decoded_text =
        std::str::from_utf8(raw_resp).map_err(|e| OlangError::utf8_slice("ffi", e))?;
    from_bool_check(
        ok_len == resp_len
            && decoded_text.contains(r#""status":"ok""#)
            && decoded_text.contains("let x ="),
        "valid FFI JSON execution roundtrip",
    )?;

    olang_fe_free(buf_ptr, payload.len().saturating_add(1));
    olang_fe_free(buf_ptr, payload.len());
    olang_fe_free(buf_ptr, payload.len());
    Ok(())
}

/// Covers [`cli`] parsing, flags, `--json-diagnostics`, `-I`, `-o`, I/O errors, and `olang-check` binary execution.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
#[test]
fn cli_driver_all_flags_faults_and_binary_covered() -> OlangResult<()> {
    let fmt_def = CliDiagnosticFormat::default();
    let fmt_json = CliDiagnosticFormat::JsonArray;
    let fmt_cp = fmt_def;
    let st_ok = CliExitStatus::Success;
    let st_err = CliExitStatus::Failure;
    let st_cp = st_ok;
    from_bool_check(
        fmt_def == CliDiagnosticFormat::HumanText
            && fmt_cp == clone_val(&fmt_def)
            && fmt_def != fmt_json
            && st_cp == clone_val(&st_ok)
            && st_ok != st_err
            && format!("{:?}", st_ok.to_exit_code()) != format!("{:?}", st_err.to_exit_code())
            && format_cli_diagnostics(&[], fmt_json) == "[]\n"
            && !format!("{fmt_def:?}{fmt_json:?}{st_ok:?}{st_err:?}").is_empty(),
        "CLI enums and formatters",
    )?;

    let ver_cmd = OlangCheckCommand::parse(&args_vec(&["--version"]))?;
    let full_cmd = OlangCheckCommand::parse(&args_vec(&[
        "--no-stdlib",
        "--json-diagnostics",
        "-I",
        "/inc",
        "-o",
        "/out/a.ocmi",
        "-emit-cmi",
        "a.ml",
    ]))?;
    from_bool_check(
        ver_cmd == OlangCheckCommand::ShowVersion
            && ver_cmd == clone_val(&ver_cmd)
            && ver_cmd != full_cmd
            && !format!("{ver_cmd:?}{full_cmd:?}").is_empty(),
        "OlangCheckCommand parse and traits",
    )?;

    for bad in [
        args_vec(&[]),
        args_vec(&["-E"]),
        args_vec(&["-I"]),
        args_vec(&["-o"]),
        args_vec(&["-bad-phase", "a.ml"]),
        args_vec(&["a.txt"]),
        args_vec(&["a.ml", "b.ml"]),
        args_vec(&["--json-diagnostics", "-bad-phase"]),
    ] {
        let out = execute_olang_check_cli(&bad, &InMemoryFs::new());
        from_bool_check(
            out.status == CliExitStatus::Failure
                && !out.stderr.is_empty()
                && OlangCheckCommand::parse(&bad).is_err(),
            "invalid CLI args fail cleanly",
        )?;
    }

    check_cli_execution_and_binary()
}

/// Exercises CLI phase runs, `-I` `.ocmi` loading, sibling `.mli`, I/O fault injection, and the `olang-check` binary.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
fn check_cli_execution_and_binary() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    fs.write_bytes(Path::new("/inc/ext.mli"), b"val k : int\n")?;
    fs.write_bytes(Path::new("/inc/readme.txt"), b"ignored")?;
    let cmi_build = execute_olang_check_cli(
        &args_vec(&["-emit-cmi", "-o", "/inc/ext.ocmi", "/inc/ext.mli"]),
        &fs,
    );
    from_bool_check(
        cmi_build.status == CliExitStatus::Success
            && cmi_build == clone_val(&cmi_build)
            && !format!("{cmi_build:?}").is_empty()
            && fs.exists(Path::new("/inc/ext.ocmi")),
        "CLI -emit-cmi writes .ocmi",
    )?;

    fs.write_bytes(
        Path::new("/proj/app.ml"),
        b"let y = List.length [Ext.k]\nlet w = function true -> 1\n",
    )?;
    fs.write_bytes(
        Path::new("/proj/app.mli"),
        b"val y : int\nval w : bool -> int\n",
    )?;
    fs.write_bytes(Path::new("/proj/plain.ml"), b"let z = Ext.k + 1\n")?;
    fs.write_bytes(Path::new("/proj/bad.ml"), b"let z : int = \"bad\"\n")?;

    let mut out_buf = Vec::new();
    let mut err_buf = Vec::new();
    let ver_exit =
        run_olang_check_main_with_io(&args_vec(&["--version"]), &fs, &mut out_buf, &mut err_buf);
    from_bool_check(
        !format!("{ver_exit:?}").is_empty()
            && String::from_utf8_lossy(&out_buf).contains("olang-check 0.0.2"),
        "run_olang_check_main_with_io --version",
    )?;

    for ok_args in [
        args_vec(&["-E", "/proj/plain.ml"]),
        args_vec(&["-dump-tokens", "/proj/plain.ml"]),
        args_vec(&["-fdebug-unparse", "/proj/plain.ml"]),
        args_vec(&["-format", "/proj/plain.ml"]),
        args_vec(&["-complete-at", "-I", "/inc", "/proj/plain.ml"]),
        args_vec(&["-hover-at", "-I", "/inc", "/proj/plain.ml"]),
        args_vec(&["-fdebug-dump-symbols", "-I", "/inc", "/proj/plain.ml"]),
        args_vec(&[
            "-fsyntax-only",
            "-I",
            "/inc",
            "-I",
            "/missing_inc",
            "-o",
            "/unused.out",
            "/proj/app.ml",
        ]),
        args_vec(&[
            "--json-diagnostics",
            "-fsyntax-only",
            "-I",
            "/inc",
            "/proj/plain.ml",
        ]),
        args_vec(&["-emit-cmi", "/inc/ext.mli"]),
    ] {
        let res = execute_olang_check_cli(&ok_args, &fs);
        from_bool_check(res.status == CliExitStatus::Success, "CLI phase success")?;
    }

    check_cli_fault_branches_and_subprocess(&fs)
}

/// Covers remaining CLI error/fault paths and runs the compiled `olang-check` executable via `Command`.
///
/// # Arguments
/// * `fs` - Populated [`InMemoryFs`] workspace.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
fn check_cli_fault_branches_and_subprocess(fs: &InMemoryFs) -> OlangResult<()> {
    let sema_fail = execute_olang_check_cli(&args_vec(&["--json-diagnostics", "/proj/bad.ml"]), fs);
    let missing_in = execute_olang_check_cli(&args_vec(&["/proj/missing.ml"]), fs);
    from_bool_check(
        sema_fail.status == CliExitStatus::Failure
            && sema_fail.stderr.starts_with('[')
            && missing_in.status == CliExitStatus::Failure,
        "CLI semantic and missing input errors",
    )?;

    fs.write_bytes(Path::new("/proj/raw.txt"), b"hi")?;
    let direct_bad_ext = OlangCheckCommand::RunPhase {
        phase: WasmFrontendPhase::TypeAndEffectCheck,
        input_path: PathBuf::from("/proj/raw.txt"),
        include_dirs: Vec::new(),
        output_path: None,
        stdlib_mode: StdlibMode::CorePreludeOnly,
        diag_format: CliDiagnosticFormat::HumanText,
    };
    from_bool_check(
        execute_olang_check_command(&direct_bad_ext, fs).status == CliExitStatus::Failure,
        "direct RunPhase bad extension handled",
    )?;

    fs.inject_io_failure("/locked/out.ocmi");
    let out_fail = execute_olang_check_cli(
        &args_vec(&["-emit-cmi", "-o", "/locked/out.ocmi", "/inc/ext.mli"]),
        fs,
    );
    from_bool_check(out_fail.status == CliExitStatus::Failure, "-o write error")?;

    let fs_mli_fail = InMemoryFs::new();
    fs_mli_fail.write_bytes(Path::new("/p/x.ml"), b"let a = 1\n")?;
    fs_mli_fail.write_bytes(Path::new("/p/x.mli"), b"val a : int\n")?;
    fs_mli_fail.inject_io_failure("/p/x.mli");
    from_bool_check(
        execute_olang_check_cli(&args_vec(&["-I", "/p", "/p/x.ml"]), &fs_mli_fail).status
            == CliExitStatus::Failure,
        "sibling .mli read fault",
    )?;

    let fs_dir_fail = InMemoryFs::new();
    fs_dir_fail.write_bytes(Path::new("/p/x.ml"), b"let a = 1\n")?;
    fs_dir_fail.write_bytes(Path::new("/bad_inc/a.ocmi"), b"bad")?;
    fs_dir_fail.inject_io_failure("/bad_inc");
    from_bool_check(
        execute_olang_check_cli(&args_vec(&["-I", "/bad_inc", "/p/x.ml"]), &fs_dir_fail).status
            == CliExitStatus::Failure,
        "-I list_files_recursive fault",
    )?;

    let fs_cmi_fail = InMemoryFs::new();
    fs_cmi_fail.write_bytes(Path::new("/p/x.ml"), b"let a = 1\n")?;
    fs_cmi_fail.write_bytes(Path::new("/inc2/a.ocmi"), b"bad")?;
    fs_cmi_fail.inject_io_failure("/inc2/a.ocmi");
    from_bool_check(
        execute_olang_check_cli(&args_vec(&["-I", "/inc2", "/p/x.ml"]), &fs_cmi_fail).status
            == CliExitStatus::Failure,
        "-I .ocmi read_bytes fault",
    )?;

    let bin = env!("CARGO_BIN_EXE_olang-check");
    let ok_proc = Command::new(bin)
        .arg("--version")
        .output()
        .map_err(|e| OlangError::io(bin, e))?;
    let err_proc = Command::new(bin)
        .args(["--json-diagnostics", "/nonexistent_olang_check_unit.ml"])
        .output()
        .map_err(|e| OlangError::io(bin, e))?;
    from_bool_check(
        ok_proc.status.success() && !err_proc.status.success(),
        "compiled olang-check binary exit codes",
    )
}
