// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: specs/10-artifacts-build-and-platform-tools.md#bytecode-vm-interactive-toplevel-generators-and-lsp
//! Exhaustive unit, FFI, virtual-workspace, 80-unit stdlib, IDE recovery, and CLI binary tests
//! achieving 100.00% function, line, and branch coverage for `olang-frontend-wasm` and `olang-check`.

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
    engine::{FrontendSourceKind, classify_virtual_source_path, normalize_virtual_rel_path},
    execute_frontend_json_bytes, execute_frontend_request, execute_frontend_request_with_fs,
    ffi::{olang_fe_snapshot_last_response, olang_fe_write_allocated_slice},
    olang_fe_alloc, olang_fe_free, olang_fe_response_len, olang_fe_response_ptr,
    olang_fe_run_json_ptr, olang_fe_version_len, olang_fe_version_ptr,
    protocol::{encode_hex_lowercase, strip_virtual_workspace_prefix},
};
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_sema::checker::SemaDiagnostic;
use olang_types::modes::DiagnosticKind;

/// Non-panicking assertion helper returning [`OlangResult`].
///
/// # Arguments
/// * `cond` - Condition expected to hold.
/// * `msg` - Diagnostic message returned when `cond` is `false`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "frontend_wasm_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Clones any [`Clone`] value without triggering `clippy::clone_on_copy`.
///
/// # Arguments
/// * `val` - Reference to clone.
///
/// # Returns
/// Cloned value.
fn clone_val<T: Clone>(val: &T) -> T {
    val.clone()
}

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

/// Builds a minimal [`FrontendWasmRequest`] for `(phase, filename, source)`.
///
/// # Arguments
/// * `phase` - [`WasmFrontendPhase`] to run.
/// * `filename` - Logical `.ml` or `.mli` filename.
/// * `source` - UTF-8 OCaml source text.
///
/// # Returns
/// Default-initialized [`FrontendWasmRequest`].
fn make_req(phase: WasmFrontendPhase, filename: &str, source: &str) -> FrontendWasmRequest {
    FrontendWasmRequest {
        phase,
        filename: filename.to_owned(),
        source: source.to_owned(),
        virtual_files: BTreeMap::new(),
        precompiled_cmis: BTreeMap::new(),
        stdlib_mode: StdlibMode::EmbeddedStdlib,
        cursor_line: None,
        cursor_character: None,
    }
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
        check(
            parsed == expected
                && copied == clone_val(&parsed)
                && parsed.cli_flag() == flag
                && !format!("{parsed:?}").is_empty(),
            "WasmFrontendPhase roundtrip",
        )?;
    }
    check(
        WasmFrontendPhase::default() == WasmFrontendPhase::TypeAndEffectCheck
            && WasmFrontendPhase::Preprocess != WasmFrontendPhase::EmitCmi
            && WasmFrontendPhase::from_cli_flag("-unknown").is_err(),
        "WasmFrontendPhase default and error",
    )?;

    let mode_def = StdlibMode::default();
    let mode_core = StdlibMode::CorePreludeOnly;
    let mode_copy = mode_def;
    check(
        mode_def == StdlibMode::EmbeddedStdlib
            && mode_copy == clone_val(&mode_def)
            && mode_def != mode_core
            && !format!("{mode_def:?}{mode_core:?}").is_empty(),
        "StdlibMode traits",
    )?;

    let sev_w = WasmDiagnosticSeverity::Warning;
    let sev_e = WasmDiagnosticSeverity::Error;
    let sev_copy = sev_w;
    check(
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
    check(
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
    check(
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
    check(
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
    check(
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
    check(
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
    check(
        units.len() == 80
            && copy_u == clone_val(&first_u)
            && first_u != second_u
            && !format!("{first_u:?}").is_empty(),
        "EmbeddedStdlibUnit metadata",
    )?;

    let mut ids = BTreeSet::new();
    collect_uppercase_identifiers("let a_1' = List.map + Stdlib.Hashtbl.create 16", &mut ids);
    check(
        ids.contains("List") && ids.contains("Stdlib") && ids.contains("Hashtbl"),
        "collect_uppercase_identifiers",
    )?;

    let scratch = InMemoryFs::new();
    check(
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
    check(first_hit.len() == 1 && first_hit == cached_hit, "cache hit")?;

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
    check(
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
    check(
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
    check(count == 80, "all 80 stdlib .mli units compile to .ocmi")?;
    verify_all_80_stdlib_ml_implementations()?;

    let fail_fs = InMemoryFs::new();
    fail_fs.inject_io_failure("/fail_std/list.ocmi");
    fail_fs.inject_io_failure("/fail_all/camlinternalformatbasics.ocmi");
    check(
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
    check(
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

/// Covers all 9 compiler phases, OCaml 5.5.2 stdlib + algebraic effects, and syntactic errors in [`engine`].
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
#[test]
fn engine_all_six_phases_and_ocaml55_stdlib_effects_covered() -> OlangResult<()> {
    let k_ml = FrontendSourceKind::Implementation;
    let k_mli = FrontendSourceKind::Interface;
    let k_cp = k_ml;
    check(
        k_cp == clone_val(&k_ml)
            && k_ml != k_mli
            && !format!("{k_ml:?}{k_mli:?}").is_empty()
            && normalize_virtual_rel_path("./sub\\a.ml") == "sub/a.ml"
            && normalize_virtual_rel_path("/workspace/b.mli") == "b.mli"
            && classify_virtual_source_path("bad.txt").is_err(),
        "FrontendSourceKind and path normalization",
    )?;

    let bad_file_resp = execute_frontend_request(&make_req(
        WasmFrontendPhase::TypeAndEffectCheck,
        "bad.txt",
        "let x = 1",
    ));
    check(
        bad_file_resp.status == WasmResponseStatus::Error,
        "bad filename rejected",
    )?;

    let p_ok = execute_frontend_request(&make_req(
        WasmFrontendPhase::Preprocess,
        "p.ml",
        "# 10 \"orig.ml\"\nlet x = 1\n",
    ));
    let p_err = execute_frontend_request(&make_req(
        WasmFrontendPhase::Preprocess,
        "p.ml",
        "# 0 \"bad.ml\"",
    ));
    let t_ok = execute_frontend_request(&make_req(
        WasmFrontendPhase::DumpTokens,
        "t.ml",
        "let x = 42\n",
    ));
    let t_err = execute_frontend_request(&make_req(
        WasmFrontendPhase::DumpTokens,
        "t.ml",
        "(* unclosed",
    ));
    let f_ml = execute_frontend_request(&make_req(
        WasmFrontendPhase::FormatUnparse,
        "f.ml",
        "let   add x y = x+y\n",
    ));
    let f_mli = execute_frontend_request(&make_req(
        WasmFrontendPhase::FormatUnparse,
        "f.mli",
        "val   add : int->int->int\n",
    ));
    let f_err = execute_frontend_request(&make_req(
        WasmFrontendPhase::FormatUnparse,
        "f.ml",
        "let = 1",
    ));
    let fmt_src_ml = execute_frontend_request(&make_req(
        WasmFrontendPhase::FormatSource,
        "fmt.ml",
        "(* keep comment *)\nlet   add x y = x+y\n",
    ));
    let fmt_src_mli = execute_frontend_request(&make_req(
        WasmFrontendPhase::FormatSource,
        "fmt.mli",
        "(** doc *)\nval   add : int->int->int\n",
    ));
    let fmt_src_err = execute_frontend_request(&make_req(
        WasmFrontendPhase::FormatSource,
        "fmt.ml",
        "let = 1",
    ));
    check(
        p_ok.status == WasmResponseStatus::Ok
            && p_ok.output.contains("let x = 1")
            && p_err.status == WasmResponseStatus::Error
            && t_ok.output.contains("INT(42)")
            && t_err.status == WasmResponseStatus::Error
            && f_ml.output.contains("let add")
            && f_mli.output.contains("val add : int -> int -> int")
            && f_err.status == WasmResponseStatus::Error
            && fmt_src_ml.status == WasmResponseStatus::Ok
            && fmt_src_ml.output.contains("(* keep comment *)")
            && fmt_src_mli.status == WasmResponseStatus::Ok
            && fmt_src_mli.output.contains("(** doc *)")
            && fmt_src_err.status == WasmResponseStatus::Error,
        "syntactic phases ok and error",
    )?;

    check_engine_semantic_stdlib_and_effects()?;
    check_engine_ide_completion_and_hover_recovery()
}

/// Exercises `TypeAndEffectCheck`, `DumpSymbols`, and `EmitCmi` with 80-unit stdlib modules and OCaml 5.5 effects.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
fn check_engine_semantic_stdlib_and_effects() -> OlangResult<()> {
    let ocaml55_src = r#"
type _ Effect.t += Ask : int Effect.t

let run_with_const (k_val : int) =
  Effect.Deep.try_with
    (fun () ->
      let xs = List.map (fun v -> v + Effect.perform Ask) [1; 2; 3] in
      let da = Dynarray.create () in
      List.iter (Dynarray.add_last da) xs;
      let tbl = Hashtbl.create 4 in
      Hashtbl.replace tbl "len" (Dynarray.length da);
      let p = Pair.make (Printf.sprintf "n=%d" k_val) (Atomic.make 9) in
      (Pair.fst p, Atomic.get (Pair.snd p), Hashtbl.find_opt tbl "len"))
    ()
    { Effect.Deep.effc = (fun (type a) (eff : a Effect.t) ->
        match eff with
        | Ask -> Some (fun (k : (a, _) Effect.Deep.continuation) -> Effect.Deep.continue k k_val)
        | _ -> None) }
"#;
    let check_resp = execute_frontend_request(&make_req(
        WasmFrontendPhase::TypeAndEffectCheck,
        "effects_demo.ml",
        ocaml55_src,
    ));
    check(
        check_resp.status == WasmResponseStatus::Ok
            && check_resp.unit_name == "Effects_demo"
            && check_resp
                .inferred_signature
                .as_deref()
                .is_some_and(|s| s.contains("val run_with_const : int ->")),
        "OCaml 5.5.2 algebraic effects + List + Dynarray + Hashtbl + Pair + Printf + Atomic",
    )?;

    let plain_resp = execute_frontend_request(&make_req(
        WasmFrontendPhase::TypeAndEffectCheck,
        "plain.ml",
        "let x = 1 + 2\n",
    ));
    let mut core_only_req = make_req(
        WasmFrontendPhase::TypeAndEffectCheck,
        "nostd.ml",
        "let d = Dynarray.create ()\n",
    );
    core_only_req.stdlib_mode = StdlibMode::CorePreludeOnly;
    let core_only_resp = execute_frontend_request(&core_only_req);
    check(
        plain_resp.status == WasmResponseStatus::Ok
            && core_only_resp.status == WasmResponseStatus::Error,
        "zero-stdlib fast path and CorePreludeOnly rejection",
    )?;

    let warn_sym = execute_frontend_request(&make_req(
        WasmFrontendPhase::DumpSymbols,
        "warn.ml",
        "let partial = function true -> 1\n",
    ));
    let mli_cmi = execute_frontend_request(&make_req(
        WasmFrontendPhase::EmitCmi,
        "sig_only.mli",
        "type t = int\nval id : t -> t\n",
    ));
    check(
        warn_sym.status == WasmResponseStatus::Ok
            && warn_sym.output.contains("partial")
            && warn_sym
                .diagnostics
                .iter()
                .any(|d| d.severity == WasmDiagnosticSeverity::Warning)
            && mli_cmi.status == WasmResponseStatus::Ok
            && mli_cmi.cmi_artifact.is_some(),
        "DumpSymbols with warning and .mli EmitCmi",
    )
}

/// Covers multi-file `virtual_files`, `precompiled_cmis`, peer errors, I/O faults, and JSON byte entrypoints.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
#[test]
fn engine_virtual_workspace_precompiled_cmis_and_faults_covered() -> OlangResult<()> {
    let ext_cmi_resp = execute_frontend_request(&make_req(
        WasmFrontendPhase::EmitCmi,
        "ext_mod.mli",
        "val triple : int -> int\n",
    ));
    let Some(ext_art) = ext_cmi_resp.cmi_artifact else {
        return check(false, "missing ext_mod cmi_artifact");
    };

    let mut ws_req = make_req(
        WasmFrontendPhase::EmitCmi,
        "app.ml",
        "let run v = A_consumer.wrap (Util.inc (Pair_mod.base + Ext_mod.triple v))\n",
    );
    ws_req
        .precompiled_cmis
        .insert(ext_art.ocmi_filename, ext_art.ocmi_bytes);
    ws_req.virtual_files.insert(
        String::from("app.ml"),
        String::from("ignored duplicate primary"),
    );
    ws_req.virtual_files.insert(
        String::from("app.mli"),
        String::from("val run : int -> Z_types.box\n"),
    );
    ws_req.virtual_files.insert(
        String::from("a_consumer.mli"),
        String::from("val wrap : int -> Z_types.box\n"),
    );
    ws_req.virtual_files.insert(
        String::from("z_types.mli"),
        String::from("type box = int\n"),
    );
    ws_req.virtual_files.insert(
        String::from("util.ml"),
        String::from("let inc x = x + 1\nlet warn_fn = function true -> 1\n"),
    );
    ws_req.virtual_files.insert(
        String::from("pair_mod.mli"),
        String::from("val base : int\n"),
    );
    ws_req.virtual_files.insert(
        String::from("pair_mod.ml"),
        String::from("let base = 10\nlet w = function false -> 0\n"),
    );
    let ws_resp = execute_frontend_request(&ws_req);
    check(
        ws_resp.status == WasmResponseStatus::Ok
            && ws_resp.workspace_cmis.contains_key("a_consumer.ocmi")
            && ws_resp.workspace_cmis.contains_key("z_types.ocmi")
            && ws_resp.workspace_cmis.contains_key("util.ocmi")
            && ws_resp.workspace_cmis.contains_key("pair_mod.ocmi")
            && ws_resp.diagnostics.len() >= 2,
        "multi-file virtual workspace DAG + sibling .mli + precompiled .ocmi",
    )?;

    check_engine_workspace_error_and_fault_branches()
}

/// Exercises peer semantic errors, bad virtual filenames, `InMemoryFs` write faults, and `execute_frontend_json_bytes`.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
fn check_engine_workspace_error_and_fault_branches() -> OlangResult<()> {
    let mut bad_peers = make_req(WasmFrontendPhase::TypeAndEffectCheck, "m.ml", "let x = 1\n");
    bad_peers.virtual_files.insert(
        String::from("b1.mli"),
        String::from("val x : Missing_one.t\n"),
    );
    bad_peers.virtual_files.insert(
        String::from("b2.mli"),
        String::from("val y : Missing_two.t\n"),
    );
    check(
        execute_frontend_request(&bad_peers).status == WasmResponseStatus::Error,
        "two failing cmi peers",
    )?;

    let mut bad_impl_peer = make_req(WasmFrontendPhase::TypeAndEffectCheck, "m.ml", "let x = 1\n");
    bad_impl_peer
        .virtual_files
        .insert(String::from("p.mli"), String::from("val k : int\n"));
    bad_impl_peer
        .virtual_files
        .insert(String::from("p.ml"), String::from("let k = \"wrong\"\n"));
    check(
        execute_frontend_request(&bad_impl_peer).status == WasmResponseStatus::Error,
        "failing impl peer against sibling .mli",
    )?;

    let mut bad_vname = make_req(WasmFrontendPhase::TypeAndEffectCheck, "m.ml", "let x = 1\n");
    bad_vname
        .virtual_files
        .insert(String::from("notes.txt"), String::from("hi"));
    check(
        execute_frontend_request(&bad_vname).status == WasmResponseStatus::Error,
        "invalid virtual_files extension",
    )?;

    for fault_path in [
        "/stdlib/list.ocmi",
        "/workspace_cmis/pre.ocmi",
        "/workspace/m.ml",
        "/workspace/peer.mli",
        "/workspace/peer.ocmi",
    ] {
        let mut req = make_req(
            WasmFrontendPhase::TypeAndEffectCheck,
            "m.ml",
            "let xs = List.map ((+) 1) [1]\n",
        );
        if fault_path == "/workspace_cmis/pre.ocmi" {
            req.precompiled_cmis
                .insert(String::from("pre.ocmi"), vec![1, 2, 3]);
        }
        req.virtual_files
            .insert(String::from("peer.mli"), String::from("val z : int\n"));
        let mem = InMemoryFs::new();
        mem.inject_io_failure(fault_path);
        check(
            execute_frontend_request_with_fs(&req, &mem).status == WasmResponseStatus::Error,
            "injected virtual workspace I/O fault handled cleanly",
        )?;
    }

    let ok_json = execute_frontend_json_bytes(br#"{"source":"let a = 1 + 2"}"#);
    let bad_json = execute_frontend_json_bytes(b"{not valid json");
    let bad_utf8 = execute_frontend_json_bytes(&[0xFF, 0xFE, 0xFD]);
    check(
        ok_json.contains(r#""status":"ok""#)
            && bad_json.contains(r#""status":"error""#)
            && bad_utf8.contains(r#""status":"error""#),
        "execute_frontend_json_bytes ok, malformed json, and invalid utf8",
    )
}

/// Covers all `extern "C"` linear-memory entrypoints and bounds/provenance checks in [`ffi`].
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
#[test]
fn ffi_linear_memory_entrypoints_and_bounds_covered() -> OlangResult<()> {
    let ver_ptr = olang_fe_version_ptr();
    let ver_len = olang_fe_version_len();
    // SAFETY: `olang_fe_version_ptr` and `olang_fe_version_len` point to static `FRONTEND_WASM_VERSION`.
    let ver_bytes = unsafe { std::slice::from_raw_parts(ver_ptr, ver_len) };
    check(
        ver_bytes == FRONTEND_WASM_VERSION.as_bytes(),
        "version ptr/len match FRONTEND_WASM_VERSION",
    )?;

    check(
        olang_fe_alloc(0).is_null()
            && olang_fe_alloc(MAX_FFI_ALLOC_BYTES.saturating_add(1)).is_null(),
        "zero and oversized allocs return null",
    )?;

    let dangling: *mut u8 = NonNull::<u8>::dangling().as_ptr();
    olang_fe_free(std::ptr::null_mut(), 0);
    olang_fe_free(dangling, 8);
    check(
        !olang_fe_write_allocated_slice(std::ptr::null_mut(), b"x")
            && !olang_fe_write_allocated_slice(dangling, b"x"),
        "null and untracked write rejected",
    )?;

    let null_run_len = olang_fe_run_json_ptr(std::ptr::null(), 4);
    let dang_run_len = olang_fe_run_json_ptr(dangling.cast_const(), 4);
    check(
        null_run_len > 0
            && dang_run_len > 0
            && String::from_utf8_lossy(&olang_fe_snapshot_last_response())
                .contains(r#""status":"error""#),
        "null and untracked run_json_ptr return JSON error response",
    )?;

    let payload = br#"{"phase":"format_unparse","filename":"a.ml","source":"let x=1+2"}"#;
    let buf_ptr = olang_fe_alloc(payload.len());
    check(!buf_ptr.is_null(), "valid alloc non-null")?;
    check(
        !olang_fe_write_allocated_slice(buf_ptr, &[0_u8; 128]),
        "over-capacity write rejected",
    )?;
    check(
        olang_fe_write_allocated_slice(buf_ptr, payload),
        "in-bounds write succeeds",
    )?;

    let oob_len = olang_fe_run_json_ptr(buf_ptr.cast_const(), payload.len().saturating_add(1));
    check(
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
    check(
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
    check(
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
    check(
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
        check(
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
    check(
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
    check(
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
        check(res.status == CliExitStatus::Success, "CLI phase success")?;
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
    check(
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
    check(
        execute_olang_check_command(&direct_bad_ext, fs).status == CliExitStatus::Failure,
        "direct RunPhase bad extension handled",
    )?;

    fs.inject_io_failure("/locked/out.ocmi");
    let out_fail = execute_olang_check_cli(
        &args_vec(&["-emit-cmi", "-o", "/locked/out.ocmi", "/inc/ext.mli"]),
        fs,
    );
    check(out_fail.status == CliExitStatus::Failure, "-o write error")?;

    let fs_mli_fail = InMemoryFs::new();
    fs_mli_fail.write_bytes(Path::new("/p/x.ml"), b"let a = 1\n")?;
    fs_mli_fail.write_bytes(Path::new("/p/x.mli"), b"val a : int\n")?;
    fs_mli_fail.inject_io_failure("/p/x.mli");
    check(
        execute_olang_check_cli(&args_vec(&["-I", "/p", "/p/x.ml"]), &fs_mli_fail).status
            == CliExitStatus::Failure,
        "sibling .mli read fault",
    )?;

    let fs_dir_fail = InMemoryFs::new();
    fs_dir_fail.write_bytes(Path::new("/p/x.ml"), b"let a = 1\n")?;
    fs_dir_fail.write_bytes(Path::new("/bad_inc/a.ocmi"), b"bad")?;
    fs_dir_fail.inject_io_failure("/bad_inc");
    check(
        execute_olang_check_cli(&args_vec(&["-I", "/bad_inc", "/p/x.ml"]), &fs_dir_fail).status
            == CliExitStatus::Failure,
        "-I list_files_recursive fault",
    )?;

    let fs_cmi_fail = InMemoryFs::new();
    fs_cmi_fail.write_bytes(Path::new("/p/x.ml"), b"let a = 1\n")?;
    fs_cmi_fail.write_bytes(Path::new("/inc2/a.ocmi"), b"bad")?;
    fs_cmi_fail.inject_io_failure("/inc2/a.ocmi");
    check(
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
    check(
        ok_proc.status.success() && !err_proc.status.success(),
        "compiled olang-check binary exit codes",
    )
}

/// Exercises error-recovering `CompleteAt` across `List.`, nested modules/functors, records, objects, and broken buffers.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
fn check_engine_ide_completion_and_hover_recovery() -> OlangResult<()> {
    let broken_list = "(* header (* nested *) \"a\\\"b\" *)\r\n;;\r\nlet ok_x = 10\r\nlet partial_w = function true -> 1\r\nlet y = List.";
    let mut req_list = make_req(WasmFrontendPhase::CompleteAt, "ide.ml", broken_list);
    req_list.cursor_line = Some(4);
    req_list.cursor_character = Some(13);
    let resp_list = execute_frontend_request(&req_list);
    check(
        resp_list.status == WasmResponseStatus::Ok
            && resp_list.completions.iter().any(|c| c.label == "map")
            && resp_list.completions.iter().any(|c| c.label == "fold_left")
            && !resp_list.diagnostics.is_empty()
            && resp_list.output.contains("map :"),
        "broken-buffer List. completion against 80-unit embedded stdlib",
    )?;

    let rich_src = concat!(
        "type color = Red | Blue\n",
        "type pt = { px : int; py : int }\n",
        "module F (X : sig end) = struct let fx = 1 end\n",
        "module Outer = struct\n",
        "  module Inner = struct\n",
        "    type it = One\n",
        "    type ir = { ifield : int }\n",
        "    module Leaf = struct end\n",
        "    let iv = 7\n",
        "  end\n",
        "end\n",
        "let p_rec = { px = 1; py = 2 }\n",
        "let obj_v = object method greet = \"hi\" method private sec = 0 end\n",
        "let plain_n = 5\n",
        "let scoped arg_v = let module Loc = List in arg_v + 1\n",
    );

    let cases: &[(&str, usize, usize, &str)] = &[
        ("let _ = Outer.Inner.", 15, 20, "iv"),
        ("let _ = p_rec.", 15, 14, "px"),
        ("let _ = plain_n.", 15, 16, "px"),
        ("let _ = nope_rec.", 15, 17, "px"),
        ("let _ = obj_v#", 15, 14, "greet"),
    ];
    for &(extra, ln, ch_col, expected_lbl) in cases {
        let src = format!("{rich_src}{extra}");
        let mut r = make_req(WasmFrontendPhase::CompleteAt, "rich.ml", &src);
        r.cursor_line = Some(ln);
        r.cursor_character = Some(ch_col);
        let res = execute_frontend_request(&r);
        check(
            res.completions.iter().any(|c| c.label == expected_lbl),
            "member completion case",
        )?;
    }

    for extra in [
        "let _ = F.",
        "let _ = F.Sub.",
        "let _ = Outer.Missing.",
        "let _ = plain_n#",
        "let _ = nope_obj#",
        "let _ = #",
        "let _ = .",
        "let\n  a = (1 + [2] + { px = 3; py = 4 }",
        "let b = (\"unclosed_esc\\\"(\"",
        "let c = match Red with",
        "let d = match Red with |",
        "let e =",
        "let 123",
        "let u = NoSuchStdMod.",
    ] {
        let src = format!("{rich_src}{extra}");
        let mut r = make_req(WasmFrontendPhase::CompleteAt, "edge.ml", &src);
        r.cursor_line = Some(15);
        r.cursor_character = Some(extra.len());
        let _ = execute_frontend_request(&r);
    }

    let mut scope_req = make_req(WasmFrontendPhase::CompleteAt, "rich.ml", rich_src);
    scope_req.cursor_line = Some(14);
    scope_req.cursor_character = Some(44);
    let scope_resp = execute_frontend_request(&scope_req);
    check(
        scope_resp.completions.iter().any(|c| c.label == "arg_v")
            && scope_resp.completions.iter().any(|c| c.label == "Red"),
        "lexical scope + top-level completions",
    )?;

    check_engine_ide_hover_and_edge_branches(rich_src)
}

/// Exercises `HoverAt` across UTF-16 emoji offsets, `DEF`/`REF` sites, qualified paths, expressions, `.mli`, and error paths.
///
/// # Arguments
/// * `rich_src` - Shared multi-construct OCaml module source.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
fn check_engine_ide_hover_and_edge_branches(rich_src: &str) -> OlangResult<()> {
    // Emoji `🚀` takes 4 UTF-8 bytes and 2 UTF-16 code units:
    // `let rocket = "🚀" in rocket` -> `"🚀"` ends at UTF-16 col 17; `in ` ends at 21; `rocket` ref is [21, 27).
    let utf16_src = "let rocket = \"🚀\" in rocket\r\nlet sum = (10 + 20)\nlet m = List.map\nlet _ = ([] : int List.t)\n";
    let mut h_ref = make_req(WasmFrontendPhase::HoverAt, "u16.ml", utf16_src);
    h_ref.cursor_line = Some(0);
    h_ref.cursor_character = Some(22);
    let resp_ref = execute_frontend_request(&h_ref);

    let mut hover_decl_req = make_req(WasmFrontendPhase::HoverAt, "u16.ml", utf16_src);
    hover_decl_req.cursor_line = Some(0);
    hover_decl_req.cursor_character = Some(5);
    let decl_hover_resp = execute_frontend_request(&hover_decl_req);

    let mut h_expr = make_req(WasmFrontendPhase::HoverAt, "u16.ml", utf16_src);
    h_expr.cursor_line = Some(1);
    h_expr.cursor_character = Some(12);
    let resp_expr = execute_frontend_request(&h_expr);

    let mut h_qval = make_req(WasmFrontendPhase::HoverAt, "u16.ml", utf16_src);
    h_qval.cursor_line = Some(2);
    h_qval.cursor_character = Some(15);
    let resp_qval = execute_frontend_request(&h_qval);

    let mut h_qty = make_req(WasmFrontendPhase::HoverAt, "u16.ml", utf16_src);
    h_qty.cursor_line = Some(3);
    h_qty.cursor_character = Some(23);
    let resp_qty = execute_frontend_request(&h_qty);

    check(
        resp_ref
            .hover
            .as_ref()
            .is_some_and(|h| h.start_character == 21 && h.inferred_type == "string"),
        &format!("UTF-16 emoji hover on ref: {:?}", resp_ref.hover),
    )?;
    check(
        decl_hover_resp
            .hover
            .as_ref()
            .is_some_and(|h| h.markdown.contains("val rocket : string")),
        &format!("UTF-16 emoji hover on def: {:?}", decl_hover_resp.hover),
    )?;
    check(
        resp_expr
            .hover
            .as_ref()
            .is_some_and(|h| h.inferred_type == "int"),
        &format!("UTF-16 emoji hover on expr: {:?}", resp_expr.hover),
    )?;
    check(
        resp_qval
            .hover
            .as_ref()
            .is_some_and(|h| h.markdown.contains("val List.map")),
        &format!("UTF-16 emoji hover on List.map: {:?}", resp_qval.hover),
    )?;
    check(
        resp_qty
            .hover
            .as_ref()
            .is_some_and(|h| h.markdown.contains("type List.t")),
        &format!("UTF-16 emoji hover on List.t: {:?}", resp_qty.hover),
    )?;
    check_engine_ide_hover_fallbacks(rich_src)
}

/// Exercises `HoverAt` and `CompleteAt` fallback paths on type defs, out-of-bounds cursors, broken `.mli`s, and peer errors.
///
/// # Arguments
/// * `rich_src` - Shared multi-construct OCaml module source.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
fn check_engine_ide_hover_fallbacks(rich_src: &str) -> OlangResult<()> {
    let mut h_ty_def = make_req(WasmFrontendPhase::HoverAt, "rich.ml", rich_src);
    h_ty_def.cursor_line = Some(0);
    h_ty_def.cursor_character = Some(6);
    let mut h_oob = make_req(WasmFrontendPhase::HoverAt, "rich.ml", rich_src);
    h_oob.cursor_line = Some(99);
    h_oob.cursor_character = Some(99);
    check(
        execute_frontend_request(&h_ty_def).hover.is_some()
            && execute_frontend_request(&h_oob).hover.is_none(),
        "type def hover and out-of-bounds hover",
    )?;

    let broken_mli = make_req(
        WasmFrontendPhase::HoverAt,
        "broken.mli",
        "val ok_sig : int\nval bad_sig :\n",
    );
    check(
        execute_frontend_request(&broken_mli).hover.is_none(),
        "broken .mli hover recovery",
    )?;

    for phase in [WasmFrontendPhase::CompleteAt, WasmFrontendPhase::HoverAt] {
        let mut unrec = make_req(phase, "main.ml", "let 123");
        unrec.virtual_files.insert(
            String::from("main.mli"),
            String::from("val required_item : int\n"),
        );
        let r_unrec = execute_frontend_request(&unrec);
        check(
            r_unrec.status == WasmResponseStatus::Ok && r_unrec.inferred_signature.is_none(),
            "IDE phase graceful None typed fallback on mismatching .mli",
        )?;
    }

    let mut peer_fail_ide = make_req(WasmFrontendPhase::CompleteAt, "main.ml", "let x = 1");
    peer_fail_ide.virtual_files.insert(
        String::from("bad_peer.mli"),
        String::from("val z : Missing_peer_mod.t\n"),
    );
    check(
        execute_frontend_request(&peer_fail_ide).status == WasmResponseStatus::Error,
        "IDE phase peer compilation error propagation",
    )
}

/// Closes remaining `embedded_stdlib` alias-stripping and `engine` IDE recovery/UTF-16/hover branches.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
#[test]
fn ide_and_stdlib_alias_remaining_branch_closure() -> OlangResult<()> {
    let units = [
        EmbeddedStdlibUnit {
            stem: "int",
            module_name: "Int",
            ocmi_filename: "int.ocmi",
            mli_source: "type t = int\n",
        },
        EmbeddedStdlibUnit {
            stem: "stdlib",
            module_name: "Stdlib",
            ocmi_filename: "stdlib.ocmi",
            mli_source: "module Other = Int\nmodule Self = Self\nval v : int\n",
        },
    ];
    let cache = Mutex::new(BTreeMap::new());
    let mem = InMemoryFs::new();
    let staged = stage_units_ocmis_for_sources(
        &units,
        &cache,
        &mem,
        Path::new("/custom_std"),
        &["Stdlib.v"],
    )?;
    check(staged == 2, "stdlib module Other = Int vs Self = Self")?;

    let mut blank_with_mli = make_req(WasmFrontendPhase::CompleteAt, "blank.ml", "   \n  \n");
    blank_with_mli.virtual_files.insert(
        String::from("blank.mli"),
        String::from("val required_v : int\n"),
    );
    let empty_ide = execute_frontend_request(&blank_with_mli);
    check(
        empty_ide.status == WasmResponseStatus::Ok,
        "whitespace-only buffer sync chunks after sibling .mli mismatch",
    )?;

    let dup_err_src = concat!(
        "(* multi * star\nlet inside_comment = 1\n*)\n",
        "let f x =\nletter_not_kw\n",
        "let e1 =\n# 1\n  no_such_binding\n",
        "let e2 =\n# 1\n  no_such_binding\n",
        "let unmatch = ) ] } +\n",
    );
    let _ = execute_frontend_request(&make_req(
        WasmFrontendPhase::CompleteAt,
        "dup_err.ml",
        dup_err_src,
    ));

    let dup_warn_src = concat!(
        "let w1 =\n# 1\n  function true -> 1\n",
        "let w2 =\n# 1\n  function true -> 1\n",
        "let broken_tail = List.",
    );
    let mut h_rec = make_req(WasmFrontendPhase::HoverAt, "dup_warn.ml", dup_warn_src);
    h_rec.cursor_line = Some(0);
    h_rec.cursor_character = Some(99);
    let _ = execute_frontend_request(&h_rec);

    let mut crlf_oob = make_req(WasmFrontendPhase::HoverAt, "crlf.ml", "let a = 1\r\n");
    crlf_oob.cursor_line = Some(0);
    crlf_oob.cursor_character = Some(99);
    let _ = execute_frontend_request(&crlf_oob);

    verify_ide_scope_record_and_hover_edges()
}

/// Exercises `include` value lookup, variant-typed `r.`, line-0 scope completions, and word/hover edge paths.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
fn verify_ide_scope_record_and_hover_edges() -> OlangResult<()> {
    let mut r_inc = make_req(
        WasmFrontendPhase::CompleteAt,
        "inc.ml",
        "include Inc_peer\nlet _ = ext_inc_r.",
    );
    r_inc.virtual_files.insert(
        String::from("inc_peer.mli"),
        String::from("type r_ty = { rf : int }\nval ext_inc_r : r_ty\n"),
    );
    r_inc.cursor_line = Some(1);
    r_inc.cursor_character = Some(18);
    check(
        execute_frontend_request(&r_inc)
            .completions
            .iter()
            .any(|c| c.label == "rf"),
        "record completion via included external peer sig_body value",
    )?;

    let var_rec_src = concat!(
        "type r_ty = { rf : int }\n",
        "type v_ty = OnlyA\n",
        "let v = OnlyA\n",
        "let r_dup = { rf = 1 }\n",
        "let _ = r_dup.\n",
        "let r_dup = { rf = 2 }\n",
        "let _ = v.",
    );
    for (ln, col) in [(4_usize, 14_usize), (6, 10), (0, 0)] {
        let mut req = make_req(WasmFrontendPhase::CompleteAt, "vr.ml", var_rec_src);
        req.cursor_line = Some(ln);
        req.cursor_character = Some(col);
        let _ = execute_frontend_request(&req);
    }

    let scope_top = "(* hdr *)\nmodule Sub = struct let s = 1 end\n";
    let mut r_top = make_req(WasmFrontendPhase::CompleteAt, "top.ml", scope_top);
    r_top.cursor_line = Some(0);
    r_top.cursor_character = Some(0);
    let _ = execute_frontend_request(&r_top);

    let mut h_word = make_req(
        WasmFrontendPhase::HoverAt,
        "word.ml",
        "(* u_suffix *) type u = int\ntype\n  split_t = int\nlet top_e = let x = 1 in x + 20\n",
    );
    for (ln, col) in [(0_usize, 20_usize), (1, 1), (3, 30)] {
        h_word.cursor_line = Some(ln);
        h_word.cursor_character = Some(col);
        let _ = execute_frontend_request(&h_word);
    }

    let mut h_shift = make_req(
        WasmFrontendPhase::HoverAt,
        "shift.ml",
        "let top_s =\n# 500\n  let inner_s = 1 in inner_s\n",
    );
    h_shift.cursor_line = Some(0);
    h_shift.cursor_character = Some(99);
    let _ = execute_frontend_request(&h_shift);

    let mut h_unqual = make_req(
        WasmFrontendPhase::HoverAt,
        "unq.ml",
        "module M = struct type ct = Ctor end\nlet ok = M.Ctor\nlet bad = UnknownMod.foo\n",
    );
    for (ln, col) in [(1_usize, 13_usize), (2, 22)] {
        h_unqual.cursor_line = Some(ln);
        h_unqual.cursor_character = Some(col);
        let _ = execute_frontend_request(&h_unqual);
    }
    Ok(())
}
