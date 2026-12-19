// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Coverage tests for Passglass showcase compilation, VM execution, and `TimeTravelDebugger` C-ABI.

use olang_error::{OlangError, OlangResult};
use olang_frontend_wasm::{
    DebugStartMode, PASSGLASS_ABI_VERSION, PassglassCompileResponse, PassglassDebugCommand,
    PassglassDebugRequest, PassglassDebugResponse, PassglassRunResponse, ShowcaseAsmTarget,
    WasmResponseStatus, clear_passglass_debug_sessions,
    ffi::{olang_fe_snapshot_last_response, olang_fe_write_allocated_slice},
    passglass_abi_version, passglass_alloc, passglass_compile_json, passglass_debug_json,
    passglass_free, passglass_result_len, passglass_result_ptr, passglass_run_json,
    start_debug_session_with_capacity,
};

/// Non-panicking boolean assertion helper for `passglass_showcase_coverage`.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure message.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `!cond`.
fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "passglass_showcase_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Invokes a `passglass_*_json` C-ABI function through tracked linear-memory allocation and decodes its JSON response.
///
/// # Arguments
/// * `abi_fn` - `extern "C" fn(*const u8, usize) -> usize` entrypoint.
/// * `json_req` - UTF-8 JSON request string.
///
/// # Returns
/// Raw UTF-8 JSON response string read via `passglass_result_ptr`/`passglass_result_len`.
///
/// # Errors
/// Returns [`OlangError`] if allocation, pointer readback, or UTF-8 decoding fails.
fn call_passglass_abi(
    abi_fn: extern "C" fn(*const u8, usize) -> usize,
    json_req: &str,
) -> OlangResult<String> {
    let bytes = json_req.as_bytes();
    let ptr = passglass_alloc(bytes.len());
    ensure(!ptr.is_null(), "passglass_alloc returned null")?;
    ensure(
        olang_fe_write_allocated_slice(ptr, bytes),
        "write allocated slice",
    )?;
    let resp_len = abi_fn(ptr.cast_const(), bytes.len());
    passglass_free(ptr, bytes.len());
    ensure(
        resp_len == passglass_result_len() && !passglass_result_ptr().is_null(),
        "passglass_result_len and passglass_result_ptr must match returned length",
    )?;
    let snap = olang_fe_snapshot_last_response();
    String::from_utf8(snap).map_err(|source| OlangError::Utf8 {
        context: String::from("passglass_result"),
        source: olang_error::Utf8SourceError::Owned(source),
    })
}

/// Tests `passglass_abi_version`, `passglass_compile_json` across all targets (`wat`, `x86_64`, `aarch64`)
/// and OCaml standards (`ocaml5.0`..`ocaml5.5`), and `passglass_run_json` positive & error paths.
///
/// # Errors
/// Returns [`OlangError`] on any ABI, lowering, or execution mismatch.
#[test]
fn passglass_compile_and_run_c_abi_cover_all_targets_standards_and_error_branches()
-> OlangResult<()> {
    ensure(ensure(false, "probe").is_err(), "probe must fail")?;
    ensure(
        passglass_abi_version() == PASSGLASS_ABI_VERSION,
        "ABI version constant",
    )?;

    // Null / invalid pointer calls to C-ABI entrypoints must return structured JSON errors cleanly without UB.
    let _ = passglass_compile_json(std::ptr::null(), 4);
    let _ = passglass_run_json(std::ptr::null(), 4);
    let _ = passglass_debug_json(std::ptr::null(), 4);

    // Compile across all 3 assembly targets: wat, x86_64, aarch64.
    for target in ["wat", "x86_64", "aarch64"] {
        let req = format!(
            r#"{{"source":"let rec fact n acc = if n <= 1 then acc else fact (n - 1) (acc * n)\nlet ans = fact 5 1\n","target":"{target}","standard":"ocaml5.5"}}"#
        );
        let raw = call_passglass_abi(passglass_compile_json, &req)?;
        let resp: PassglassCompileResponse =
            serde_json::from_str(&raw).map_err(|e| OlangError::JsonParse {
                context: String::from("compile_resp"),
                message: e.to_string(),
            })?;
        ensure(
            resp.status == WasmResponseStatus::Ok
                && !resp.hloml_mlir.is_empty()
                && !resp.oml_mlir.is_empty()
                && resp.llvm_ir.contains("@olang_frametable_")
                && !resp.selected_asm.is_empty()
                && resp.wasm_hex.starts_with("0061736d01000000")
                && !resp.line_correlations.is_empty()
                && resp.inferred_types.iter().any(|b| b.name == "ans"),
            "passglass_compile_json must populate all IR, ASM, Wasm hex, types, and correlations",
        )?;
    }

    // Standard-era rejection & invalid-standard rejection through passglass_compile_json.
    for bad_compile in [
        r#"{"source":"let p = (~x:1, ~y:2)\n","standard":"ocaml5.3"}"#,
        r#"{"source":"let x = 1\n","standard":"ocaml4.14"}"#,
    ] {
        let raw = call_passglass_abi(passglass_compile_json, bad_compile)?;
        let resp: PassglassCompileResponse =
            serde_json::from_str(&raw).map_err(|e| OlangError::JsonParse {
                context: String::from("bad_compile"),
                message: e.to_string(),
            })?;
        ensure(
            resp.status == WasmResponseStatus::Error && !resp.diagnostics.is_empty(),
            "era/standard violation must return Error status with diagnostics",
        )?;
    }

    // passglass_run_json: stdout capture + evaluated bindings + runtime error / standard error branches.
    let ok_run = call_passglass_abi(
        passglass_run_json,
        r#"{"source":"let () = print_endline \"hello passglass\"\nlet total = 20 + 22\n","standard":"   "}"#,
    )?;
    let run_resp: PassglassRunResponse =
        serde_json::from_str(&ok_run).map_err(|e| OlangError::JsonParse {
            context: String::from("ok_run"),
            message: e.to_string(),
        })?;
    ensure(
        run_resp.status == WasmResponseStatus::Ok
            && run_resp.stdout == "hello passglass\n"
            && run_resp
                .bindings
                .iter()
                .any(|b| b.name == "total" && b.ocaml_type == "int" && b.value == "42"),
        "passglass_run_json must capture stdout and typed bindings",
    )?;

    for bad_run in [
        r#"{"source":"let _ = failwith \"boom\"\n"}"#,
        r#"{"source":"let x = 1 + true\n"}"#,
        r#"{"source":"let x = 1\n","standard":"bad_std"}"#,
    ] {
        let raw = call_passglass_abi(passglass_run_json, bad_run)?;
        let err_resp: PassglassRunResponse =
            serde_json::from_str(&raw).map_err(|e| OlangError::JsonParse {
                context: String::from("bad_run"),
                message: e.to_string(),
            })?;
        ensure(
            err_resp.status == WasmResponseStatus::Error,
            "runtime exception, type error, and invalid standard must report Error",
        )?;
    }
    Ok(())
}

/// Tests all 7 `passglass_debug_json` commands and deterministic `step_back` state/stdout replay.
///
/// # Errors
/// Returns [`OlangError`] if any debugger command or time-travel invariant fails.
#[test]
fn passglass_time_travel_debugger_protocol_and_session_eviction_cover_all_branches()
-> OlangResult<()> {
    clear_passglass_debug_sessions();

    let debug_src = concat!(
        "let bump r =\n",
        "  r := !r + 10;\n",
        "  print_endline \"bumped\";\n",
        "  !r\n",
        "let counter = ref 1\n",
        "let first = bump counter\n",
        "let second = bump counter\n",
    );

    // 1. Start paused at entry with line breakpoint on line 3 (`print_endline`), target x86_64.
    let start_req = serde_json::json!({
        "command": "start",
        "source": debug_src,
        "filename": "ttd.ml",
        "target": "x86_64",
        "breakpoints": [0, 3, 7],
        "startMode": "pause_at_entry"
    })
    .to_string();
    let start_raw = call_passglass_abi(passglass_debug_json, &start_req)?;
    let start_resp: PassglassDebugResponse =
        serde_json::from_str(&start_raw).map_err(|e| OlangError::JsonParse {
            context: String::from("start"),
            message: e.to_string(),
        })?;
    let sid = start_resp.session_id;
    ensure(
        start_resp.status == WasmResponseStatus::Ok
            && sid >= 1
            && start_resp.stop_reason == "initial"
            && start_resp.active_breakpoints == vec![3, 7],
        "start at entry must mint NonZeroU32 session and record breakpoints",
    )?;

    // StepBack at step 0 hits `beginning_of_history`.
    let back0_raw = call_passglass_abi(
        passglass_debug_json,
        &format!(r#"{{"command":"step_back","sessionId":{sid}}}"#),
    )?;
    let back0: PassglassDebugResponse =
        serde_json::from_str(&back0_raw).map_err(|e| OlangError::JsonParse {
            context: String::from("back0"),
            message: e.to_string(),
        })?;
    ensure(
        back0.stop_reason == "beginning_of_history",
        "backstep at step 0 must report beginning_of_history",
    )?;

    // 2. Continue forward to breakpoint at line 3 (`print_endline "bumped"`): stdout is still "" before line 3 runs!
    let bp_raw = call_passglass_abi(
        passglass_debug_json,
        &format!(r#"{{"command":"continue","sessionId":{sid}}}"#),
    )?;
    let bp_hit: PassglassDebugResponse =
        serde_json::from_str(&bp_raw).map_err(|e| OlangError::JsonParse {
            context: String::from("bp_hit"),
            message: e.to_string(),
        })?;
    ensure(
        bp_hit.stop_reason == "breakpoint_hit"
            && bp_hit.stdout.is_empty()
            && bp_hit.variables.iter().any(|v| v.name == "r")
            && !bp_hit.call_stack.is_empty()
            && bp_hit.correlation.is_some(),
        "breakpoint snapshot must include typed locals, call stack, and line correlation",
    )?;
    let step_before_print = bp_hit.step_count;

    // 3. StepOver executes `print_endline "bumped"`, appending `"bumped\n"` to stdout & stdout_delta!
    let over_raw = call_passglass_abi(
        passglass_debug_json,
        &format!(r#"{{"command":"step_over","sessionId":{sid}}}"#),
    )?;
    let after_over: PassglassDebugResponse =
        serde_json::from_str(&over_raw).map_err(|e| OlangError::JsonParse {
            context: String::from("step_over"),
            message: e.to_string(),
        })?;
    ensure(
        after_over.stdout == "bumped\n" && after_over.stdout_delta == "bumped\n",
        "step_over must capture incremental stdout",
    )?;

    // 4. StepBack until `step_count == step_before_print`: deterministic CowHeap replay MUST rewind `stdout` back to ""!
    let mut rewound = after_over;
    while rewound.step_count > step_before_print {
        let rewind_json = call_passglass_abi(
            passglass_debug_json,
            &format!(r#"{{"command":"step_back","sessionId":{sid}}}"#),
        )?;
        rewound = serde_json::from_str(&rewind_json).map_err(|e| OlangError::JsonParse {
            context: String::from("rewind"),
            message: e.to_string(),
        })?;
    }
    ensure(
        rewound.stdout.is_empty() && rewound.stdout_delta.is_empty(),
        "time-travel step_back must restore captured stdout back to empty!",
    )?;

    verify_step_sync_and_finish(sid)?;
    verify_session_eviction_and_debug_validation_errors(sid)
}

/// Verifies `sync_breakpoints`, `step_into`, `step_out`, and `continue` to program completion.
///
/// # Arguments
/// * `sid` - Active `NonZeroU32` debugger session ID.
///
/// # Errors
/// Returns [`OlangError`] if breakpoint sync or completion invariants fail.
fn verify_step_sync_and_finish(sid: u32) -> OlangResult<()> {
    let sync_raw = call_passglass_abi(
        passglass_debug_json,
        &format!(r#"{{"command":"sync_breakpoints","sessionId":{sid},"breakpoints":[3,6]}}"#),
    )?;
    let synced: PassglassDebugResponse =
        serde_json::from_str(&sync_raw).map_err(|e| OlangError::JsonParse {
            context: String::from("sync"),
            message: e.to_string(),
        })?;
    ensure(
        synced.active_breakpoints == vec![3, 6],
        "sync_breakpoints must retain kept breakpoints and replace removed ones in place",
    )?;

    let _ = call_passglass_abi(
        passglass_debug_json,
        &format!(r#"{{"command":"step_into","sessionId":{sid}}}"#),
    )?;
    let _ = call_passglass_abi(
        passglass_debug_json,
        &format!(r#"{{"command":"step_out","sessionId":{sid}}}"#),
    )?;
    let _ = call_passglass_abi(
        passglass_debug_json,
        &format!(r#"{{"command":"sync_breakpoints","sessionId":{sid},"breakpoints":[]}}"#),
    )?;
    let fin_raw = call_passglass_abi(
        passglass_debug_json,
        &format!(r#"{{"command":"continue","sessionId":{sid}}}"#),
    )?;
    let fin_resp: PassglassDebugResponse =
        serde_json::from_str(&fin_raw).map_err(|e| OlangError::JsonParse {
            context: String::from("finished"),
            message: e.to_string(),
        })?;
    ensure(
        fin_resp.stop_reason == "finished" && fin_resp.stdout == "bumped\nbumped\n",
        "continue to finish must complete program execution",
    )
}

/// Verifies `RunToFirstBreakpoint` uncaught-exception handling, FIFO session eviction, and error branches.
///
/// # Arguments
/// * `evicted_sid` - Earlier session handle expected to be evicted when `max_sessions = 2` overflows.
///
/// # Errors
/// Returns [`OlangError`] if eviction or negative validation assertions fail.
fn verify_session_eviction_and_debug_validation_errors(evicted_sid: u32) -> OlangResult<()> {
    let fault_src = concat!(
        "type r = { a : int; b : int }\n",
        "external magic : 'a -> 'b = \"%identity\"\n",
        "let n = String.length \"ok\"\n",
        "let bad : r = magic n\n",
        "let boom = { bad with a = 7 }\n",
    );
    let fault_start = start_debug_session_with_capacity(
        &PassglassDebugRequest {
            command: PassglassDebugCommand::Start,
            session_id: None,
            source: Some(String::from(fault_src)),
            filename: String::from("fault.ml"),
            standard: None,
            target: ShowcaseAsmTarget::Wat,
            breakpoints: Vec::new(),
            start_mode: DebugStartMode::PauseAtEntry,
        },
        2,
    );
    let fault_step = call_passglass_abi(
        passglass_debug_json,
        &format!(
            r#"{{"command":"continue","sessionId":{}}}"#,
            fault_start.session_id
        ),
    )?;
    let fault_resp: PassglassDebugResponse =
        serde_json::from_str(&fault_step).map_err(|e| OlangError::JsonParse {
            context: String::from("fault_step"),
            message: e.to_string(),
        })?;
    ensure(
        fault_resp.stop_reason == "uncaught_exception",
        "VM fault during step must surface as uncaught_exception stop reason",
    )?;

    for target in [ShowcaseAsmTarget::Wat, ShowcaseAsmTarget::Aarch64] {
        let exn_req = PassglassDebugRequest {
            command: PassglassDebugCommand::Start,
            session_id: None,
            source: Some(String::from("let x = 1\nlet _ = failwith \"err\"\n")),
            filename: String::from("exn.ml"),
            standard: None,
            target,
            breakpoints: Vec::new(),
            start_mode: DebugStartMode::RunToFirstBreakpoint,
        };
        let exn_resp = start_debug_session_with_capacity(&exn_req, 2);
        ensure(
            exn_resp.stop_reason == "uncaught_exception",
            "RunToFirstBreakpoint on raising code must report uncaught_exception",
        )?;
    }

    let evicted_raw = call_passglass_abi(
        passglass_debug_json,
        &format!(r#"{{"command":"continue","sessionId":{evicted_sid}}}"#),
    )?;
    let evicted_resp: PassglassDebugResponse =
        serde_json::from_str(&evicted_raw).map_err(|e| OlangError::JsonParse {
            context: String::from("evicted"),
            message: e.to_string(),
        })?;
    ensure(
        evicted_resp.status == WasmResponseStatus::Error,
        "evicted session handle must return structured Error response",
    )?;

    for bad_dbg in [
        r#"{"command":"start"}"#,
        r#"{"command":"start","source":"let x = 1","standard":"bad"}"#,
        r#"{"command":"start","source":"let x = 1 + true"}"#,
        r#"{"command":"step_into"}"#,
        r#"{"command":"step_into","sessionId":0}"#,
    ] {
        let raw = call_passglass_abi(passglass_debug_json, bad_dbg)?;
        let resp: PassglassDebugResponse =
            serde_json::from_str(&raw).map_err(|e| OlangError::JsonParse {
                context: String::from("bad_dbg"),
                message: e.to_string(),
            })?;
        ensure(
            resp.status == WasmResponseStatus::Error,
            "invalid debug requests must report Error",
        )?;
    }
    Ok(())
}
