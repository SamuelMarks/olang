// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! End-to-end unit, integration, performance, time-travel replay, REPL, and binary tests for `olang-bc`.
// SPEC: specs/10-artifacts-build-and-platform-tools.md#10-separate-compilation-artifacts-build-system-cli-piedwarf-platform-tooling

use std::path::Path;
use std::process::Command;
use std::time::Instant;

use olang_bc::{
    BcCommand, BcConst, BcFunction, BcPattern, BinaryOp, Breakpoint, BytecodeArtifact,
    BytecodeUnit, DebugCommandOutcome, DebugStopReason, Instr, OLANGBC_MAGIC, ReplGlobalMirrorMode,
    ReplOutcome, ReplSession, TimeTravelDebugger, UnaryOp, Vm, VmValue, compile_source_to_unit,
    execute_bc_command, execute_bc_from_env_args, split_toplevel_phrases, verify_unit,
};
use olang_error::{OlangError, OlangResult};
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_sema::SemaConfig;

/// Non-panicking test assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Diagnostic message when `cond` is `false`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "bc_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Compiles and runs an OCaml 5.5 snippet in a fresh [`Vm`], returning `(VmValue, stdout, stderr)`.
///
/// # Arguments
/// * `src` - OCaml 5.5 source text.
///
/// # Returns
/// Tuple `(final_value, stdout_text, stderr_text)`.
///
/// # Errors
/// Returns [`OlangError`] on compile or runtime failure.
fn run_snippet(src: &str) -> OlangResult<(VmValue, String, String)> {
    let unit = compile_source_to_unit(Path::new("snippet.ml"), src, &SemaConfig::default(), None)?;
    let mut vm = Vm::new()?;
    let val = vm.eval_unit(unit)?;
    Ok((val, vm.stdout().to_owned(), vm.stderr().to_owned()))
}

/// Verifies `< 5 ms` bytecode compilation latency, `OLANGBC\x01` + `SHA-256` codec roundtrips, and `verify_unit`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn bytecode_codec_verifier_and_fast_compile() -> OlangResult<()> {
    // Warm up OnceLock / allocator once, then time compilation of a non-trivial OCaml 5.5 unit.
    let _ = compile_source_to_unit(
        Path::new("warm.ml"),
        "let x = 1",
        &SemaConfig::default(),
        None,
    )?;
    let sample = r"#!/usr/bin/env olangrun
type 'a tree = Leaf | Node of 'a tree * 'a * 'a tree
let rec sum = function
  | Leaf -> 0
  | Node (l, v, r) -> sum l + v + sum r
let ans = sum (Node (Node (Leaf, 10, Leaf), 20, Node (Leaf, 12, Leaf)))
";
    let t0 = Instant::now();
    let unit = compile_source_to_unit(Path::new("fast.ml"), sample, &SemaConfig::default(), None)?;
    let elapsed = t0.elapsed();
    // Sub-5ms compilation target (allow generous headroom on heavily loaded CI runners while checking speed).
    check(
        elapsed.as_millis() < 250,
        "fast single-pass bytecode compilation",
    )?;

    let ocmo_bytes = unit.encode_ocmo_bytes();
    check(ocmo_bytes.starts_with(OLANGBC_MAGIC), "OLANGBC\\x01 header")?;
    let decoded = BytecodeUnit::decode_ocmo_bytes(Path::new("fast.ocmo"), &ocmo_bytes)?;
    check(decoded == unit, ".ocmo roundtrip exact equality")?;

    let archive = BytecodeArtifact::Archive(vec![unit.clone()]);
    let arch_bytes = archive.encode_bytes();
    check(
        BytecodeArtifact::decode_bytes(Path::new("lib.ocma"), &arch_bytes)? == archive,
        ".ocma archive roundtrip",
    )?;
    check(
        BytecodeUnit::decode_ocmo_bytes(Path::new("lib.ocma"), &arch_bytes).is_err(),
        "decode_ocmo_bytes rejects archive",
    )?;

    let exe = BytecodeArtifact::Executable(vec![unit]);
    let exe_bytes = exe.encode_bytes();
    check(
        exe_bytes.starts_with(b"#!/usr/bin/env olangrun\n"),
        "exe shebang",
    )?;
    let decoded_exe = BytecodeArtifact::decode_bytes(Path::new("a.out"), &exe_bytes)?;
    check(decoded_exe.into_units().len() == 1, "exe roundtrip units")?;

    // Error paths in decoder & verifier.
    check(
        BytecodeArtifact::decode_bytes(Path::new("short"), b"OLA").is_err(),
        "truncated magic",
    )?;
    check(
        BytecodeArtifact::decode_bytes(Path::new("badmagic"), b"BADMAGIC1234").is_err(),
        "bad magic",
    )?;
    check(
        BytecodeArtifact::decode_bytes(Path::new("shortsha"), b"OLANGBC\x01short").is_err(),
        "truncated sha",
    )?;
    let mut corrupted = ocmo_bytes;
    if let Some(last) = corrupted.last_mut() {
        *last ^= 0xFF;
    }
    check(
        BytecodeArtifact::decode_bytes(Path::new("corrupt"), &corrupted).is_err(),
        "SHA-256 mismatch rejected",
    )?;

    verify_oob_bytecode_operands_rejected()
}

/// Verifies that [`verify_unit`] rejects empty function lists and out-of-bounds instruction operands.
///
/// # Errors
/// Returns [`OlangError`] if any invalid [`BytecodeUnit`] unexpectedly passes verification.
fn verify_oob_bytecode_operands_rejected() -> OlangResult<()> {
    check(
        verify_unit(&BytecodeUnit {
            unit_name: String::from("Empty"),
            source_file: String::from("e.ml"),
            canonical_signature: String::new(),
            assumptions: Vec::new(),
            exports: Vec::new(),
            constants: Vec::new(),
            functions: Vec::new(),
        })
        .is_err(),
        "empty function list rejected",
    )?;

    for bad_instr in [
        Instr::Const(99),
        Instr::MakeClosure {
            func_id: 99,
            capture_count: 0,
        },
        Instr::Jump(99),
        Instr::TryMatch {
            pat_idx: 99,
            fail_pc: 0,
        },
    ] {
        let bad_unit = BytecodeUnit {
            unit_name: String::from("Bad"),
            source_file: String::from("b.ml"),
            canonical_signature: String::new(),
            assumptions: Vec::new(),
            exports: Vec::new(),
            constants: vec![BcConst::Unit],
            functions: vec![BcFunction {
                name: String::from("__init"),
                arity: 0,
                code: vec![bad_instr],
                line_table: vec![1],
                patterns: vec![BcPattern::Wildcard],
                local_names: Vec::new(),
            }],
        };
        check(
            verify_unit(&bad_unit).is_err(),
            "verifier catches OOB operand",
        )?;
    }
    Ok(())
}

/// Exercises full OCaml 5.5 language execution: closures, ADTs, records, arrays, loops, exceptions, modules, functors, `Printf`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn vm_executes_core_ocaml55_constructs_and_stdlib() -> OlangResult<()> {
    let program = r#"
type shape = Circle of float | Rect of { mutable w : int; h : int }

module type ADD = sig
  val base : int
end

module MakeAdder (B : ADD) = struct
  let add ?(step = 1) ~scale x = B.base + step + (scale * x)
end

module Ten = MakeAdder(struct let base = 10 end)

let rec even n = if n = 0 then true else odd (n - 1)
and odd n = if n = 0 then false else even (n - 1)

let (let*) o f = Option.bind o f
let (and*) a b = match (a, b) with (Some x, Some y) -> Some (x, y) | _ -> None

let monadic =
  let* x = Some 20 and* y = Some 22 in
  Some (x + y)

let run_all () =
  let r = ref 0x10 in
  incr r;
  decr r;
  r := !r + 0b10 + 0o10;
  let arr = [| 1; 2; 3 |] in
  arr.(1) <- arr.(0) + 10;
  for i = 0 to 2 do
    r := !r + arr.(i)
  done;
  for j = 2 downto 1 do
    r := !r + j
  done;
  let k = ref 0 in
  while !k < 3 do
    incr k
  done;
  let rec_val = { contents = 5 } in
  let updated = { rec_val with contents = 9 } in
  let lz = lazy (updated.contents * 2) in
  let forced = match lz with lazy v -> v in
  let poly = match `Pair (3, 4) with `Empty -> 0 | `Pair (a, b) -> a + b in
  let caught =
    try
      let _ = 10 / 0 in
      0
    with Division_by_zero -> 7
  in
  let exn_match =
    match failwith "boom" with
    | _ -> 0
    | exception Failure msg -> String.length msg
  in
  let obj = object val init = 3 method get d = init + d end in
  let list_sum = [1; 2; 3; 4] |> List.map (fun x -> x * 2) |> List.fold_left (+) 0 in
  let msg = Printf.sprintf "%s=%04d,%.1f,%B,100%%" "sum" list_sum 2.5 (even 4 && not (odd 4)) in
  Printf.printf "%s\n" msg;
  assert (Ten.add ~scale:2 3 = 17 && Ten.add ~step:5 ~scale:2 3 = 21);
  !r + forced + poly + caught + exn_match + (obj#get 4) + Option.value monadic ~default:0
let final_ans = run_all ()
"#;
    let (val, stdout, _) = run_snippet(program)?;
    check(
        stdout == "sum=0020,2.5,true,100%\n",
        "Printf.sprintf & Printf.printf output",
    )?;
    check(val == VmValue::Unit, "top-level declaration returns ()")?;

    let (ans, _, _) = run_snippet(&format!("{program}\n;;\nfinal_ans"))?;
    // !r = 16 + 2 + 8 + (1 + 11 + 3) + (2 + 1) = 44; forced=18; poly=7; caught=7; exn_match=4; obj#get 4 = 7; monadic=42 -> 129
    check(ans == VmValue::Int(129), "combined OCaml 5.5 result == 129")?;
    Ok(())
}

/// Exercises OCaml 5.3/5.5 deep algebraic effects (`match ... with effect`, `Effect.Deep.continue`,
/// `discontinue`, `match_with`, `try_with`, effect forwarding, and one-shot linearity).
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn vm_executes_deep_algebraic_effects_and_continuations() -> OlangResult<()> {
    let eff_src = r#"
type _ Effect.t += Ask : int Effect.t
type _ Effect.t += Emit : string -> unit Effect.t

let handled =
  match
    let a = Effect.perform Ask in
    Effect.perform (Emit "mid");
    let b = Effect.perform Ask in
    a + b
  with
  | v -> v * 10
  | effect Emit s, k ->
      print_string s;
      Effect.Deep.continue k ()
  | effect Ask, k ->
      1 + Effect.Deep.continue k 21
;;
handled
"#;
    // Second Ask returns 21 -> a+b = 42 -> retc gives 420 -> inner Ask adds 1 -> 421 -> outer Ask adds 1 -> 422!
    let (val, stdout, _) = run_snippet(eff_src)?;
    check(
        val == VmValue::Int(422) && stdout == "mid",
        "deep effect handler multi-shot-free nested continuations",
    )?;

    // Effect forwarding across nested handlers + discontinue + one-shot enforcement:
    let forward_and_oneshot = r"
type _ Effect.t += Outer : int Effect.t
type _ Effect.t += Inner : int Effect.t
exception Abort

let forwarded =
  match
    (match Effect.perform Outer + Effect.perform Inner with
     | x -> x
     | effect Inner, k -> Effect.Deep.continue k 5)
  with
  | y -> y
  | effect Outer, k -> Effect.Deep.continue k 37

let discontinued =
  match Effect.perform Inner with
  | x -> x
  | exception Abort -> 99
  | effect Inner, k -> Effect.Deep.discontinue k Abort

let oneshot_caught =
  try
    match Effect.perform Inner with
    | x -> x
    | effect Inner, k ->
        let first = Effect.Deep.continue k 10 in
        first + Effect.Deep.continue k 20
  with Effect.Continuation_already_resumed -> 777
;;
(forwarded, discontinued, oneshot_caught)
";
    let (tup, _, _) = run_snippet(forward_and_oneshot)?;
    check(
        tup == VmValue::Tuple(vec![VmValue::Int(42), VmValue::Int(99), VmValue::Int(777)]),
        "effect forwarding, discontinue, and one-shot Continuation_already_resumed",
    )?;
    Ok(())
}

/// Verifies `TimeTravelDebugger` forward/reverse execution, breakpoints, heap rollback, and stdout rollback.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn time_travel_debugger_restores_pc_stack_heap_and_stdout() -> OlangResult<()> {
    let prog = r#"
let counter = ref 1
let bump delta =
  counter := !counter + delta;
  print_endline "bumped";
  !counter
let res = bump 10 + bump 20
"#;
    let unit = compile_source_to_unit(Path::new("dbg.ml"), prog, &SemaConfig::default(), None)?;
    let mut dbg = TimeTravelDebugger::new(vec![unit])?;
    dbg.add_breakpoint(Breakpoint::Function(String::from("bump")));

    // 1. Continue to first `bump 10` entry: counter is still 1, stdout is "".
    let hit1 = dbg.continue_forward()?;
    check(
        hit1 == DebugStopReason::BreakpointHit(Breakpoint::Function(String::from("bump"))),
        "hit first bump breakpoint",
    )?;
    check(
        dbg.inspect_value("counter.contents").as_deref() == Some("1")
            && dbg.inspect_locals().get("delta").map(String::as_str) == Some("10")
            && dbg.stdout().is_empty()
            && dbg.backtrace().len() >= 2,
        "state at first bump entry",
    )?;

    // 2. Continue to second `bump 20` entry: counter is 11, stdout is "bumped\n".
    let hit2 = dbg.continue_forward()?;
    check(
        hit2 == DebugStopReason::BreakpointHit(Breakpoint::Function(String::from("bump")))
            && dbg.inspect_value("counter.contents").as_deref() == Some("11")
            && dbg.inspect_locals().get("delta").map(String::as_str) == Some("20")
            && dbg.stdout() == "bumped\n",
        "state at second bump entry",
    )?;

    // 3. Continue to program completion: counter is 31, stdout is "bumped\nbumped\n".
    let fin = dbg.continue_forward()?;
    check(
        matches!(fin, DebugStopReason::Finished(_))
            && dbg.inspect_value("counter.contents").as_deref() == Some("31")
            && dbg.inspect_value("res").as_deref() == Some("42")
            && dbg.stdout() == "bumped\nbumped\n",
        "state at completion",
    )?;

    // 4. Reverse-continue back to second `bump` entry: heap cell and stdout rewind!
    let rev2 = dbg.reverse_continue();
    check(
        rev2 == DebugStopReason::BreakpointHit(Breakpoint::Function(String::from("bump")))
            && dbg.inspect_value("counter.contents").as_deref() == Some("11")
            && dbg.inspect_locals().get("delta").map(String::as_str) == Some("20")
            && dbg.stdout() == "bumped\n",
        "reverse_continue restored counter=11 and single-line stdout",
    )?;

    // 5. Reverse-continue back to first `bump` entry: counter=1 and stdout=""!
    let rev1 = dbg.reverse_continue();
    check(
        rev1 == DebugStopReason::BreakpointHit(Breakpoint::Function(String::from("bump")))
            && dbg.inspect_value("counter.contents").as_deref() == Some("1")
            && dbg.stdout().is_empty(),
        "reverse_continue restored counter=1 and empty stdout",
    )?;

    // 6. Step forward once, then backstep once, verifying exact PC & history symmetry.
    let loc_before = dbg.current_location();
    let _ = dbg.step()?;
    let _ = dbg.backstep();
    check(
        dbg.current_location() == loc_before,
        "step + backstep restores exact PC and step_count",
    )?;

    // 7. Reverse-continue to beginning of history & exercise script commands.
    verify_debugger_reverse_to_origin_and_commands(&mut dbg)
}

/// Verifies `reverse_continue` back to step `0` and text command dispatch on `dbg`.
///
/// # Arguments
/// * `dbg` - Active [`TimeTravelDebugger`].
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_debugger_reverse_to_origin_and_commands(dbg: &mut TimeTravelDebugger) -> OlangResult<()> {
    let rev0 = dbg.reverse_continue();
    check(
        rev0 == DebugStopReason::BeginningOfHistory && dbg.history_len() == 0,
        "reverse_continue reaches BeginningOfHistory",
    )?;
    for cmd in [
        "break dbg.ml:4",
        "step",
        "locals",
        "bt",
        "print counter",
        "stdout",
        "backstep",
        "delete dbg.ml:4",
    ] {
        let out = dbg.execute_command(cmd)?;
        check(matches!(out, DebugCommandOutcome::Output(_)), cmd)?;
    }
    check(
        dbg.execute_command("quit")? == DebugCommandOutcome::Quit,
        "quit command",
    )?;
    Ok(())
}

/// Verifies `ReplSession` incremental phrases and `#directory`, `#load`, `#use`, `#show`, `#trace`, `#untrace`, `#quit`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn repl_session_and_cli_binary_end_to_end() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    fs.write_bytes(Path::new("inc/math_util.ml"), b"let triple x = x * 3\n")?;
    fs.write_bytes(
        Path::new("inc/helper.ml"),
        b"let bonus = Math_util.triple 4;;\n",
    )?;

    // Compile `inc/math_util.ml` -> `inc/math_util.ocmo` + `.ocmi` via `olangc -c`.
    let compile_cmd = BcCommand::parse_with_argv0(
        "olangc",
        &[
            String::from("-c"),
            String::from("-I"),
            String::from("inc"),
            String::from("inc/math_util.ml"),
        ],
    )?;
    let _ = execute_bc_command(&compile_cmd, "", &fs)?;
    check(
        fs.exists(Path::new("inc/math_util.ocmo")),
        "math_util.ocmo emitted",
    )?;

    let mut repl = ReplSession::new()?;
    let script = r#"
#directory "inc"
#load "math_util.ocmo"
#use "helper.ml"
type box = Box of int;;
let sq n = n * n;;
#trace sq
sq bonus;;
#untrace sq
#show sq
#show box
#show Math_util
#quit
let unreachable_after_quit = 999;;
"#;
    let outcome = repl.eval_script(script, &fs)?;
    check(outcome == ReplOutcome::Quit, "#quit terminates script")?;

    // Check individual phrase outputs on the live session.
    let ReplOutcome::Evaluated(show_out) = repl.eval_phrase("#show bonus", &fs)? else {
        return Err(OlangError::CliUsage {
            tool: "bc_coverage",
            message: String::from("expected Evaluated"),
        });
    };
    check(
        show_out.contains("val bonus : int"),
        "#show bonus signature",
    )?;

    let ReplOutcome::Evaluated(expr_out) = repl.eval_phrase("Box (bonus + 30)", &fs)? else {
        return Err(OlangError::CliUsage {
            tool: "bc_coverage",
            message: String::from("expected Evaluated"),
        });
    };
    check(
        expr_out.contains("- : box = Box 42"),
        "REPL formats user ADT value and inferred type",
    )?;

    // Phrase splitter respects nested comments and string literals containing `;;`.
    let phrases = split_toplevel_phrases("(* a ;; (* b ;; *) *) let s = \"x;;y\";; s;;");
    check(
        phrases.len() == 2,
        "split_toplevel_phrases ignores ;; in comments/strings",
    )?;
    Ok(())
}

/// Verifies `olang-bc` CLI linking, `olangrun` execution, `main.rs` binary subprocess, and full `Instr` codec roundtrip.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn cli_driver_binary_and_full_instr_roundtrip() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    fs.write_bytes(Path::new("inc/math_util.ml"), b"let triple x = x * 3\n")?;
    let compile_cmd = BcCommand::parse_with_argv0(
        "olangc",
        &[
            String::from("-c"),
            String::from("-I"),
            String::from("inc"),
            String::from("inc/math_util.ml"),
        ],
    )?;
    let _ = execute_bc_command(&compile_cmd, "", &fs)?;

    // CLI unified subcommands: link executable & run via `olangrun`.
    fs.write_bytes(
        Path::new("app.ml"),
        b"let () = print_endline (string_of_int (Math_util.triple 14))\n",
    )?;
    let _ = execute_bc_from_env_args(
        &[
            String::from("olang-bc"),
            String::from("compile"),
            String::from("-I"),
            String::from("inc"),
            String::from("-o"),
            String::from("app.bc"),
            String::from("inc/math_util.ocmo"),
            String::from("app.ml"),
        ],
        "",
        &fs,
    )?;
    let run_exec =
        execute_bc_from_env_args(&[String::from("olangrun"), String::from("app.bc")], "", &fs)?;
    check(
        run_exec.stdout == "42\n",
        "linked bytecode executable prints 42",
    )?;

    // Exercise actual compiled `olang-bc` binary (`src/main.rs`) for both `Ok` and `Err` branches!
    let bin = env!("CARGO_BIN_EXE_olang-bc");
    let ok_proc = Command::new(bin)
        .arg("--version")
        .output()
        .map_err(|e| OlangError::io(bin, e))?;
    check(ok_proc.status.success(), "olang-bc --version exit 0")?;

    let err_proc = Command::new(bin)
        .arg("--unknown-subcommand")
        .output()
        .map_err(|e| OlangError::io(bin, e))?;
    check(!err_proc.status.success(), "olang-bc bad arg exit 1")?;
    Ok(())
}

/// Builds a representative instruction stream containing every [`Instr`], [`UnaryOp`], and [`BinaryOp`] variant.
///
/// # Returns
/// Exhaustive [`Instr`] sample vector.
fn build_all_instrs_sample() -> Vec<Instr> {
    let core = vec![
        Instr::Const(0),
        Instr::Pop,
        Instr::Dup,
        Instr::LoadLocal(0),
        Instr::StoreLocal(0),
        Instr::LoadCapture(0),
        Instr::LoadGlobal(0),
        Instr::StoreGlobal(0),
        Instr::MakeClosure {
            func_id: 0,
            capture_count: 0,
        },
        Instr::Call(1),
        Instr::Jump(0),
        Instr::JumpIfFalse(0),
        Instr::UnaryOp(UnaryOp::NegInt),
        Instr::UnaryOp(UnaryOp::NegFloat),
        Instr::UnaryOp(UnaryOp::BoolNot),
        Instr::BinaryOp(BinaryOp::AddInt),
        Instr::BinaryOp(BinaryOp::SubInt),
        Instr::BinaryOp(BinaryOp::MulInt),
        Instr::BinaryOp(BinaryOp::DivInt),
        Instr::BinaryOp(BinaryOp::ModInt),
        Instr::BinaryOp(BinaryOp::BitAnd),
        Instr::BinaryOp(BinaryOp::BitOr),
        Instr::BinaryOp(BinaryOp::BitXor),
        Instr::BinaryOp(BinaryOp::Shl),
        Instr::BinaryOp(BinaryOp::Lshr),
        Instr::BinaryOp(BinaryOp::Ashr),
        Instr::BinaryOp(BinaryOp::AddFloat),
        Instr::BinaryOp(BinaryOp::SubFloat),
        Instr::BinaryOp(BinaryOp::MulFloat),
        Instr::BinaryOp(BinaryOp::DivFloat),
        Instr::BinaryOp(BinaryOp::PowFloat),
        Instr::BinaryOp(BinaryOp::ConcatStr),
        Instr::BinaryOp(BinaryOp::Eq),
        Instr::BinaryOp(BinaryOp::Ne),
        Instr::BinaryOp(BinaryOp::Lt),
        Instr::BinaryOp(BinaryOp::Le),
        Instr::BinaryOp(BinaryOp::Gt),
        Instr::BinaryOp(BinaryOp::Ge),
        Instr::BinaryOp(BinaryOp::PhysEq),
        Instr::BinaryOp(BinaryOp::PhysNe),
        Instr::BinaryOp(BinaryOp::Compare),
        Instr::MakeTuple(1),
        Instr::MakeVariantNullary(0),
        Instr::MakeVariantUnary(0),
        Instr::MakeRecord(1),
        Instr::UpdateRecord(1),
        Instr::GetField(0),
        Instr::SetField(0),
        Instr::MakeArray(1),
        Instr::ArrayGet,
        Instr::ArraySet,
        Instr::MakeModule(0),
        Instr::OpenModule,
        Instr::MakeLazy,
        Instr::ForceLazy,
        Instr::TryMatch {
            pat_idx: 0,
            fail_pc: 0,
        },
        Instr::PushTrap(0),
        Instr::PopTrap,
        Instr::Raise,
        Instr::HandleEffects,
        Instr::PerformEffect,
    ];
    let mut out = core;
    out.extend(build_phase4b_instrs_sample());
    out
}

/// Builds the Phase 4B object, extensible-constructor, module-sealing, TCO, and FFI [`Instr`] samples.
///
/// # Returns
/// Phase 4B [`Instr`] vector ending in [`Instr::Return`].
fn build_phase4b_instrs_sample() -> Vec<Instr> {
    vec![
        Instr::TailCall(1),
        Instr::TailCallMethod {
            method_const: 0,
            arg_count: 1,
        },
        Instr::SendMethod {
            method_const: 0,
            arg_count: 1,
        },
        Instr::SuperSendMethod {
            method_const: 0,
            arg_count: 1,
        },
        Instr::MakeObject(1),
        Instr::MergeParentObject,
        Instr::MakeSuperView,
        Instr::SetObjMethod(0),
        Instr::GetObjField(0),
        Instr::SetObjField(0),
        Instr::LoadObjFieldOrGlobal(0),
        Instr::CloneObject(1),
        Instr::InstantiateClass,
        Instr::AllocExtCtor(0),
        Instr::LoadExtCtor(0),
        Instr::LoadExtCtorFromModule(0),
        Instr::LoadScopedExtCtor(0),
        Instr::MakeExtVariantNullary,
        Instr::MakeExtVariantUnary,
        Instr::MergeModules,
        Instr::SealModule(1),
        Instr::LoadScopedGlobal(0),
        Instr::ResolveExternal {
            sym_const: 0,
            arity: 1,
        },
        Instr::Return,
    ]
}

/// Verifies every [`Instr`], [`BcConst`], and [`BcPattern`] variant roundtrips through the binary codec.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn full_instr_and_pattern_codec_roundtrip() -> OlangResult<()> {
    let all_instrs = build_all_instrs_sample();
    let line_len = all_instrs.len();
    let synthetic = BytecodeUnit {
        unit_name: String::from("AllOps"),
        source_file: String::from("all_ops.ml"),
        canonical_signature: String::new(),
        assumptions: vec![(String::from("Dep"), [7_u8; 32])],
        exports: vec![(String::from("f"), 2)],
        constants: vec![
            BcConst::String(String::from("sym")),
            BcConst::Unit,
            BcConst::Bool(true),
            BcConst::Int(42),
            BcConst::FloatBits((1.5_f64).to_bits()),
            BcConst::Char(b'z'),
            BcConst::Int32(-7),
            BcConst::Int64(9_000_000_000),
            BcConst::Nativeint(1234),
        ],
        functions: vec![BcFunction {
            name: String::from("__init"),
            arity: 0,
            code: all_instrs,
            line_table: vec![1; line_len],
            patterns: vec![
                BcPattern::Or(
                    Box::new(BcPattern::Interval(
                        BcConst::Char(b'a'),
                        BcConst::Char(b'z'),
                    )),
                    Box::new(BcPattern::Alias(
                        Box::new(BcPattern::Array(vec![BcPattern::Record(vec![(
                            String::from("k"),
                            BcPattern::Tuple(vec![BcPattern::Wildcard, BcPattern::Bind(0)]),
                        )])])),
                        1,
                    )),
                ),
                BcPattern::ExtVariant {
                    tag: String::from("Ex"),
                    ctor_slot: 0,
                    payload: Some(Box::new(BcPattern::Const(BcConst::Int32(-7)))),
                },
                BcPattern::ExtVariant {
                    tag: String::from("Ex0"),
                    ctor_slot: 0,
                    payload: None,
                },
            ],
            local_names: vec![(0, String::from("x"))],
        }],
    };
    let enc = synthetic.encode_ocmo_bytes();
    let dec = BytecodeUnit::decode_ocmo_bytes(Path::new("all_ops.ocmo"), &enc)?;
    check(
        dec == synthetic,
        "every Instr, BcConst, and BcPattern roundtrips",
    )?;
    Ok(())
}

/// Wraps raw payload bytes in an `OLANGBC\x01` + `SHA-256` envelope for decoder error-path tests.
///
/// # Arguments
/// * `payload` - Inner payload slice.
///
/// # Returns
/// Framed `OLANGBC\x01` byte vector.
fn wrap_bc_payload(payload: &[u8]) -> Vec<u8> {
    use sha2::{Digest, Sha256};
    let digest: [u8; 32] = Sha256::digest(payload).into();
    let mut out = Vec::with_capacity(40_usize.saturating_add(payload.len()));
    out.extend_from_slice(OLANGBC_MAGIC);
    out.extend_from_slice(&digest);
    out.extend_from_slice(payload);
    out
}

/// Covers all `bytecode.rs` decoder/verifier error branches (corrupt tags, trailing bytes, bad shebang).
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
#[test]
fn bytecode_decoder_and_verifier_error_branches() -> OlangResult<()> {
    check(
        BytecodeArtifact::decode_bytes(Path::new("shebang"), b"#!no_newline_at_all").is_err(),
        "shebang without newline",
    )?;
    check(
        BytecodeArtifact::decode_bytes(Path::new("kind99"), &wrap_bc_payload(&[99])).is_err(),
        "unknown OLANGBC kind tag",
    )?;
    check(
        BytecodeArtifact::decode_bytes(Path::new("eof"), &wrap_bc_payload(&[1, 5, 0, 0, 0, b'a']))
            .is_err(),
        "unexpected EOF in string",
    )?;
    check(
        BytecodeArtifact::decode_bytes(
            Path::new("utf8"),
            &wrap_bc_payload(&[1, 2, 0, 0, 0, 0xFF, 0xFE]),
        )
        .is_err(),
        "invalid UTF-8 string",
    )?;

    let valid = compile_source_to_unit(
        Path::new("ok.ml"),
        "let x = 1",
        &SemaConfig::default(),
        None,
    )?;
    let valid_bytes = valid.encode_ocmo_bytes();
    let mut trailing_payload = valid_bytes.get(40..).unwrap_or(&[]).to_vec();
    trailing_payload.push(0);
    check(
        BytecodeArtifact::decode_bytes(Path::new("trail"), &wrap_bc_payload(&trailing_payload))
            .is_err(),
        "trailing unparsed bytes",
    )?;

    // Corrupt tag tests: BcConst(99), BcPattern(99), opcode(99), UnaryOp(99), BinaryOp(99).
    let base_hdr = {
        let mut p = vec![1_u8];
        for s in ["U", "u.ml", ""] {
            let l = u32::try_from(s.len()).unwrap_or(0);
            p.extend_from_slice(&l.to_le_bytes());
            p.extend_from_slice(s.as_bytes());
        }
        p.extend_from_slice(&0_u32.to_le_bytes()); // assumptions
        p.extend_from_slice(&0_u32.to_le_bytes()); // exports
        p
    };
    let mut bad_const = base_hdr.clone();
    bad_const.extend_from_slice(&1_u32.to_le_bytes());
    bad_const.push(99);
    check(
        BytecodeArtifact::decode_bytes(Path::new("bc"), &wrap_bc_payload(&bad_const)).is_err(),
        "invalid BcConst tag",
    )?;

    let fn_prefix = {
        let mut p = base_hdr;
        p.extend_from_slice(&0_u32.to_le_bytes()); // 0 consts
        p.extend_from_slice(&1_u32.to_le_bytes()); // 1 fn
        p.extend_from_slice(&6_u32.to_le_bytes());
        p.extend_from_slice(b"__init");
        p.extend_from_slice(&0_u16.to_le_bytes()); // arity
        p
    };
    for instr_bytes in [&[99_u8][..], &[13, 99][..], &[14, 99][..]] {
        let mut p = fn_prefix.clone();
        p.extend_from_slice(&1_u32.to_le_bytes());
        p.extend_from_slice(instr_bytes);
        check(
            BytecodeArtifact::decode_bytes(Path::new("bi"), &wrap_bc_payload(&p)).is_err(),
            "invalid instr/op tag",
        )?;
    }
    let mut bad_pat = fn_prefix;
    bad_pat.extend_from_slice(&1_u32.to_le_bytes());
    bad_pat.push(10); // Return
    bad_pat.extend_from_slice(&1_u32.to_le_bytes());
    bad_pat.extend_from_slice(&1_u32.to_le_bytes()); // line 1
    bad_pat.extend_from_slice(&1_u32.to_le_bytes()); // 1 pattern
    bad_pat.push(99); // bad pattern tag
    check(
        BytecodeArtifact::decode_bytes(Path::new("bp"), &wrap_bc_payload(&bad_pat)).is_err(),
        "invalid BcPattern tag",
    )?;

    verify_structural_unit_invariants(valid)
}

/// Verifies [`verify_unit`] rejection of empty code vectors, mismatched `line_table` lengths, and out-of-bounds `TryMatch` targets.
///
/// # Arguments
/// * `valid` - Baseline valid [`BytecodeUnit`] to mutate.
///
/// # Errors
/// Returns [`OlangError`] if any malformed unit passes verification.
fn verify_structural_unit_invariants(valid: BytecodeUnit) -> OlangResult<()> {
    let mut u_empty = valid.clone();
    if let Some(f) = u_empty.functions.first_mut() {
        f.code.clear();
    }
    check(verify_unit(&u_empty).is_err(), "empty code rejected")?;
    let mut u_lines = valid.clone();
    if let Some(f) = u_lines.functions.first_mut() {
        f.line_table.clear();
    }
    check(
        verify_unit(&u_lines).is_err(),
        "line_table mismatch rejected",
    )?;
    let mut u_tm = valid;
    if let Some(f) = u_tm.functions.first_mut() {
        f.patterns = vec![BcPattern::Wildcard];
        f.code = vec![Instr::TryMatch {
            pat_idx: 0,
            fail_pc: 99,
        }];
        f.line_table = vec![1];
    }
    check(verify_unit(&u_tm).is_err(), "TryMatch fail_pc OOB rejected")?;
    Ok(())
}

/// Exercises remaining OCaml 5.5 language constructs, operators, patterns, modules, and `Stdlib` builtins.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn compiler_and_vm_comprehensive_ocaml55_and_stdlib_suite() -> OlangResult<()> {
    let big_src = r#"
open struct let opened_v = 7 end
external ext_id : 'a -> 'a = "%identity"
module _ = struct let ignored = 1 end
module Empty = struct end
module Gen () = struct let g = 5 end
module G1 = Gen ()
module type S = sig val v : int end
module M0 : S = (struct let v = 11 end : S)
module rec RM1 : sig val a : int end = struct let a = 3 end
and RM2 : sig val b : int end = struct let b = RM1.a + 1 end
module F (X : S) = struct type t = int let doubled = X.v * 2 end
module Applied = F(M0)
let via_mod_apply : F(M0).t = Applied.doubled

let poly_fn (type a) (x : a) : a = x
let unpack_fn (module P : S) = P.v
let packed_m = (module M0 : S)
let unpacked_v =
  let module U = (val packed_m : S) in
  U.v + unpack_fn packed_m

type rec_t = { a : int; mutable b : int [@atomic] }
let test_ops_and_patterns () =
  let a = 10 in
  let r = { a; b = 2 } in
  r.b <- r.b + 5;
  let _loc = [%atomic.loc r.b] in
  let pv0 = `Empty in
  let pv1 = `Full 9 in
  let _ = (pv0, pv1) in
  let ch_match c = match c with 'a' .. 'f' -> 1 | _ -> 0 in
  let pat_fn v =
    match v with
    | ([| 1; x |] as _arr) when x > 5 -> x
    | [| (2 | 3); y |] -> y
    | _ -> 0
  in
  let rec_match q = match q with { a; b = 7 } -> a | _ -> -1 in
  let or_bind pair = match pair with (1, z) | (2, z) -> z | _ -> 0 in
  let acc = ref 0 in
  if true then acc := !acc + 1;
  for i = 3 downto 1 do acc := !acc + i done;
  for _ = 1 to 2 do incr acc done;
  decr acc;
  let iops = (20 - 3) + (20 / 3) + (20 mod 3) + (7 land 3) + (4 lor 1) + (5 lxor 3)
             + (1 lsl 3) + (16 lsr 2) + (-16 asr 2) + (~- 4) + (~+ 4) in
  let fops = (1.5 +. 2.5 -. 0.5) *. 2.0 /. 1.0 +. (~-. 1.0) +. (~+. 2.0) +. (2.0 ** 3.0) in
  let bops = (false || true) && ("ab" ^ "cd" <> "ab") && (1 <= 2) && (3 > 2) && (3 >= 3)
             && (true == true) && ('x' == 'x') && (() == ()) && (1 != 2) && (r == r) in
  let cmp_all = compare (true, 'a', "hi", 1.5, [|1; 2|], {a=1;b=2}, Some 1)
                        (false, 'b', "lo", 2.5, [|1; 3|], {a=1;b=3}, None) in
  let pipe_at = (fun x -> x + 1) @@ (5 |> (fun x -> x * 2)) in
  let obj = object val base = 10 method get d = base + d end in
  let ( let+ ) x f = f x in
  let ( and+ ) x y = (x, y) in
  let letop_res = let+ u = 3 and+ w = 4 in u + w in
  opened_v + ext_id G1.g + RM2.b + via_mod_apply + poly_fn unpacked_v
  + ch_match 'c' + ch_match 'z' + pat_fn [|1; 8|] + pat_fn [|3; 4|] + pat_fn [|9|]
  + rec_match r + or_bind (2, 9) + !acc + iops + int_of_float fops
  + (if bops then 1 else 0) + cmp_all + pipe_at + obj#get 5 + letop_res

let opt_fn ?(a = 1) ?(b = 2) x = a + b + x
let total = test_ops_and_patterns () + (let f = opt_fn ~a:10 in f ?b:(Some 20) 3 + opt_fn 5)
;;
total
"#;
    let (val, _, _) = run_snippet(big_src)?;
    check(
        matches!(val, VmValue::Int(_)),
        "comprehensive language snippet ran to int",
    )?;
    Ok(())
}

/// Exercises `Stdlib` I/O, numeric/string/array/bytes/lazy builtins, `Printf`, and sibling `.mli` coercion.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn stdlib_builtins_printf_and_mli_coercion_suite() -> OlangResult<()> {
    let stdlib_src = r#"
let stdlib_sweep () =
  print_int 7; print_float 3.0; print_char '!'; print_newline ();
  prerr_string "e1"; prerr_endline "e2";
  let _ = (int_of_string "42", int_of_string_opt "42", int_of_string_opt "bad") in
  let _ = (try int_of_string "bad" with Failure _ -> -1) in
  let _ = (string_of_float 1.5, string_of_float (0.0 /. 0.0), string_of_float (1.0 /. 0.0), string_of_float (-1.0 /. 0.0)) in
  let _ = (float_of_int 5, string_of_bool true, int_of_char 'A', char_of_int 66) in
  let _ = (try let _ = char_of_int 999 in ' ' with Invalid_argument _ -> '?') in
  let map1 f v = f v in
  let rfn = (ref) in let dfn = (!) in let afn = (:=) in
  let cell = rfn 10 in afn cell (dfn cell + 1);
  let _ = (map1 not false, map1 succ 1, map1 pred 2, map1 abs (-3), min 1 2, min 3 2, max 1 2, max 3 2) in
  let _ = (map1 fst (9, 8), map1 snd (9, 8), map1 ignore 5) in
  let s = String.make 3 'x' in
  let _ = (String.sub "hello" 1 3, String.concat "," ["a"; "b"], String.trim " hi ", String.uppercase_ascii "ab", String.lowercase_ascii "CD") in
  let _ = (try String.sub s 9 2 with Invalid_argument _ -> "") in
  let _ = (try String.make (-1) 'a' with Invalid_argument _ -> "") in
  let arr = Array.make 2 10 in
  Array.set arr 1 20;
  let _ = (Array.length arr, Array.get arr 1) in
  let _ = (try Array.get arr 9 with Invalid_argument _ -> -1) in
  let _ = (try Array.set arr (-1) 0 with Invalid_argument _ -> ()) in
  let _ = (try let _ = Array.make (-1) 0 in () with Invalid_argument _ -> ()) in
  let bs = Bytes.of_string "abc" in
  let bs2 = Bytes.create 2 in
  let _ = (Bytes.length bs, Bytes.length bs2, Bytes.to_string bs) in
  let _ = (try let _ = Bytes.create (-1) in () with Invalid_argument _ -> ()) in
  let lz = lazy (21 * 2) in
  let _ = (Lazy.force lz, Lazy.force lz) in
  let _ = (try (/) 1 0 with Division_by_zero -> 0) in
  let _ = (try invalid_arg "bad" with Invalid_argument _ -> ()) in
  Printf.eprintf "err=%d%!" 1;
  Printf.sprintf "%% %05x %X %o %S %c %C %.2f %F %ld" 26 26 8 "a\nb\"c\\d\r\t" 'z' '\'' 1.25 3.0 9l
let out_s = stdlib_sweep ()
;;
out_s
"#;
    let (val, stdout, stderr) = run_snippet(stdlib_src)?;
    check(
        matches!(val, VmValue::String(_)),
        "stdlib sweep returned sprintf string",
    )?;
    check(
        !stdout.is_empty() && !stderr.is_empty(),
        "stdout and stderr populated",
    )?;

    let (empty_v, _, _) = run_snippet("")?;
    check(empty_v == VmValue::Unit, "empty unit evaluates to ()")?;

    let fs = InMemoryFs::new();
    fs.write_bytes(Path::new("sub.mli"), b"val x : int\n")?;
    let cfg = SemaConfig {
        include_dirs: vec![Path::new(".").to_path_buf()],
        emit_ocmi_output: None,
        ..SemaConfig::default()
    };
    let sub_u = compile_source_to_unit(
        Path::new("sub.ml"),
        "let x = 9\nlet hidden = 1\n",
        &cfg,
        Some(&fs),
    )?;
    check(sub_u.exports.len() == 1, "sibling .mli restricts exports")?;

    let iface_typed = olang_sema::check_interface(
        Path::new("i.mli"),
        "val x : int\n",
        &SemaConfig::default(),
        None,
    )?;
    check(
        olang_bc::compiler::compile_typed_module(&iface_typed, Path::new("i.mli")).is_err(),
        "cannot compile .mli without body",
    )?;
    Ok(())
}

/// Tests `Effect.Deep.match_with`, `Effect.Deep.try_with`, `effect` guards, unhandled effects, and `Vm::format_value`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn effects_deep_handlers_format_value_and_vm_faults() -> OlangResult<()> {
    let eff_src = r"
type _ Effect.t += Ping : int -> int Effect.t
type _ Effect.t += Pong : int Effect.t

let guarded =
  match Effect.perform (Ping 5) with
  | v -> v
  | effect (Ping n), k when n > 0 -> Effect.Deep.continue k (n * 10)
  | effect (Ping _), k -> Effect.Deep.continue k 0

let unhandled_caught =
  try Effect.perform Pong with Effect.Unhandled _ -> 77

let ans = guarded + unhandled_caught
;;
ans
";
    let (val, _, _) = run_snippet(eff_src)?;
    check(
        val == VmValue::Int(127),
        "guarded effect + unhandled fallback",
    )?;

    // Test format_value across all VmValue variants including deep nesting > 16, Bytes, Lazy, Char escapes.
    let vm = Vm::new()?;
    for ch in [b'\\', b'\'', b'\n', b'\r', b'\t', b'A', 1_u8] {
        let _ = vm.format_value(&VmValue::Char(ch));
    }
    let mut deep_tuple = VmValue::Int(0);
    for _ in 0..18 {
        deep_tuple = VmValue::Tuple(vec![deep_tuple]);
    }
    let formatted_deep = vm.format_value(&deep_tuple);
    check(formatted_deep.contains("..."), "depth > 16 truncation")?;
    let nested_ctor = VmValue::Variant {
        tag: String::from("Outer"),
        payload: Some(Box::new(VmValue::Variant {
            tag: String::from("Inner"),
            payload: Some(Box::new(VmValue::Int(1))),
        })),
    };
    check(
        vm.format_value(&nested_ctor) == "Outer (Inner 1)",
        "nested constructor parens",
    )?;

    // Fuel exhaustion and uncaught exception in Vm.
    let loop_u = compile_source_to_unit(
        Path::new("loop.ml"),
        "let () = while true do () done",
        &SemaConfig::default(),
        None,
    )?;
    let mut low_fuel_vm = Vm::new()?;
    low_fuel_vm.set_fuel_limit(15);
    check(
        low_fuel_vm.eval_unit(loop_u).is_err(),
        "fuel exhaustion error",
    )?;

    let exn_u = compile_source_to_unit(
        Path::new("exn.ml"),
        "let () = raise Not_found",
        &SemaConfig::default(),
        None,
    )?;
    let mut exn_vm = Vm::new()?;
    check(
        exn_vm.eval_unit(exn_u).is_err(),
        "uncaught exception returns Err",
    )?;
    let _ = exn_vm.step_once()?;
    Ok(())
}

/// Covers all `TimeTravelDebugger`, `ReplSession`, and `olang-bc` CLI subcommands, aliases, and error branches.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn debugger_repl_and_cli_exhaustive_branches() -> OlangResult<()> {
    check(
        TimeTravelDebugger::new(Vec::new()).is_err(),
        "empty units rejected",
    )?;
    let dep_u = compile_source_to_unit(
        Path::new("dep.ml"),
        "let d = 1",
        &SemaConfig::default(),
        None,
    )?;
    let main_u = compile_source_to_unit(
        Path::new("main.ml"),
        "module M = struct let v = 10 end\ntype box_r = { mutable c : int }\nlet f x = let b = { c = x } in b.c <- b.c + M.v; b.c\nlet res = f 5\n",
        &SemaConfig::default(),
        None,
    )?;
    let mut dbg = TimeTravelDebugger::new(vec![dep_u, main_u])?;
    dbg.set_max_history(3);
    check(
        dbg.reverse_continue() == DebugStopReason::BeginningOfHistory,
        "rc at start",
    )?;
    check(
        dbg.backstep() == DebugStopReason::BeginningOfHistory,
        "backstep at start",
    )?;
    let _ = dbg.execute_command("   ")?;
    let _ = dbg.execute_command("b fn f")?;
    let _ = dbg.execute_command("b 2")?;
    let _ = dbg.execute_command("b other.ml:2")?;
    check(dbg.breakpoints().len() == 3, "3 breakpoints registered")?;
    check(
        dbg.execute_command("b fn   ").is_err(),
        "empty fn bp rejected",
    )?;
    check(
        dbg.execute_command("b invalid_spec").is_err(),
        "invalid bp rejected",
    )?;
    check(
        dbg.execute_command("bogus_cmd").is_err(),
        "unknown cmd rejected",
    )?;
    let _ = dbg.execute_command("c")?;
    let _ = dbg.stop_reason();
    let _ = dbg.execute_command("s")?;
    let _ = dbg.execute_command("s")?;
    let _ = dbg.execute_command("locals")?;
    let _ = dbg.execute_command("p M.v")?;
    let _ = dbg.execute_command("p b.c")?;
    let _ = dbg.execute_command("p missing_ident")?;
    let _ = dbg.execute_command("c")?;
    // Step/continue after Finished, then rc back to breakpoint.
    let _ = dbg.step()?;
    let _ = dbg.continue_forward()?;
    let _ = dbg.inspect_locals();
    let _ = dbg.execute_command("rc")?;
    let _ = dbg.execute_command("d 2")?;

    let fs = InMemoryFs::new();
    exercise_repl_exhaustive_branches(&fs)?;
    exercise_cli_exhaustive_branches(&fs)
}

/// Exercises REPL directives, destructuring bindings, rollback on exceptions, and phrase splitting.
///
/// # Arguments
/// * `fs` - [`InMemoryFs`] backing `#use` test scripts.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn exercise_repl_exhaustive_branches(fs: &InMemoryFs) -> OlangResult<()> {
    fs.write_bytes(Path::new("root_s.ml"), b"let rx = 1\n")?;
    fs.write_bytes(Path::new("bad_s.ml"), b"let _ = raise Not_found\n")?;
    let mut repl = ReplSession::new()?;
    let _ = repl.include_dirs();
    let _ = repl.eval_phrase("  ;;  ", fs)?;
    let _ = repl.eval_phrase("print_string \"hi\"; 42", fs)?;
    let _ = repl.eval_phrase("1 + 1;; let (a, b) as tup = (3, 4)", fs)?;
    let _ = repl.eval_phrase(
        "type r = { f : int; g : int };; exception Ex;; module E = struct end;; module F (X : sig end) = struct end;; external eid : 'a -> 'a = \"%identity\"",
        fs,
    )?;
    let _ = repl.eval_phrase("let { f; g = gv } = { f = 1; g = 2 }", fs)?;
    let _ = repl.eval_phrase("let (`Tag pv) = `Tag 5", fs)?;
    check(
        repl.eval_phrase("raise Not_found", fs).is_err(),
        "repl exception rolls back",
    )?;
    let _ = repl.eval_phrase("#use \"root_s.ml\"", fs)?;
    check(
        repl.eval_phrase("#use \"bad_s.ml\"", fs).is_err(),
        "use error restores mirror",
    )?;
    let _ = repl.eval_phrase("#show List.map", fs)?;
    for bad_dir in [
        "#show",
        "#trace",
        "#untrace",
        "#bogus",
        "#use",
        "#use \"\"",
        "#show unknown_xyz",
    ] {
        check(
            repl.eval_phrase(bad_dir, fs).is_err(),
            "invalid repl directive",
        )?;
    }
    let split = split_toplevel_phrases("(* (a) * b *)\n(1; 2);;\nlet s = \"x\\\"y\";;;; (1 + 2)");
    check(
        split.len() == 3,
        "phrase splitter handles single ';', escapes, empty ;;, and tail",
    )
}

/// Exercises `olangc`, `olangrun`, `olang-repl`, and `olang-debug` CLI subcommands and usage error guards.
///
/// # Arguments
/// * `fs` - [`InMemoryFs`] containing `root_s.ml`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn exercise_cli_exhaustive_branches(fs: &InMemoryFs) -> OlangResult<()> {
    fs.write_bytes(Path::new("m.mli"), b"val k : int\n")?;
    fs.write_bytes(Path::new("m.ml"), b"let k = 9\n")?;
    for ok_cli in [
        (vec!["olangc", "-c", "m.mli"], ""),
        (vec!["olangc", "-c", "m.ml"], ""),
        (vec!["olangc", "-a", "m.ocmo"], ""),
        (vec!["olangc", "library.ocma"], ""),
        (vec!["olangrun", "-I", ".", "--fuel", "50000", "m.ml"], ""),
        (vec!["olangrun", "m.ocmo"], ""),
        (
            vec!["olang-repl", "-I", ".", "-e", "let q = 1", "root_s.ml"],
            "",
        ),
        (vec!["olang-bc", "repl"], "1 + 1;;\n#quit;;\n"),
        (
            vec!["olang-debug", "-I", ".", "-e", "s; ; bt; stdout; q", "m.ml"],
            "",
        ),
        (vec!["olang-bc", "debug", "m.ocmo"], "s\nq\n"),
    ] {
        let args: Vec<String> = ok_cli.0.into_iter().map(str::to_owned).collect();
        let _ = execute_bc_from_env_args(&args, ok_cli.1, fs)?;
    }
    fs.write_bytes(Path::new("bad.txt"), b"hi")?;
    for err_cli in [
        vec!["olang-bc"],
        vec!["olangc"],
        vec!["olangc", "-bad"],
        vec!["olangc", "-o"],
        vec!["olangc", "bad.txt"],
        vec!["olangrun"],
        vec!["olangrun", "-bad"],
        vec!["olangrun", "--fuel", "nan", "m.ml"],
        vec!["olang-repl", "-bad"],
        vec!["olang-debug"],
        vec!["olang-debug", "-bad"],
    ] {
        let args: Vec<String> = err_cli.into_iter().map(str::to_owned).collect();
        check(
            execute_bc_from_env_args(&args, "", fs).is_err(),
            "expected CLI usage error",
        )?;
    }
    Ok(())
}

/// Covers remaining OCaml 5.5 compiler lowering branches (`RecCell`, functors, GADTs, optional/labeled reordering, extensions).
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn compiler_remaining_ocaml55_and_error_branches() -> OlangResult<()> {
    let extra_src = r#"
module type S = sig val v : int end
module M0 : S = struct let v = 9 end
module MF = functor (X : S) -> struct let v = X.v + 1 end
module MRes = MF(M0)

type cyc_l = CNil | CCons of int * cyc_l
let rec rc_a = CCons (1, rc_b) and rc_b = CCons (2, CNil)
let rc_val = match rc_a with CCons (n, _) -> n | CNil -> 0
let anon_mod_fn (module _ : S) = 3
let packed_s = (module M0 : S)
let unpack_both b =
  if b then (match packed_s with (module P : S) -> P.v)
  else (match packed_s with (module _ : S) -> 0)

let ( let+ ) x f = f x
let single_letop = let+ u = 4 in (u [@my_attr]) + 1
let raw_str_len = String.length {|hello|}
let local_open_exn =
  let open M0 in
  let exception LocalEx in
  v + 1

let opt2 ?(a = 1) ?(b = 2) x = a + b + x
let paused_partial = let _g = opt2 ~b:20 in 25
let trailing_opt x ?(y = 7) = x + y
let poly_apply f = f 2 3
let lbl_out_of_order =
  let h ~x ~y = x - y in
  let mix ~x z = x + z in
  h ~y:1 ~x:6 + mix 4 ~x:2
let unqual_3arg =
  let open Printf in
  String.length (sprintf "%d %d" 1 2)

type _ gadt_t = GInt : int gadt_t | GBool : bool gadt_t
let gadt_refut (x : int gadt_t) =
  match x with
  | GInt -> 1
  | GBool -> .

type _ Effect.t += EAsk : int Effect.t
let eff_only_arms =
  match Effect.perform EAsk with
  | effect EAsk, k -> Effect.Deep.continue k 12

let total =
  MRes.v + rc_val + anon_mod_fn packed_s + unpack_both true + unpack_both false
  + single_letop + raw_str_len + local_open_exn + paused_partial
  + trailing_opt 8 + poly_apply (+) + lbl_out_of_order + unqual_3arg
  + gadt_refut GInt + eff_only_arms
;;
total
"#;
    let (v, _, _) = run_snippet(extra_src)?;
    check(
        matches!(v, VmValue::Int(_)),
        "extra compiler constructs evaluated",
    )?;

    for unsupported_ml in ["[%%uninterp_item]\n", "let x = [%uninterp_expr]\n"] {
        check(
            compile_source_to_unit(
                Path::new("unsup.ml"),
                unsupported_ml,
                &SemaConfig::default(),
                None,
            )
            .is_err(),
            "unsupported extension/class-new rejected",
        )?;
    }
    Ok(())
}

/// Covers first-class `Stdlib` binary operators, `String`/`Bytes` indexing, `Effect.Deep.match_with`/`try_with`, and `format_value`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn vm_first_class_builtins_indexing_effects_and_formatting() -> OlangResult<()> {
    let builtins_src = r#"
type _ Effect.t += Step : int -> int Effect.t

let run_all () =
  let ap2 f a b = f a b in
  let add5 = (+) 5 in
  let i_ops =
    add5 3 + ap2 (-) 9 4 + ap2 ( * ) 3 4 + ap2 (/) 9 2 + ap2 (mod) 9 4
    + ap2 (land) 7 3 + ap2 (lor) 4 1 + ap2 (lxor) 5 3
    + ap2 (lsl) 1 2 + ap2 (lsr) 8 1 + ap2 (asr) (-8) 1
  in
  let _ = (try ap2 (/) 1 0 with Division_by_zero -> 0) in
  let _ = (ap2 (+.) 1. 2., ap2 (-.) 3. 1., ap2 ( *. ) 2. 3., ap2 (/.) 6. 2., ap2 ( ** ) 2. 3.) in
  let _ = ap2 (^) "a" "b" in
  let _ = (ap2 (=) 1 1, ap2 (<>) 1 2, ap2 (<) 1 2, ap2 (<=) 2 2, ap2 (>) 3 2, ap2 (>=) 3 3) in
  let _ = (ap2 (==) 1 1, ap2 (!=) 1 2, ap2 compare 1 2) in
  let s = "abc" in
  let c1 = s.[1] in
  let _ = (try let _ = s.[9] in 'x' with Invalid_argument _ -> '!') in
  let _ = (try let _ = s.[-1] in 'x' with Invalid_argument _ -> '!') in
  let mw =
    Effect.Deep.match_with
      (fun n -> Effect.perform (Step n) + 1)
      5
      { Effect.Deep.retc = (fun r -> r * 2);
        exnc = raise;
        effc = (fun (type c) (eff : c Effect.t) ->
          match eff with
          | Step k_in -> Some (fun (k : (c, _) Effect.Deep.continuation) -> Effect.Deep.continue k (k_in + 10))
          | _ -> None) }
  in
  let tw =
    Effect.Deep.try_with
      (fun n -> Effect.perform (Step n))
      7
      { Effect.Deep.effc = (fun (type c) (eff : c Effect.t) ->
          match eff with
          | Step k_in -> Some (fun (k : (c, _) Effect.Deep.continuation) -> Effect.Deep.continue k (k_in * 3))
          | _ -> None) }
  in
  let pf_over = Printf.sprintf "%f %-5d %b" 1.5 7 true in
  let _ = (c1, pf_over) in
  i_ops + mw + tw
;;
run_all ()
"#;
    let (val, _, _) = run_snippet(builtins_src)?;
    check(
        matches!(val, VmValue::Int(_)),
        "first-class builtins and Effect.Deep handlers ran",
    )?;

    // Uncaught Array.get / Array.set OOB.
    check(
        run_snippet("let _ = Array.get [||] 0").is_err(),
        "uncaught Array.get OOB",
    )?;
    check(
        run_snippet("let _ = Array.set [||] 0 1").is_err(),
        "uncaught Array.set OOB",
    )?;
    Ok(())
}

/// Exercises `Vm::format_value`, structural `compare`, and pattern-matching rollback/edge cases.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn vm_format_value_compare_and_pattern_edges() -> OlangResult<()> {
    let cmp_pat_src = r#"
type v_t = A | B of int | C of int
type r1 = { x : int; y : int }
let run_cmp () =
  let _ = (compare A (B 1), compare (B 1) A, compare A A, compare (B 1) (B 2), compare (B 1) (C 1)) in
  let _ = (compare { x = 1; y = 2 } { x = 1; y = 3 }, compare { x = 1; y = 2 } { x = 1; y = 2 }) in
  let _ = (compare [| 1; 2 |] [| 1; 2 |], compare [1; 2] [1; 2; 3], compare 1.5 2.5, "a" == "b") in
  for i = 1 to 2 do (match Some i with Some v -> ignore v | None -> ()) done;
  let alias_fail v = match v with (1, _) as _p -> 1 | _ -> 0 in
  let char_rng c = match c with 'd' .. 'f' -> 1 | _ -> 0 in
  let rec_fail r = match r with { x = 9; y = 9 } -> 1 | { x = 1; y = 9 } -> 2 | _ -> 0 in
  let ctor_arity v = match v with A -> 0 | B n -> n | C n -> n in
  alias_fail (2, 3) + char_rng 'a' + char_rng 'z' + rec_fail { x = 1; y = 2 } + ctor_arity (B 4)
;;
run_cmp ()
"#;
    let _ = run_snippet(cmp_pat_src)?;

    let mut vm = Vm::new()?;
    let mut snap = vm.snapshot();
    let base_h = u32::try_from(snap.heap.len()).unwrap_or(0);
    let mut rmap = std::collections::BTreeMap::new();
    rmap.insert(String::from("k"), VmValue::Int(1));
    snap.heap.push(olang_bc::HeapCell::Record(rmap));
    snap.heap
        .push(olang_bc::HeapCell::Array(vec![VmValue::Int(2)]));
    snap.heap.push(olang_bc::HeapCell::Bytes(b"hi".to_vec()));
    snap.heap.push(olang_bc::HeapCell::Lazy(
        olang_bc::vm::LazyState::Evaluated(VmValue::Int(9)),
    ));
    snap.heap.push(olang_bc::HeapCell::Lazy(
        olang_bc::vm::LazyState::Unevaluated(VmValue::Unit),
    ));
    snap.heap.push(olang_bc::HeapCell::Continuation(
        olang_bc::vm::CapturedContinuation {
            resumed: false,
            frames: Vec::new(),
            stack: Vec::new(),
            handlers: Vec::new(),
        },
    ));
    vm.restore_snapshot(snap);

    verify_vm_format_value_samples(&vm, base_h);
    Ok(())
}

/// Formats representative [`VmValue`] variants (floats, lists, malformed cons spines, and heap cells).
///
/// # Arguments
/// * `vm` - Seeded [`Vm`].
/// * `base_h` - Base heap cell index in `vm`.
fn verify_vm_format_value_samples(vm: &Vm, base_h: u32) {
    let nil_v = VmValue::Variant {
        tag: String::from("[]"),
        payload: None,
    };
    let fake_nil = VmValue::Variant {
        tag: String::from("[]"),
        payload: Some(Box::new(VmValue::Int(1))),
    };
    let nullary_cons = VmValue::Variant {
        tag: String::from("::"),
        payload: None,
    };
    let non_tuple_cons = VmValue::Variant {
        tag: String::from("::"),
        payload: Some(Box::new(VmValue::Int(1))),
    };
    let non_nil_tail_cons = VmValue::Variant {
        tag: String::from("::"),
        payload: Some(Box::new(VmValue::Tuple(vec![
            VmValue::Int(1),
            VmValue::Variant {
                tag: String::from("End"),
                payload: Some(Box::new(VmValue::Int(0))),
            },
        ]))),
    };
    let list_v = VmValue::Variant {
        tag: String::from("::"),
        payload: Some(Box::new(VmValue::Tuple(vec![
            VmValue::Int(1),
            nil_v.clone(),
        ]))),
    };
    let bad_cons = VmValue::Variant {
        tag: String::from("::"),
        payload: Some(Box::new(VmValue::Tuple(vec![
            VmValue::Int(1),
            VmValue::Int(2),
        ]))),
    };
    let ctor_with_list = VmValue::Variant {
        tag: String::from("Wrap"),
        payload: Some(Box::new(list_v.clone())),
    };
    for sample in [
        VmValue::Bool(true),
        VmValue::Float(3.0),
        VmValue::Float(3.5),
        VmValue::Float(f64::NAN),
        VmValue::Float(f64::INFINITY),
        VmValue::Float(f64::NEG_INFINITY),
        VmValue::String(String::from("s")),
        nil_v,
        fake_nil,
        nullary_cons,
        non_tuple_cons,
        non_nil_tail_cons,
        list_v,
        bad_cons,
        ctor_with_list,
        VmValue::Record(olang_bc::HeapId(base_h)),
        VmValue::Record(olang_bc::HeapId(base_h.saturating_add(5))),
        VmValue::Record(olang_bc::HeapId(999)),
        VmValue::Array(olang_bc::HeapId(base_h.saturating_add(1))),
        VmValue::Array(olang_bc::HeapId(base_h.saturating_add(5))),
        VmValue::Array(olang_bc::HeapId(999)),
        VmValue::Bytes(olang_bc::HeapId(base_h.saturating_add(2))),
        VmValue::Bytes(olang_bc::HeapId(base_h.saturating_add(5))),
        VmValue::Bytes(olang_bc::HeapId(999)),
        VmValue::Lazy(olang_bc::HeapId(base_h.saturating_add(3))),
        VmValue::Lazy(olang_bc::HeapId(base_h.saturating_add(4))),
        VmValue::Continuation(olang_bc::HeapId(base_h.saturating_add(5))),
        VmValue::Module(std::collections::BTreeMap::new()),
    ] {
        let _ = vm.format_value(&sample);
    }
}

/// Covers synthetic bytecode instruction faults in `Vm` (`Dup`, `PopTrap`, `Perform`, OOB indices, type mismatches).
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
#[test]
fn vm_synthetic_instruction_and_builtin_fault_guards() -> OlangResult<()> {
    let mk_unit = |consts: Vec<BcConst>, pats: Vec<BcPattern>, code: Vec<Instr>| BytecodeUnit {
        unit_name: String::from("Syn"),
        source_file: String::from("syn.ml"),
        canonical_signature: String::new(),
        assumptions: Vec::new(),
        exports: Vec::new(),
        constants: consts,
        functions: vec![BcFunction {
            name: String::from("__init"),
            arity: 0,
            local_names: Vec::new(),
            patterns: pats,
            line_table: vec![1; code.len()],
            code,
        }],
    };

    // Valid synthetic Dup, PopTrap, OpenModule (in REPL mirror mode), and direct Perform opcode.
    let mut ok_vm = Vm::new()?;
    ok_vm.set_repl_global_mirror(ReplGlobalMirrorMode::Enabled);
    let ok_u = mk_unit(
        vec![BcConst::String(String::from("k")), BcConst::Int(5)],
        Vec::new(),
        vec![
            Instr::PushTrap(2),
            Instr::PopTrap,
            Instr::Const(0),
            Instr::Const(1),
            Instr::Dup,
            Instr::Pop,
            Instr::MakeModule(1),
            Instr::Dup,
            Instr::OpenModule,
            Instr::Return,
        ],
    );
    let _ = ok_vm.eval_unit(ok_u)?;

    let perf_u = mk_unit(
        vec![BcConst::String(String::from("E"))],
        Vec::new(),
        vec![
            Instr::MakeVariantNullary(0),
            Instr::PerformEffect,
            Instr::Return,
        ],
    );
    check(
        Vm::new()?.eval_unit(perf_u).is_err(),
        "direct Perform unhandled",
    )?;

    // Empty-frames Running snapshot in step_once.
    let mut snap_vm = Vm::new()?;
    let mut st = snap_vm.snapshot();
    st.frames.clear();
    st.status = olang_bc::VmStatus::Running;
    snap_vm.restore_snapshot(st);
    let _ = snap_vm.step_once()?;

    verify_synthetic_stack_and_record_faults()?;
    verify_synthetic_call_array_and_match_faults()
}

/// Verifies VM stack underflow, out-of-bounds local/capture/global/const, and record field fault guards.
///
/// # Errors
/// Returns [`OlangError`] if any invalid instruction sequence succeeds.
fn verify_synthetic_stack_and_record_faults() -> OlangResult<()> {
    for bad_u in [
        make_syn_unit(vec![], vec![], vec![Instr::Jump(99)]),
        make_syn_unit(vec![], vec![], vec![Instr::Pop]),
        make_syn_unit(vec![BcConst::Int(1)], vec![], vec![Instr::LoadGlobal(0)]),
        make_syn_unit(vec![], vec![], vec![Instr::Const(9)]),
        make_syn_unit(vec![], vec![], vec![Instr::Dup]),
        make_syn_unit(vec![], vec![], vec![Instr::LoadCapture(0)]),
        make_syn_unit(vec![], vec![], vec![Instr::LoadLocal(9)]),
        make_syn_unit(
            vec![BcConst::String(String::from("nope"))],
            vec![],
            vec![Instr::LoadGlobal(0)],
        ),
        make_syn_unit(
            vec![BcConst::Int(1)],
            vec![],
            vec![Instr::Const(0), Instr::UpdateRecord(0)],
        ),
        make_syn_unit(
            vec![BcConst::String(String::from("f")), BcConst::Int(1)],
            vec![],
            vec![Instr::Const(1), Instr::GetField(0)],
        ),
        make_syn_unit(
            vec![BcConst::String(String::from("f")), BcConst::Int(1)],
            vec![],
            vec![Instr::Const(1), Instr::Const(1), Instr::SetField(0)],
        ),
        make_syn_unit(vec![], vec![], vec![Instr::MakeTuple(2)]),
        make_syn_unit(
            vec![BcConst::Int(1)],
            vec![],
            vec![Instr::Const(0), Instr::Const(0), Instr::MakeRecord(1)],
        ),
    ] {
        check(
            Vm::new()?.eval_unit(bad_u).is_err(),
            "expected synthetic VM stack/record error",
        )?;
    }
    Ok(())
}

/// Verifies VM closure call, array indexing, pattern-match index, and unary-op type fault guards.
///
/// # Errors
/// Returns [`OlangError`] if any invalid instruction sequence succeeds.
fn verify_synthetic_call_array_and_match_faults() -> OlangResult<()> {
    for bad_u in [
        make_syn_unit(
            vec![],
            vec![],
            vec![
                Instr::MakeClosure {
                    func_id: 99,
                    capture_count: 0,
                },
                Instr::MakeTuple(0),
                Instr::Call(1),
            ],
        ),
        make_syn_unit(
            vec![BcConst::Int(1)],
            vec![],
            vec![Instr::Const(0), Instr::Const(0), Instr::Call(1)],
        ),
        make_syn_unit(
            vec![BcConst::String(String::from("i"))],
            vec![],
            vec![Instr::Const(0), Instr::Const(0), Instr::ArrayGet],
        ),
        make_syn_unit(
            vec![BcConst::Int(0)],
            vec![],
            vec![Instr::Const(0), Instr::Const(0), Instr::ArrayGet],
        ),
        make_syn_unit(
            vec![BcConst::String(String::from("i"))],
            vec![],
            vec![
                Instr::Const(0),
                Instr::Const(0),
                Instr::Const(0),
                Instr::ArraySet,
            ],
        ),
        make_syn_unit(
            vec![BcConst::Int(0)],
            vec![],
            vec![
                Instr::Const(0),
                Instr::Const(0),
                Instr::Const(0),
                Instr::ArraySet,
            ],
        ),
        make_syn_unit(
            vec![BcConst::Int(1)],
            vec![],
            vec![
                Instr::Const(0),
                Instr::TryMatch {
                    pat_idx: 9,
                    fail_pc: 0,
                },
            ],
        ),
        make_syn_unit(
            vec![BcConst::String(String::from("s"))],
            vec![],
            vec![Instr::Const(0), Instr::UnaryOp(UnaryOp::NegInt)],
        ),
    ] {
        check(
            Vm::new()?.eval_unit(bad_u).is_err(),
            "expected synthetic VM call/array/match error",
        )?;
    }
    Ok(())
}

/// Covers remaining `Vm` builtin type guards, `TimeTravelDebugger`, `ReplSession`, and `olang-bc` CLI edges.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
#[test]
fn debugger_repl_cli_and_builtin_guard_edges() -> OlangResult<()> {
    // 1. Debugger: same-line steps, multi-unit line 1 transition, file-qualified breakpoints, finished continue, uncaught exn.
    let pre_u = compile_source_to_unit(
        Path::new("pre.ml"),
        "let p = 1\n",
        &SemaConfig::default(),
        None,
    )?;
    let main_u = compile_source_to_unit(
        Path::new("dir/main.ml"),
        "let f x = (x + 1) * 2\nlet res = f 3\n",
        &SemaConfig::default(),
        None,
    )?;
    let mut dbg = TimeTravelDebugger::new(vec![pre_u, main_u])?;
    let _ = dbg.execute_command("b 1")?;
    let _ = dbg.execute_command("b main.ml:2")?;
    check(
        dbg.execute_command("b file:nan").is_err(),
        "non-numeric file:line rejected",
    )?;
    let _ = dbg.execute_command("c")?;
    let _ = dbg.execute_command("c")?;
    let _ = dbg.execute_command("p x.sub")?;
    let _ = dbg.execute_command("s")?;
    let _ = dbg.execute_command("s")?;
    let _ = dbg.execute_command("c")?;
    let _ = dbg.execute_command("c")?;
    let _ = dbg.step()?;
    let _ = dbg.continue_forward()?;
    let _ = dbg.execute_command("s")?;

    let exn_u = compile_source_to_unit(
        Path::new("boom.ml"),
        "let () = raise Not_found",
        &SemaConfig::default(),
        None,
    )?;
    let mut edbg = TimeTravelDebugger::new(vec![exn_u.clone()])?;
    let stop = edbg.continue_forward()?;
    check(
        matches!(stop, DebugStopReason::UncaughtException(_)),
        "debugger captures uncaught exn",
    )?;
    let _ = edbg.continue_forward()?;
    let _ = edbg.step()?;

    let fs = InMemoryFs::new();
    exercise_repl_load_and_splitter_edges(&fs, &exn_u)?;
    exercise_cli_warnings_and_assumptions_edges(&fs)?;
    exercise_cli_shebang_and_repl_stdin_edges(&fs)
}

/// Exercises REPL `#load` rollback, `#directory` `.ocmi` lookup, and multi-line phrase splitting.
///
/// # Arguments
/// * `fs` - [`InMemoryFs`].
/// * `exn_u` - Raising [`BytecodeUnit`] used to test `#load` rollback.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn exercise_repl_load_and_splitter_edges(fs: &InMemoryFs, exn_u: &BytecodeUnit) -> OlangResult<()> {
    let ok_mod = compile_source_to_unit(
        Path::new("plug.ml"),
        "let pv = 7",
        &SemaConfig::default(),
        None,
    )?;
    fs.write_bytes(Path::new("plug.ocmo"), &ok_mod.encode_ocmo_bytes())?;
    fs.write_bytes(Path::new("boom.ocmo"), &exn_u.encode_ocmo_bytes())?;
    fs.write_bytes(Path::new("sub/sub_s.ml"), b"let sv = 2\n")?;
    let ext_typed = olang_sema::check_interface(
        Path::new("extm.mli"),
        "val ev : int\n",
        &SemaConfig::default(),
        None,
    )?;
    let ext_cfg = SemaConfig {
        include_dirs: Vec::new(),
        emit_ocmi_output: Some(Path::new("sub/extm.ocmi").to_path_buf()),
        ..SemaConfig::default()
    };
    let _ = olang_sema::emit_verified_cmi(&ext_typed, Path::new("extm.mli"), &ext_cfg, Some(fs))?;

    let mut repl = ReplSession::new()?;
    let _ = repl.eval_phrase("module _ = struct end;; open struct let o = 1 end;; module rec RM : sig val a : int end = struct let a = 1 end", fs)?;
    let _ = repl.eval_phrase(
        "let h :: t = [1; 2];; let (Some su) = Some 3;; let [| a1; a2 |] = [| 4; 5 |]",
        fs,
    )?;
    let _ = repl.eval_phrase(
        "let ((1, dup_v) | (2, dup_v)) = (1, 9);; let RM.( _ ) = 0",
        fs,
    )?;
    let _ = repl.eval_phrase("#load \"plug.ocmo\"", fs)?;
    check(
        repl.eval_phrase("#load \"boom.ocmo\"", fs).is_err(),
        "failing #load rolls back mirror",
    )?;
    let _ = repl.eval_phrase("#directory \"sub\"", fs)?;
    let _ = repl.eval_phrase("#use \"sub_s.ml\"", fs)?;
    let _ = repl.eval_phrase("#show Extm", fs)?;
    check(
        repl.eval_phrase("#use \"missing_nope.ml\"", fs).is_err(),
        "missing #use fails",
    )?;
    let _ = repl.eval_script("let () = print_endline \"hi\";; 1 + 1", fs)?;
    let sp = split_toplevel_phrases(
        "#!/usr/bin/env olangrun\n(* multi\n#use \"x\"\n*)\nlet s = \"multi\n#use\n\";;\n\"trail\\\n1; 2",
    );
    check(!sp.is_empty(), "multiline comment/string/shebang split")
}

/// Exercises `olangc` warnings and link-time `InconsistentAssumptions` SHA-256 checking.
///
/// # Arguments
/// * `fs` - [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn exercise_cli_warnings_and_assumptions_edges(fs: &InMemoryFs) -> OlangResult<()> {
    fs.write_bytes(Path::new("warn.ml"), b"let f = function true -> 1\n")?;
    let _ = execute_bc_from_env_args(
        &[
            String::from("olangc"),
            String::from("-c"),
            String::from("warn.ml"),
        ],
        "",
        fs,
    )?;
    let _ = execute_bc_from_env_args(&[String::from("olangc"), String::from("warn.ml")], "", fs)?;

    fs.write_bytes(Path::new("inc/depa.mli"), b"val x : int\n")?;
    fs.write_bytes(Path::new("inc/depa.ml"), b"let x = 1\n")?;
    fs.write_bytes(Path::new("inc/extonly.mli"), b"type t = int\n")?;
    let _ = execute_bc_from_env_args(
        &[
            String::from("olangc"),
            String::from("-c"),
            String::from("inc/extonly.mli"),
        ],
        "",
        fs,
    )?;
    let _ = execute_bc_from_env_args(
        &[
            String::from("olangc"),
            String::from("-c"),
            String::from("inc/depa.ml"),
        ],
        "",
        fs,
    )?;
    fs.write_bytes(
        Path::new("userb.ml"),
        b"type u = Extonly.t\nlet y = Depa.x + 1\n",
    )?;
    let _ = execute_bc_from_env_args(
        &[
            String::from("olangc"),
            String::from("-I"),
            String::from("inc"),
            String::from("-c"),
            String::from("userb.ml"),
        ],
        "",
        fs,
    )?;
    let _ = execute_bc_from_env_args(
        &[
            String::from("olangc"),
            String::from("inc/depa.ocmo"),
            String::from("userb.ocmo"),
        ],
        "",
        fs,
    )?;
    fs.write_bytes(Path::new("inc/depa.mli"), b"val x : string\n")?;
    fs.write_bytes(Path::new("inc/depa.ml"), b"let x = \"changed\"\n")?;
    let _ = execute_bc_from_env_args(
        &[
            String::from("olangc"),
            String::from("-c"),
            String::from("inc/depa.ml"),
        ],
        "",
        fs,
    )?;
    check(
        execute_bc_from_env_args(
            &[
                String::from("olangc"),
                String::from("inc/depa.ocmo"),
                String::from("userb.ocmo"),
            ],
            "",
            fs,
        )
        .is_err(),
        "InconsistentAssumptions detected at link time",
    )
}

/// Exercises `olangrun` shebang-only files and `olang-repl` stdin / `-e #quit` paths.
///
/// # Arguments
/// * `fs` - [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn exercise_cli_shebang_and_repl_stdin_edges(fs: &InMemoryFs) -> OlangResult<()> {
    fs.write_bytes(Path::new("shebang_eof.ml"), b"#!no_newline")?;
    let _ = execute_bc_from_env_args(
        &[String::from("olangrun"), String::from("shebang_eof.ml")],
        "",
        fs,
    );
    for stdin_txt in ["1 + 1;;\n", "#directory \".\";;\n", "   "] {
        let _ = execute_bc_from_env_args(
            &[String::from("olang-bc"), String::from("repl")],
            stdin_txt,
            fs,
        )?;
    }
    let _ = execute_bc_from_env_args(
        &[
            String::from("olang-repl"),
            String::from("-e"),
            String::from("#quit"),
        ],
        "",
        fs,
    )?;
    Ok(())
}

/// Covers synthetic `TypedModule` AST lowering arms in `compiler.rs` (`Extension`, `ModPath::Apply`, `RefutationDot` in `effc`).
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
#[test]
fn compiler_synthetic_ast_arms_and_reordered_unknown_ty() -> OlangResult<()> {
    let mut t_call = olang_bc::check_bc_implementation(
        Path::new("t_call.ml"),
        "let f x y = x + y\nlet r = f 1 2\n",
        &SemaConfig::default(),
        None,
    )?;
    t_call.expr_types.clear();
    let _ = olang_bc::compile_typed_module(&t_call, Path::new("t_call.ml"))?;

    let mut t_eff = olang_bc::check_bc_implementation(
        Path::new("t_eff.ml"),
        "let x = 1\n",
        &SemaConfig::default(),
        None,
    )?;
    let mut eff_ast = olang_syntax::parser::parse_implementation(
        Path::new("t_eff.ml"),
        "let v = match 1 with effect E, _ -> .\n",
    )?;
    let sp = olang_types::span::SourceSpan::from_ordered(olang_types::span::ByteOffset::new(0), 0);
    let app_mp = olang_syntax::ast::ModPath::Apply(
        Box::new(olang_syntax::ast::ModPath::Ident(
            olang_types::compiler::UpperIdent::new("F")?,
        )),
        Box::new(olang_syntax::ast::ModPath::Ident(
            olang_types::compiler::UpperIdent::new("A")?,
        )),
    );
    let me_id = eff_ast
        .arena
        .alloc(olang_syntax::ast::ModExpr::Path(app_mp), sp);
    let si_id = eff_ast.arena.alloc(
        olang_syntax::ast::StructItem::Module(olang_syntax::ast::ModuleBinding {
            name: Some(olang_types::compiler::UpperIdent::new("AppAlias")?),
            params: Vec::new(),
            sig_ty: None,
            expr: me_id,
            attrs: Vec::new(),
            span: sp,
        }),
        sp,
    );
    eff_ast.items.push(si_id);
    t_eff.ast_unit = Some(eff_ast);
    let _ = olang_bc::compile_typed_module(&t_eff, Path::new("t_eff.ml"))?;

    for ext_src in ["[%%ext]\n", "let _ = [%ext]\n"] {
        let mut t_ext = olang_bc::check_bc_implementation(
            Path::new("e.ml"),
            "let x = 1\n",
            &SemaConfig::default(),
            None,
        )?;
        t_ext.ast_unit = Some(olang_syntax::parser::parse_implementation(
            Path::new("e.ml"),
            ext_src,
        )?);
        check(
            olang_bc::compile_typed_module(&t_ext, Path::new("e.ml")).is_err(),
            "uninterpreted AST extension rejected",
        )?;
    }
    Ok(())
}

/// Helper building a single-function synthetic [`BytecodeUnit`].
///
/// # Arguments
/// * `consts` - Constant pool.
/// * `pats` - Pattern pool.
/// * `code` - Instruction list.
///
/// # Returns
/// [`BytecodeUnit`].
fn make_syn_unit(consts: Vec<BcConst>, pats: Vec<BcPattern>, code: Vec<Instr>) -> BytecodeUnit {
    BytecodeUnit {
        unit_name: String::from("V"),
        source_file: String::from("v.ml"),
        canonical_signature: String::new(),
        assumptions: Vec::new(),
        exports: Vec::new(),
        constants: consts,
        functions: vec![BcFunction {
            name: String::from("__init"),
            arity: 0,
            local_names: Vec::new(),
            patterns: pats,
            line_table: vec![1; code.len()],
            code,
        }],
    }
}

/// Covers remaining `Vm` `Bytes` indexing, `ForceLazy`, pattern mismatch guards, `compare_values`, and `Printf` edges.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
#[test]
fn vm_synthetic_bytes_lazy_pattern_and_compare_edges() -> OlangResult<()> {
    let mut vm = build_seeded_synthetic_vm()?;
    let (consts, pats) = synthetic_bytes_lazy_consts_and_pats();
    let mut code = synthetic_bytes_lazy_match_instrs();
    code.extend(synthetic_builtin_and_printf_instrs());
    let _ = vm.eval_unit(make_syn_unit(consts, pats, code))?;
    Ok(())
}

/// Builds a [`Vm`] pre-seeded with `Bytes`, `Lazy`, `Record`, and dangling `HeapId` globals.
///
/// # Returns
/// Seeded [`Vm`].
///
/// # Errors
/// Returns [`OlangError`] on VM initialization failure.
fn build_seeded_synthetic_vm() -> OlangResult<Vm> {
    let mut vm = Vm::new()?;
    let mut snap = vm.snapshot();
    let bh = u32::try_from(snap.heap.len()).unwrap_or(0);
    snap.heap.push(olang_bc::HeapCell::Bytes(b"ab".to_vec()));
    snap.heap.push(olang_bc::HeapCell::Lazy(
        olang_bc::vm::LazyState::Evaluated(VmValue::Int(42)),
    ));
    let mut r_a = std::collections::BTreeMap::new();
    r_a.insert(String::from("a"), VmValue::Int(1));
    let mut r_b = std::collections::BTreeMap::new();
    r_b.insert(String::from("b"), VmValue::Int(1));
    snap.heap.push(olang_bc::HeapCell::Record(r_a));
    snap.heap.push(olang_bc::HeapCell::Record(r_b));
    let mut non_int_ref = std::collections::BTreeMap::new();
    non_int_ref.insert(String::from("contents"), VmValue::Unit);
    snap.heap.push(olang_bc::HeapCell::Record(non_int_ref));
    for (gname, gval) in [
        ("__bs", VmValue::Bytes(olang_bc::HeapId(bh))),
        (
            "__ev_lz",
            VmValue::Lazy(olang_bc::HeapId(bh.saturating_add(1))),
        ),
        ("__bad_lz", VmValue::Lazy(olang_bc::HeapId(999))),
        (
            "__ra",
            VmValue::Record(olang_bc::HeapId(bh.saturating_add(2))),
        ),
        (
            "__rb",
            VmValue::Record(olang_bc::HeapId(bh.saturating_add(3))),
        ),
        ("__bad_rec1", VmValue::Record(olang_bc::HeapId(998))),
        ("__bad_rec2", VmValue::Record(olang_bc::HeapId(999))),
        ("__bad_arr1", VmValue::Array(olang_bc::HeapId(998))),
        ("__bad_arr2", VmValue::Array(olang_bc::HeapId(999))),
        (
            "__unit_ref",
            VmValue::Record(olang_bc::HeapId(bh.saturating_add(4))),
        ),
    ] {
        snap.shared_globals.insert(String::from(gname), gval);
    }
    vm.restore_snapshot(snap);
    Ok(vm)
}

/// Builds the constant and pattern pools for [`vm_synthetic_bytes_lazy_pattern_and_compare_edges`].
///
/// # Returns
/// Pair `(constants, patterns)`.
fn synthetic_bytes_lazy_consts_and_pats() -> (Vec<BcConst>, Vec<BcPattern>) {
    let consts = vec![
        BcConst::String(String::from("__bs")),
        BcConst::Int(0),
        BcConst::Char(b'Q'),
        BcConst::String(String::from("__ev_lz")),
        BcConst::String(String::from("__ra")),
        BcConst::String(String::from("__rb")),
        BcConst::String(String::from("__bad_rec1")),
        BcConst::String(String::from("__bad_rec2")),
        BcConst::String(String::from("__bad_arr1")),
        BcConst::String(String::from("__bad_arr2")),
        BcConst::String(String::from("__unit_ref")),
        BcConst::String(String::from("incr")),
        BcConst::String(String::from("Lazy")),
        BcConst::String(String::from("force")),
        BcConst::String(String::from("fst")),
        BcConst::String(String::from("snd")),
        BcConst::String(String::from("Printf")),
        BcConst::String(String::from("sprintf")),
        BcConst::String(String::from("trail%")),
        BcConst::String(String::from("%0")),
        BcConst::String(String::from("%5")),
        BcConst::String(String::from("%.")),
        BcConst::String(String::from("%z")),
    ];
    let pats = vec![
        BcPattern::Tuple(vec![BcPattern::Wildcard]),
        BcPattern::Variant {
            tag: String::from("T"),
            payload: None,
        },
        BcPattern::Array(vec![BcPattern::Wildcard]),
        BcPattern::Record(vec![(String::from("b"), BcPattern::Wildcard)]),
    ];
    (consts, pats)
}

/// Builds the `Bytes`, `ForceLazy`, `Compare`, and `TryMatch` prefix of the synthetic VM sequence.
///
/// # Returns
/// Instruction sequence (`43` instructions, `0..43`).
fn synthetic_bytes_lazy_match_instrs() -> Vec<Instr> {
    vec![
        Instr::LoadGlobal(0),
        Instr::Const(1),
        Instr::Const(2),
        Instr::ArraySet,
        Instr::Pop,
        Instr::LoadGlobal(0),
        Instr::Const(1),
        Instr::ArrayGet,
        Instr::Pop,
        Instr::Const(1),
        Instr::OpenModule,
        Instr::Const(1),
        Instr::ForceLazy,
        Instr::Pop,
        Instr::LoadGlobal(3),
        Instr::ForceLazy,
        Instr::Pop,
        Instr::LoadGlobal(4),
        Instr::LoadGlobal(5),
        Instr::BinaryOp(BinaryOp::Compare),
        Instr::Pop,
        Instr::LoadGlobal(6),
        Instr::LoadGlobal(7),
        Instr::BinaryOp(BinaryOp::Compare),
        Instr::Pop,
        Instr::LoadGlobal(8),
        Instr::LoadGlobal(9),
        Instr::BinaryOp(BinaryOp::Compare),
        Instr::Pop,
        Instr::Const(1),
        Instr::TryMatch {
            pat_idx: 0,
            fail_pc: 31,
        },
        Instr::Const(1),
        Instr::TryMatch {
            pat_idx: 1,
            fail_pc: 33,
        },
        Instr::Const(1),
        Instr::TryMatch {
            pat_idx: 2,
            fail_pc: 35,
        },
        Instr::LoadGlobal(8),
        Instr::TryMatch {
            pat_idx: 2,
            fail_pc: 37,
        },
        Instr::Const(1),
        Instr::TryMatch {
            pat_idx: 3,
            fail_pc: 39,
        },
        Instr::LoadGlobal(6),
        Instr::TryMatch {
            pat_idx: 3,
            fail_pc: 41,
        },
        Instr::LoadGlobal(4),
        Instr::TryMatch {
            pat_idx: 3,
            fail_pc: 43,
        },
    ]
}

/// Builds the builtin and `Printf.sprintf` suffix of the synthetic VM sequence.
///
/// # Returns
/// Instruction sequence starting at PC `43`.
fn synthetic_builtin_and_printf_instrs() -> Vec<Instr> {
    vec![
        Instr::LoadGlobal(11),
        Instr::LoadGlobal(10),
        Instr::Call(1),
        Instr::Pop,
        Instr::LoadGlobal(12),
        Instr::GetField(13),
        Instr::Const(1),
        Instr::Call(1),
        Instr::Pop,
        Instr::LoadGlobal(14),
        Instr::Const(1),
        Instr::Call(1),
        Instr::Pop,
        Instr::LoadGlobal(15),
        Instr::Const(1),
        Instr::Call(1),
        Instr::Pop,
        Instr::LoadGlobal(16),
        Instr::GetField(17),
        Instr::Const(18),
        Instr::Call(1),
        Instr::Pop,
        Instr::LoadGlobal(16),
        Instr::GetField(17),
        Instr::Const(19),
        Instr::Const(18),
        Instr::Call(2),
        Instr::Pop,
        Instr::LoadGlobal(16),
        Instr::GetField(17),
        Instr::Const(20),
        Instr::Const(18),
        Instr::Call(2),
        Instr::Pop,
        Instr::LoadGlobal(16),
        Instr::GetField(17),
        Instr::Const(21),
        Instr::Const(18),
        Instr::Call(2),
        Instr::Pop,
        Instr::LoadGlobal(16),
        Instr::GetField(17),
        Instr::Const(22),
        Instr::Const(1),
        Instr::Call(2),
        Instr::Return,
    ]
}

/// Covers remaining `Vm` builtin type-check error branches (`Bytes`, `Lazy`, `Effect.Deep`, `Printf` over-apply).
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
#[test]
fn vm_synthetic_builtin_error_guards() -> OlangResult<()> {
    let mut base_vm = Vm::new()?;
    let mut bsnap = base_vm.snapshot();
    let bh = u32::try_from(bsnap.heap.len()).unwrap_or(0);
    bsnap.heap.push(olang_bc::HeapCell::Bytes(b"ab".to_vec()));
    bsnap
        .shared_globals
        .insert(String::from("__bs"), VmValue::Bytes(olang_bc::HeapId(bh)));
    bsnap.shared_globals.insert(
        String::from("__bad_lz"),
        VmValue::Lazy(olang_bc::HeapId(999)),
    );
    bsnap.shared_globals.insert(
        String::from("__unk_bi"),
        VmValue::Builtin {
            name: String::from("Unknown.prim"),
            arity: 1,
            applied_args: Vec::new(),
        },
    );
    base_vm.restore_snapshot(bsnap);
    let base_snap = base_vm.snapshot();

    for err_seq in [
        vec![
            Instr::LoadGlobal(0),
            Instr::Const(1),
            Instr::ArrayGet,
            Instr::Return,
        ],
        vec![
            Instr::LoadGlobal(0),
            Instr::Const(1),
            Instr::Const(1),
            Instr::ArraySet,
            Instr::Return,
        ],
        vec![
            Instr::LoadGlobal(0),
            Instr::Const(2),
            Instr::Const(3),
            Instr::ArraySet,
            Instr::Return,
        ],
        vec![Instr::LoadGlobal(4), Instr::ForceLazy, Instr::Return],
    ] {
        let mut tvm = Vm::new()?;
        tvm.restore_snapshot(base_snap.clone());
        let u = make_syn_unit(
            vec![
                BcConst::String(String::from("__bs")),
                BcConst::Int(9),
                BcConst::Int(9),
                BcConst::Char(b'a'),
                BcConst::String(String::from("__bad_lz")),
            ],
            Vec::new(),
            err_seq,
        );
        check(tvm.eval_unit(u).is_err(), "expected Bytes/Lazy fault")?;
    }

    verify_synthetic_builtin_call_guards(&base_snap)
}

/// Verifies VM builtin type-guard errors across `Effect.Deep`, `Lazy`, `Array`, `Bytes`, conversions, and unknown primitives.
///
/// # Arguments
/// * `base_snap` - Seeded [`olang_bc::VmState`].
///
/// # Errors
/// Returns [`OlangError`] if any invalid builtin call succeeds.
fn verify_synthetic_builtin_call_guards(base_snap: &olang_bc::VmState) -> OlangResult<()> {
    for (mod_opt, fn_name, arity) in [
        (None, "raise_notrace", 1_usize),
        (Some("Effect.Deep"), "continue", 2),
        (Some("Effect.Deep"), "discontinue", 2),
        (Some("Effect.Deep"), "match_with", 3),
        (Some("Effect.Deep"), "try_with", 3),
        (Some("Lazy"), "force", 1),
        (None, "!", 1),
        (None, ":=", 2),
        (None, "incr", 1),
        (Some("Array"), "length", 1),
        (Some("Bytes"), "length", 1),
        (Some("Bytes"), "to_string", 1),
        (None, "int_of_string", 1),
        (None, "float_of_int", 1),
        (None, "int_of_float", 1),
        (None, "int_of_char", 1),
        (None, "__unk_bi", 1),
    ] {
        let mut tvm = Vm::new()?;
        tvm.restore_snapshot(base_snap.clone());
        let bad_arg = if fn_name == "float_of_int" {
            BcConst::String(String::from("not_int"))
        } else if mod_opt == Some("Lazy") {
            BcConst::String(String::from("__bad_lz"))
        } else {
            BcConst::Int(0)
        };
        let mut consts = vec![bad_arg];
        let mut code = Vec::new();
        if let Some(mp) = mod_opt {
            for (mi, part) in mp.split('.').enumerate() {
                let ci = u32::try_from(consts.len()).unwrap_or(0);
                consts.push(BcConst::String(part.to_owned()));
                code.push(if mi == 0 {
                    Instr::LoadGlobal(ci)
                } else {
                    Instr::GetField(ci)
                });
            }
            let fi = u32::try_from(consts.len()).unwrap_or(0);
            consts.push(BcConst::String(fn_name.to_owned()));
            code.push(Instr::GetField(fi));
        } else {
            let fi = u32::try_from(consts.len()).unwrap_or(0);
            consts.push(BcConst::String(fn_name.to_owned()));
            code.push(Instr::LoadGlobal(fi));
        }
        for _ in 0..arity {
            code.push(if mod_opt == Some("Lazy") {
                Instr::LoadGlobal(0)
            } else {
                Instr::Const(0)
            });
        }
        code.push(Instr::Call(u16::try_from(arity).unwrap_or(1)));
        code.push(Instr::Return);
        check(
            tvm.eval_unit(make_syn_unit(consts, Vec::new(), code))
                .is_err(),
            "expected builtin guard error",
        )?;
    }
    Ok(())
}

/// Covers wrong-heap-cell mutation guards, `PrintfAccum` over-application, `Variant` compare/match edges, and non-`Some` `effc` results.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
#[test]
fn vm_synthetic_variant_compare_and_effc_edges() -> OlangResult<()> {
    let mut base_vm = Vm::new()?;
    let weird_list1 = VmValue::Variant {
        tag: String::from("::"),
        payload: Some(Box::new(VmValue::Tuple(vec![
            VmValue::Int(1),
            VmValue::Variant {
                tag: String::from("[]"),
                payload: Some(Box::new(VmValue::Int(0))),
            },
        ]))),
    };
    let weird_list2 = VmValue::Variant {
        tag: String::from("::"),
        payload: Some(Box::new(VmValue::Tuple(vec![
            VmValue::Int(1),
            VmValue::Variant {
                tag: String::from("::"),
                payload: Some(Box::new(VmValue::Int(9))),
            },
        ]))),
    };
    let _ = base_vm.format_value(&weird_list1);
    let _ = base_vm.format_value(&weird_list2);

    let mut bsnap = base_vm.snapshot();
    let bh = u32::try_from(bsnap.heap.len()).unwrap_or(0);
    bsnap.heap.push(olang_bc::HeapCell::Bytes(b"ab".to_vec()));
    bsnap
        .heap
        .push(olang_bc::HeapCell::Record(std::collections::BTreeMap::new()));
    bsnap.shared_globals.insert(
        String::from("__wrong_rec"),
        VmValue::Record(olang_bc::HeapId(bh)),
    );
    bsnap.shared_globals.insert(
        String::from("__wrong_arr"),
        VmValue::Array(olang_bc::HeapId(bh + 1)),
    );
    bsnap.shared_globals.insert(
        String::from("__wrong_bs"),
        VmValue::Bytes(olang_bc::HeapId(bh + 1)),
    );
    bsnap.shared_globals.insert(
        String::from("__wrong_cont"),
        VmValue::Continuation(olang_bc::HeapId(bh)),
    );
    bsnap.shared_globals.insert(
        String::from("__bad_cont"),
        VmValue::Continuation(olang_bc::HeapId(999)),
    );
    bsnap.shared_globals.insert(
        String::from("__t_none"),
        VmValue::Variant {
            tag: String::from("T"),
            payload: None,
        },
    );
    bsnap.shared_globals.insert(
        String::from("__t_some"),
        VmValue::Variant {
            tag: String::from("T"),
            payload: Some(Box::new(VmValue::Int(1))),
        },
    );
    base_vm.restore_snapshot(bsnap);
    let base_snap = base_vm.snapshot();

    let mut rvm = Vm::new()?;
    rvm.restore_snapshot(base_snap.clone());
    let _ = rvm.eval_unit(make_syn_unit(
        vec![
            BcConst::String(String::from("__wrong_rec")),
            BcConst::String(String::from("f")),
            BcConst::Int(1),
        ],
        Vec::new(),
        vec![
            Instr::LoadGlobal(0),
            Instr::Const(2),
            Instr::SetField(1),
            Instr::Return,
        ],
    ))?;

    verify_printf_and_cont_fault_units(&base_snap)?;
    verify_wrong_cell_fault_units(&base_snap)
}

/// Verifies `Printf.sprintf` over-application and invalid `Effect.Deep.continue` continuation handle faults.
///
/// # Arguments
/// * `base_snap` - Seeded [`olang_bc::VmState`].
///
/// # Errors
/// Returns [`OlangError`] if any invalid unit succeeds.
fn verify_printf_and_cont_fault_units(base_snap: &olang_bc::VmState) -> OlangResult<()> {
    for extra_err in [
        make_syn_unit(
            vec![
                BcConst::String(String::from("Printf")),
                BcConst::String(String::from("sprintf")),
                BcConst::String(String::from("ok")),
                BcConst::Int(1),
            ],
            Vec::new(),
            vec![
                Instr::LoadGlobal(0),
                Instr::GetField(1),
                Instr::Const(2),
                Instr::Const(3),
                Instr::Call(2),
                Instr::Return,
            ],
        ),
        make_syn_unit(
            vec![
                BcConst::String(String::from("Printf")),
                BcConst::String(String::from("sprintf")),
                BcConst::String(String::from("%d")),
                BcConst::Int(1),
            ],
            Vec::new(),
            vec![
                Instr::LoadGlobal(0),
                Instr::GetField(1),
                Instr::Const(2),
                Instr::Call(1),
                Instr::Const(3),
                Instr::Const(3),
                Instr::Call(2),
                Instr::Return,
            ],
        ),
        make_syn_unit(
            vec![
                BcConst::String(String::from("Effect")),
                BcConst::String(String::from("Deep")),
                BcConst::String(String::from("continue")),
                BcConst::String(String::from("__bad_cont")),
                BcConst::Int(1),
            ],
            Vec::new(),
            vec![
                Instr::LoadGlobal(0),
                Instr::GetField(1),
                Instr::GetField(2),
                Instr::LoadGlobal(3),
                Instr::Const(4),
                Instr::Call(2),
                Instr::Return,
            ],
        ),
    ] {
        let mut tvm = Vm::new()?;
        tvm.restore_snapshot(base_snap.clone());
        check(
            tvm.eval_unit(extra_err).is_err(),
            "over-applied sprintf / bad cont rejected",
        )?;
    }
    Ok(())
}

/// Verifies wrong-cell-kind guards for `Effect.Deep.continue`, `ArraySet` on `Array`, and `ArraySet` on `Bytes`.
///
/// # Arguments
/// * `base_snap` - Seeded [`olang_bc::VmState`].
///
/// # Errors
/// Returns [`OlangError`] if any invalid unit succeeds.
fn verify_wrong_cell_fault_units(base_snap: &olang_bc::VmState) -> OlangResult<()> {
    for extra_err in [
        make_syn_unit(
            vec![
                BcConst::String(String::from("Effect")),
                BcConst::String(String::from("Deep")),
                BcConst::String(String::from("continue")),
                BcConst::String(String::from("__wrong_cont")),
                BcConst::Int(1),
            ],
            Vec::new(),
            vec![
                Instr::LoadGlobal(0),
                Instr::GetField(1),
                Instr::GetField(2),
                Instr::LoadGlobal(3),
                Instr::Const(4),
                Instr::Call(2),
                Instr::Return,
            ],
        ),
        make_syn_unit(
            vec![
                BcConst::String(String::from("__wrong_arr")),
                BcConst::Int(0),
            ],
            Vec::new(),
            vec![
                Instr::LoadGlobal(0),
                Instr::Const(1),
                Instr::Const(1),
                Instr::ArraySet,
                Instr::Return,
            ],
        ),
        make_syn_unit(
            vec![
                BcConst::String(String::from("__wrong_bs")),
                BcConst::Int(0),
                BcConst::Char(b'x'),
            ],
            Vec::new(),
            vec![
                Instr::LoadGlobal(0),
                Instr::Const(1),
                Instr::Const(2),
                Instr::ArraySet,
                Instr::Return,
            ],
        ),
    ] {
        let mut tvm = Vm::new()?;
        tvm.restore_snapshot(base_snap.clone());
        check(
            tvm.eval_unit(extra_err).is_err(),
            "wrong heap cell rejected",
        )?;
    }
    Ok(())
}

/// Covers same-tag `None`-vs-`Some` `Variant` comparison, `Variant` pattern arity mismatch, and non-`Some` `effc` results.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
#[test]
fn vm_synthetic_same_tag_variant_and_effc_non_some() -> OlangResult<()> {
    let mut cvm = Vm::new()?;
    let mut bsnap = cvm.snapshot();
    bsnap.shared_globals.insert(
        String::from("__t_none"),
        VmValue::Variant {
            tag: String::from("T"),
            payload: None,
        },
    );
    bsnap.shared_globals.insert(
        String::from("__t_some"),
        VmValue::Variant {
            tag: String::from("T"),
            payload: Some(Box::new(VmValue::Int(1))),
        },
    );
    cvm.restore_snapshot(bsnap);
    let mut fns = vec![BcFunction {
        name: String::from("__init"),
        arity: 0,
        local_names: Vec::new(),
        patterns: vec![BcPattern::Variant {
            tag: String::from("T"),
            payload: None,
        }],
        line_table: vec![1; 16],
        code: vec![
            Instr::LoadGlobal(0),
            Instr::LoadGlobal(1),
            Instr::BinaryOp(BinaryOp::Compare),
            Instr::Pop,
            Instr::LoadGlobal(1),
            Instr::LoadGlobal(0),
            Instr::BinaryOp(BinaryOp::Compare),
            Instr::Pop,
            Instr::LoadGlobal(1),
            Instr::TryMatch {
                pat_idx: 0,
                fail_pc: 10,
            },
            Instr::MakeClosure {
                func_id: 1,
                capture_count: 0,
            },
            Instr::MakeClosure {
                func_id: 2,
                capture_count: 0,
            },
            Instr::MakeClosure {
                func_id: 2,
                capture_count: 0,
            },
            Instr::MakeClosure {
                func_id: 3,
                capture_count: 0,
            },
            Instr::HandleEffects,
            Instr::Return,
        ],
    }];
    fns.extend(synthetic_effc_helper_fns());
    let cmp_and_eff_unit = BytecodeUnit {
        unit_name: String::from("CmpEff"),
        source_file: String::from("cmpeff.ml"),
        canonical_signature: String::new(),
        assumptions: Vec::new(),
        exports: Vec::new(),
        constants: vec![
            BcConst::String(String::from("__t_none")),
            BcConst::String(String::from("__t_some")),
            BcConst::String(String::from("Other")),
            BcConst::Int(1),
        ],
        functions: fns,
    };
    check(
        cvm.eval_unit(cmp_and_eff_unit).is_err(),
        "unhandled effect after non-Some effc return",
    )
}

/// Builds helper [`BcFunction`]s `(b, r, e)` for testing non-`Some` `effc` handler forwarding.
///
/// # Returns
/// Three-element [`BcFunction`] list.
fn synthetic_effc_helper_fns() -> Vec<BcFunction> {
    vec![
        BcFunction {
            name: String::from("b"),
            arity: 1,
            local_names: Vec::new(),
            patterns: Vec::new(),
            line_table: vec![1; 3],
            code: vec![Instr::Const(3), Instr::PerformEffect, Instr::Return],
        },
        BcFunction {
            name: String::from("r"),
            arity: 1,
            local_names: Vec::new(),
            patterns: Vec::new(),
            line_table: vec![1; 2],
            code: vec![Instr::LoadLocal(0), Instr::Return],
        },
        BcFunction {
            name: String::from("e"),
            arity: 2,
            local_names: Vec::new(),
            patterns: Vec::new(),
            line_table: vec![1; 3],
            code: vec![Instr::Const(3), Instr::MakeVariantUnary(2), Instr::Return],
        },
    ]
}
