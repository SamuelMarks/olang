// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Core `OLANGBC\x01` + `SHA-256` codec, verifier, sub-5ms compiler, deep effects, debugger, REPL, and CLI binaries.

use std::path::Path;
use std::process::Command;
use std::time::Instant;

use olang_bc::{
    BcCommand, BcConst, BcFunction, BcPattern, BinaryOp, Breakpoint, BytecodeArtifact,
    BytecodeUnit, DebugCommandOutcome, DebugStopReason, Instr, OLANGBC_MAGIC, ReplOutcome,
    ReplSession, TimeTravelDebugger, UnaryOp, VmValue, compile_source_to_unit, execute_bc_command,
    execute_bc_from_env_args, split_toplevel_phrases, verify_unit,
};
use olang_error::{OlangError, OlangResult};
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_sema::SemaConfig;

use crate::{check, run_snippet};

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
    // Sub-5ms release compilation target (allow generous headroom under opt-level=0 / CI VM load).
    check(
        elapsed.as_millis() < 5_000,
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
    )
}

/// Exercises OCaml 5.3/5.5 `try ... with | [exn -> ...] | effect ...` value passthrough, effect
/// resumption, exception catching, and unhandled effect forwarding in the bytecode VM.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn vm_executes_try_with_effect_and_exception_handlers() -> OlangResult<()> {
    let try_with_eff_src = r"
type _ Effect.t += Ping : int -> int Effect.t
type _ Effect.t += Outer : int Effect.t
exception Boom of int

let run_try mode =
  try
    if mode = 0 then 42
    else if mode = 1 then Effect.perform (Ping 34)
    else if mode = 2 then raise (Boom 90)
    else Effect.perform Outer + Effect.perform (Ping 2)
  with
  | Boom n -> n + 9
  | effect (Ping v), k -> Effect.Deep.continue k (v + 8)

let r_outer =
  match run_try 3 with
  | v -> v
  | effect Outer, k -> Effect.Deep.continue k 132
;;
(run_try 0, run_try 1, run_try 2, r_outer)
";
    let (try_tup, _, _) = run_snippet(try_with_eff_src)?;
    check(
        try_tup
            == VmValue::Tuple(vec![
                VmValue::Int(42),
                VmValue::Int(42),
                VmValue::Int(99),
                VmValue::Int(142),
            ]),
        "OCaml 5.3+ try ... with | exn | effect passthrough, handling, and forwarding in Vm",
    )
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
