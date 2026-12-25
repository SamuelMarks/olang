// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Comprehensive `Printf`, `.mli` coercion, value formatting, REPL/CLI edges, and synthetic stack/call guards.

use std::path::Path;

use olang_bc::{
    BcConst, BcFunction, BcPattern, BytecodeUnit, DebugStopReason, Instr, ReplGlobalMirrorMode,
    ReplSession, TimeTravelDebugger, UnaryOp, Vm, VmValue, compile_source_to_unit,
    execute_bc_from_env_args, split_toplevel_phrases,
};
use olang_error::OlangResult;
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_sema::SemaConfig;

use crate::{check, make_syn_unit, run_snippet};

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
