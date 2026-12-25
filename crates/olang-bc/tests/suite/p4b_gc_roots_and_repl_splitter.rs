// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Phase 4B GC root scanning, debugger stepping/conditions, REPL printers/directives, and shadowed builtins.

use std::collections::BTreeMap;
use std::path::Path;

use olang_bc::{
    BcConst, BcFunction, BigarrayCell, Breakpoint, BytecodeUnit, CowHeap, DebugStopReason,
    GcCycleKind, HeapCell, HeapId, HeapSlot, Instr, ReplSession, ShallowFiberState,
    TimeTravelDebugger, Vm, VmValue, compile_source_to_unit, execute_bc_from_env_args,
    gc::canonical_builtin_ext_id,
    has_toplevel_phrase_terminator, split_toplevel_phrases,
    vm::{CallFrame, CapturedContinuation, EffcStyle, HandlerEntry, PostReturnHook},
};
use olang_error::OlangResult;
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_sema::SemaConfig;

use crate::{check, clear_dbg_bps};

/// Covers `gc.rs` root scanning across all hooks/handlers/continuations and `CowHeap` helpers.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn gc_root_scanning_across_hooks_handlers_and_continuations() -> OlangResult<()> {
    for name in [
        "Match_failure",
        "Assert_failure",
        "Invalid_argument",
        "Failure",
        "Not_found",
        "Out_of_memory",
        "Stack_overflow",
        "Sys_error",
        "End_of_file",
        "Division_by_zero",
        "Sys_blocked_io",
        "Undefined_recursive_module",
        "Exit",
        "Unhandled",
        "Continuation_already_resumed",
        "Break",
        "Undefined",
    ] {
        check(
            canonical_builtin_ext_id(name).is_some(),
            "known canonical exn",
        )?;
    }
    check(
        canonical_builtin_ext_id("CustomExn").is_none(),
        "unknown canonical exn",
    )?;

    let mut heap = CowHeap::new();
    let h_rec = heap.alloc(HeapCell::Record(BTreeMap::new()));
    let h_weak = heap.alloc(HeapCell::WeakArray(vec![None]));
    check(
        heap.slot_at(0)
            .and_then(HeapSlot::next_free_index)
            .is_none(),
        "occupied slot",
    )?;
    check(
        heap.weak_array_mut(0).is_none() && heap.weak_array_mut(1).is_some(),
        "weak_array_mut",
    )?;
    heap.collect_mark_and_sweep(&[h_weak], GcCycleKind::Major);
    check(
        heap.get_mut(usize::try_from(h_rec.0).unwrap_or(0))
            .is_none(),
        "free get_mut None",
    )?;
    heap.collect_mark_and_sweep(&[HeapId(9999), h_rec], GcCycleKind::Compact);
    check(heap.is_empty(), "compacted trailing free slots")?;
    exercise_gc_snapshot_root_scanning()
}

/// Exercises `Vm::collect_garbage` root scanning across continuations, objects, handlers, and post-return hooks.
///
/// # Errors
/// Returns [`OlangError`] on VM initialization failure.
fn exercise_gc_snapshot_root_scanning() -> OlangResult<()> {
    let mut vm = Vm::new()?;
    let mut snap = vm.snapshot();
    let rec_id = snap.heap.alloc(HeapCell::Record(BTreeMap::new()));
    let cont_id = snap
        .heap
        .alloc(HeapCell::Continuation(CapturedContinuation {
            resumed: false,
            frames: vec![CallFrame {
                unit_idx: 0,
                func_id: 0,
                pc: 0,
                stack_base: 0,
                locals: vec![VmValue::Record(rec_id)],
                captures: Vec::new(),
                post_return: Vec::new(),
            }],
            stack: vec![VmValue::Record(rec_id)],
            handlers: vec![HandlerEntry::Exception {
                frame_depth: 1,
                stack_depth: 0,
                handler_pc: 0,
            }],
        }));
    let sh_u = snap
        .heap
        .alloc(HeapCell::ShallowContinuation(ShallowFiberState::Unstarted(
            VmValue::Record(rec_id),
        )));
    let sh_s = snap
        .heap
        .alloc(HeapCell::ShallowContinuation(ShallowFiberState::Suspended(
            CapturedContinuation {
                resumed: false,
                frames: Vec::new(),
                stack: vec![VmValue::Record(rec_id)],
                handlers: Vec::new(),
            },
        )));
    let sh_c = snap
        .heap
        .alloc(HeapCell::ShallowContinuation(ShallowFiberState::Consumed));
    let obj_val = VmValue::Object {
        class_id: 1,
        oid: 1,
        fields: rec_id,
        methods: BTreeMap::from([(String::from("m"), VmValue::Record(rec_id))]),
    };
    snap.stack.extend([
        obj_val.clone(),
        VmValue::Continuation(cont_id),
        VmValue::ShallowCont(sh_u),
        VmValue::ShallowCont(sh_s),
        VmValue::ShallowCont(sh_c),
        VmValue::Closure {
            unit_idx: 0,
            func_id: 0,
            captures: vec![VmValue::Record(rec_id)],
            applied_args: vec![VmValue::Record(rec_id)],
        },
        VmValue::Builtin {
            name: String::from("+"),
            arity: 2,
            applied_args: vec![VmValue::Record(rec_id)],
        },
    ]);
    populate_gc_handlers_and_hooks(&mut snap, rec_id, cont_id, sh_s, obj_val);
    vm.restore_snapshot(snap);
    vm.collect_garbage(GcCycleKind::FullMajor);
    Ok(())
}

/// Attaches synthetic exception/effect handlers and post-return hooks referencing `rec_id` onto `snap`.
///
/// # Arguments
/// * `snap` - Mutable [`olang_bc::VmState`].
/// * `rec_id` - Referenced [`HeapId`].
/// * `cont_id` - Deep continuation [`HeapId`].
/// * `sh_s` - Shallow continuation [`HeapId`].
/// * `obj_val` - Sample [`VmValue::Object`].
fn populate_gc_handlers_and_hooks(
    snap: &mut olang_bc::VmState,
    rec_id: HeapId,
    cont_id: HeapId,
    sh_s: HeapId,
    obj_val: VmValue,
) {
    snap.handlers.extend([
        HandlerEntry::Exception {
            frame_depth: 0,
            stack_depth: 0,
            handler_pc: 0,
        },
        HandlerEntry::Effect {
            frame_depth: 0,
            stack_depth: 0,
            retc: VmValue::Record(rec_id),
            exnc: VmValue::Record(rec_id),
            effc: VmValue::Record(rec_id),
            style: EffcStyle::Direct2Arg,
        },
        HandlerEntry::ShallowEffect {
            frame_depth: 0,
            stack_depth: 0,
            retc: VmValue::Record(rec_id),
            exnc: VmValue::Record(rec_id),
            effc: VmValue::Record(rec_id),
        },
    ]);
    snap.frames.push(CallFrame {
        unit_idx: 0,
        func_id: 0,
        pc: 0,
        stack_base: 0,
        locals: Vec::new(),
        captures: Vec::new(),
        post_return: vec![
            PostReturnHook::MemoizeLazy(rec_id),
            PostReturnHook::UnwrapEffectResult {
                eff_val: VmValue::Record(rec_id),
                cont_id,
                style: EffcStyle::Direct2Arg,
            },
            PostReturnHook::UnwrapShallowEffectResult {
                eff_val: VmValue::Record(rec_id),
                cont_id: sh_s,
                shallow_clauses: (
                    VmValue::Record(rec_id),
                    VmValue::Record(rec_id),
                    VmValue::Record(rec_id),
                ),
            },
            PostReturnHook::RunObjectInitializers {
                self_obj: obj_val,
                remaining_inits: vec![VmValue::Record(rec_id)],
            },
            PostReturnHook::ApplyRemaining(vec![VmValue::Record(rec_id)]),
            PostReturnHook::TraceExit(String::from("f")),
            PostReturnHook::CompleteEffectBody,
            PostReturnHook::CompleteShallowBody,
        ],
    });
}

/// Covers remaining `debugger.rs` time-travel `goto`, `step_over`/`step_out` breakpoints, object inspection, and condition parser branches.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn debugger_exhaustive_goto_stepping_and_condition_edges() -> OlangResult<()> {
    let src = r#"
let rec work n = if n <= 0 then 0 else 1 + work (n - 1)
let obj = object val f = 42 method get = f end
let r = ref { contents = 5 }
let s = "\"a=b\""
let fn_v x = x
let ans = work 4 + obj#get + !(!r) + String.length s + fn_v 1
"#;
    let unit = compile_source_to_unit(Path::new("dbg.ml"), src, &SemaConfig::default(), None)?;
    let mut dbg = TimeTravelDebugger::new(vec![unit])?;
    check(dbg.history_len() == 0, "history_len at step 0 is 0")?;

    let id1 = dbg.add_conditional_breakpoint(Breakpoint::Function(String::from("work")), None)?;
    let id2 = dbg.add_conditional_breakpoint(Breakpoint::Function(String::from("work")), None)?;
    check(id1 == id2, "duplicate breakpoint reuses id")?;

    let _ = dbg.continue_forward()?;
    let r_bp = dbg.step_over()?;
    check(
        matches!(r_bp, DebugStopReason::BreakpointHit(_)),
        "step_over stops on recursive breakpoint",
    )?;
    check(dbg.history_len() > 0, "history_len > 0 after stepping")?;
    let _ = (
        dbg.backtrace(),
        dbg.select_frame(1),
        dbg.selected_frame_location(),
        dbg.select_frame(0),
    );

    clear_dbg_bps(&mut dbg);
    let _ = dbg.goto_step(0)?;
    dbg.add_breakpoint(Breakpoint::Function(String::from("work")));
    let _ = dbg.continue_forward()?;
    clear_dbg_bps(&mut dbg);
    let _ = (dbg.step_over()?, dbg.step_over()?);

    let _ = dbg.goto_step(0)?;
    dbg.add_breakpoint(Breakpoint::Function(String::from("work")));
    let _ = (dbg.continue_forward()?, dbg.step()?);
    check(
        matches!(dbg.step_out()?, DebugStopReason::BreakpointHit(_)),
        "step_out breakpoint",
    )?;

    clear_dbg_bps(&mut dbg);
    let cur = dbg.current_step();
    let _ = (
        dbg.goto_step(cur.saturating_add(2))?,
        dbg.goto_step(100_000)?,
    );

    let loop_u = compile_source_to_unit(
        Path::new("big.ml"),
        "let rec lp n = if n <= 0 then 0 else lp (n - 1) let z = lp 600",
        &SemaConfig::default(),
        None,
    )?;
    let mut big_dbg = TimeTravelDebugger::new(vec![loop_u])?;
    let _ = big_dbg.continue_forward()?;
    let end_step = big_dbg.current_step();
    let _ = (
        big_dbg.goto_step(10)?,
        big_dbg.goto_step(end_step.saturating_sub(5))?,
    );

    for cmd in ["print .x", "print obj.f", "print ans.nope", "delete #999"] {
        let _ = dbg.execute_command(cmd);
    }
    for bad_cmd in [
        "break ",
        "break fn ",
        "break :10",
        "break fn work if ",
        "break fn fn_v if 1bad = 1",
        "break fn fn_v if a$b = 1",
        "break fn fn_v if )(",
    ] {
        check(
            dbg.execute_command(bad_cmd).is_err(),
            "malformed break errors",
        )?;
    }
    for (idx, cond) in [
        "(1 = 2) || (0xff > 0o10 && 0b101 <= +5 && -5 < 0 && -9223372036854775808 < 0)",
        "((s = \"\\\"a=b\\\"\")) && ('a' <> 'b') && (1 >= 1) && (1 == 1) && (1 != 2)",
        "!ans = 0",
        "!s = 0",
        "fn_v = fn_v",
        "fn_v <> fn_v",
        "5 > 3",
        "3 < 5",
        "unbound_v = 1",
    ]
    .into_iter()
    .enumerate()
    {
        clear_dbg_bps(&mut dbg);
        let _ = dbg.goto_step(0)?;
        let line_no = idx.saturating_add(1);
        let _ = dbg.execute_command(&format!("break fn fn_v if {cond}"))?;
        let _ = dbg.execute_command(&format!("break {line_no} if {cond}"))?;
        let _ = dbg.execute_command("info breakpoints")?;
        let _ = dbg.continue_forward()?;
    }
    Ok(())
}

/// Covers remaining `repl.rs` type-directed formatting, `Obj.magic` fallbacks, custom printers, `#load_rec`/`#show`, and phrase scanner branches.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn repl_typed_printers_directives_and_phrase_scanner_edges() -> OlangResult<()> {
    let mut repl = ReplSession::new()?;
    let fs = InMemoryFs::new();
    for phrase in [
        "type my_rec = { a : int; b : int; c : int };;",
        "type 'a my_var = EmptyV | OneV of 'a | PairV of int * 'a | InlineV of { rx : 'a };;",
        "type priv_t = private int;;",
        "module type MSig = sig val x : int end;;",
        "module MImpl = struct let x = 7 let pp (_ : int) = \"m_pp\" let bad_pp (_ : int) : string = failwith \"boom\" let non_str_pp (_ : int) : string = Obj.magic 42 end;;",
        "({ a = 1; b = 2; c = 3 }, EmptyV, OneV 9, PairV (1, \"hi\"), InlineV { rx = 5 });;",
        "(`Tag0, `Tag1 (1, 2), [||], [|1; 2; 3|], ([] : int list), lazy 42, Iarray.of_list [1; 2]);;",
        "(module MImpl : MSig);;",
        "(Obj.magic 5 : int64);;",
        "(Obj.magic 6 : nativeint);;",
        "(Obj.magic 0 : int * int);;",
        "(Obj.magic 0 : int ref);;",
        "(Obj.magic 0 : int list);;",
        "(Obj.magic (Some 1) : int list);;",
        "(Obj.magic 0 : int array);;",
        "(Obj.magic (Bytes.create 1) : int array);;",
        "(Obj.magic 0 : my_rec);;",
        "(Obj.magic 0 : int my_var);;",
        "Obj.magic (1, 2, 3);;",
        "Obj.magic (Some (1, 2));;",
        "Obj.magic (Some [1; 2]);;",
        "Obj.magic (Some { a = 1; b = 2; c = 3 });;",
        "Obj.magic (Some \"hello\");;",
        "Obj.magic (Some \"hello world\");;",
        "#print_length 1;;",
        "{ a = 1; b = 2; c = 3 };;",
        "[|1; 2; 3|];;",
        "Obj.magic (1, 2, 3);;",
        "#print_depth 0;;",
        "{ a = 1; b = 2; c = 3 };;",
        "[|1; 2|];;",
        "[1; 2];;",
        "ref 9;;",
        "PairV (1, 2);;",
        "`Tag1 3;;",
        "Obj.magic (1, 2);;",
        "Obj.magic (Some 1);;",
        "#print_depth 20;;",
        "#print_length 50;;",
        "let poly_pp (x : 'a my_var) = \"poly_v\" let fmt_fail (_ : Format.formatter) (_ : my_rec) : unit = failwith \"fboom\";;",
        "#install_printer poly_pp;;",
        "#install_printer fmt_fail;;",
        "#install_printer MImpl.bad_pp;;",
        "#install_printer MImpl.non_str_pp;;",
        "(OneV 3, { a = 1; b = 2; c = 3 }, 42, Obj.magic 1);;",
        "#show my_rec;;",
        "#show MImpl;;",
        "#show List;;",
        "#show List.map;;",
    ] {
        let _ = repl.eval_phrase(phrase, &fs)?;
    }
    check(
        repl.eval_phrase("#show nope_sym;;", &fs).is_err(),
        "unknown #show fails",
    )?;

    fs.write_bytes(Path::new("sub/depa.ml"), b"let v = 10\n")?;
    fs.write_bytes(
        Path::new("sub/depb.ml"),
        b"let w = Depa.v + List.length [1]\n",
    )?;
    for f in ["sub/depa.ml", "sub/depb.ml"] {
        let _ = execute_bc_from_env_args(
            &[
                String::from("olangc"),
                String::from("-I"),
                String::from("sub"),
                String::from("-c"),
                String::from(f),
            ],
            "",
            &fs,
        )?;
    }
    let _ = repl.eval_phrase("#load_rec \"sub/depb.ocmo\";;", &fs)?;
    let _ = repl.eval_phrase("#load_rec \"sub/depb.ocmo\";;", &fs)?;
    verify_phrase_splitter_tricky_inputs()
}

/// Verifies `has_toplevel_phrase_terminator` and `split_toplevel_phrases` across nested comments, char literals, and raw strings.
///
/// # Errors
/// Returns [`OlangError`] on assertion mismatch.
fn verify_phrase_splitter_tricky_inputs() -> OlangResult<()> {
    let tricky = "(* outer (* inner ;; *) still comment *) let s = \"a\\\"b;;\" and c1 = '\\n' and c2 = '\\x41' and r = {tag|;;|tag} and x' = 1;; let y = {BAD| + 1;;";
    check(
        split_toplevel_phrases(tricky).len() == 2,
        "split tricky phrases",
    )?;
    for incomplete in [
        "(* unclosed ;;",
        "\"unclosed \\\" ;;",
        "{my_tag| unclosed ;;",
        "let c = '' in c",
        "let c = '\n' in c",
        "let c = '\r' in c",
        "let c = '\\x4",
        "let c = '\\\n",
        "let x = {123|",
        "let x = {",
        "(* outer (* inner ( * *) end *) 1;;",
        "let a = x_ 'a' and b = x_'a' and c = ''a' in a;;",
    ] {
        let _ = (
            has_toplevel_phrase_terminator(incomplete),
            split_toplevel_phrases(incomplete),
        );
    }
    let raw_multi = "let s = {|\n#not_a_directive\n|};;\n#print_depth 10";
    check(
        split_toplevel_phrases(raw_multi).len() == 2,
        "multiline raw string ignores # line",
    )?;
    Ok(())
}

/// Covers shadowed `VmValue::Builtin` primitives in `stdlib_builtins.rs` and `vm.rs` directly via `invoke_callable_value`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn stdlib_shadowed_builtins_direct_dispatch() -> OlangResult<()> {
    let mut vm = Vm::new()?;
    let call_ok =
        |vm: &mut Vm, name: &str, arity: u16, args: Vec<VmValue>| -> OlangResult<VmValue> {
            vm.invoke_callable_value(
                VmValue::Builtin {
                    name: name.to_owned(),
                    arity,
                    applied_args: Vec::new(),
                },
                args,
            )
        };
    for (name, a, b) in [
        ("Int32.sub", VmValue::Int32(9), VmValue::Int32(4)),
        ("Int32.mul", VmValue::Int32(3), VmValue::Int32(4)),
        ("Int32.div", VmValue::Int32(9), VmValue::Int32(2)),
        ("Int32.rem", VmValue::Int32(9), VmValue::Int32(2)),
        ("Int32.logxor", VmValue::Int32(6), VmValue::Int32(3)),
        ("Int32.shift_left", VmValue::Int32(1), VmValue::Int(3)),
        ("Int64.sub", VmValue::Int64(9), VmValue::Int64(4)),
        ("Int64.mul", VmValue::Int64(3), VmValue::Int64(4)),
        ("Int64.div", VmValue::Int64(9), VmValue::Int64(2)),
        ("Int64.rem", VmValue::Int64(9), VmValue::Int64(2)),
        ("Int64.shift_left", VmValue::Int64(1), VmValue::Int(3)),
        ("Float.equal", VmValue::Float(1.5), VmValue::Float(1.5)),
        ("Format.pp_print_bool", VmValue::Int(1), VmValue::Bool(true)),
        (
            "String.contains",
            VmValue::String(String::from("abc")),
            VmValue::Char(b'b'),
        ),
        (
            "String.index_opt",
            VmValue::String(String::from("abc")),
            VmValue::Char(b'b'),
        ),
        (
            "String.index_opt",
            VmValue::String(String::from("abc")),
            VmValue::Char(b'z'),
        ),
        (
            "String.split_on_char",
            VmValue::Char(b','),
            VmValue::String(String::from("a,b")),
        ),
        (
            "String.starts_with",
            VmValue::String(String::from("a")),
            VmValue::String(String::from("ab")),
        ),
        (
            "String.ends_with",
            VmValue::String(String::from("b")),
            VmValue::String(String::from("ab")),
        ),
        (
            "Str.split",
            VmValue::String(String::from(",")),
            VmValue::String(String::from("a,,b")),
        ),
        ("min", VmValue::Int(2), VmValue::Int(5)),
        ("-", VmValue::Int(7), VmValue::Int(3)),
        ("*", VmValue::Int(7), VmValue::Int(3)),
        ("/", VmValue::Int(7), VmValue::Int(3)),
        ("lsl", VmValue::Int(1), VmValue::Int(2)),
        ("**", VmValue::Float(2.0), VmValue::Float(3.0)),
        (
            "^",
            VmValue::String(String::from("a")),
            VmValue::String(String::from("b")),
        ),
    ] {
        let _ = call_ok(&mut vm, name, 2, vec![a, b])?;
    }
    exercise_shadowed_unary_and_container_builtins(&mut vm)
}

/// Exercises unary, 3/4-arg, and edge-case `stdlib_builtins.rs` primitives directly on `vm`.
///
/// # Arguments
/// * `vm` - Active [`Vm`].
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_shadowed_unary_and_container_builtins(vm: &mut Vm) -> OlangResult<()> {
    let call = |vm: &mut Vm, name: &str, arity: u16, args: Vec<VmValue>| {
        vm.invoke_callable_value(
            VmValue::Builtin {
                name: name.to_owned(),
                arity,
                applied_args: Vec::new(),
            },
            args,
        )
    };
    for (name, arg) in [
        ("Int32.of_string", VmValue::String(String::from(" 42 "))),
        ("Int32.of_string_opt", VmValue::String(String::from(" 42 "))),
        ("Int64.to_int32", VmValue::Int64(12)),
        ("Int64.of_string", VmValue::String(String::from(" 42 "))),
        ("Int64.of_string_opt", VmValue::String(String::from(" 42 "))),
        ("Float.neg", VmValue::Float(2.5)),
        ("Int.neg", VmValue::Int(9)),
        ("Unit.to_string", VmValue::Unit),
        (
            "float_of_string_opt",
            VmValue::String(String::from(" 1.25 ")),
        ),
        ("int_of_string", VmValue::String(String::from("99"))),
        ("float_of_int", VmValue::Int(99)),
        ("Printexc.to_string", VmValue::String(String::from("ex"))),
        ("Printexc.backtrace_status", VmValue::Unit),
        ("Printexc.get_backtrace", VmValue::Unit),
        ("caml_rt_fresh_oo_id", VmValue::Unit),
        (
            "String.capitalize_ascii",
            VmValue::String(String::from("hello")),
        ),
        ("String.capitalize_ascii", VmValue::String(String::new())),
        (
            "String.uppercase_ascii",
            VmValue::String(String::from("hi")),
        ),
        (
            "String.lowercase_ascii",
            VmValue::String(String::from("HI")),
        ),
        ("Gc.set", VmValue::Record(HeapId(99999))),
        ("In_channel.close", VmValue::Int(9999)),
        (
            "Filename.remove_extension",
            VmValue::String(String::from("dir./")),
        ),
        (
            "Filename.remove_extension",
            VmValue::String(String::from("dir/.hidden")),
        ),
        ("@", VmValue::Unit),
    ] {
        let _ = call(vm, name, 1, vec![arg])?;
    }
    let _ = call(
        vm,
        "Str.string_match",
        3,
        vec![
            VmValue::String(String::from("ab")),
            VmValue::String(String::from("abcd")),
            VmValue::Int(0),
        ],
    )?;
    let _ = call(
        vm,
        "Str.global_replace",
        3,
        vec![
            VmValue::String(String::from("a")),
            VmValue::String(String::from("x")),
            VmValue::String(String::from("aba")),
        ],
    )?;
    let _ = call(
        vm,
        "caml_rt_hash",
        3,
        vec![VmValue::Int(10), VmValue::Int(100), VmValue::Int(7)],
    )?;
    let _ = call(
        vm,
        "caml_rt_hash",
        4,
        vec![
            VmValue::Int(10),
            VmValue::Int(100),
            VmValue::Int(7),
            VmValue::String(String::from("k")),
        ],
    )?;
    let _ = call(
        vm,
        "Out_channel.output_string",
        2,
        vec![VmValue::Int(9999), VmValue::String(String::from("x"))],
    )?;
    exercise_shadowed_bytes_array_and_lexing(vm)
}

/// Exercises `Bytes.*`, `Array.*`, and `Lexing.*` direct builtin edges on `vm`.
///
/// # Arguments
/// * `vm` - Active [`Vm`].
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_shadowed_bytes_array_and_lexing(vm: &mut Vm) -> OlangResult<()> {
    let call = |vm: &mut Vm, name: &str, arity: u16, args: Vec<VmValue>| {
        vm.invoke_callable_value(
            VmValue::Builtin {
                name: name.to_owned(),
                arity,
                applied_args: Vec::new(),
            },
            args,
        )
    };
    let bs = call(vm, "Bytes.create", 1, vec![VmValue::Int(4)])?;
    let bs2 = call(
        vm,
        "Bytes.make",
        2,
        vec![VmValue::Int(3), VmValue::Char(b'z')],
    )?;
    let _ = call(vm, "Bytes.copy", 1, vec![bs2.clone()])?;
    let _ = call(
        vm,
        "Bytes.sub_string",
        3,
        vec![bs2.clone(), VmValue::Int(1), VmValue::Int(2)],
    )?;
    check(
        call(
            vm,
            "Bytes.make",
            2,
            vec![VmValue::Int(-1), VmValue::Char(b'z')],
        )
        .is_err(),
        "Bytes.make -1",
    )?;
    check(
        call(
            vm,
            "Bytes.sub_string",
            3,
            vec![bs2, VmValue::Int(2), VmValue::Int(9)],
        )
        .is_err(),
        "Bytes.sub_string OOB",
    )?;

    let mut snap = vm.snapshot();
    let arr_id = snap.heap.alloc(HeapCell::Array(vec![
        VmValue::Int(10),
        VmValue::Int(20),
        VmValue::Int(30),
    ]));
    let empty_pos = snap.heap.alloc(HeapCell::Record(BTreeMap::new()));
    let mut lex_m = BTreeMap::new();
    lex_m.insert(String::from("lex_buffer"), bs);
    lex_m.insert(String::from("lex_start_pos"), VmValue::Int(-1));
    lex_m.insert(String::from("lex_curr_pos"), VmValue::Int(2));
    lex_m.insert(String::from("lex_curr_p"), VmValue::Record(empty_pos));
    let lex_id = snap.heap.alloc(HeapCell::Record(lex_m));
    let ba_id = snap.heap.alloc(HeapCell::Bigarray(BigarrayCell {
        dims: vec![1, 1],
        fortran_layout: false,
        data: vec![VmValue::Int(0)],
    }));
    vm.restore_snapshot(snap);

    let arr = VmValue::Array(arr_id);
    let _ = call(vm, "Array.copy", 1, vec![arr.clone()])?;
    let _ = call(
        vm,
        "Array.sub",
        3,
        vec![arr.clone(), VmValue::Int(1), VmValue::Int(2)],
    )?;
    let _ = call(vm, "Array.append", 2, vec![arr.clone(), arr.clone()])?;
    let _ = call(vm, "Array.to_list", 1, vec![arr.clone()])?;
    let _ = call(
        vm,
        "Array.set",
        3,
        vec![arr.clone(), VmValue::Int(0), VmValue::Int(99)],
    )?;
    check(
        call(
            vm,
            "Array.sub",
            3,
            vec![arr.clone(), VmValue::Int(2), VmValue::Int(9)],
        )
        .is_err(),
        "Array.sub OOB",
    )?;
    let _ = call(vm, "Lexing.lexeme", 1, vec![VmValue::Record(lex_id)])?;
    let _ = call(vm, "Lexing.new_line", 1, vec![VmValue::Record(lex_id)])?;
    exercise_remaining_builtin_errors_and_marshal_tuple(vm, arr, VmValue::Array(ba_id))
}

/// Exercises remaining `Hashtbl`, `Weak`, `Bigarray.Genarray`, `Filename.chop_extension`, `In_channel`, `Dynlink`, and `Marshal` tuple branches.
///
/// # Arguments
/// * `vm` - Active [`Vm`].
/// * `non_kv_arr` - Non-pair [`VmValue::Array`] for `Hashtbl` error/skip paths.
/// * `ba_val` - `Bigarray` [`VmValue`] handle.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_remaining_builtin_errors_and_marshal_tuple(
    vm: &mut Vm,
    non_kv_arr: VmValue,
    ba_val: VmValue,
) -> OlangResult<()> {
    let call = |vm: &mut Vm, name: &str, arity: u16, args: Vec<VmValue>| {
        vm.invoke_callable_value(
            VmValue::Builtin {
                name: name.to_owned(),
                arity,
                applied_args: Vec::new(),
            },
            args,
        )
    };
    check(
        call(
            vm,
            "Hashtbl.nope",
            2,
            vec![non_kv_arr.clone(), VmValue::Int(1)],
        )
        .is_err(),
        "unknown Hashtbl",
    )?;
    let _ = call(vm, "Hashtbl.find_opt", 2, vec![non_kv_arr, VmValue::Int(1)])?;
    let tbl = call(vm, "Hashtbl.create", 1, vec![VmValue::Int(4)])?;
    let clos = VmValue::Builtin {
        name: String::from("%identity"),
        arity: 1,
        applied_args: Vec::new(),
    };
    let _ = call(
        vm,
        "Hashtbl.add",
        3,
        vec![tbl.clone(), clos.clone(), VmValue::Int(1)],
    )?;
    check(
        call(vm, "Hashtbl.find_opt", 2, vec![tbl, clos]).is_err(),
        "Hashtbl closure key compare error",
    )?;

    check(
        call(
            vm,
            "Bigarray.Genarray.get",
            2,
            vec![ba_val, VmValue::Int(0)],
        )
        .is_err(),
        "Genarray non-array coords",
    )?;
    let wk = call(vm, "Weak.create", 1, vec![VmValue::Int(2)])?;
    let other_v = VmValue::Variant {
        tag: String::from("Other"),
        payload: Some(Box::new(VmValue::Int(1))),
    };
    let _ = call(vm, "Weak.set", 3, vec![wk, VmValue::Int(0), other_v])?;
    exercise_chop_open_dynlink_and_marshal_tuple(vm)
}

/// Exercises `Filename.chop_extension`, `In_channel.open_text`, `Dynlink.loadfile` errors and `Marshal` tuple roundtrip.
///
/// # Arguments
/// * `vm` - Active [`Vm`].
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_chop_open_dynlink_and_marshal_tuple(vm: &mut Vm) -> OlangResult<()> {
    let call = |vm: &mut Vm, name: &str, arity: u16, args: Vec<VmValue>| {
        vm.invoke_callable_value(
            VmValue::Builtin {
                name: name.to_owned(),
                arity,
                applied_args: Vec::new(),
            },
            args,
        )
    };
    check(
        call(
            vm,
            "Filename.chop_extension",
            1,
            vec![VmValue::String(String::from("no_ext"))],
        )
        .is_err(),
        "chop_extension",
    )?;
    check(
        call(
            vm,
            "In_channel.open_text",
            1,
            vec![VmValue::String(String::from(
                "/nonexistent_olang_bc_test_dir_zzz/f",
            ))],
        )
        .is_err(),
        "open_text fail",
    )?;
    check(
        call(
            vm,
            "Dynlink.loadfile",
            1,
            vec![VmValue::String(String::from(
                "/nonexistent_olang_bc_test_dir_zzz/p.ocmo",
            ))],
        )
        .is_err(),
        "Dynlink missing",
    )?;

    let m_tup = call(
        vm,
        "Marshal.to_string",
        2,
        vec![
            VmValue::Tuple(vec![VmValue::Int(7), VmValue::String(String::from("ok"))]),
            VmValue::Variant {
                tag: String::from("[]"),
                payload: None,
            },
        ],
    )?;
    let dec = call(vm, "Marshal.from_string", 2, vec![m_tup, VmValue::Int(0)])?;
    check(
        dec == VmValue::Tuple(vec![VmValue::Int(7), VmValue::String(String::from("ok"))]),
        "Marshal tuple roundtrip",
    )
}

/// Covers remaining `debugger.rs` (`step_over` return-from-frame, command/parser errors) and `repl.rs`
/// (warnings, labeled tuples, `floatarray`, `Obj.magic` fallbacks, `Some (Some 1)`, `r.pp` printer, `#require` & `#load_rec` dependency graph edges).
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn debugger_and_repl_remaining_edges() -> OlangResult<()> {
    let dbg_src = "let f x = x + 1\nlet y = f 10\n";
    let u = compile_source_to_unit(Path::new("d2.ml"), dbg_src, &SemaConfig::default(), None)?;
    let mut dbg = TimeTravelDebugger::new(vec![u])?;
    dbg.add_breakpoint(Breakpoint::Function(String::from("f")));
    let _ = dbg.continue_forward()?;
    clear_dbg_bps(&mut dbg);
    while dbg.backtrace().len() > 1 {
        let _ = dbg.step_over()?;
    }
    let _ = dbg.goto_step(0)?;
    dbg.add_breakpoint(Breakpoint::Function(String::from("f")));
    let _ = dbg.continue_forward()?;
    clear_dbg_bps(&mut dbg);
    while dbg.backtrace().len() > 1 {
        let prev_step = dbg.current_step();
        let _ = dbg.step()?;
        if dbg.backtrace().len() > 1 && dbg.current_step() > prev_step {
            let _ = dbg.step_over()?;
            break;
        }
    }
    let _ = dbg.goto_step(0)?;
    let _ = dbg.step()?;
    let _ = dbg.execute_command("frame")?;
    let _ = dbg.execute_command("frame 0")?;
    let _ = dbg.execute_command("delete #notnum");
    for bad in [
        "frame nope",
        "break fn",
        "break 1 if ( )",
        "break 1 if ((1 = 1)",
        "break 1 if 1 >> 2",
        "break 1 if 'ab' = 'a'",
        "break 1 if !",
    ] {
        check(
            dbg.execute_command(bad).is_err(),
            "expected debugger command error",
        )?;
    }
    exercise_repl_remaining_typed_and_load_rec_edges()
}

/// Exercises remaining `repl.rs` warnings, labeled tuples, `floatarray`, `Open` types, `Obj.magic` edges, `r.pp` printer, and `#load_rec` graph branches.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_repl_remaining_typed_and_load_rec_edges() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    fs.write_bytes(Path::new("pkgdir/rq.ml"), b"let v = 1\n")?;
    let _ = execute_bc_from_env_args(
        &[
            String::from("olangc"),
            String::from("-c"),
            String::from("pkgdir/rq.ml"),
        ],
        "",
        &fs,
    )?;
    let badcons_u = BytecodeUnit {
        unit_name: String::from("Badcons"),
        source_file: String::from("badcons.ml"),
        canonical_signature: String::from("val c1 : int\nval c3 : int\nval cnil : int\n"),
        assumptions: Vec::new(),
        exports: Vec::new(),
        constants: vec![
            BcConst::String(String::from("::")),
            BcConst::Int(5),
            BcConst::String(String::from("c1")),
            BcConst::String(String::from("c3")),
            BcConst::String(String::from("[]")),
            BcConst::String(String::from("cnil")),
        ],
        functions: vec![BcFunction {
            name: String::from("__init"),
            arity: 0,
            code: vec![
                Instr::Const(1),
                Instr::MakeVariantUnary(0),
                Instr::StoreGlobal(2),
                Instr::Const(1),
                Instr::Const(1),
                Instr::Const(1),
                Instr::MakeTuple(3),
                Instr::MakeVariantUnary(0),
                Instr::StoreGlobal(3),
                Instr::Const(1),
                Instr::MakeVariantUnary(4),
                Instr::StoreGlobal(5),
                Instr::Const(1),
                Instr::Return,
            ],
            line_table: vec![1; 14],
            patterns: Vec::new(),
            local_names: Vec::new(),
        }],
    };
    fs.write_bytes(Path::new("badcons.ocmo"), &badcons_u.encode_ocmo_bytes())?;
    let mut repl = ReplSession::new()?;
    let _ = repl.eval_phrase("#require \"badcons.ocmo\";;", &fs)?;
    let _ = repl.eval_phrase("#require \"pkgdir/rq.ocmo\";;", &fs)?;
    let _ = repl.eval_phrase("#warnings \"+26\";;", &fs)?;
    for p in [
        "let warn_fn () = let unused_v = 1 in 2;;",
        "(~x:1, ~y:2);;",
        "Float.Array.create 2;;",
        "(Obj.magic 7 : int32);;",
        "(Obj.magic (Bigarray.Array1.create Bigarray.int Bigarray.c_layout 2) : int array);;",
        "type open_t = ..;;",
        "type open_t += OpenC;;",
        "OpenC;;",
        "type rec_a = { fa : int };;",
        "(Obj.magic (ref 1) : rec_a);;",
        "(Obj.magic { fa = 1 } : int ref);;",
        "(Obj.magic None : int list);;",
        "type var_n = NullC;;",
        "type var_p = NullC of int | OtherC of int;;",
        "(Obj.magic (NullC 5) : var_n);;",
        "(Obj.magic (OtherC 5) : var_n);;",
        "(Obj.magic Badcons.c1 : int list);;",
        "(Obj.magic Badcons.c3 : int list);;",
        "(Obj.magic Badcons.cnil : int list);;",
        "Obj.magic [1; 2];;",
        "Obj.magic Badcons.cnil;;",
        "Some (Some 1);;",
        "`Wrap (`Inner 1);;",
        "Obj.magic (Some (Some 1));;",
        "type pp_holder = { pp : int -> string };;",
        "let holder_r = { pp = (fun _ -> \"r_pp\") };;",
        "#install_printer holder_r.pp;;",
        "42;;",
    ] {
        let _ = repl.eval_phrase(p, &fs)?;
    }
    check(
        repl.eval_phrase("#install_printer (+);;", &fs).is_err(),
        "int->int->int rejected",
    )?;
    exercise_repl_load_rec_cycle_and_archive(&mut repl, &fs)
}

/// Exercises `#load_rec` across archive batches, cyclic module assumptions, `shared_globals`, and missing dependencies.
///
/// # Arguments
/// * `repl` - Active [`ReplSession`] with `pkgdir` already in `include_dirs`.
/// * `fs` - [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_repl_load_rec_cycle_and_archive(
    repl: &mut ReplSession,
    fs: &InMemoryFs,
) -> OlangResult<()> {
    let mut u_top = compile_source_to_unit(
        Path::new("top_lr.ml"),
        "let z = 1",
        &SemaConfig::default(),
        None,
    )?;
    let mut unit_alpha = compile_source_to_unit(
        Path::new("cyca.ml"),
        "let a = 1",
        &SemaConfig::default(),
        None,
    )?;
    let mut unit_beta = compile_source_to_unit(
        Path::new("cycb.ml"),
        "let b = 2",
        &SemaConfig::default(),
        None,
    )?;
    unit_alpha.assumptions.push((String::from("Cycb"), [0; 32]));
    unit_beta.assumptions.push((String::from("Cyca"), [0; 32]));
    u_top.assumptions.extend([
        (String::from("List"), [0; 32]),
        (String::from("MissingGhost"), [0; 32]),
        (String::from("Cyca"), [0; 32]),
    ]);
    fs.write_bytes(
        Path::new("pkgdir/cyca.ocmo"),
        &unit_alpha.encode_ocmo_bytes(),
    )?;
    fs.write_bytes(
        Path::new("pkgdir/cycb.ocmo"),
        &unit_beta.encode_ocmo_bytes(),
    )?;
    fs.write_bytes(Path::new("top_lr.ocmo"), &u_top.encode_ocmo_bytes())?;
    let cma_bytes = olang_bc::BytecodeArtifact::Archive(vec![unit_alpha, unit_beta]).encode_bytes();
    fs.write_bytes(Path::new("batch.ocma"), &cma_bytes)?;

    let mut repl2 = ReplSession::new()?;
    let _ = repl2.eval_phrase("#load_rec \"batch.ocma\";;", fs)?;
    let _ = repl.eval_phrase("#load_rec \"top_lr.ocmo\";;", fs)?;
    Ok(())
}
