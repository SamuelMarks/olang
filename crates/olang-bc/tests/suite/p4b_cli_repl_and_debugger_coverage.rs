// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `ocamlc` CLI personas/flags, interactive TTY REPL directives, and 10k-step periodic-checkpoint time-travel debugger.

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::time::Instant;

use olang_bc::{
    BcArtifactStyle, BcBinAnnotMode, BcCommand, BcCompileOptions, BcCustomRuntimeMode,
    BcDebugInfoMode, BcInputSyntax, BcLinkAllMode, BcPattern, Breakpoint, CHECKPOINT_INTERVAL,
    DEFAULT_REPL_PRINT_DEPTH, DEFAULT_REPL_PRINT_LENGTH, DEFAULT_STDLIB_WHERE, DebugCommandOutcome,
    DebugStopReason, OCAML_STD_VERSION_NUM, ReplSession, TimeTravelDebugger,
    check_bc_implementation_with_opens, check_bc_interface_with_opens, compile_source_to_unit,
    compile_source_to_unit_with_opens, execute_bc_command, execute_bc_command_with_tty,
    execute_bc_from_env_args, execute_bc_from_env_args_with_tty, has_toplevel_phrase_terminator,
    read_interactive_phrase, run_interactive_debug_tty, run_interactive_repl_tty,
    split_toplevel_phrases,
};
use olang_error::OlangResult;
use olang_ports::{
    fs::{FsPort, InMemoryFs},
    tty::{PhraseReadOutcome, ScriptedTtyDouble, StdioTtyAdapter, TtyReadlinePort},
};
use olang_sema::SemaConfig;

use crate::ensure;

/// Verifies `ocamlc`, `ocamlrun`, `ocaml`, and `ocamldebug` CLI personas and compiler flags.
///
/// Covers `.cmo`/`.cma`/`.cmi`/`.cmt`/`.cmti` emission, `-H`, `-open`, `-no-alias-deps`,
/// `-bin-annot`, `-w`, `-warn-error`, `--cookie`, `-impl`, `-intf`, `-config`, and `[@@deriving]`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn ocamlc_cli_personas_flags_bin_annot_and_deriving() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    // 1. Info flags: -vnum, -where, -config, -config-var.
    let vnum = execute_bc_from_env_args(&[String::from("ocamlc"), String::from("-vnum")], "", &fs)?;
    ensure(
        vnum.stdout.trim() == OCAML_STD_VERSION_NUM,
        "-vnum == 5.5.2",
    )?;
    let wh = execute_bc_from_env_args(
        &[String::from("ocamlc.opt"), String::from("-where")],
        "",
        &fs,
    )?;
    ensure(wh.stdout.trim() == DEFAULT_STDLIB_WHERE, "-where path")?;
    let cfg_out = execute_bc_from_env_args(
        &[String::from("ocamlc.byte"), String::from("-config")],
        "",
        &fs,
    )?;
    ensure(
        cfg_out.stdout.contains("architecture: bytecode"),
        "-config table",
    )?;
    let cvar = execute_bc_from_env_args(
        &[
            String::from("ocamlc"),
            String::from("-config-var"),
            String::from("os_type"),
        ],
        "",
        &fs,
    )?;
    ensure(cvar.stdout.trim() == "Unix", "-config-var os_type")?;
    ensure(
        execute_bc_from_env_args(
            &[
                String::from("ocamlc"),
                String::from("-config-var"),
                String::from("nope"),
            ],
            "",
            &fs,
        )
        .is_err(),
        "unknown -config-var fails",
    )?;

    // 2. Hidden -H dir + visible -I dir + -open + -bin-annot + standard .cmi/.cmo/.cma/.cmt/.cmti!
    fs.write_bytes(Path::new("hid/htypes.mli"), b"type hidden_t = int\n")?;
    let _ = execute_bc_from_env_args(
        &[
            String::from("ocamlc"),
            String::from("-c"),
            String::from("-bin-annot"),
            String::from("hid/htypes.mli"),
        ],
        "",
        &fs,
    )?;
    ensure(
        fs.exists(Path::new("hid/htypes.cmi")) && fs.exists(Path::new("hid/htypes.cmti")),
        "ocamlc -c -bin-annot emitted .cmi and .cmti",
    )?;

    fs.write_bytes(
        Path::new("vis/api.mli"),
        b"val make_h : int -> Htypes.hidden_t\n",
    )?;
    fs.write_bytes(Path::new("vis/api.ml"), b"let make_h x = x + 1\n")?;
    let _ = execute_bc_from_env_args(
        &[
            String::from("ocamlc"),
            String::from("-c"),
            String::from("-I"),
            String::from("hid"),
            String::from("-I"),
            String::from("vis"),
            String::from("-bin-annot"),
            String::from("vis/api.mli"),
            String::from("vis/api.ml"),
        ],
        "",
        &fs,
    )?;
    ensure(
        fs.exists(Path::new("vis/api.cmo")) && fs.exists(Path::new("vis/api.cmt")),
        "ocamlc -c emitted .cmo and .cmt",
    )?;
    verify_ocamlc_cma_link_and_run(&fs)?;
    verify_cli_additional_modes_and_errors(&fs)
}

/// Archives `vis/api.cmo` into `vis/api.cma`, links `client.byte` with `-H`, `-open`, and `[@@deriving]`, and runs via `ocamlrun.opt`.
///
/// # Arguments
/// * `fs` - Shared [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_ocamlc_cma_link_and_run(fs: &InMemoryFs) -> OlangResult<()> {
    let _ = execute_bc_from_env_args(
        &[
            String::from("ocamlc"),
            String::from("-a"),
            String::from("-g"),
            String::from("-linkall"),
            String::from("-o"),
            String::from("vis/api.cma"),
            String::from("vis/api.cmo"),
        ],
        "",
        fs,
    )?;
    fs.write_bytes(
        Path::new("client.src"),
        b"type color = Red | Blue [@@deriving eq, ord]\nlet () = printf \"%d:%b:%s\\n\" (Api.make_h 41) (equal_color Red Red) Sys.argv.(1)\n",
    )?;
    let _ = execute_bc_from_env_args(
        &[
            String::from("ocamlc"),
            String::from("-H"),
            String::from("hid"),
            String::from("-I"),
            String::from("vis"),
            String::from("-I"),
            String::from("+stdlib"),
            String::from("-I"),
            String::from("+unix"),
            String::from("-open"),
            String::from("Printf"),
            String::from("-no-alias-deps"),
            String::from("-custom"),
            String::from("-w"),
            String::from("-26"),
            String::from("-warn-error"),
            String::from("-a"),
            String::from("--cookie"),
            String::from("library-name=\"demo\""),
            String::from("-dllib"),
            String::from("-lunix"),
            String::from("-dllpath"),
            String::from("vis"),
            String::from("-o"),
            String::from("client.byte"),
            String::from("vis/api.cma"),
            String::from("-impl"),
            String::from("client.src"),
        ],
        "",
        fs,
    )?;
    let run_out = execute_bc_from_env_args(
        &[
            String::from("ocamlrun.opt"),
            String::from("-dllpath"),
            String::from("vis"),
            String::from("-dllib"),
            String::from("-lunix"),
            String::from("client.byte"),
            String::from("arg_ok"),
        ],
        "",
        fs,
    )?;
    ensure(
        run_out.stdout == "42:true:arg_ok\n",
        "ocamlc + ocamlrun.opt with -H, -open, [@@deriving], .cma, and Sys.argv",
    )
}

/// Covers `-intf`, default `library.cma`, `.mli` in link mode, `olangc -bin-annot` (`.ocmt`), and CLI error guards.
///
/// # Arguments
/// * `fs` - Shared [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_cli_additional_modes_and_errors(fs: &InMemoryFs) -> OlangResult<()> {
    fs.write_bytes(Path::new("raw_sig.sig"), b"val z : int\n")?;
    let _ = execute_bc_from_env_args(
        &[
            String::from("olangc"),
            String::from("-c"),
            String::from("-bin-annot"),
            String::from("-o"),
            String::from("raw_sig.ocmi"),
            String::from("-intf"),
            String::from("raw_sig.sig"),
        ],
        "",
        fs,
    )?;
    ensure(
        fs.exists(Path::new("raw_sig.ocmt")),
        "olangc -bin-annot .ocmt",
    )?;

    fs.write_bytes(Path::new("pair_m.mli"), b"val v : int\n")?;
    fs.write_bytes(Path::new("pair_m.ml"), b"let v = 5\n")?;
    let _ = execute_bc_from_env_args(
        &[
            String::from("ocamlc"),
            String::from("-a"),
            String::from("-bin-annot"),
            String::from("pair_m.mli"),
            String::from("pair_m.ml"),
        ],
        "",
        fs,
    )?;
    ensure(
        fs.exists(Path::new("library.cma")),
        "default library.cma emitted",
    )?;

    // Exercise direct APIs with explicit opens & non-matching explicit_inputs fallback.
    let _ = check_bc_interface_with_opens(
        Path::new("t.mli"),
        "val s : string\n",
        &SemaConfig::default(),
        &[String::from("Printf")],
        Some(fs),
    )?;
    let _ = check_bc_implementation_with_opens(
        Path::new("t.ml"),
        "let s = sprintf \"%d\" 1\n",
        &SemaConfig::default(),
        &[String::from("Printf")],
        Some(fs),
    )?;
    let _ = compile_source_to_unit_with_opens(
        Path::new("t.ml"),
        "let s = sprintf \"%d\" 1\n",
        &SemaConfig::default(),
        &[String::from("Printf")],
        Some(fs),
    )?;
    let manual_cmd = BcCommand::Compile {
        mode: olang_bc::CompileLinkMode::CompileOnly,
        include_dirs: Vec::new(),
        output: None,
        inputs: vec![PathBuf::from("pair_m.ml")],
        options: BcCompileOptions {
            artifact_style: BcArtifactStyle::OlangCleanRoom,
            bin_annot: BcBinAnnotMode::EmitBinAnnot,
            debug_info: BcDebugInfoMode::WithDebugSymbols,
            link_all: BcLinkAllMode::LinkAll,
            custom_runtime: BcCustomRuntimeMode::CustomRuntime,
            explicit_inputs: Vec::new(),
            ..BcCompileOptions::default()
        },
    };
    let _ = execute_bc_command(&manual_cmd, "", fs)?;
    let _ = execute_bc_command_with_tty(&BcCommand::ShowVersion, "", None, fs)?;
    let _ = (
        BcInputSyntax::default(),
        BcPattern::Wildcard,
        DebugCommandOutcome::Quit,
    );

    for bad_args in [
        vec!["ocamlc", "--cookie", "no_equals", "pair_m.ml"],
        vec!["ocamlc", "--cookie", "=empty_key", "pair_m.ml"],
        vec!["ocamlc", "-config-var"],
        vec!["olang-bc", "bogus_sub"],
    ] {
        let owned: Vec<String> = bad_args.into_iter().map(str::to_owned).collect();
        ensure(
            execute_bc_from_env_args(&owned, "", fs).is_err(),
            "CLI error guard",
        )?;
    }
    Ok(())
}

/// Verifies interactive TTY `olang-repl` / `ocaml`, custom printers, directives, and phrase splitting.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn interactive_tty_repl_printers_directives_and_phrase_splitter() -> OlangResult<()> {
    let fs = setup_repl_test_fs_and_verify_splitter()?;

    // Interactive ScriptedTtyDouble session testing continuation prompts, error recovery, printers, and directives!
    let mut tty = ScriptedTtyDouble::from_lines([
        "let x =",
        "  let semi = ';' and raw = {|;;|} in",
        "  if semi = ';' && String.length raw = 2 then 40 else 0;;",
        "1 + \"type_error_recovers\";;",
        "raise Not_found;;",
        "#mod_use \"secret_mod.ml\"",
        "#mod_use \"plain_mod.ml\"",
        "Secret_mod.make 3;;",
        "(ref 9, 4l, 5L, 6n, object method m = 1 end);;",
        "type money = USD of int;;",
        "let pp_money (USD c) = Printf.sprintf \"$%d\" c;;",
        "#install_printer pp_money",
        "USD 25;;",
        "let pp_fmt fmt (USD c) = Format.fprintf fmt \"USD(%d)\" c;;",
        "#install_printer pp_fmt",
        "USD 99;;",
        "#remove_printer pp_fmt",
        "USD 25;;",
        "#print_depth 1",
        "#print_length 2",
        "[1; 2; 3; 4];;",
        "((1, 2), [|10; 20; 30|], ref (1, 2));;",
        "#print_depth 50",
        "#print_length 100",
        "#directory \"lib\"",
        "#load_rec \"dep_top.cmo\"",
        "Dep_top.top_v + Plain_mod.p;;",
        "#require \"unix\"",
        "#require \"dep_base\"",
        "#warnings \"-26\"",
        "#warn_error \"-a\"",
        "#quit",
    ]);
    let exec = execute_bc_from_env_args_with_tty(
        &[
            String::from("ocaml"),
            String::from("-open"),
            String::from("Fun"),
        ],
        "",
        Some(&mut tty),
        &fs,
    )?;
    ensure(
        tty.observed_prompts().first().map(String::as_str) == Some("# ")
            && tty.observed_prompts().get(1).map(String::as_str) == Some("  ")
            && !tty.history().is_empty(),
        "interactive REPL emitted '# ' and '  ' continuation prompts and recorded history",
    )?;
    ensure(
        exec.stderr.lines().count() == 2,
        &format!(
            "interactive REPL caught compile & runtime errors on stderr and kept running (got {} lines: {:?})",
            exec.stderr.lines().count(),
            exec.stderr
        ),
    )?;
    ensure(
        exec.stdout.contains("<abstr>")
            && exec.stdout.contains("{contents = 9}")
            && exec.stdout.contains("4l")
            && exec.stdout.contains("5L")
            && exec.stdout.contains("6n")
            && exec.stdout.contains("<obj>")
            && exec.stdout.contains("$25")
            && exec.stdout.contains("USD(99)")
            && exec.stdout.contains("[1; 2; ...]")
            && exec.stdout.contains("119"),
        "type-directed printing (<abstr>, ref, l/L/n, <obj>, printers, print_depth/length, #mod_use, #load_rec)",
    )?;

    verify_repl_edge_and_error_branches(&fs)
}

/// Verifies character-literal / raw-string phrase splitting and seeds `#mod_use` / `#load_rec` fixtures.
///
/// # Returns
/// Populated [`InMemoryFs`] containing compiled `.cmo`/`.cmi` fixtures.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn setup_repl_test_fs_and_verify_splitter() -> OlangResult<InMemoryFs> {
    let tricky = "let c1 = ';';;\nlet c2 = '\\'';;\nlet s = {|a;;b|} and t = {ext|x;;y|ext};;\nlet f x' = x';;\n";
    let chunks = split_toplevel_phrases(tricky);
    ensure(
        chunks.len() == 4
            && has_toplevel_phrase_terminator("let c = ';';;")
            && !has_toplevel_phrase_terminator("let c = ';'"),
        "phrase splitter handles ';' char literals, primed idents, and raw strings",
    )?;

    let fs = InMemoryFs::new();
    fs.write_bytes(
        Path::new("secret_mod.mli"),
        b"type t\nval make : int -> t\n",
    )?;
    fs.write_bytes(
        Path::new("secret_mod.ml"),
        b"type t = int\nlet make n = n * 10\n",
    )?;
    fs.write_bytes(Path::new("plain_mod.ml"), b"let p = 77\n")?;
    fs.write_bytes(Path::new("lib/dep_base.ml"), b"let base_v = 12\n")?;
    fs.write_bytes(
        Path::new("lib/dep_top.ml"),
        b"let top_v = Dep_base.base_v + 30\n",
    )?;
    let _ = execute_bc_from_env_args(
        &[
            String::from("ocamlc"),
            String::from("-c"),
            String::from("-I"),
            String::from("lib"),
            String::from("lib/dep_base.ml"),
            String::from("lib/dep_top.ml"),
        ],
        "",
        &fs,
    )?;
    Ok(fs)
}

/// Covers `StdioTtyAdapter`, script `Sys.argv`, `#ppx` error, `#install_printer`/`#remove_printer` errors, and EOF handling.
///
/// # Arguments
/// * `fs` - Shared [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_repl_edge_and_error_branches(fs: &InMemoryFs) -> OlangResult<()> {
    // Stream-backed StdioTtyAdapter reaching EOF with un-terminated tail phrase.
    let reader = Cursor::new(b"   \n40 + 2".to_vec());
    let writer: Vec<u8> = Vec::new();
    let mut stdio_tty = StdioTtyAdapter::from_streams(reader, writer);
    let mut session = ReplSession::new()?;
    ensure(
        session.print_depth() == DEFAULT_REPL_PRINT_DEPTH
            && session.print_length() == DEFAULT_REPL_PRINT_LENGTH,
        "default print limits",
    )?;
    let out = run_interactive_repl_tty(&mut session, &mut stdio_tty, fs)?;
    ensure(out.stdout.contains("42"), "EOF flushes trailing phrase")?;
    ensure(
        read_interactive_phrase(&mut stdio_tty, "# ", "  ")? == PhraseReadOutcome::EndOfInput,
        "clean EndOfInput on empty EOF",
    )?;

    // Injected TTY I/O error propagates cleanly.
    let mut err_tty = ScriptedTtyDouble::default();
    err_tty.inject_io_error("simulated disconnect");
    ensure(
        run_interactive_repl_tty(&mut session, &mut err_tty, fs).is_err(),
        "TTY I/O failure propagated",
    )?;

    // Script mode with trailing Sys.argv arguments.
    fs.write_bytes(Path::new("arg_s.ml"), b"Sys.argv.(1);;\n")?;
    let s_exec = execute_bc_from_env_args(
        &[
            String::from("ocaml"),
            String::from("arg_s.ml"),
            String::from("hello_arg"),
        ],
        "",
        fs,
    )?;
    ensure(
        s_exec.stdout.contains("\"hello_arg\""),
        "ocaml script.ml forwards Sys.argv",
    )?;

    // Error guards on new REPL directives and add_open_module.
    ensure(
        session.add_open_module("Nonexistent_mod_xyz", fs).is_err(),
        "bad -open module",
    )?;
    let _ = session.eval_phrase("let not_a_printer = 5;; let bad_arity (x : int) = x", fs)?;
    let _ = session.eval_phrase("class demo_c = object method m = 1 end", fs)?;
    let _ = session.eval_phrase("#show demo_c", fs)?;
    for bad in [
        "#install_printer",
        "#install_printer unbound_pp",
        "#install_printer not_a_printer",
        "#install_printer bad_arity",
        "#remove_printer",
        "#remove_printer not_installed_pp",
        "#print_depth nan",
        "#print_length -1",
        "#require \"missing_pkg_xyz\"",
    ] {
        ensure(
            session.eval_phrase(bad, fs).is_err(),
            "expected REPL directive error",
        )?;
    }
    let _ = session.eval_phrase("#ppx \"nonexistent_ppx_binary_xyz\"", fs)?;
    ensure(
        session.eval_phrase("1 + 1", fs).is_err(),
        "failing #ppx command surfaces error",
    )?;
    Ok(())
}

/// Verifies scalable `Arc`-COW periodic-checkpoint [`TimeTravelDebugger`] navigation and conditions.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn periodic_checkpoint_debugger_goto_next_finish_frames_and_conditions() -> OlangResult<()> {
    // 1. Multi-unit step-0 tracing: breakpoint inside dependency module fires from step 0!
    let dep_src = "let dep_helper x = x * 10\nlet dep_init = dep_helper 4\n";
    let main_src = r"
module M = struct let count = 15 end
let flag = ref false
let inner a =
  let doubled = a * 2 in
  doubled + 1
let outer y =
  if y > 10 then flag := true;
  let mid = inner y in
  mid + M.count
let ans = outer 5 + outer 20
";
    let dep_u = compile_source_to_unit(Path::new("dep.ml"), dep_src, &SemaConfig::default(), None)?;
    let main_u =
        compile_source_to_unit(Path::new("main.ml"), main_src, &SemaConfig::default(), None)?;
    let mut dbg = TimeTravelDebugger::new(vec![dep_u, main_u])?;
    ensure(
        dbg.checkpoint_interval() == CHECKPOINT_INTERVAL
            && dbg.current_step() == 0
            && dbg.checkpoint_count() == 1,
        "initial checkpoint 0 recorded",
    )?;
    dbg.set_checkpoint_interval(8);
    dbg.set_max_history(4);

    // Break inside `dep_helper` in `dep.ml` — fires right during dependency unit 0 initialization!
    let _ = dbg.execute_command("break fn dep_helper")?;
    let dep_hit = dbg.continue_forward()?;
    ensure(
        dep_hit == DebugStopReason::BreakpointHit(Breakpoint::Function(String::from("dep_helper")))
            && dbg.inspect_locals().get("x").map(String::as_str) == Some("4"),
        "dependency unit initializer traced from step 0",
    )?;
    let step_at_dep = dbg.current_step();

    // Conditional breakpoint on `outer`: only stop when `(y >= 20 && M.count = 15) || !flag`!
    let _ = dbg.execute_command("info breakpoints")?;
    let _ = dbg.execute_command("delete #1")?;
    ensure(
        dbg.format_breakpoints_info() == "No breakpoints.",
        "delete #1 cleared breakpoints",
    )?;
    let _ = dbg.execute_command(
        "break fn outer if (y >= 20 && M.count = 15 && not (!flag)) || y == 999",
    )?;
    let info_txt = dbg.format_breakpoints_info();
    ensure(
        info_txt.contains("#2") && info_txt.contains("if"),
        "info b shows condition",
    )?;

    // Continue skips `outer 5` (y=5, !flag=false) and stops on `outer 20`!
    let cond_hit = dbg.continue_forward()?;
    ensure(
        cond_hit == DebugStopReason::BreakpointHit(Breakpoint::Function(String::from("outer")))
            && dbg.inspect_locals().get("y").map(String::as_str) == Some("20"),
        "conditional breakpoint skipped y=5 and triggered at y=20",
    )?;

    verify_debugger_frames_finish_and_goto(&mut dbg, step_at_dep)?;
    verify_debugger_10k_replay_cond_ops_and_tty()
}

/// Exercises `up`, `down`, `frame`, `finish`, `next`, checkpoint thinning, and `goto` on `dbg`.
///
/// # Arguments
/// * `dbg` - Active [`TimeTravelDebugger`] paused at `outer 20`.
/// * `step_at_dep` - Recorded historical step inside `dep_helper`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_debugger_frames_finish_and_goto(
    dbg: &mut TimeTravelDebugger,
    step_at_dep: u64,
) -> OlangResult<()> {
    let _ = dbg.execute_command("break fn inner")?;
    let _ = dbg.continue_forward()?;
    ensure(dbg.selected_frame() == 0, "selected_frame starts at 0")?;
    let _ = dbg.execute_command("up")?;
    ensure(
        dbg.selected_frame() == 1
            && dbg.inspect_locals().get("y").map(String::as_str) == Some("20"),
        "up selects caller frame 'outer' with y=20",
    )?;
    let _ = dbg.execute_command("bt")?;
    let _ = dbg.execute_command("frame")?;
    let _ = dbg.execute_command("down")?;
    ensure(dbg.selected_frame() == 0, "down returns to frame #0")?;
    let _ = dbg.execute_command("frame 1")?;
    let _ = dbg.execute_command("frame 0")?;

    let _ = dbg.execute_command("finish")?;
    let _ = dbg.execute_command("next")?;
    let _ = dbg.continue_forward()?;
    let end_step = dbg.current_step();
    ensure(
        dbg.checkpoint_count() <= 4 && end_step > step_at_dep,
        "periodic checkpoints thinned to max_history=4",
    )?;

    let _ = dbg.execute_command(&format!("goto {step_at_dep}"))?;
    ensure(
        dbg.current_step() == step_at_dep
            && dbg.inspect_locals().get("x").map(String::as_str) == Some("4"),
        "goto restored exact historical step via checkpoint replay",
    )?;
    let _ = dbg.execute_command(&format!("goto {end_step}"))?;
    ensure(
        matches!(dbg.stop_reason(), DebugStopReason::Finished(_)),
        "goto forward reaches end",
    )?;
    let g0 = dbg.goto_step(0)?;
    ensure(
        g0 == DebugStopReason::BeginningOfHistory
            && dbg.current_step() == 0
            && dbg.history_len() == 0,
        "step 0 checkpoint was never evicted; goto 0 reaches BeginningOfHistory",
    )
}

/// Verifies `10,000+`-step time-travel replay across `1_024`-step checkpoints, all condition operators,
/// debugger error guards, and interactive `ocamldebug` TTY loop.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_debugger_10k_replay_cond_ops_and_tty() -> OlangResult<()> {
    let loop_src = r"
let rec spin n acc =
  if n <= 0 then acc
  else spin (n - 1) (acc + 1)
let done_v = spin 3000 0
";
    let unit =
        compile_source_to_unit(Path::new("spin.ml"), loop_src, &SemaConfig::default(), None)?;
    let mut sdbg = TimeTravelDebugger::new(vec![unit])?;
    let fin = sdbg.continue_forward()?;
    ensure(
        matches!(fin, DebugStopReason::Finished(_)) && sdbg.current_step() > 12_000,
        "12,000+ instructions executed under default 1,024 checkpoint interval",
    )?;
    let mid_step = 5_500_u64;
    let t_seek = Instant::now();
    let _ = sdbg.goto_step(mid_step)?;
    ensure(
        sdbg.current_step() == mid_step
            && sdbg.history_len() == 6
            && sdbg.checkpoint_count() >= 12
            && t_seek.elapsed().as_millis() < 5_000,
        "periodic-checkpoint replay seek to step 5,500",
    )?;
    let _ = sdbg.backstep();
    ensure(
        sdbg.current_step() == mid_step.saturating_sub(1),
        "backstep from 5,500 -> 5,499",
    )?;

    // Condition parser/evaluator coverage across all literals & comparison ops + interactive TTY loop.
    let cond_src = r#"
let check_types (i32 : int32) (i64 : int64) (ni : nativeint) (fl : float) (ch : char) (s : string) (u : unit) =
  (i32, i64, ni, fl, ch, s, u)
let res = check_types 0x10l (-5L) 0b11n 2.5 'a' "ok" ()
"#;
    let fs = InMemoryFs::new();
    fs.write_bytes(Path::new("cond.ml"), cond_src.as_bytes())?;
    let mut tty = ScriptedTtyDouble::from_lines([
        "   ",
        "info b",
        "b fn check_types if i32 = 16l && i64 < 0L && ni <> 0n && fl <= 2.5 && ch >= 'a' && s != \"no\" && u = () && true && not false",
        "info breakpoints",
        "c",
        "locals",
        "unknown_cmd_recovers",
        "goto 0",
        "n",
        "q",
    ]);
    let exec = execute_bc_from_env_args_with_tty(
        &[String::from("ocamldebug"), String::from("cond.ml")],
        "",
        Some(&mut tty),
        &fs,
    )?;
    ensure(
        exec.stdout.contains("BreakpointHit") && exec.stderr.contains("Error:"),
        "interactive ocamldebug evaluated rich condition and recovered from invalid command",
    )?;

    // Exercise remaining debugger command error guards and EOF exit.
    let mut eof_tty = ScriptedTtyDouble::from_lines(["s"]);
    let _ = run_interactive_debug_tty(&mut sdbg, &mut eof_tty)?;
    for bad_cmd in [
        "down",
        "frame 999",
        "frame nan",
        "goto nan",
        "info bogus",
        "b fn   ",
        "b fn spin if ",
        "b fn spin if ===",
        "b fn spin if () = 123bad",
    ] {
        let _ = sdbg.goto_step(0)?;
        ensure(
            sdbg.execute_command(bad_cmd).is_err(),
            "expected debugger command error",
        )?;
    }
    // Step_over and step_out when already Finished.
    let _ = sdbg.continue_forward()?;
    let _ = sdbg.step_over()?;
    let _ = sdbg.step_out()?;
    Ok(())
}
