// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Targeted full-branch coverage suite for `olang-bc` Phase 4B modules.
//!
//! Exercises remaining CLI, compiler, OOP/module-sealing, 80-unit stdlib C primitive table,
//! runtime stdlib builtins, COW mark-and-sweep GC, time-travel debugger, and REPL branches.
// SPEC: specs/10-artifacts-build-and-platform-tools.md#10-separate-compilation-artifacts-build-system-cli-piedwarf-platform-tooling

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use olang_bc::{
    BcArtifactStyle, BcCommand, BcConst, BcFunction, BcPattern, BigarrayCell, Breakpoint,
    BytecodeUnit, CowHeap, DebugStopReason, ExtCtorId, GcCycleKind, HeapCell, HeapId, HeapSlot,
    Instr, ReplSession, ShallowFiberState, TimeTravelDebugger, Vm, VmIoConfig, VmValue,
    cached_stdlib_ocma_units, check_bc_implementation_with_opens, check_bc_interface_with_opens,
    compile_source_to_unit, compile_source_to_unit_with_opens, compile_typed_module,
    encode_stdlib_ocma_bytes, execute_bc_command_with_tty, execute_bc_from_env_args,
    gc::canonical_builtin_ext_id,
    has_toplevel_phrase_terminator, load_verified_stdlib_ocma_units, phys_equal_values,
    resolve_standard_c_primitive, run_interactive_debug_tty, seeded_structural_hash,
    split_toplevel_phrases, structural_compare,
    vm::{CallFrame, CapturedContinuation, EffcStyle, HandlerEntry, LazyState, PostReturnHook},
};
use olang_error::{OlangError, OlangResult};
use olang_ports::{
    dynlib::{InMemoryDynlinkDouble, LoadedSectionRange, PluginLoadedSections, VirtualDynlibImage},
    fs::{FileStatMetadata, FsPort, InMemoryFs},
    tty::ScriptedTtyDouble,
};
use olang_rt::compare::{FloatNanPolicy, StructuralOrdering};
use olang_sema::SemaConfig;
use olang_syntax::parser::parse_implementation_with_source_map;

/// Non-panicking test assertion helper returning [`OlangResult`].
///
/// # Arguments
/// * `cond` - Condition expected to be `true`.
/// * `msg` - Failure explanation.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "phase4b_branch_test",
            message: msg.to_owned(),
        })
    }
}

/// Clears all active breakpoints from `dbg`.
///
/// # Arguments
/// * `dbg` - Target [`TimeTravelDebugger`].
fn clear_dbg_bps(dbg: &mut TimeTravelDebugger) {
    let active: Vec<Breakpoint> = dbg.breakpoints().iter().cloned().collect();
    for bp in active {
        let _ = dbg.remove_breakpoint(&bp);
    }
}

/// Evaluates an OCaml 5.5 program snippet in a fresh [`Vm`] and returns `(value, stdout, stderr)`.
///
/// # Arguments
/// * `src` - OCaml 5.5 source string.
///
/// # Returns
/// Tuple `(final_val, stdout, stderr)`.
///
/// # Errors
/// Returns [`OlangError`] on compile or runtime failure.
fn run_snippet(src: &str) -> OlangResult<(VmValue, String, String)> {
    let unit = compile_source_to_unit(Path::new("snippet.ml"), src, &SemaConfig::default(), None)?;
    let mut vm = Vm::new()?;
    let val = vm.eval_unit(unit)?;
    Ok((val, vm.stdout().to_owned(), vm.stderr().to_owned()))
}

/// Failing [`FsPort`] double for exercising error branches on file read/write/list/remove.
#[derive(Debug)]
struct FailingFsDouble {
    /// Whether `list_files_recursive` returns a synthetic unreadable file path instead of failing.
    list_unreadable: bool,
}

impl FsPort for FailingFsDouble {
    fn read_to_string(&self, _path: &Path) -> OlangResult<String> {
        Err(OlangError::CliUsage {
            tool: "fs",
            message: String::from("fail"),
        })
    }

    fn read_bytes(&self, _path: &Path) -> OlangResult<Vec<u8>> {
        Err(OlangError::CliUsage {
            tool: "fs",
            message: String::from("simulated read failure"),
        })
    }

    fn write_bytes(&self, _path: &Path, _bytes: &[u8]) -> OlangResult<()> {
        Err(OlangError::CliUsage {
            tool: "fs",
            message: String::from("simulated write failure"),
        })
    }

    fn exists(&self, path: &Path) -> bool {
        path == Path::new("dir_only")
    }

    fn create_dir_all(&self, _dir: &Path) -> OlangResult<()> {
        Err(OlangError::CliUsage {
            tool: "fs",
            message: String::from("fail"),
        })
    }

    fn remove_file(&self, _path: &Path) -> OlangResult<()> {
        Err(OlangError::CliUsage {
            tool: "fs",
            message: String::from("simulated remove failure"),
        })
    }

    fn remove_dir_all(&self, _dir: &Path) -> OlangResult<()> {
        Err(OlangError::CliUsage {
            tool: "fs",
            message: String::from("fail"),
        })
    }

    fn list_files_recursive(&self, _dir: &Path) -> OlangResult<Vec<PathBuf>> {
        if self.list_unreadable {
            Ok(vec![PathBuf::from("unreadable_ghost.bin")])
        } else {
            Err(OlangError::CliUsage {
                tool: "fs",
                message: String::from("simulated list failure"),
            })
        }
    }

    fn set_executable(&self, _path: &Path) -> OlangResult<()> {
        Err(OlangError::CliUsage {
            tool: "fs",
            message: String::from("fail"),
        })
    }

    fn is_executable(&self, _path: &Path) -> bool {
        false
    }

    fn file_stat(&self, _path: &Path) -> OlangResult<FileStatMetadata> {
        Err(OlangError::CliUsage {
            tool: "fs",
            message: String::from("fail"),
        })
    }
}

/// Covers remaining `cli.rs` flags (`-pp`, `-ppx`, `-I +`, `-I +stdlib`), warnings, compile errors, and debug TTY edges.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn cli_flags_warnings_errors_and_debug_tty_edges() -> OlangResult<()> {
    let cmd = BcCommand::parse_with_argv0(
        "ocamlc",
        &[
            String::from("-c"),
            String::from("-I"),
            String::from("+"),
            String::from("-I"),
            String::from("+stdlib"),
            String::from("-warn-error"),
            String::from("-a"),
            String::from("-open"),
            String::from("List"),
            String::from("-pp"),
            String::from("cat"),
            String::from("-ppx"),
            String::from("cat"),
            String::from("--cookie"),
            String::from("k=\"v\""),
            String::from("a.ml"),
        ],
    )?;
    check(
        matches!(
            cmd,
            BcCommand::Compile {
                ref options,
                ..
            } if options.artifact_style == BcArtifactStyle::OcamlStandard
        ),
        "parsed extended ocamlc flags",
    )?;

    let fs = InMemoryFs::new();
    fs.write_bytes(
        Path::new("warn.ml"),
        b"let f () = let unused_v = 1 in ()\nlet () = f ()\n",
    )?;
    let _ = execute_bc_from_env_args(
        &[
            String::from("olangc"),
            String::from("-w"),
            String::from("+26"),
            String::from("-c"),
            String::from("warn.ml"),
        ],
        "",
        &fs,
    )?;
    let _ = execute_bc_from_env_args(
        &[
            String::from("olangc"),
            String::from("-w"),
            String::from("+26"),
            String::from("warn.ml"),
            String::from("-o"),
            String::from("warn.obyte"),
        ],
        "",
        &fs,
    )?;

    fs.write_bytes(Path::new("bad.ml"), b"let x : int = \"bad\"\n")?;
    for args in [
        vec![
            String::from("olangc"),
            String::from("-c"),
            String::from("bad.ml"),
        ],
        vec![
            String::from("olangc"),
            String::from("bad.ml"),
            String::from("-o"),
            String::from("b.obyte"),
        ],
    ] {
        check(
            execute_bc_from_env_args(&args, "", &fs).is_err(),
            "bad.ml fails",
        )?;
    }
    verify_cli_debug_tty_edges(&fs)
}

/// Verifies empty `BcCommand::Debug` execution and interactive `run_interactive_debug_tty` error recovery.
///
/// # Arguments
/// * `fs` - [`InMemoryFs`] containing `warn.obyte`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn verify_cli_debug_tty_edges(fs: &InMemoryFs) -> OlangResult<()> {
    let dbg_out = execute_bc_command_with_tty(
        &BcCommand::Debug {
            target: PathBuf::from("warn.obyte"),
            include_dirs: Vec::new(),
            commands: Vec::new(),
        },
        "",
        None,
        fs,
    )?;
    check(
        dbg_out.stdout.is_empty(),
        "empty debug script produces empty stdout",
    )?;

    let unit =
        compile_source_to_unit(Path::new("d.ml"), "let x = 1", &SemaConfig::default(), None)?;
    let mut dbg = TimeTravelDebugger::new(vec![unit])?;
    let mut tty = ScriptedTtyDouble::from_lines(["", "stdout", "unknown_dbg_cmd", "quit"]);
    let transcript = run_interactive_debug_tty(&mut dbg, &mut tty)?;
    check(
        transcript.stderr.contains("Error:"),
        "debug tty catches command error",
    )
}

/// Covers remaining `compiler.rs` open/interface edges, negative boxed pattern literals, tail `let*`, and local declarations.
///
/// # Errors
/// Returns [`OlangError`] on compile or runtime failure.
#[test]
fn compiler_opens_patterns_let_op_and_local_decls() -> OlangResult<()> {
    check(
        compile_source_to_unit_with_opens(
            Path::new("u.ml"),
            "let x = 1",
            &SemaConfig::default(),
            &[String::from("NoSuchModule")],
            None,
        )
        .is_err(),
        "unbound -open fails",
    )?;

    let iface = check_bc_interface_with_opens(
        Path::new("m.mli"),
        "val x : int",
        &SemaConfig::default(),
        &[],
        None,
    )?;
    check(iface.unit_name == "M", "checked interface with fs = None")?;

    let fs = InMemoryFs::new();
    fs.write_bytes(Path::new("sub/foo.mli"), b"val x : int\n")?;
    let _ = execute_bc_from_env_args(
        &[
            String::from("olangc"),
            String::from("-c"),
            String::from("sub/foo.mli"),
        ],
        "",
        &fs,
    )?;
    let self_open_cfg = SemaConfig {
        include_dirs: vec![PathBuf::from("sub")],
        ..SemaConfig::default()
    };
    let self_open_unit = compile_source_to_unit_with_opens(
        Path::new("sub/foo.ml"),
        "let x = 42",
        &self_open_cfg,
        &[String::from("Foo")],
        Some(&fs),
    )?;
    check(
        self_open_unit.unit_name == "Foo",
        "compiled self-opened unit",
    )?;

    let src = r#"
module type s_low = sig val a : int end
module M1 = struct let a = 10 end
module M2 = struct let b = 20 end
include struct let top_inc = 5 end
exception ReboundExn = Not_found
external ext_id : 'a -> 'a = "%identity"

let ( let* ) o f =
  match o with
  | Some v -> f v
  | None -> None

let tail_let_op x =
  let* v = x in
  Some (v + 1)

let neg_pat_check a b c =
  let r1 = match a with -10l -> 1 | _ -> 0 in
  let r2 = match b with -20L -> 2 | _ -> 0 in
  let r3 = match c with -30n -> 4 | _ -> 0 in
  r1 + r2 + r3

let local_decls_all () =
  let open M1 in
  let open M2 in
  let exception LocalE of int in
  let class lc = object method v = 7 end in
  let module type SUp = sig val z : int end in
  let module type slow = sig val z : int end in
  let type loc_t = int in
  let class type lct = object method v : int end in
  let caught = try raise (LocalE 3) with LocalE n -> n in
  a + b + top_inc + caught + (new lc)#v

let bools = List.map not [true; false]
;;
(tail_let_op (Some 9), neg_pat_check (-10l) (-20L) (-30n), local_decls_all (), ext_id 4, bools)
"#;
    let (val, _, _) = run_snippet(src)?;
    check(
        matches!(val, VmValue::Tuple(ref items) if items.len() == 5),
        "ran negative boxed patterns, tail let*, and local decls",
    )
}

/// Covers `compiler_oop.rs` inheritance fields, 0-arg external/nested classes, class exprs/fields, custom multi-index, and sealing.
///
/// # Errors
/// Returns [`OlangError`] on compile or runtime failure.
#[test]
fn compiler_oop_classes_sealing_and_bigarray_genarray_index() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    fs.write_bytes(
        Path::new("sub/extcls.ml"),
        b"class ext_zero = object method get = 100 end\n",
    )?;
    let _ = execute_bc_from_env_args(
        &[
            String::from("ocamlc"),
            String::from("-c"),
            String::from("sub/extcls.ml"),
        ],
        "",
        &fs,
    )?;

    let main_src = r#"
let global_bonus = 7
class base_no_alias = object val mutable bx = 10 method bump d = bx + d end
class child_no_alias = object inherit base_no_alias method read_both = bx + global_bonus end
class child_with_super = object inherit base_no_alias as super method bump d = super#bump (d + 1) end
class zero_local = object method get = 11 method add_lbl ~k x = k + x end
module Outer = struct
  class mid_zero = object method get = 22 end
  module Inner = struct class deep_zero = object method get = 33 end end
end
module MakeClsF (X : sig end) = struct
  class fcls x = object method get = x end
end
module AppliedCls = MakeClsF(Outer)
class ['a] rich_cls ?(d = 5) (a, b) =
  let sum = a + b + d in
  (object
    val v = sum [@@ocaml.doc "field"]
    method eval ?(inc = 1) (p, q) = v + inc + p + q
    constraint 'a = int
    [@@@ocaml.warning "-32"]
  end : object method eval : ?inc:int -> int * int -> int end)
module Indexed = struct
  let ( .%() ) t k = t + k
  let ( .%(;..) ) t ks = t + Array.length ks
  let tail_read t = t.%(5)
  let multi_read t = t.%(2; 3)
end
module type BaseSig = sig val base_v : int end
module type RichSig = sig
  type t
  external id : int -> int = "%identity"
  exception Se
  type exn += Te1
  module Sub : sig val y : int end
  module rec R : sig val r : int end
  class sc : object method m : int end
  include BaseSig
  module type InnerMT
  class type ict = object method m : int end
  open Sub
  [@@@ocaml.warning "-32"]
end
module ImplRich : RichSig with type t = int = struct
  type t = int
  let hidden_secret = 999
  external id : int -> int = "%identity"
  exception Se
  type exn += Te1
  module Sub = struct let y = 3 end
  module rec R : sig val r : int end = struct let r = 4 end
  class sc = object method m = 5 end
  let base_v = 6
  module type InnerMT = sig end
  class type ict = object method m : int end
end
module SigHolder = struct module type S = sig val keep : int end end
module ConstrainedViaPath : SigHolder.S = struct let keep = 8 let drop = 9 end
module type FunctorSig = functor (X : sig end) -> sig end
module IdFunc : FunctorSig = functor (X : sig end) -> struct end
let ga_test () =
  let ga = Bigarray.Genarray.create Bigarray.int Bigarray.c_layout [|2; 2; 1; 2|] in
  ga.{1, 0, 0, 1} <- 77;
  ga.{1, 0, 0, 1}
let () =
  let c1 = new child_no_alias and c2 = new child_with_super and z0 = new zero_local in
  let z1 = new Outer.mid_zero and z2 = new Outer.Inner.deep_zero and z3 = new Extcls.ext_zero in
  let rc1 = new rich_cls (1, 2) and rc2 = new rich_cls ~d:10 (1, 2) in
  print_int (
    c1#read_both + c2#bump 4 + z0#get + z0#add_lbl ~k:3 4 + z1#get + z2#get + z3#get
    + (new AppliedCls.fcls 6)#get
    + rc1#eval (3, 4) + rc2#eval ~inc:2 (3, 4) + Indexed.tail_read 10 + Indexed.multi_read 1
    + ImplRich.id ImplRich.base_v + ImplRich.Sub.y + ImplRich.R.r + (new ImplRich.sc)#m
    + ConstrainedViaPath.keep + ga_test ())
"#;
    fs.write_bytes(Path::new("main_oop.ml"), main_src.as_bytes())?;
    link_and_run_main_oop(&fs)
}

/// Links `sub/extcls.cmo` with `main_oop.ml` and runs the resulting `main_oop.byte`.
///
/// # Arguments
/// * `fs` - [`InMemoryFs`] with compiled `sub/extcls.cmo` and `main_oop.ml`.
///
/// # Errors
/// Returns [`OlangError`] on link or execution failure.
fn link_and_run_main_oop(fs: &InMemoryFs) -> OlangResult<()> {
    let _ = execute_bc_from_env_args(
        &[
            String::from("ocamlc"),
            String::from("-I"),
            String::from("sub"),
            String::from("sub/extcls.cmo"),
            String::from("main_oop.ml"),
            String::from("-o"),
            String::from("main_oop.byte"),
        ],
        "",
        fs,
    )?;
    let run_out = execute_bc_from_env_args(
        &[String::from("ocamlrun"), String::from("main_oop.byte")],
        "",
        fs,
    )?;
    check(!run_out.stdout.is_empty(), "executed oop & sealing suite")
}

/// Covers synthetic AST extension error arms and module-parameter class compilation in `compiler.rs` & `compiler_oop.rs`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
#[test]
fn compiler_synthetic_extension_and_module_param_arms() -> OlangResult<()> {
    let base_typed = check_bc_implementation_with_opens(
        Path::new("syn.ml"),
        "let x = 1",
        &SemaConfig::default(),
        &[],
        None,
    )?;
    for syn_src in [
        "include [%ext]",
        "class c = [%cext]",
        "class cm (module M : sig end) (module _ : sig end) (type a) = object [%%cfext] end",
    ] {
        let (unit, _) = parse_implementation_with_source_map(Path::new("syn.ml"), syn_src)?;
        let mut typed = base_typed.clone();
        typed.ast_unit = Some(unit);
        check(
            compile_typed_module(&typed, Path::new("syn.ml")).is_err(),
            "synthetic unexpanded extension rejected",
        )?;
    }

    let (mut app_unit, _) = parse_implementation_with_source_map(Path::new("syn.ml"), "1")?;
    let first_si = *app_unit.items.first().ok_or_else(|| OlangError::CliUsage {
        tool: "test",
        message: String::from("empty"),
    })?;
    let span = app_unit.arena.get(first_si)?.span;
    let e_new = app_unit.arena.alloc(
        olang_syntax::ast::Expr::NewInstance(olang_syntax::ast::QualIdent {
            module_path: Some(olang_syntax::ast::ModPath::Apply(
                Box::new(olang_syntax::ast::ModPath::Ident(
                    olang_types::compiler::UpperIdent::new("F")?,
                )),
                Box::new(olang_syntax::ast::ModPath::Ident(
                    olang_types::compiler::UpperIdent::new("A")?,
                )),
            )),
            name: olang_types::compiler::LowerIdent::new("c")?,
        }),
        span,
    );
    let si = app_unit
        .arena
        .alloc(olang_syntax::ast::StructItem::Eval(e_new), span);
    app_unit.items = vec![si];
    let mut app_typed = base_typed;
    app_typed.ast_unit = Some(app_unit);
    let _ = compile_typed_module(&app_typed, Path::new("syn.ml"))?;
    Ok(())
}

/// Known C primitive symbol table verified by [`stdlib_bc_all_c_primitives_and_cache_hits`].
const ALL_KNOWN_C_PRIMITIVES: &[&str] = &[
    "%identity",
    "%opaque",
    "%ignore",
    "%boolnot",
    "%negint",
    "%succint",
    "%predint",
    "%addint",
    "%subint",
    "%mulint",
    "%divint",
    "%modint",
    "%andint",
    "%orint",
    "%xorint",
    "%lslint",
    "%lsrint",
    "%asrint",
    "%eq",
    "%noteq",
    "%lessthan",
    "%lessequal",
    "%greaterthan",
    "%greaterequal",
    "%compare",
    "%phys_eq",
    "%phys_noteq",
    "%negfloat",
    "%absfloat",
    "%addfloat",
    "%subfloat",
    "%mulfloat",
    "%divfloat",
    "caml_power_float",
    "caml_sqrt_float",
    "caml_sin_float",
    "caml_cos_float",
    "caml_floor_float",
    "caml_ceil_float",
    "%floatofint",
    "%intoffloat",
    "%makemutable",
    "%field0",
    "%field1",
    "%setfield0",
    "%raise",
    "%lazy_force",
    "%string_length",
    "%string_safe_get",
    "%bytes_length",
    "%bytes_safe_set",
    "caml_create_bytes",
    "%array_length",
    "caml_make_vect",
    "%int32_neg",
    "%int32_add",
    "%int32_sub",
    "%int32_mul",
    "%int32_div",
    "%int32_mod",
    "%int32_and",
    "%int32_or",
    "%int32_xor",
    "%int32_lsl",
    "%int32_asr",
    "%int32_lsr",
    "%int32_of_int",
    "%int32_to_int",
    "caml_int32_of_float",
    "caml_int32_to_float",
    "caml_int32_of_string",
    "%int64_neg",
    "%int64_add",
    "%int64_sub",
    "%int64_mul",
    "%int64_div",
    "%int64_mod",
    "%int64_and",
    "%int64_or",
    "%int64_xor",
    "%int64_lsl",
    "%int64_asr",
    "%int64_lsr",
    "%int64_of_int",
    "%int64_to_int",
    "%int64_of_int32",
    "%int64_to_int32",
    "caml_int64_of_float",
    "caml_int64_to_float",
    "caml_int64_of_string",
    "%nativeint_neg",
    "%nativeint_add",
    "%nativeint_sub",
    "%nativeint_mul",
    "%nativeint_div",
    "%nativeint_mod",
    "%nativeint_and",
    "%nativeint_or",
    "%nativeint_xor",
    "%nativeint_lsl",
    "%nativeint_asr",
    "%nativeint_lsr",
    "%nativeint_of_int",
    "%nativeint_to_int",
    "caml_nativeint_of_float",
    "caml_nativeint_to_float",
    "caml_nativeint_of_string",
    "caml_int_of_string",
    "caml_float_of_string",
    "caml_hash",
    "caml_fresh_oo_id",
    "caml_marshal_data_size",
    "caml_output_value_to_string",
    "caml_input_value_from_string",
    "caml_md5_string",
    "caml_gc_minor",
    "caml_gc_major",
    "caml_gc_full_major",
    "caml_gc_compaction",
    "caml_gc_stat",
    "caml_gc_quick_stat",
    "caml_gc_counters",
    "caml_sys_exit",
    "caml_sys_getenv",
];

/// Covers all C primitive resolution entries in `stdlib_bc.rs` and `OnceLock` cache hits.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn stdlib_bc_all_c_primitives_and_cache_hits() -> OlangResult<()> {
    let c1 = cached_stdlib_ocma_units()?;
    let c2 = cached_stdlib_ocma_units()?;
    let u1 = load_verified_stdlib_ocma_units()?;
    let u2 = load_verified_stdlib_ocma_units()?;
    let b1 = encode_stdlib_ocma_bytes()?;
    let b2 = encode_stdlib_ocma_bytes()?;
    check(
        c1.len() == c2.len() && u1.len() == u2.len() && b1.len() == b2.len(),
        "stdlib OnceLock caches hit",
    )?;

    for &sym in ALL_KNOWN_C_PRIMITIVES {
        check(
            resolve_standard_c_primitive(sym, 1).is_some(),
            "resolved C primitive",
        )?;
    }
    check(
        resolve_standard_c_primitive("no_such_c_sym", 1).is_none(),
        "unknown C primitive returns None",
    )
}

/// Covers `Int32`, `Int64`, `Nativeint`, `Float`, and `Gc` builtins in `stdlib_builtins.rs`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn stdlib_builtins_numeric_and_gc_full_arms() -> OlangResult<()> {
    let src = r#"
let test_i32 () =
  let a = Int32.add 10l 5l in
  let b = Int32.sub a 3l in
  let c = Int32.mul b 2l in
  let d = Int32.div c 4l and e = Int32.rem c 5l in
  let _ = (Int32.div Int32.min_int (-1l), Int32.rem Int32.min_int (-1l)) in
  let dz = try Int32.div 1l 0l with Division_by_zero -> 0l in
  let _ = (Int32.neg d, Int32.abs (-3l), Int32.succ e, Int32.pred e) in
  let _ = (Int32.logand 7l 3l, Int32.logor 4l 1l, Int32.logxor 5l 3l) in
  let _ = (Int32.shift_left 1l 3, Int32.shift_right (-8l) 1, Int32.shift_right_logical (-1l) 4) in
  let _ = (Int32.to_int (Int32.of_int 9), Int32.to_float (Int32.of_float 3.7)) in
  let s1 = Int32.of_string "42" and s2 = try Int32.of_string "bad" with Failure _ -> 0l in
  ignore (Int32.of_string_opt "12", Int32.of_string_opt "bad", Int32.to_string s1, dz, s2)

let test_i64_and_native () =
  let b = Int64.mul (Int64.sub (Int64.add 20L 5L) 3L) 2L in
  let _ = (Int64.div b 3L, Int64.rem b 3L, Int64.div Int64.min_int (-1L), Int64.rem Int64.min_int (-1L)) in
  let _ = try Int64.div 1L 0L with Division_by_zero -> 0L in
  let _ = (Int64.neg 1L, Int64.abs (-2L), Int64.succ 1L, Int64.pred 1L) in
  let _ = (Int64.logand 7L 3L, Int64.logor 4L 1L, Int64.logxor 5L 3L) in
  let _ = (Int64.shift_left 1L 4, Int64.shift_right (-8L) 1, Int64.shift_right_logical (-1L) 4) in
  let _ = (Int64.to_int (Int64.of_int 5), Int64.to_int32 (Int64.of_int32 7l), Int64.to_float (Int64.of_float 9.5)) in
  let _ = (Int64.of_string "99", try Int64.of_string "bad" with Failure _ -> 0L) in
  let _ = (Int64.of_string_opt "99", Int64.of_string_opt "bad", Int64.to_string 99L) in
  let _ = (Nativeint.add 1n 2n, Nativeint.sub 5n 2n, Nativeint.mul 3n 4n, Nativeint.div 9n 2n, Nativeint.rem 9n 2n) in
  let _ = (Nativeint.of_string "7", try Nativeint.of_string "bad" with Failure _ -> 0n) in
  ignore (Nativeint.of_string_opt "7", Nativeint.of_string_opt "bad", Nativeint.to_string 7n)

let test_float_and_gc () =
  let _ = (Float.abs (-1.5), sin 0.0, cos 0.0, Float.sqrt 4.0) in
  let _ = (Float.floor 1.9, Float.ceil 1.1, Float.trunc (-1.9), Float.round 1.6) in
  let _ = (Float.is_nan Float.nan, Float.is_infinite Float.infinity, Float.is_finite 1.0) in
  let _ = (Float.equal Float.nan Float.nan, Float.Array.create 2) in
  let _ = try Float.Array.create (-1) with Invalid_argument _ -> [||] in
  Gc.minor (); Gc.major (); Gc.full_major (); Gc.compact ();
  let _ = (Gc.stat (), Gc.quick_stat (), Gc.counters (), Gc.minor_words (), Gc.allocated_bytes ()) in
  Gc.set (Gc.get ());
  Gc.set (Obj.magic (ref 1));
  Gc.set (Obj.magic 0)
;;
test_i32 (); test_i64_and_native (); test_float_and_gc ()
"#;
    let (val, _, _) = run_snippet(src)?;
    check(val == VmValue::Unit, "numeric & Gc builtins succeeded")
}

/// Covers `Bigarray`, `Hashtbl`, `Buffer`, `Dynarray`, `Queue`, `Stack`, and `Weak` builtins in `stdlib_builtins.rs`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn stdlib_builtins_bigarray_hashtbl_containers_and_weak() -> OlangResult<()> {
    let src = r#"
let test_bigarray () =
  let a0 = Bigarray.Array0.create Bigarray.float64 Bigarray.c_layout in
  Bigarray.Array0.set a0 2.5;
  let _ = Bigarray.Array0.get a0 in
  let a1 = Bigarray.Array1.create Bigarray.char Bigarray.fortran_layout 2 in
  Bigarray.Array1.set a1 1 'z';
  let _ = (Bigarray.Array1.get a1 1, Bigarray.Array1.dim a1) in
  let _ = try Bigarray.Array1.get a1 0 with Invalid_argument _ -> 'a' in
  let _ = try Bigarray.Array1.get a1 3 with Invalid_argument _ -> 'a' in
  let a2 = Bigarray.Array2.create Bigarray.int Bigarray.c_layout 2 3 in
  Bigarray.Array2.fill a2 9;
  let _ = (Bigarray.Array2.dim1 a2, Bigarray.Array2.dim2 a2, Bigarray.Array2.get a2 1 2) in
  let a3 = Bigarray.Array3.create Bigarray.int Bigarray.c_layout 1 2 3 in
  let _ = (Bigarray.Array3.dim3 a3, Bigarray.Array3.set a3 0 1 2 5, Bigarray.Array3.get a3 0 1 2) in
  let ga = Bigarray.Genarray.create Bigarray.int Bigarray.c_layout [|2; 3|] in
  Bigarray.Genarray.fill ga 4;
  let _ = (Bigarray.Genarray.num_dims ga, Bigarray.Genarray.dims ga, Bigarray.Genarray.nth_dim ga 1) in
  let _ = try Bigarray.Genarray.nth_dim ga (-1) with Invalid_argument _ -> 0 in
  let _ = try Bigarray.Genarray.nth_dim ga 9 with Invalid_argument _ -> 0 in
  let _ = try Bigarray.Genarray.get ga [|1|] with Invalid_argument _ -> 0 in
  let _ = try ignore (Bigarray.Array1.create Bigarray.int Bigarray.c_layout (-1)) with Invalid_argument _ -> () in
  let _ = try ignore (Bigarray.Array2.create Bigarray.int Bigarray.c_layout (-1) 2) with Invalid_argument _ -> () in
  let _ = try ignore (Bigarray.Array3.create Bigarray.int Bigarray.c_layout 1 (-1) 2) with Invalid_argument _ -> () in
  try ignore (Bigarray.Genarray.create Bigarray.int Bigarray.c_layout [|-1|]) with Invalid_argument _ -> ()

let test_containers_and_weak () =
  let h = Hashtbl.create 4 in
  let _ = (Hashtbl.hash (1, "a"), Hashtbl.seeded_hash 7 [|1; 2|]) in
  Hashtbl.add h "k" 1; Hashtbl.add h "k" 2; Hashtbl.replace h "k" 3; Hashtbl.replace h "m" 4;
  let _ = (Hashtbl.length h, Hashtbl.mem h "k", Hashtbl.find h "k", Hashtbl.find_opt h "k", Hashtbl.find_opt h "z") in
  let _ = (Hashtbl.find_all h "k", Hashtbl.to_seq_keys h, try Hashtbl.find h "nope" with Not_found -> 0) in
  Hashtbl.remove h "k"; Hashtbl.remove h "nope"; Hashtbl.clear h;
  let fake_h : (int, int) Hashtbl.t = Obj.magic [| 42 |] in
  let _ = (Hashtbl.find_all fake_h 1, Hashtbl.to_seq_keys fake_h) in
  let buf = Buffer.create 8 in
  Buffer.add_char buf 'a'; Buffer.add_string buf "bc"; Buffer.add_bytes buf (Bytes.of_string "d");
  let _ = (Buffer.contents buf, Buffer.to_bytes buf) in
  Buffer.clear buf;
  let da = Dynarray.create () in
  let _ = (Dynarray.is_empty da, Dynarray.pop_last_opt da, (try Dynarray.pop_last da with _ -> 0)) in
  Dynarray.add_last da 5; ignore (Dynarray.pop_last_opt da); Dynarray.add_last da 6; Dynarray.clear da;
  let st = Stack.create () in
  let _ = (Stack.top_opt st, (try Stack.top st with _ -> 0)) in
  Stack.push 9 st; ignore (Stack.top st, Stack.top_opt st);
  let q = Queue.create () in
  let _ = (Queue.peek_opt q, Queue.take_opt q, (try Queue.peek q with _ -> 0), (try Queue.take q with _ -> 0)) in
  Queue.add 8 q; ignore (Queue.peek q, Queue.peek_opt q, Queue.take_opt q);
  let w = Weak.create 2 in
  let _ = try ignore (Weak.create (-1)) with Invalid_argument _ -> () in
  Weak.set w 0 (Some "live"); Weak.set w 1 None;
  let _ = (Weak.length w, Weak.get w 0, Weak.get w 1, Weak.check w 0, Weak.check w 1) in
  List.iter (fun bad_i ->
    (try Weak.set w bad_i None with Invalid_argument _ -> ());
    (try ignore (Weak.get w bad_i) with Invalid_argument _ -> ());
    (try ignore (Weak.check w bad_i) with Invalid_argument _ -> ())
  ) [-1; 5]
;;
test_bigarray (); test_containers_and_weak ()
"#;
    let (val, _, _) = run_snippet(src)?;
    check(val == VmValue::Unit, "containers & weak builtins succeeded")
}

/// Covers channels, `Printf`/`Format`, `Oo`/`Obj`, `Filename`, `Lexing`, `Marshal`, `Uchar`, `Sys`/`Unix`/`Domain`, and string/array/bytes helpers.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn stdlib_builtins_io_format_reflection_marshal_and_sys() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    fs.write_bytes(Path::new("in.txt"), b"line1\r\nline2")?;
    fs.write_bytes(
        Path::new("plug.ml"),
        b"let () = print_string \"dyn_loaded;\"\n",
    )?;
    let _ = execute_bc_from_env_args(
        &[
            String::from("olangc"),
            String::from("-c"),
            String::from("plug.ml"),
        ],
        "",
        &fs,
    )?;

    let src = r#"
let test_io_and_format () =
  let l1 = read_line () and _ = try read_line () with End_of_file -> "eof" in
  let rest_stdin = In_channel.input_all In_channel.stdin in
  let lines = In_channel.with_open_text "in.txt" (fun ic ->
    (In_channel.input_line ic, input_line ic, In_channel.input_line ic,
     try input_line ic with End_of_file -> "eof2")) in
  let _ = try In_channel.with_open_text "missing.txt" In_channel.input_all with Sys_error _ -> "" in
  Out_channel.with_open_text "out.txt" (fun oc ->
    Out_channel.output_string oc "hi"; Out_channel.output_bytes oc (Bytes.of_string "!");
    Out_channel.output_char oc '\n'; Printf.fprintf oc "n=%d" 7;
    Out_channel.flush oc; Out_channel.close oc;
    Out_channel.output_string oc "closed"; Out_channel.flush oc);
  Out_channel.output_string Out_channel.stdout "so;"; Out_channel.output_string Out_channel.stderr "se;";
  Out_channel.flush Out_channel.stdout;
  Printf.fprintf Out_channel.stdout "pf1;"; Printf.fprintf Out_channel.stderr "pf2;";
  let pb = Buffer.create 16 in
  Printf.bprintf pb "bp=%d" 3;
  Format.fprintf Format.std_formatter "fs=%d;" 1; Format.fprintf Format.err_formatter "fe=%d;" 2;
  Format.fprintf (Obj.magic pb) "fb=%d;" 3;
  Format.pp_print_string Format.std_formatter "s"; Format.pp_print_int Format.err_formatter 9;
  Format.pp_print_float Format.str_formatter 1.5; Format.pp_print_char (Obj.magic pb) 'x';
  Format.pp_print_bool Format.str_formatter true; Format.pp_print_newline Format.str_formatter ();
  Format.pp_print_space Format.str_formatter (); Format.pp_print_cut Format.str_formatter ();
  ignore (Format.flush_str_formatter (), l1, rest_stdin, lines)

external obj_field0 : Obj.t -> Obj.t = "%field0"
external marshal_data_size : bytes -> int -> int = "caml_marshal_data_size"

let test_obj_filename_lexing () =
  let o = object val x = 1 method get = x end in
  let o2 = Oo.copy o in
  let _ = (Oo.id o, Oo.id o2) in
  let samples : Obj.t list = [
    Obj.repr (); Obj.repr 7; Obj.repr 3l; Obj.repr 4L; Obj.repr 5n; Obj.repr 1.5;
    Obj.repr "s"; Obj.repr (Bytes.create 2); Obj.repr (1, 2); Obj.repr (ref 9);
    Obj.repr [|1; 2|]; Obj.repr None; Obj.repr (Some 4); Obj.repr Not_found;
    Obj.repr (Failure "e"); Obj.repr (lazy 1); Obj.repr o; Obj.repr (fun x -> x)] in
  let _ = List.map (fun v -> (Obj.is_int v, Obj.is_block v, Obj.tag v, Obj.size v, obj_field0 v)) samples in
  let ec1 = Obj.Extension_constructor.of_val Not_found in
  let ec2 = Obj.Extension_constructor.of_val (Obj.magic (Some 1)) in
  let _ = try ignore (Obj.Extension_constructor.of_val 42) with Invalid_argument _ -> () in
  let _ = (Obj.Extension_constructor.name ec1, Obj.Extension_constructor.id ec1,
           Obj.Extension_constructor.name (Obj.magic 0), Obj.Extension_constructor.id (Obj.magic 0), ec2) in
  let _ = (Filename.is_relative "a/b", Filename.check_suffix "a.ml" ".ml", Filename.chop_suffix "a.ml" ".ml") in
  let _ = (try Filename.chop_suffix "a.ml" ".c" with Invalid_argument _ -> "") in
  let _ = (Filename.chop_suffix_opt ~suffix:".ml" "a.ml", Filename.chop_suffix_opt ~suffix:".c" "a.ml") in
  let _ = (Filename.extension "a.ml", Filename.extension "abc", Filename.remove_extension "a.ml", Filename.remove_extension "abc") in
  let _ = (Filename.chop_extension "a.ml", try Filename.chop_extension "a.b/c" with Invalid_argument _ -> "") in
  let _ = (Filename.basename "dir/a.ml", Filename.basename "", Filename.dirname "dir/a.ml", Filename.dirname "a.ml") in
  let _ = (Filename.concat "dir" "a.ml", Filename.quote "a'b") in
  let lb = Lexing.from_string "hello\n" in
  let _ = (Lexing.lexeme_start lb, Lexing.lexeme_end lb, Lexing.lexeme lb, Lexing.lexeme_char lb 1) in
  let _ = try Lexing.lexeme_char lb 99 with Invalid_argument _ -> ' ' in
  Lexing.new_line lb;
  let fake_lb : Lexing.lexbuf = Obj.magic (ref 0) in
  ignore (Lexing.lexeme fake_lb, try Lexing.lexeme_char fake_lb 0 with Invalid_argument _ -> ' ');
  Lexing.new_line fake_lb

;;
test_io_and_format (); test_obj_filename_lexing ()
"#;
    let unit = compile_source_to_unit(Path::new("io_all.ml"), src, &SemaConfig::default(), None)?;
    let mut vm = Vm::new()?;
    vm.set_stdin_buffer("first_stdin_line\n");
    let _ = vm.eval_unit_with_fs(unit, &fs)?;
    exercise_marshal_sys_domain_and_dynlink(&fs)
}

/// Exercises `Marshal`, `Uchar`, `Sys`, `Unix`, `Domain`, `Digest`, `Str`, and `Dynlink` OCaml calls against `fs`.
///
/// # Arguments
/// * `fs` - [`InMemoryFs`] containing `in.txt` and `plug.ocmo`.
///
/// # Errors
/// Returns [`OlangError`] on compile or evaluation failure.
fn exercise_marshal_sys_domain_and_dynlink(fs: &InMemoryFs) -> OlangResult<()> {
    let src = r#"
external marshal_data_size : bytes -> int -> int = "caml_marshal_data_size"
let () =
  let payload = ((), true, 7, 3l, 4L, 5n, 2.5, 'k', "hi", (None, Some 9, ref 1, [|2|], Bytes.of_string "b")) in
  let ms = Marshal.to_string payload [] and mb = Marshal.to_bytes payload [] in
  let _ = (Marshal.from_string ms 0, Marshal.from_bytes mb 0, marshal_data_size mb 0) in
  let _ = try Marshal.to_string (fun x -> x) [] with Invalid_argument _ -> "" in
  let _ = try Marshal.from_string ms (-1) with Invalid_argument _ -> payload in
  let _ = try Marshal.from_string "short" 0 with Failure _ -> payload in
  let _ = (Unit.to_string (), Bool.to_int true, Bool.to_int false) in
  let _ = (Uchar.is_valid 65, Uchar.is_valid 0xD800, Uchar.is_valid 0xE001) in
  let _ = (Uchar.of_int 65, Uchar.of_int 0xE001, try Uchar.of_int (-1) with Invalid_argument _ -> Uchar.of_int 0) in
  prerr_int 12; prerr_newline ();
  let _ = (float_of_string "1.5", try float_of_string "bad" with Failure _ -> 0.0) in
  let _ = (float_of_string_opt "1.5", float_of_string_opt "bad") in
  let _ = (bool_of_string_opt "true", bool_of_string_opt "false", bool_of_string_opt "nope") in
  let _ = try exit 0 with _ -> () in
  Unix.putenv "K" "V";
  let _ = (Sys.getenv "K", try Sys.getenv "NOPE" with Not_found -> "") in
  let _ = (Sys.getenv_opt "K", Sys.getenv_opt "NOPE", Sys.getcwd (), Sys.file_exists "in.txt", Sys.is_directory "in.txt") in
  (try Sys.remove "no_such.txt" with Sys_error _ -> ());
  let _ = (Unix.gettimeofday (), Unix.getpid (), Unix.openfile "in.txt" [] 0) in
  let d = Domain.spawn (fun () -> 42) in
  let _ = (Domain.join d, Domain.self_index (), Domain.count (), Domain.DLS.new_key (fun () -> 1)) in
  let _ = Digest.to_hex (Digest.bytes (Bytes.of_string "abc")) in
  let _ = (Str.string_match (Str.regexp "ab") "abcd" 0, Str.split (Str.regexp ",") "a,,b") in
  Dynlink.loadfile "plug.ocmo"; (try Dynlink.loadfile "missing.ocmo" with Failure _ -> ());
  let _ = (String.contains "abc" 'b', String.index_opt "abc" 'b', String.index_opt "abc" 'z') in
  let _ = (String.split_on_char ',' "a,b", String.starts_with ~prefix:"a" "ab", String.ends_with ~suffix:"b" "ab") in
  let _ = (String.capitalize_ascii "hi", String.capitalize_ascii "") in
  let arr = Array.of_list [1; 2; 3] in
  let _ = (Array.copy arr, Array.sub arr 1 2, Array.append arr [|4|], Array.to_list arr) in
  let _ = try Array.sub arr 2 5 with Invalid_argument _ -> [||] in
  let bs = Bytes.make 3 'a' in
  let _ = try Bytes.make (-1) 'a' with Invalid_argument _ -> Bytes.create 0 in
  ignore (Bytes.copy bs, Bytes.sub_string bs 1 2, try Bytes.sub_string bs 2 5 with Invalid_argument _ -> "")
"#;
    let unit = compile_source_to_unit(Path::new("m_all.ml"), src, &SemaConfig::default(), None)?;
    let mut vm = Vm::new()?;
    let _ = vm.eval_unit_with_fs(unit, fs)?;
    check(
        vm.stdout().contains("dyn_loaded;"),
        "Dynlink.loadfile executed",
    )
}

/// Covers synthetic builtin guard errors and corrupt `Marshal` headers in `stdlib_builtins.rs` & `vm.rs`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
#[test]
fn stdlib_builtins_synthetic_error_guards_and_corrupt_marshal() -> OlangResult<()> {
    let mut vm = Vm::new()?;
    let call_err = |vm: &mut Vm, name: &str, args: Vec<VmValue>| -> OlangResult<()> {
        let b = VmValue::Builtin {
            name: name.to_owned(),
            arity: u16::try_from(args.len().max(1)).unwrap_or(1),
            applied_args: Vec::new(),
        };
        check(
            vm.invoke_callable_value(b, args).is_err(),
            "expected builtin error",
        )
    };

    for (name, args) in [
        ("ffi:unregistered_sym", vec![VmValue::Unit]),
        ("Int32.add", vec![VmValue::Unit, VmValue::Int32(1)]),
        ("Int32.unknown", vec![VmValue::Int32(1)]),
        ("Int64.add", vec![VmValue::Unit, VmValue::Int64(1)]),
        ("Int64.unknown", vec![VmValue::Int64(1)]),
        ("Float.unknown", vec![VmValue::Float(1.0)]),
        ("Gc.unknown", vec![VmValue::Unit]),
        (
            "Bigarray.Genarray.create",
            vec![VmValue::Int(1), VmValue::Int(0), VmValue::Unit],
        ),
        ("Bigarray.unknown_create", vec![VmValue::Unit]),
        ("Bigarray.fill", vec![VmValue::Unit, VmValue::Int(0)]),
        (
            "Bigarray.fill",
            vec![VmValue::Array(HeapId(99999)), VmValue::Int(0)],
        ),
        ("Hashtbl.clear", vec![VmValue::Unit]),
        ("Hashtbl.clear", vec![VmValue::Array(HeapId(99999))]),
        ("Hashtbl.unknown", vec![VmValue::Array(HeapId(0))]),
        ("Queue.add", vec![VmValue::Int(1), VmValue::Unit]),
        ("Dynarray.clear", vec![VmValue::Unit]),
        ("Dynarray.unknown", vec![VmValue::Array(HeapId(0))]),
        ("Buffer.clear", vec![VmValue::Unit]),
        (
            "Buffer.add_bytes",
            vec![VmValue::Bytes(HeapId(0)), VmValue::Unit],
        ),
        ("Buffer.unknown", vec![VmValue::Bytes(HeapId(0))]),
        ("Weak.length", vec![VmValue::Unit]),
        ("Weak.length", vec![VmValue::Array(HeapId(0))]),
        (
            "Out_channel.output_bytes",
            vec![VmValue::Int(1), VmValue::Unit],
        ),
        ("In_channel.unknown", vec![VmValue::Unit]),
        (
            "Printf.bprintf",
            vec![VmValue::Unit, VmValue::String(String::new())],
        ),
        ("Format.pp_unknown", vec![VmValue::Int(-1), VmValue::Unit]),
        ("Oo.id", vec![VmValue::Unit]),
        ("Oo.copy", vec![VmValue::Unit]),
        ("Obj.unknown", vec![VmValue::Unit]),
        ("Filename.unknown", vec![VmValue::String(String::new())]),
        ("Lexing.lexeme", vec![VmValue::Unit]),
        ("Lexing.unknown", vec![VmValue::Record(HeapId(0))]),
        ("Marshal.from_bytes", vec![VmValue::Unit, VmValue::Int(0)]),
        ("Marshal.unknown", vec![VmValue::Unit]),
        ("Digest.bytes", vec![VmValue::Unit]),
        ("Array.copy", vec![VmValue::Unit]),
        (
            "Array.sub",
            vec![VmValue::Unit, VmValue::Int(0), VmValue::Int(0)],
        ),
        ("Array.append", vec![VmValue::Unit, VmValue::Unit]),
        ("Array.to_list", vec![VmValue::Unit]),
        ("Bytes.copy", vec![VmValue::Unit]),
        (
            "Bytes.sub_string",
            vec![VmValue::Unit, VmValue::Int(0), VmValue::Int(0)],
        ),
    ] {
        call_err(&mut vm, name, args)?;
    }
    exercise_corrupt_marshal_and_flush_errors(&mut vm)
}

/// Exercises `Weak.unknown`, `caml_rt_marshal_data_size`, corrupt `Marshal` headers, and failing `Out_channel` flush.
///
/// # Arguments
/// * `vm` - Mutable [`Vm`] instance.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_corrupt_marshal_and_flush_errors(vm: &mut Vm) -> OlangResult<()> {
    let wh = vm.invoke_callable_value(
        VmValue::Builtin {
            name: String::from("Weak.create"),
            arity: 1,
            applied_args: Vec::new(),
        },
        vec![VmValue::Int(1)],
    )?;
    check(
        vm.invoke_callable_value(
            VmValue::Builtin {
                name: String::from("Weak.unknown"),
                arity: 1,
                applied_args: Vec::new(),
            },
            vec![wh],
        )
        .is_err(),
        "Weak.unknown errors",
    )?;

    for (data_len, tail) in [
        (8_u8, b"XXXX1234".as_slice()),
        (5_u8, b"OBCM\xFF".as_slice()),
        (50_u8, b"OBCM".as_slice()),
    ] {
        let mut hdr = vec![0x84_u8, 0x95, 0xA6, 0xBE, 0, 0, 0, data_len];
        hdr.extend_from_slice(&[0; 12]);
        hdr.extend_from_slice(tail);
        let iso: String = hdr.iter().map(|&b| char::from(b)).collect();
        let _ = vm.invoke_callable_value(
            VmValue::Builtin {
                name: String::from("caml_rt_marshal_data_size"),
                arity: 2,
                applied_args: Vec::new(),
            },
            vec![VmValue::String(iso.clone()), VmValue::Int(0)],
        )?;
        check(
            vm.invoke_callable_value(
                VmValue::Builtin {
                    name: String::from("Marshal.from_string"),
                    arity: 2,
                    applied_args: Vec::new(),
                },
                vec![VmValue::String(iso), VmValue::Int(0)],
            )
            .is_err(),
            "corrupt marshal payload rejected",
        )?;
    }
    check(
        vm.invoke_callable_value(
            VmValue::Builtin {
                name: String::from("caml_rt_marshal_data_size"),
                arity: 2,
                applied_args: Vec::new(),
            },
            vec![VmValue::Unit, VmValue::Int(0)],
        )
        .is_err(),
        "marshal_data_size on Unit fails",
    )?;

    let mut vm_fail = Vm::new()?;
    vm_fail.set_fs_port(Arc::new(FailingFsDouble {
        list_unreadable: false,
    }));
    let u_flush = compile_source_to_unit(
        Path::new("fl.ml"),
        r#"Out_channel.with_open_text "f.txt" (fun oc -> Out_channel.output_string oc "x"; Out_channel.close oc)"#,
        &SemaConfig::default(),
        None,
    )?;
    check(
        vm_fail.eval_unit(u_flush).is_err(),
        "flush failure raises Sys_error",
    )
}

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

/// Covers `gc.rs` `structural_compare`, `phys_equal_values`, and `seeded_structural_hash` edges.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn gc_structural_compare_phys_eq_and_hash_edges() -> OlangResult<()> {
    let mut ch = CowHeap::new();
    let b1 = ch.alloc(HeapCell::Bytes(b"a".to_vec()));
    let b2 = ch.alloc(HeapCell::Bytes(b"b".to_vec()));
    let lz1 = ch.alloc(HeapCell::Lazy(LazyState::Evaluated(VmValue::Int(1))));
    let lz2 = ch.alloc(HeapCell::Lazy(LazyState::Evaluated(VmValue::Int(2))));
    let lz_u = ch.alloc(HeapCell::Lazy(LazyState::Unevaluated(VmValue::Unit)));
    let ba1 = ch.alloc(HeapCell::Bigarray(BigarrayCell {
        dims: vec![1],
        fortran_layout: false,
        data: vec![VmValue::Int(1)],
    }));
    let ba2 = ch.alloc(HeapCell::Bigarray(BigarrayCell {
        dims: vec![2],
        fortran_layout: false,
        data: vec![VmValue::Int(1), VmValue::Int(2)],
    }));
    let ec1 = VmValue::ExtCtor {
        tag: String::from("E"),
        id: ExtCtorId(1),
    };
    let ec2 = VmValue::ExtCtor {
        tag: String::from("E"),
        id: ExtCtorId(2),
    };
    let ev1 = VmValue::ExtVariant {
        tag: String::from("E"),
        id: ExtCtorId(1),
        payload: None,
    };
    check(
        structural_compare(
            &VmValue::Unit,
            &VmValue::Int(1),
            &ch,
            FloatNanPolicy::TotalOrder,
        ) == Ok(StructuralOrdering::Less),
        "distinct rank compare",
    )?;
    for (lhs, rhs) in [
        (&ec1, &ec2),
        (&ev1, &ev1),
        (&ec1, &ev1),
        (&VmValue::Bytes(b1), &VmValue::Bytes(b2)),
        (&VmValue::Bytes(b1), &VmValue::Bytes(HeapId(999))),
        (&VmValue::Array(ba1), &VmValue::Array(ba2)),
        (&VmValue::Array(ba1), &VmValue::Array(ba1)),
        (&VmValue::Lazy(lz1), &VmValue::Lazy(lz2)),
        (&VmValue::Lazy(lz1), &VmValue::Lazy(HeapId(999))),
        (
            &VmValue::Module(BTreeMap::new()),
            &VmValue::Module(BTreeMap::new()),
        ),
    ] {
        let _ = structural_compare(lhs, rhs, &ch, FloatNanPolicy::TotalOrder);
    }
    check(
        structural_compare(
            &VmValue::Lazy(lz_u),
            &VmValue::Lazy(lz1),
            &ch,
            FloatNanPolicy::TotalOrder,
        )
        .is_err(),
        "unevaluated lazy compare fails",
    )?;
    check(
        phys_equal_values(&ec1, &ec1) && phys_equal_values(&ev1, &ev1),
        "ExtCtor phys_eq",
    )?;

    let mut deep = VmValue::Bytes(b1);
    for _ in 0..10 {
        deep = VmValue::Tuple(vec![
            deep,
            VmValue::Bytes(HeapId(999)),
            VmValue::Variant {
                tag: String::from("Some"),
                payload: Some(Box::new(VmValue::Int(1))),
            },
            VmValue::Variant {
                tag: String::from("None"),
                payload: None,
            },
            VmValue::Module(BTreeMap::new()),
        ]);
    }
    let _ = seeded_structural_hash(1, &deep, &ch);
    Ok(())
}

/// Covers remaining `vm.rs` public APIs, `StdFs` fallback, `FsPort` errors, FFI/dllib edges, and `Effect.Shallow` forwarding.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn vm_apis_stdfs_dllib_and_shallow_forwarding() -> OlangResult<()> {
    let mut vm = Vm::new()?;
    check(!format!("{vm:?}").is_empty(), "Vm Debug format")?;
    vm.set_io_config(VmIoConfig::default());
    vm.set_argv(Vec::new());
    check(
        vm.mount_units_for_execution(Vec::new()).1 == 0,
        "mount 0 units",
    )?;

    let tmp_file =
        std::env::temp_dir().join(format!("olang_bc_stdfs_probe_{}.txt", std::process::id()));
    let tmp_path = tmp_file.to_string_lossy().replace('\\', "/");
    let stdfs_src = format!(
        r#"
Out_channel.with_open_text "{tmp_path}" (fun oc -> Out_channel.output_string oc "ok"; Out_channel.close oc);
let c = In_channel.with_open_text "{tmp_path}" In_channel.input_all in
let ex = Sys.file_exists "{tmp_path}" and d = Sys.is_directory "{tmp_path}" in
Sys.remove "{tmp_path}"; (c, ex, d)
"#
    );
    let u_stdfs = compile_source_to_unit(
        Path::new("stdfs.ml"),
        &stdfs_src,
        &SemaConfig::default(),
        None,
    )?;
    let _ = vm.eval_unit(u_stdfs)?;

    let u_simple = compile_source_to_unit(
        Path::new("s.ml"),
        r#"Sys.is_directory "dir_only""#,
        &SemaConfig::default(),
        None,
    )?;
    let _ = vm.eval_unit_with_fs(
        u_simple.clone(),
        &FailingFsDouble {
            list_unreadable: false,
        },
    )?;
    let _ = vm.eval_unit_with_fs(
        u_simple.clone(),
        &FailingFsDouble {
            list_unreadable: true,
        },
    )?;
    vm.set_fs_port(Arc::new(FailingFsDouble {
        list_unreadable: false,
    }));
    check(!format!("{vm:?}").is_empty(), "Vm Debug with FsPort")?;
    let _ = vm.eval_unit_with_fs(
        u_simple,
        &FailingFsDouble {
            list_unreadable: false,
        },
    )?;
    exercise_vm_ffi_dllib_and_shallow_forwarding()
}

/// Exercises `Vm` dynamic library port, 0-arity FFI registration, and shallow-to-deep effect forwarding.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_vm_ffi_dllib_and_shallow_forwarding() -> OlangResult<()> {
    let mut vm_ffi = Vm::new()?;
    check(
        vm_ffi.load_dllib(Path::new("libnone.so")).is_err(),
        "load_dllib without port",
    )?;
    let dyn_double = Arc::new(InMemoryDynlinkDouble::new());
    dyn_double.register_plugin(
        "libempty.so",
        VirtualDynlibImage {
            symbols: BTreeMap::new(),
            sections: PluginLoadedSections {
                text: LoadedSectionRange {
                    virtual_addr: 0x1000,
                    byte_len: 16,
                },
                stackmaps: None,
                eh_frame: None,
            },
        },
    );
    vm_ffi.set_dynlib_port(dyn_double);
    check(!format!("{vm_ffi:?}").is_empty(), "DynlibHolder Debug fmt")?;
    let _ = vm_ffi.load_dllib(Path::new("libempty.so"))?;
    vm_ffi.register_ffi_primitive("zero_cb", 0, |args| {
        Ok(args.first().cloned().unwrap_or(VmValue::Int(77)))
    });
    let u_ffi0 = compile_source_to_unit(
        Path::new("ffi0.ml"),
        r#"external zc : int -> int = "zero_cb" let r = zc 5"#,
        &SemaConfig::default(),
        None,
    )?;
    let _ = vm_ffi.eval_unit(u_ffi0)?;
    let u_unres = compile_source_to_unit(
        Path::new("unres.ml"),
        r#"external nope : int -> int = "missing_c_sym" let r = nope 1"#,
        &SemaConfig::default(),
        None,
    )?;
    check(vm_ffi.eval_unit(u_unres).is_err(), "unresolved C external")?;

    let edge_src = r"
type _ Effect.t += E2 : int Effect.t
let app_fn = ( @ )
let l_res = (app_fn [] [1], app_fn [1; 2] [3])
let fn_min = try ignore (min (fun x -> x) (fun x -> x)); 0 with Invalid_argument _ -> 1
let fn_max = try ignore (max (fun x -> x) (fun x -> x)); 0 with Invalid_argument _ -> 1
let rec tco_with_trap n = if n <= 0 then 0 else try tco_with_trap (n - 1) with Not_found -> -1
let shallow_edges () =
  let k0 = Effect.Shallow.fiber (fun () -> 99) in
  let disc0 = Effect.Shallow.discontinue_with k0 Not_found {
    Effect.Shallow.retc = (fun x -> x); exnc = (fun _ -> 123);
    effc = (fun (type a) (_ : a Effect.t) -> None) } in
  let outer = Effect.Deep.try_with (fun () ->
    let k1 = Effect.Shallow.fiber (fun () -> try Effect.perform E2 with Division_by_zero -> 0) in
    Effect.Shallow.continue_with k1 () {
      Effect.Shallow.retc = (fun x -> x); exnc = raise;
      effc = (fun (type a) (_ : a Effect.t) -> None) }
  ) () {
    Effect.Deep.effc = (fun (type a) (e : a Effect.t) ->
      match e with E2 -> Some (fun (k : (a, _) Effect.Deep.continuation) -> Effect.Deep.continue k 44) | _ -> None) } in
  (disc0, outer)
;;
(l_res, fn_min, fn_max, tco_with_trap 3, shallow_edges ())
";
    let u_edge =
        compile_source_to_unit(Path::new("edge.ml"), edge_src, &SemaConfig::default(), None)?;
    let mut vm_edge = Vm::new()?;
    vm_edge.trace_function("tco_with_trap");
    let _ = vm_edge.eval_unit(u_edge)?;
    Ok(())
}

/// Covers synthetic Phase 4B opcode fault guards and cross-variant pattern matching in `vm.rs`.
///
/// Runs a synthetic 0-arg `"__init"` [`BytecodeUnit`] and returns `Ok(true)` if execution errored.
///
/// # Arguments
/// * `code` - Instruction sequence.
/// * `patterns` - Pattern pool.
///
/// # Returns
/// `Ok(true)` when `eval_unit` returns `Err`.
///
/// # Errors
/// Returns [`OlangError`] only if `Vm::new` fails.
fn run_synthetic_init_unit(code: Vec<Instr>, patterns: Vec<BcPattern>) -> OlangResult<bool> {
    let len = code.len();
    let unit = BytecodeUnit {
        unit_name: String::from("Syn"),
        source_file: String::from("syn.ml"),
        canonical_signature: String::new(),
        assumptions: Vec::new(),
        exports: Vec::new(),
        constants: vec![BcConst::String(String::from("Not_found")), BcConst::Int(1)],
        functions: vec![BcFunction {
            name: String::from("__init"),
            arity: 0,
            code,
            line_table: vec![1; len],
            patterns,
            local_names: Vec::new(),
        }],
    };
    let mut vm = Vm::new()?;
    Ok(vm.eval_unit(unit).is_err())
}

/// Covers synthetic Phase 4B opcode fault guards and cross-variant pattern matching in `vm.rs`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn vm_synthetic_phase4b_opcode_and_pattern_guards() -> OlangResult<()> {
    for bad_seq in [
        vec![
            Instr::Const(1),
            Instr::SendMethod {
                method_const: 0,
                arg_count: 0,
            },
            Instr::Return,
        ],
        vec![
            Instr::MakeObject(1),
            Instr::SendMethod {
                method_const: 0,
                arg_count: 0,
            },
            Instr::Return,
        ],
        vec![
            Instr::Const(1),
            Instr::Const(1),
            Instr::SuperSendMethod {
                method_const: 0,
                arg_count: 0,
            },
            Instr::Return,
        ],
        vec![
            Instr::MakeObject(1),
            Instr::MakeObject(1),
            Instr::SuperSendMethod {
                method_const: 0,
                arg_count: 0,
            },
            Instr::Return,
        ],
        vec![
            Instr::Const(1),
            Instr::Const(1),
            Instr::MergeParentObject,
            Instr::Return,
        ],
        vec![
            Instr::Const(1),
            Instr::Const(1),
            Instr::MakeSuperView,
            Instr::Return,
        ],
        vec![
            Instr::Const(1),
            Instr::Const(1),
            Instr::SetObjMethod(0),
            Instr::Return,
        ],
        vec![Instr::Const(1), Instr::GetObjField(0), Instr::Return],
        vec![Instr::MakeObject(1), Instr::GetObjField(0), Instr::Return],
    ] {
        check(
            run_synthetic_init_unit(bad_seq, Vec::new())?,
            "Phase 4B OOP opcode guard errored",
        )?;
    }
    verify_synthetic_module_and_cross_variant_guards()
}

/// Verifies remaining synthetic module/ext-variant opcode guards and canonical `Variant` <-> `ExtVariant` cross-matching.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn verify_synthetic_module_and_cross_variant_guards() -> OlangResult<()> {
    for bad_seq in [
        vec![
            Instr::Const(1),
            Instr::Const(1),
            Instr::SetObjField(0),
            Instr::Return,
        ],
        vec![Instr::Const(1), Instr::CloneObject(0), Instr::Return],
        vec![Instr::Const(1), Instr::InstantiateClass, Instr::Return],
        vec![
            Instr::Const(1),
            Instr::LoadExtCtorFromModule(0),
            Instr::Return,
        ],
        vec![
            Instr::MakeModule(0),
            Instr::LoadExtCtorFromModule(1),
            Instr::Return,
        ],
        vec![Instr::Const(1), Instr::MakeExtVariantNullary, Instr::Return],
        vec![
            Instr::Const(1),
            Instr::Const(1),
            Instr::MergeModules,
            Instr::Return,
        ],
        vec![
            Instr::Const(1),
            Instr::Const(1),
            Instr::SealModule(1),
            Instr::Return,
        ],
        vec![
            Instr::Const(1),
            Instr::Const(0),
            Instr::SealModule(1),
            Instr::Return,
        ],
    ] {
        check(
            run_synthetic_init_unit(bad_seq, Vec::new())?,
            "Phase 4B module opcode guard errored",
        )?;
    }

    let cross_ok = !run_synthetic_init_unit(
        vec![
            Instr::LoadExtCtor(0),
            Instr::MakeExtVariantNullary,
            Instr::TryMatch {
                pat_idx: 0,
                fail_pc: 4,
            },
            Instr::MakeVariantNullary(0),
            Instr::TryMatch {
                pat_idx: 1,
                fail_pc: 6,
            },
            Instr::Const(1),
            Instr::Return,
        ],
        vec![
            BcPattern::Variant {
                tag: String::from("Not_found"),
                payload: None,
            },
            BcPattern::ExtVariant {
                tag: String::from("Not_found"),
                ctor_slot: 99,
                payload: None,
            },
        ],
    )?;
    check(
        cross_ok,
        "canonical Variant <-> ExtVariant cross-match succeeded",
    )?;
    verify_invalid_effect_handler_records()
}

/// Verifies that `Effect.{Shallow.continue_with, Deep.match_with, Deep.try_with}` reject invalid handler records.
///
/// # Errors
/// Returns [`OlangError`] on unexpected success.
fn verify_invalid_effect_handler_records() -> OlangResult<()> {
    let mut vm = Vm::new()?;
    let sh_f = vm.invoke_callable_value(
        VmValue::Builtin {
            name: String::from("Effect.Shallow.fiber"),
            arity: 1,
            applied_args: Vec::new(),
        },
        vec![VmValue::Unit],
    )?;
    for (bname, arg0) in [
        ("Effect.Shallow.continue_with", sh_f),
        ("Effect.Deep.match_with", VmValue::Unit),
        ("Effect.Deep.try_with", VmValue::Unit),
    ] {
        for third in [VmValue::Unit, VmValue::Record(HeapId(99999))] {
            check(
                vm.invoke_callable_value(
                    VmValue::Builtin {
                        name: String::from(bname),
                        arity: 3,
                        applied_args: Vec::new(),
                    },
                    vec![arg0.clone(), VmValue::Unit, third],
                )
                .is_err(),
                "invalid effect handler record rejected",
            )?;
        }
    }
    Ok(())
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

/// Covers remaining `compiler_oop.rs` lowering arms (`TypeExpr::Poly`, abstract `module type`, lowercase `ModTypeName`,
/// `ClassExpr::Fun`/`Apply`, `ModPath::Apply` `new F(A).c`, qualified receiver `#method`, method-before-`inherit`, and `LoadObjFieldOrGlobal` fallback).
///
/// # Errors
/// Returns [`OlangError`] on compile or evaluation failure.
#[test]
fn compiler_oop_remaining_forms_and_apply_modpath() -> OlangResult<()> {
    let src = r#"
external ext_poly : 'a. 'a -> 'a = "%identity"
module type s_low = sig val a : int end
module MLow : s_low = struct let a = 11 let hidden = 99 end
module OuterAbs = struct
  module type AbstractMT
end
module Holder = struct
  let obj = object method get = 22 end
end
module MkCls (X : sig val k : int end) = struct
  class c = object method v = X.k end
end
module ArgK = struct let k = 33 end
class c_fun = fun (x : int) -> object method get = x end
class c_app = c_fun 44
let top_g = 100
class base_p = object
  val px = 5
  initializer ()
end
class child_pre = object
  method pre = 1
  inherit base_p
  initializer ()
  method sum = let _ = max_int in px + top_g
end
module AppliedK = MkCls(ArgK)
let res =
  let o1 = new c_app in
  let o2 = new AppliedK.c in
  let o3 = new child_pre in
  let open Holder in
  let exn_nf = Not_found in
  ignore exn_nf;
  ext_poly MLow.a + Holder.obj#get + o1#get + o2#v + o3#pre + o3#sum
;;
res
"#;
    let (val, _, _) = run_snippet(src)?;
    check(
        val == VmValue::Int(11 + 22 + 44 + 33 + 1 + 105),
        "OOP remaining forms evaluated",
    )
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

/// Covers remaining `gc.rs` and `vm.rs` branches (`Lazy` GC mark, `seeded_structural_hash` depth 0, `StdFs` errors,
/// `"Stdlib"` `publish_completed_unit`, `eval_units_with_fs` remove/error, `GetField` on `Object`, `apply_tail_callable` local trap/trace/invalid, and pattern mismatches).
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn gc_and_vm_remaining_edges() -> OlangResult<()> {
    let mut ch = CowHeap::new();
    let b_ok = ch.alloc(HeapCell::Bytes(b"xyz".to_vec()));
    let mut rm = BTreeMap::new();
    rm.insert(String::from("f"), VmValue::Int(5));
    let r_ok = ch.alloc(HeapCell::Record(rm));
    let a_ok = ch.alloc(HeapCell::Array(vec![VmValue::Int(9)]));
    for v in [
        VmValue::Bytes(b_ok),
        VmValue::Bytes(HeapId(9999)),
        VmValue::Record(r_ok),
        VmValue::Record(HeapId(9999)),
        VmValue::Array(a_ok),
        VmValue::Array(HeapId(9999)),
    ] {
        let _ = seeded_structural_hash(42, &v, &ch);
    }
    let vn = VmValue::Variant {
        tag: String::from("None"),
        payload: None,
    };
    check(phys_equal_values(&vn, &vn), "nullary Variant phys_eq")?;

    let mut vm = Vm::new()?;
    let mut snap = vm.snapshot();
    let lz_id = snap
        .heap
        .alloc(HeapCell::Lazy(LazyState::Evaluated(VmValue::Int(11))));
    let ba_id = snap.heap.alloc(HeapCell::Bigarray(BigarrayCell {
        dims: vec![1],
        fortran_layout: false,
        data: vec![VmValue::Int(3)],
    }));
    let rec_id = snap.heap.alloc(HeapCell::Record(BTreeMap::from([(
        String::from("x"),
        VmValue::Int(8),
    )])));
    snap.stack.extend([
        VmValue::Lazy(lz_id),
        VmValue::Array(ba_id),
        VmValue::Record(rec_id),
    ]);
    vm.restore_snapshot(snap);
    vm.collect_garbage(GcCycleKind::FullMajor);

    check(
        !vm.format_value(&VmValue::ExtCtor {
            tag: String::from("E"),
            id: ExtCtorId(1),
        })
        .is_empty(),
        "fmt ExtCtor",
    )?;
    check(
        vm.format_value(&VmValue::Object {
            class_id: 1,
            oid: 1,
            fields: rec_id,
            methods: BTreeMap::new(),
        }) == "<obj>",
        "fmt Object",
    )?;
    check(
        vm.format_value(&VmValue::Builtin {
            name: String::from("+"),
            arity: 2,
            applied_args: Vec::new(),
        }) == "<fun>",
        "fmt Builtin",
    )?;
    check(
        vm.format_value(&VmValue::Array(ba_id)) == "[|3|]",
        "fmt Bigarray via heap_array",
    )?;
    check(
        vm.invoke_callable_value(
            VmValue::Builtin {
                name: String::from("%identity"),
                arity: 1,
                applied_args: Vec::new(),
            },
            vec![VmValue::Int(77)],
        )? == VmValue::Int(77),
        "synchronous %identity invoke_callable_value",
    )?;
    exercise_vm_synthetic_units_and_effects(&mut vm, rec_id)
}

/// Exercises synthetic `"Stdlib"` publishing, `StdFs` errors, `eval_units_with_fs` remove/partial-read, effect/TCO/external/pattern edges on `vm`.
///
/// # Arguments
/// * `vm` - Active [`Vm`].
/// * `rec_id` - Live record [`HeapId`] on `vm`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_vm_synthetic_units_and_effects(vm: &mut Vm, rec_id: HeapId) -> OlangResult<()> {
    let mut s = vm.snapshot();
    s.shared_globals
        .insert(String::from("NonModSlot"), VmValue::Int(0));
    vm.restore_snapshot(s);
    let stdlib_extra = BytecodeUnit {
        unit_name: String::from("Stdlib"),
        source_file: String::from("stdlib/extra_cov.ml"),
        canonical_signature: String::new(),
        assumptions: Vec::new(),
        exports: Vec::new(),
        constants: vec![
            BcConst::String(String::from("__cov_scalar")),
            BcConst::Int(505),
            BcConst::String(String::from("NonModSlot")),
        ],
        functions: vec![BcFunction {
            name: String::from("__init"),
            arity: 0,
            code: vec![
                Instr::Const(1),
                Instr::StoreGlobal(0),
                Instr::MakeModule(0),
                Instr::StoreGlobal(2),
                Instr::Const(1),
                Instr::Return,
            ],
            line_table: vec![1; 6],
            patterns: Vec::new(),
            local_names: Vec::new(),
        }],
    };
    let _ = vm.eval_unit(stdlib_extra)?;

    let bad_stdfs = compile_source_to_unit(
        Path::new("bad_stdfs.ml"),
        r#"
let _ = try let oc = Out_channel.open_text "/nonexistent_olang_bc_test_dir_zzz/o" in Out_channel.flush oc with Sys_error _ -> ()
let _ = try Sys.remove "/nonexistent_olang_bc_test_dir_zzz/o" with Sys_error _ -> ()
let s = Printf.sprintf "%lx %lX %lo" 255l 255l 255l
"#,
        &SemaConfig::default(),
        None,
    )?;
    let _ = vm.eval_unit(bad_stdfs)?;

    let mem_fs = InMemoryFs::new();
    mem_fs.write_bytes(Path::new("victim.txt"), b"bye")?;
    let rm_u = compile_source_to_unit(
        Path::new("rm.ml"),
        r#"Out_channel.with_open_text "ephem.txt" Out_channel.close; Sys.remove "ephem.txt"; (Sys.is_directory "missing", Sys.is_directory "victim.txt", Sys.remove "victim.txt")"#,
        &SemaConfig::default(),
        None,
    )?;
    let _ = vm.eval_unit_with_fs(rm_u, &mem_fs)?;
    check(
        !mem_fs.exists(Path::new("victim.txt")),
        "journaled remove_file replayed",
    )?;

    let mut vm_no_dl = Vm::new()?;
    vm_no_dl.register_ffi_primitive("c_val_sym", 1, |_| Ok(VmValue::Int(9)));
    let u_val_ext = BytecodeUnit {
        unit_name: String::from("Ext0"),
        source_file: String::from("ext0.ml"),
        canonical_signature: String::new(),
        assumptions: Vec::new(),
        exports: Vec::new(),
        constants: vec![
            BcConst::String(String::from("c_val_sym")),
            BcConst::String(String::from("missing_no_dl")),
        ],
        functions: vec![BcFunction {
            name: String::from("__init"),
            arity: 0,
            code: vec![
                Instr::ResolveExternal {
                    sym_const: 0,
                    arity: 0,
                },
                Instr::Pop,
                Instr::ResolveExternal {
                    sym_const: 1,
                    arity: 1,
                },
                Instr::Return,
            ],
            line_table: vec![1; 4],
            patterns: Vec::new(),
            local_names: Vec::new(),
        }],
    };
    check(
        vm_no_dl.eval_unit(u_val_ext).is_err(),
        "no dynlib_port unresolved external",
    )?;
    exercise_vm_tail_effect_and_pattern_edges(vm, rec_id)
}

/// Exercises `GetField` on `Object`, `apply_tail_callable` trap/invalid/trace, `Effect` handler mismatches, `Shallow` inner handlers, and pattern mismatches.
///
/// # Arguments
/// * `vm` - Active [`Vm`].
/// * `rec_id` - Live record [`HeapId`] on `vm`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_vm_tail_effect_and_pattern_edges(vm: &mut Vm, rec_id: HeapId) -> OlangResult<()> {
    check(
        vm.invoke_callable_value(
            VmValue::Builtin {
                name: String::from("Effect.Shallow.continue_with"),
                arity: 3,
                applied_args: Vec::new(),
            },
            vec![VmValue::Int(0), VmValue::Unit, VmValue::Unit],
        )
        .is_err(),
        "continue_with non-ShallowCont",
    )?;
    let mut h_rec = BTreeMap::new();
    let id_fn = VmValue::Builtin {
        name: String::from("%identity"),
        arity: 1,
        applied_args: Vec::new(),
    };
    h_rec.insert(String::from("retc"), id_fn.clone());
    h_rec.insert(String::from("exnc"), id_fn.clone());
    h_rec.insert(String::from("effc"), id_fn.clone());
    let mut s = vm.snapshot();
    let h_hid = s.heap.alloc(HeapCell::Record(h_rec));
    vm.restore_snapshot(s);
    check(
        vm.invoke_callable_value(
            VmValue::Builtin {
                name: String::from("Effect.Shallow.continue_with"),
                arity: 3,
                applied_args: Vec::new(),
            },
            vec![
                VmValue::ShallowCont(rec_id),
                VmValue::Unit,
                VmValue::Record(h_hid),
            ],
        )
        .is_err(),
        "continue_with ShallowCont pointing to Record",
    )?;
    check(
        vm.invoke_callable_value(
            VmValue::Builtin {
                name: String::from("+"),
                arity: 2,
                applied_args: Vec::new(),
            },
            vec![VmValue::String(String::from("a")), VmValue::Int(1)],
        )
        .is_err(),
        "binary_op_builtin type error",
    )?;
    check(
        vm.invoke_callable_value(
            VmValue::Builtin {
                name: String::from("="),
                arity: 2,
                applied_args: Vec::new(),
            },
            vec![id_fn.clone(), id_fn],
        )
        .is_err(),
        "binary_op_builtin functional compare",
    )?;
    exercise_vm_ocaml_shallow_and_pattern_mismatches()
}

/// Exercises shallow inner handler capture, traced tail-call target, `BinaryOp::AddInt` fault, and cross-variant mismatches.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_vm_ocaml_shallow_and_pattern_mismatches() -> OlangResult<()> {
    let ocaml_edges = r"
type _ Effect.t += AskS : int Effect.t
exception LocalGenExn
let rec traced_tail n = if n <= 0 then 0 else traced_tail (n - 1)
let untraced_caller x = traced_tail x
let k1 = Effect.Shallow.fiber (fun () -> try Effect.perform AskS + 1 with Exit -> -1)
let h1 = {
  Effect.Shallow.retc = (fun x -> x);
  exnc = raise;
  effc = (fun (type a) (e : a Effect.t) ->
    match e with AskS -> Some (fun (k : (a, _) Effect.Shallow.continuation) ->
      Effect.Shallow.continue_with k 41 {
        Effect.Shallow.retc = (fun x -> x); exnc = raise;
        effc = (fun (type b) (_ : b Effect.t) -> None) }) | _ -> None)
}
let v1 = Effect.Shallow.continue_with k1 () h1
let m1 = match (Obj.magic LocalGenExn : int option) with Some x -> x | _ -> 0
let m2 = match (Obj.magic Not_found : int option) with Some x -> x | _ -> 0
let m3 = match (Obj.magic 0 : exn) with Not_found -> 1 | _ -> 2
let m4 = match (Obj.magic None : exn) with LocalGenExn -> 1 | Not_found -> 2 | _ -> 3
let t_res = untraced_caller 2
;;
(v1, m1, m2, m3, m4, t_res)
";
    let u_ed = compile_source_to_unit(
        Path::new("vm_ed.ml"),
        ocaml_edges,
        &SemaConfig::default(),
        None,
    )?;
    let mut vm2 = Vm::new()?;
    vm2.trace_function("traced_tail");
    let _ = vm2.eval_unit(u_ed)?;

    let u_bad_add = compile_source_to_unit(
        Path::new("bad_add.ml"),
        r#"(Obj.magic "s" : int) + 1"#,
        &SemaConfig::default(),
        None,
    )?;
    check(
        vm2.eval_unit(u_bad_add).is_err(),
        "non-int BinaryOp AddInt faults",
    )?;

    let u_sh_other = compile_source_to_unit(
        Path::new("sh_other.ml"),
        r"
type _ Effect.t += AskO : int Effect.t
let k = Effect.Shallow.fiber (fun () -> Effect.perform AskO)
let _ = Effect.Shallow.continue_with k () {
  Effect.Shallow.retc = (fun x -> x); exnc = raise;
  effc = (fun (type a) (_ : a Effect.t) -> Obj.magic (Ok 1)) }
",
        &SemaConfig::default(),
        None,
    )?;
    let _ = vm2.eval_unit(u_sh_other);
    exercise_vm_low_level_instr_and_hook_guards()
}

/// Exercises low-level synthetic instructions (`GetField` on `Object`, `PushTrap` + `TailCall`, invalid closure `TailCall`,
/// `LoadObjFieldOrGlobal`/`LoadScoped*` non-object/non-module fallbacks, unknown `ExtVariant` pattern, and mismatched effect hooks).
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_vm_low_level_instr_and_hook_guards() -> OlangResult<()> {
    let syn_ok = BytecodeUnit {
        unit_name: String::from("LowOk"),
        source_file: String::from("low_ok.ml"),
        canonical_signature: String::new(),
        assumptions: Vec::new(),
        exports: Vec::new(),
        constants: vec![
            BcConst::String(String::from("f")),
            BcConst::Int(12),
            BcConst::String(String::from("Not_found")),
        ],
        functions: vec![
            BcFunction {
                name: String::from("__init"),
                arity: 0,
                code: vec![
                    Instr::Const(1),
                    Instr::StoreGlobal(0),
                    Instr::MakeObject(1),
                    Instr::Dup,
                    Instr::Const(1),
                    Instr::SetObjField(0),
                    Instr::Pop,
                    Instr::GetField(0),
                    Instr::Pop,
                    Instr::Const(1),
                    Instr::LoadObjFieldOrGlobal(0),
                    Instr::Pop,
                    Instr::Const(1),
                    Instr::LoadScopedGlobal(0),
                    Instr::Pop,
                    Instr::Const(1),
                    Instr::LoadScopedExtCtor(2),
                    Instr::Pop,
                    Instr::Const(1),
                    Instr::TryMatch {
                        pat_idx: 0,
                        fail_pc: 21,
                    },
                    Instr::Const(1),
                    Instr::PushTrap(26),
                    Instr::MakeClosure {
                        func_id: 1,
                        capture_count: 0,
                    },
                    Instr::Const(1),
                    Instr::TailCall(1),
                    Instr::PopTrap,
                    Instr::Return,
                ],
                line_table: vec![1; 27],
                patterns: vec![BcPattern::ExtVariant {
                    tag: String::from("UnknownCustomExn"),
                    ctor_slot: 99,
                    payload: None,
                }],
                local_names: Vec::new(),
            },
            BcFunction {
                name: String::from("id1"),
                arity: 1,
                code: vec![Instr::LoadLocal(0), Instr::Return],
                line_table: vec![1, 1],
                patterns: Vec::new(),
                local_names: Vec::new(),
            },
        ],
    };
    let mut vm = Vm::new()?;
    let _ = vm.eval_unit(syn_ok)?;
    exercise_mismatched_effect_hooks_and_bad_tco()
}

/// Exercises mismatched `CompleteShallowBody` / `CompleteEffectBody` hooks and out-of-range `func_id` `TailCall`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected success.
fn exercise_mismatched_effect_hooks_and_bad_tco() -> OlangResult<()> {
    for want_shallow in [true, false] {
        let ret_u = BytecodeUnit {
            unit_name: String::from("H"),
            source_file: String::from("h.ml"),
            canonical_signature: String::new(),
            assumptions: Vec::new(),
            exports: Vec::new(),
            constants: vec![BcConst::Unit],
            functions: vec![BcFunction {
                name: String::from("__init"),
                arity: 0,
                code: vec![Instr::Return],
                line_table: vec![1],
                patterns: Vec::new(),
                local_names: Vec::new(),
            }],
        };
        let mut vm_ret = Vm::new()?;
        let uidx = vm_ret.mount_unit_for_execution(ret_u);
        let mut s2 = vm_ret.snapshot();
        s2.handlers.push(if want_shallow {
            HandlerEntry::Effect {
                frame_depth: 0,
                stack_depth: 0,
                retc: VmValue::Unit,
                exnc: VmValue::Unit,
                effc: VmValue::Unit,
                style: EffcStyle::Direct2Arg,
            }
        } else {
            HandlerEntry::ShallowEffect {
                frame_depth: 0,
                stack_depth: 0,
                retc: VmValue::Unit,
                exnc: VmValue::Unit,
                effc: VmValue::Unit,
            }
        });
        if let Some(f0) = s2.frames.first_mut() {
            f0.unit_idx = uidx;
            f0.post_return.push(if want_shallow {
                PostReturnHook::CompleteShallowBody
            } else {
                PostReturnHook::CompleteEffectBody
            });
        }
        s2.stack.push(VmValue::Unit);
        vm_ret.restore_snapshot(s2);
        check(
            vm_ret.step_once().is_err(),
            "missing matching effect handler errors",
        )?;
    }

    let bad_tco = BytecodeUnit {
        unit_name: String::from("BadTco"),
        source_file: String::from("bt.ml"),
        canonical_signature: String::new(),
        assumptions: Vec::new(),
        exports: Vec::new(),
        constants: vec![BcConst::Unit],
        functions: vec![BcFunction {
            name: String::from("__init"),
            arity: 0,
            code: vec![Instr::LoadLocal(0), Instr::Const(0), Instr::TailCall(1)],
            line_table: vec![1, 1, 1],
            patterns: Vec::new(),
            local_names: Vec::new(),
        }],
    };
    let mut vm_bt = Vm::new()?;
    let _ = vm_bt.mount_unit_for_execution(bad_tco);
    let mut sb = vm_bt.snapshot();
    if let Some(f0) = sb.frames.first_mut() {
        f0.locals.push(VmValue::Closure {
            unit_idx: 9999,
            func_id: 9999,
            captures: Vec::new(),
            applied_args: Vec::new(),
        });
    }
    vm_bt.restore_snapshot(sb);
    let _ = vm_bt.step_once()?;
    let _ = vm_bt.step_once()?;
    check(
        vm_bt.step_once().is_err(),
        "invalid func_id TailCall errors",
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

/// Covers `Gc.major_slice`, `Atomic.{exchange,compare_and_set,fetch_and_add}`, `Atomic.Loc.*`,
/// invalid `Obj.magic` cell error paths, and `Domain.spawn` transient GC root pinning.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn atomic_loc_gc_major_slice_and_domain_spawn_rooting_cover_all_branches() -> OlangResult<()> {
    let src = r#"
type box_rec = { mutable v : int; mutable atom_n : int [@atomic]; mutable atom_s : string [@atomic] }
let run () =
  let live = { v = 10; atom_n = 20; atom_s = "a" } in
  let a = Atomic.make_contended 5 in
  let old_a = Atomic.exchange a 7 in
  let cas_hit = Atomic.compare_and_set a 7 9 in
  let cas_miss = Atomic.compare_and_set a 7 99 in
  let prev_add = Atomic.fetch_and_add a 4 in
  let prev_loc = Atomic.Loc.fetch_and_add [%atomic.loc live.atom_n] 3 in
  let old_loc = Atomic.Loc.exchange [%atomic.loc live.atom_n] 30 in
  let loc_hit = Atomic.Loc.compare_and_set [%atomic.loc live.atom_n] 30 40 in
  let loc_miss = Atomic.Loc.compare_and_set [%atomic.loc live.atom_n] 30 50 in
  Atomic.Loc.incr [%atomic.loc live.atom_n];
  Atomic.Loc.decr [%atomic.loc live.atom_n];
  Atomic.Loc.set [%atomic.loc live.atom_s] "b";
  let str_loc = Atomic.Loc.get [%atomic.loc live.atom_s] in
  let total =
    try
      let f x y = x + y in
      f live.v
        (let h = Domain.spawn (fun () -> ignore (Gc.major_slice 8); Gc.compact (); Atomic.get a) in
         Domain.join h)
    with Sys_error _ -> 0
  in
  if cas_hit && (not cas_miss) && loc_hit && (not loc_miss) && str_loc = "b" then
    old_a + prev_add + prev_loc + old_loc + Atomic.Loc.get [%atomic.loc live.atom_n] + total
  else -1
let () = print_int (run ())
"#;
    let (_, stdout, _) = run_snippet(src)?;
    check(
        stdout == "120",
        "Atomic/Atomic.Loc/Domain.spawn/Gc.major_slice parity",
    )?;
    for bad_src in [
        "let _ = Atomic.exchange (Obj.magic (1, 2)) 3",
        "let _ = Atomic.compare_and_set (Obj.magic 0) 1 2",
        "let _ = Atomic.fetch_and_add (Obj.magic (1, 2)) 3",
        "let _ : int = Atomic.fetch_and_add (Obj.magic (Atomic.make \"s\")) 1",
        "let _ = incr (Obj.magic (Atomic.make \"s\"))",
    ] {
        let _ = run_snippet(bad_src);
    }
    Ok(())
}

/// Covers higher-order optional-parameter erasure in both `TailPos::NonTail` and `TailPos::Tail`
/// bytecode compilation as well as `ReplSession::eval_phrase`.
///
/// # Errors
/// Returns [`OlangError`] on compilation or runtime mismatch.
#[test]
fn bytecode_and_repl_higher_order_optional_erasure_tail_and_nontail() -> OlangResult<()> {
    let src = concat!(
        "type 'a shr = 'a -> int\n",
        "let f ?(k = 1) ?(m = 2) x = x + k + m\n",
        "let use_shr (h : int shr) = h 39\n",
        "let mk_tail () : int shr = f\n",
        "let () = print_int ((use_shr f) + ((mk_tail ()) 39))\n",
    );
    let (_, stdout, _) = run_snippet(src)?;
    check(
        stdout == "84",
        "bytecode NonTail Call and Tail TailCall optional-erasure parity",
    )?;

    let vfs = InMemoryFs::new();
    let mut repl = ReplSession::new()?;
    let out = repl.eval_phrase(
        "type 'a shr = 'a -> int;; let f ?(k = 1) x = x + k;; let use_shr (h : int shr) = h 41;; use_shr f;;",
        &vfs,
    )?;
    check(
        format!("{out:?}").contains("42"),
        "REPL phrase evaluation preserves erased_optional_args",
    )
}
