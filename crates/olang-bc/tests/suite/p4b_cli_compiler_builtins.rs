// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Phase 4B CLI flags, warnings, OOP compiler lowering, stdlib C primitive table, and numeric/I/O builtins.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use olang_bc::{
    BcArtifactStyle, BcCommand, HeapId, TimeTravelDebugger, Vm, VmValue, cached_stdlib_ocma_units,
    check_bc_implementation_with_opens, check_bc_interface_with_opens, compile_source_to_unit,
    compile_source_to_unit_with_opens, compile_typed_module, encode_stdlib_ocma_bytes,
    execute_bc_command_with_tty, execute_bc_from_env_args, load_verified_stdlib_ocma_units,
    resolve_standard_c_primitive, run_interactive_debug_tty,
};
use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::{FsPort, InMemoryFs},
    tty::ScriptedTtyDouble,
};
use olang_sema::SemaConfig;
use olang_syntax::parser::parse_implementation_with_source_map;

use crate::{FailingFsDouble, check, run_snippet};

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
  let _ = (Filename.is_relative "a/b", Filename.is_relative "/a/b", Filename.check_suffix "a.ml" ".ml", Filename.chop_suffix "a.ml" ".ml") in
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
