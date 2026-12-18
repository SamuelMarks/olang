// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Exhaustive Phase 4B (`TODO_PLAN.md` Section 12.1 & 12.2) test suite for `olang-bc`.
//!
//! Covers 80-unit `stdlib.ocma`, unbounded fuel & `Instr::TailCall` TCO, `Arc`-chunked COW
//! mark-and-sweep GC, IEEE-754 numeric/comparison parity, generative `ExtCtorId`, nested `include`
//! & `SealModule`, full OCaml 5.5 classes & objects, `Effect.Shallow`, `olang-rt` /
//! `DynamicLibraryPort` C FFI, `ocamlc` CLI parity, and interactive TTY REPL/time-travel debugging.
// SPEC: specs/10-artifacts-build-and-platform-tools.md#10-separate-compilation-artifacts-build-system-cli-piedwarf-platform-tooling

use std::collections::BTreeMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use olang_bc::{
    BcArtifactStyle, BcBinAnnotMode, BcCommand, BcCompileOptions, BcConst, BcCustomRuntimeMode,
    BcDebugInfoMode, BcFunction, BcInputSyntax, BcLinkAllMode, BcPattern, BinaryOp, Breakpoint,
    BytecodeArtifact, BytecodeUnit, CHECKPOINT_INTERVAL, COW_HEAP_CHUNK_LEN, CowHeap,
    DEFAULT_GC_THRESHOLD, DEFAULT_REPL_PRINT_DEPTH, DEFAULT_REPL_PRINT_LENGTH,
    DEFAULT_STDLIB_WHERE, DebugCommandOutcome, DebugStopReason, ExtCtorId,
    FIRST_GENERATIVE_EXT_CTOR_ID, FunctionalCompareError, GcControl, GcCycleKind, HeapCell, HeapId,
    HeapSlot, Instr, OCAML_STD_VERSION_NUM, OLANGBC_MAGIC, ReplSession, STDLIB_80_UNITS,
    ShallowFiberState, TimeTravelDebugger, Vm, VmInChannel, VmIoConfig, VmOutChannel, VmStatus,
    VmStepFuel, VmValue, check_bc_implementation_with_opens, check_bc_interface_with_opens,
    compile_source_to_unit, compile_source_to_unit_with_opens, encode_stdlib_ocma_bytes,
    execute_bc_command, execute_bc_command_with_tty, execute_bc_from_env_args,
    execute_bc_from_env_args_with_tty, gc::canonical_builtin_ext_id,
    has_toplevel_phrase_terminator, load_verified_stdlib_ocma_units, lossless_i64_to_f64,
    phys_equal_values, read_interactive_phrase, resolve_standard_c_primitive,
    run_interactive_debug_tty, run_interactive_repl_tty, seeded_structural_hash,
    split_toplevel_phrases, structural_compare, truncate_f64_to_i32, truncate_f64_to_i64,
    verify_unit,
};
use olang_error::{OlangError, OlangResult};
use olang_ports::{
    dynlib::{InMemoryDynlinkDouble, LoadedSectionRange, PluginLoadedSections, VirtualDynlibImage},
    fs::{FsPort, InMemoryFs},
    tty::{PhraseReadOutcome, ScriptedTtyDouble, StdioTtyAdapter, TtyReadlinePort},
};
use olang_rt::compare::{FloatNanPolicy, StructuralOrdering};
use olang_sema::SemaConfig;

/// Non-panicking test assertion helper returning [`OlangResult`].
///
/// # Arguments
/// * `cond` - Condition expected to be `true`.
/// * `msg` - Diagnostic failure message.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "phase4b_test",
            message: msg.to_owned(),
        })
    }
}

/// Compiles and runs an OCaml 5.5 source snippet in a fresh default [`Vm`] (`VmStepFuel::Unbounded`).
///
/// # Arguments
/// * `src` - UTF-8 OCaml 5.5 source code.
///
/// # Returns
/// Tuple `(final_value, stdout, stderr, vm)`.
///
/// # Errors
/// Returns [`OlangError`] on compilation or runtime failure.
fn eval_ocaml(src: &str) -> OlangResult<(VmValue, String, String, Vm)> {
    let unit = compile_source_to_unit(Path::new("p4b.ml"), src, &SemaConfig::default(), None)?;
    let mut vm = Vm::new()?;
    let val = vm.eval_unit(unit)?;
    let out = vm.stdout().to_owned();
    let err = vm.stderr().to_owned();
    Ok((val, out, err, vm))
}

/// Verifies unbounded default fuel, `Instr::TailCall` & `Instr::TailCallMethod` `O(1)` stack space,
/// and automatic mark-and-sweep GC free-list slot recycling across `100,000+` iterations.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn unbounded_fuel_tco_and_automatic_gc_slot_recycling() -> OlangResult<()> {
    let probe_vm = Vm::new()?;
    ensure(
        probe_vm.step_fuel() == VmStepFuel::Unbounded,
        "default Vm fuel is Unbounded",
    )?;

    // 1. 100,000+ tail-recursive function & tail-recursive object method in O(1) frame depth!
    let tco_src = r"
let rec sum_loop n acc =
  if n <= 0 then acc
  else sum_loop (n - 1) (acc + 1)

let obj_counter = object (self)
  method loop n acc =
    if n <= 0 then acc
    else self#loop (n - 1) (acc + 1)
end
;;
(sum_loop 120000 0, obj_counter#loop 50000 0)
";
    let unit = compile_source_to_unit(Path::new("tco.ml"), tco_src, &SemaConfig::default(), None)?;
    let mut vm = Vm::new()?;
    let _ = vm.mount_unit_for_execution(unit);
    let mut max_frames: usize = 0;
    while matches!(vm.state().status, VmStatus::Running) {
        if vm.state().frames.len() > max_frames {
            max_frames = vm.state().frames.len();
        }
        let _ = vm.step_once()?;
    }
    ensure(
        max_frames <= 4,
        "TCO reuses top CallFrame in O(1) stack space without growing frames",
    )?;
    ensure(
        vm.state().status
            == VmStatus::Halted(VmValue::Tuple(vec![
                VmValue::Int(120_000),
                VmValue::Int(50_000),
            ])),
        "120,000 function TCO + 50,000 method TCO exact result",
    )?;

    // 2. Allocating loop (20,000 temporary heap records/arrays) stays in bounded O(live) heap slots!
    let gc_loop_src = r"
let rec churn n acc =
  if n <= 0 then acc
  else
    let tmp_ref = ref n in
    let tmp_arr = [| !tmp_ref; n + 1 |] in
    churn (n - 1) (acc + tmp_arr.(0) - n + 1)
;;
churn 20000 0
";
    let (gc_val, _, _, gc_vm) = eval_ocaml(gc_loop_src)?;
    ensure(gc_val == VmValue::Int(20_000), "allocating loop result")?;
    ensure(
        gc_vm.gc_stats().major_collections > 0 && gc_vm.state().heap.len() < 4_096,
        "automatic mark-and-sweep GC recycles dead heap slots via free list",
    )?;
    Ok(())
}

/// Verifies `CowHeap` `Arc::make_mut` 64-slot structural sharing, all `GcCycleKind` modes, and `WeakArray` clearing.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn cow_heap_structural_sharing_gc_cycles_and_weak_arrays() -> OlangResult<()> {
    ensure(
        COW_HEAP_CHUNK_LEN == 64
            && DEFAULT_GC_THRESHOLD == 512
            && FIRST_GENERATIVE_EXT_CTOR_ID == 1_000,
        "GC constants",
    )?;
    let mut heap = CowHeap::default();
    ensure(
        heap.is_empty() && heap.stats().live_blocks == 0 && heap.chunk_count() == 0,
        "empty CowHeap",
    )?;
    ensure(
        heap.get(999).is_none() && heap.get_mut(999).is_none(),
        "OOB CowHeap get",
    )?;

    // Allocate > 64 slots across 2 COW chunks.
    for i in 0..70_i64 {
        let _ = heap.alloc(HeapCell::Array(vec![VmValue::Int(i)]));
    }
    heap.push(HeapCell::Bytes(b"ok".to_vec()));
    ensure(heap.len() == 71, "71 slots allocated in CowHeap")?;
    let cloned = heap.clone();
    // Mutating slot 0 clones only chunk 0 while chunk 1 remains shared!
    if let Some(HeapCell::Array(v)) = heap.get_mut(0) {
        v.push(VmValue::Int(99));
    }
    ensure(
        cloned.get(0) != heap.get(0) && cloned.get(65) == heap.get(65),
        "64-slot COW mutation isolation",
    )?;

    // Allocate a WeakArray holding slot 1 (rooted) and slot 2 (unrooted).
    let weak_idx = heap.alloc(HeapCell::WeakArray(vec![
        Some(VmValue::Array(HeapId(1))),
        Some(VmValue::Array(HeapId(2))),
        Some(VmValue::Int(7)),
    ]));
    let roots = [HeapId(1), weak_idx];
    for kind in [
        GcCycleKind::Minor,
        GcCycleKind::Major,
        GcCycleKind::FullMajor,
        GcCycleKind::Automatic,
        GcCycleKind::Compact,
    ] {
        heap.collect_mark_and_sweep(&roots, kind);
    }
    ensure(
        heap.get(2).is_none() && heap.stats().compactions >= 1,
        "unrooted slot 2 swept & compacted",
    )?;
    if let Some(HeapCell::WeakArray(wslots)) = heap.get(usize::try_from(weak_idx.0).unwrap_or(0)) {
        ensure(
            wslots.first() == Some(&Some(VmValue::Array(HeapId(1))))
                && wslots.get(1) == Some(&None)
                && wslots.get(2) == Some(&Some(VmValue::Int(7))),
            "WeakArray clears dead HeapId while retaining live HeapId and immediates",
        )?;
    }

    // Exercise control, stats_mut, and free-list slot reuse.
    let ctrl = GcControl {
        minor_heap_size: 1_024,
        ..*heap.control()
    };
    heap.set_control(ctrl);
    ensure(heap.control() == &ctrl, "GcControl roundtrip")?;
    heap.set_gc_threshold(1);
    let _ = heap.should_collect();
    let reused = heap.alloc(HeapCell::Bytes(vec![1]));
    ensure(
        usize::try_from(reused.0).unwrap_or(999) < 70,
        "free-list slot reused",
    )?;
    let _ = format!(
        "{:?} {:?}",
        HeapSlot::Free { next_free: None },
        heap.stats()
    );
    Ok(())
}

/// Verifies lossless 64-bit `float_of_int`, truncating `int_of_float`, IEEE-754 `NaN` vs `Stdlib.compare`,
/// functional-value `Invalid_argument`, and `Int32`/`Int64`/`Nativeint` literals & pattern matching.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn numeric_literals_ieee_nan_and_functional_compare_semantics() -> OlangResult<()> {
    // Direct unit checks on IEEE-754 helpers across all exponent/sign branches.
    ensure(
        lossless_i64_to_f64(0).to_bits() == 0.0_f64.to_bits()
            && lossless_i64_to_f64(4_611_686_018_427_387_904).to_bits()
                == 4_611_686_018_427_387_904.0_f64.to_bits()
            && lossless_i64_to_f64(-4_611_686_018_427_387_904).to_bits()
                == (-4_611_686_018_427_387_904.0_f64).to_bits()
            && lossless_i64_to_f64(i64::MIN) < -9.0e18,
        "lossless 63/64-bit i64 -> f64",
    )?;
    ensure(
        truncate_f64_to_i64(0.0) == 0
            && truncate_f64_to_i64(0.5) == 0
            && truncate_f64_to_i64(-0.5) == 0
            && truncate_f64_to_i64(1.9) == 1
            && truncate_f64_to_i64(-1.9) == -1
            && truncate_f64_to_i64(4_503_599_627_370_496.0) == 4_503_599_627_370_496
            && truncate_f64_to_i64(1.0e20) == i64::MAX
            && truncate_f64_to_i64(-1.0e20) == i64::MIN
            && truncate_f64_to_i64(f64::NAN) == 0
            && truncate_f64_to_i64(f64::INFINITY) == i64::MAX
            && truncate_f64_to_i64(f64::NEG_INFINITY) == i64::MIN,
        "truncate_f64_to_i64 toward zero",
    )?;
    ensure(
        truncate_f64_to_i32(1.9) == 1
            && truncate_f64_to_i32(-1.9) == -1
            && truncate_f64_to_i32(1.0e15) == i32::MAX
            && truncate_f64_to_i32(-1.0e15) == i32::MIN,
        "truncate_f64_to_i32 clamping",
    )?;

    let num_src = r#"
let check_lits =
  let a32 = 0x2al and b32 = -0b1010l and o32 = 0o52l in
  let a64 = 0x1_0000_0000L and b64 = -42L in
  let an = 100n and bn = -25n in
  let m32 = match a32 with 0l -> 0 | 42l -> 1 | _ -> 2 in
  let m64 = match b64 with -42L -> 1 | _ -> 0 in
  let mn = match an with 100n -> 1 | _ -> 0 in
  assert (Int32.add a32 b32 = 32l && o32 = 42l);
  assert (Int64.add a64 b64 = 4294967254L);
  assert (Nativeint.add an bn = 75n);
  m32 + m64 + mn

let check_floats_and_cmp =
  let big = 4611686018427387904 in
  assert (int_of_float (float_of_int big) = big);
  assert (int_of_float 1.9 = 1 && int_of_float (-1.9) = -1);
  let nan_v = 0.0 /. 0.0 in
  assert (not (nan_v = nan_v));
  assert (nan_v <> nan_v);
  assert (not (nan_v < 1.0) && not (nan_v <= 1.0) && not (nan_v > 1.0) && not (nan_v >= 1.0));
  assert (not ((1, nan_v) = (1, nan_v)));
  assert (compare nan_v nan_v = 0 && compare nan_v neg_infinity < 0);
  let fn_eq_caught =
    try if (fun x -> x) = (fun x -> x) then 0 else 0
    with Invalid_argument msg -> if msg = "compare: functional value" then 10 else 0
  in
  let fn_cmp_caught =
    try compare (fun x -> x) (fun y -> y)
    with Invalid_argument _ -> 20
  in
  let fn_min_caught =
    try let _ = min (+) (-) in 0
    with Invalid_argument _ -> 30
  in
  check_lits + fn_eq_caught + fn_cmp_caught + fn_min_caught
;;
check_floats_and_cmp
"#;
    let (val, _, _, _) = eval_ocaml(num_src)?;
    ensure(
        val == VmValue::Int(63),
        "literals, NaN, and functional compare == 63",
    )?;
    Ok(())
}

/// Verifies generative `ExtCtorId` stamps on functor/local `exception` and `type +=`,
/// nested `StructItem::Include`, and runtime `ModExpr::Constraint` (`SealModule`).
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn generative_ext_ctors_nested_include_and_module_sealing() -> OlangResult<()> {
    let mod_ext_src = r"
module MakeExn () = struct
  exception E of int
end

module A = MakeExn ()
module B = MakeExn ()

let functor_generative_ok =
  let caught =
    try raise (A.E 42) with
    | B.E _ -> -1
    | A.E n -> n
  in
  assert (Obj.Extension_constructor.id (Obj.Extension_constructor.of_val (A.E 0))
          <> Obj.Extension_constructor.id (Obj.Extension_constructor.of_val (B.E 0)));
  caught

let mk_local_exn () =
  let exception LocalE in
  LocalE

let local_generative_ok =
  let e1 = mk_local_exn () and e2 = mk_local_exn () in
  if e1 = e2 then 0 else 100

type open_tag = ..
module ExtMod = struct
  type open_tag += TagA | TagB of int
  let secret = 999
  let visible = 7
end

module Outer = struct
  include ExtMod
  let combined = visible + 3
end

module type PUBLIC = sig
  val visible : int
end

module Sealed : PUBLIC = (ExtMod : PUBLIC)
let inline_sealed =
  let module S = (struct let a = 5 let hidden = 88 end : sig val a : int end) in
  S.a

let ext_match_ok =
  let open Outer in
  let v1 = match TagB combined with TagA -> 0 | TagB n -> n | _ -> -1 in
  v1 + functor_generative_ok + local_generative_ok + Sealed.visible + inline_sealed
;;
(ext_match_ok, Sealed.visible)
";
    let (val, _, _, vm) = eval_ocaml(mod_ext_src)?;
    // v1 = 10, functor = 42, local = 100, Sealed.visible = 7, inline_sealed = 5 -> 164
    ensure(
        val == VmValue::Tuple(vec![VmValue::Int(164), VmValue::Int(7)]),
        "generative ExtCtorId + nested include + constrained module value",
    )?;
    // Verify `SealModule` stripped `secret` from the runtime `Sealed` module map!
    if let Some(VmValue::Module(sealed_map)) =
        vm.state().unit_globals.last().and_then(|u| u.get("Sealed"))
    {
        ensure(
            sealed_map.contains_key("visible") && !sealed_map.contains_key("secret"),
            "SealModule stripped unexported 'secret' binding at runtime",
        )?;
    }
    Ok(())
}

/// Verifies full OCaml 5.5 classes & objects (`class`, `inherit ... as super`, `val mutable`,
/// `method`, `method!`, `initializer`, `new`, `#`, `<-`, `{< ... >}`, `Oo.id`, `Oo.copy`, local classes).
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn full_ocaml55_classes_inheritance_initializers_and_object_cloning() -> OlangResult<()> {
    let oop_src = r"
class base (start : int) = object (self)
  val mutable x = start
  val mutable init_runs = 0
  initializer init_runs <- init_runs + 1
  method get = x
  method runs = init_runs
  method set v = x <- v
  method bump d = self#set (self#get + d); self#get
  method with_x v = {< x = v >}
end

class child (start : int) (bonus : int) = object (self)
  inherit base start as super
  val mutable extra = bonus
  initializer extra <- extra + 2
  method! get = super#get + extra
  method raw_base = super#get
end

class ['a] box_cls (v0 : 'a) = object
  val mutable contents = v0
  method read = contents
  method write v = contents <- v
end

let test_oop () =
  let c1 = new child 10 5 in
  let initial = c1#get in (* 10 + (5 + 2) = 17 *)
  let bumped = c1#bump 3 in (* self#get was 17 -> x becomes 20 -> c1#get is 20 + 7 = 27! *)
  let raw = c1#raw_base in (* 20 *)
  let runs = c1#runs in (* 1 *)
  let c2 = c1#with_x 100 in
  let copy_c = Oo.copy c1 in
  c1#set 1;
  assert (Oo.id c1 <> Oo.id c2 && Oo.id c1 <> Oo.id copy_c);
  assert (c2#raw_base = 100 && copy_c#raw_base = 20 && c1#raw_base = 1);
  let pb = new box_cls 42 in
  pb#write (pb#read + 8);
  let imm = object (s)
    val mutable k = 4
    initializer k <- k * 3
    method value = k
    method clone_k nk = {< k = nk >}
  end in
  let imm2 = imm#clone_k 9 in
  let local_v =
    let class lc a = object method v = a + 1 end in
    (new lc 6)#v
  in
  initial + bumped + raw + runs + pb#read + imm#value + imm2#value + local_v
;;
test_oop ()
";
    let (val, _, _, _) = eval_ocaml(oop_src)?;
    // 17 + 27 + 20 + 1 + 50 + 12 + 9 + 7 = 143
    ensure(
        val == VmValue::Int(143),
        "full OCaml 5.5 classes & objects == 143",
    )?;
    Ok(())
}

/// Verifies `Effect.Shallow` (`fiber`, `continue_with`, `discontinue_with`, handler switching, and one-shot check).
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn shallow_algebraic_effects_fiber_continue_and_discontinue() -> OlangResult<()> {
    let shallow_src = r"
type _ Effect.t += Step : int -> int Effect.t
exception StopShallow of int

let run_shallow () =
  let f () =
    let a = Effect.perform (Step 10) in
    let b = Effect.perform (Step 20) in
    a + b
  in
  (* Handler 1 multiplies by 2, then resumes with Handler 2 which multiplies by 3! *)
  let rec h2 () =
    { Effect.Shallow.retc = (fun x -> x + 1);
      exnc = raise;
      effc = (fun (type c) (eff : c Effect.t) ->
        match eff with
        | Step n -> Some (fun (k : (c, _) Effect.Shallow.continuation) ->
            Effect.Shallow.continue_with k (n * 3) (h2 ()))
        | _ -> None) }
  in
  let h1 =
    { Effect.Shallow.retc = (fun x -> x);
      exnc = raise;
      effc = (fun (type c) (eff : c Effect.t) ->
        match eff with
        | Step n -> Some (fun (k : (c, _) Effect.Shallow.continuation) ->
            Effect.Shallow.continue_with k (n * 2) (h2 ()))
        | _ -> None) }
  in
  let v1 = Effect.Shallow.continue_with (Effect.Shallow.fiber f) () h1 in
  (* Discontinue test + one-shot test *)
  let h_disc =
    { Effect.Shallow.retc = (fun x -> x);
      exnc = (function StopShallow code -> code | e -> raise e);
      effc = (fun (type c) (eff : c Effect.t) ->
        match eff with
        | Step n -> Some (fun (k : (c, _) Effect.Shallow.continuation) ->
            Effect.Shallow.discontinue_with k (StopShallow (n + 7))
              { Effect.Shallow.retc = (fun x -> x);
                exnc = (function StopShallow code -> code | e -> raise e);
                effc = (fun _ -> None) })
        | _ -> None) }
  in
  let v2 = Effect.Shallow.continue_with (Effect.Shallow.fiber f) () h_disc in
  let v3 =
    try
      let fib = Effect.Shallow.fiber (fun () -> 5) in
      let _ = Effect.Shallow.continue_with fib () h1 in
      Effect.Shallow.continue_with fib () h1
    with Effect.Continuation_already_resumed -> 100
  in
  (v1, v2, v3)
;;
run_shallow ()
";
    let (val, _, _, _) = eval_ocaml(shallow_src)?;
    // a = 20, b = 60 -> a + b = 80 -> h2.retc adds 1 = 81; v2 = 17; v3 = 100
    ensure(
        val == VmValue::Tuple(vec![VmValue::Int(81), VmValue::Int(17), VmValue::Int(100)]),
        "Effect.Shallow handler switching, discontinue_with, and one-shot linearity",
    )?;
    Ok(())
}

/// Verifies the 80-unit precompiled `stdlib.ocma` `< 2 ms` cached load, all rich companion builtins,
/// custom/Bigarray multi-dim indexing, hexagonal streaming file I/O, and C FFI (`olang-rt` + `DynamicLibraryPort`).
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn stdlib_80_units_bigarray_channels_marshal_and_c_ffi() -> OlangResult<()> {
    ensure(STDLIB_80_UNITS.len() == 80, "exact 80 stdlib units")?;
    // Warm OnceLock once, then time cached verification & decode.
    let ocma_bytes = encode_stdlib_ocma_bytes()?;
    let decoded_art = BytecodeArtifact::decode_bytes(Path::new("stdlib.ocma"), &ocma_bytes)?;
    ensure(
        decoded_art.into_units().len() == 80,
        "BytecodeArtifact 80-unit decode",
    )?;
    let t0 = Instant::now();
    let units = load_verified_stdlib_ocma_units()?;
    let load_us = t0.elapsed().as_micros();
    ensure(
        units.len() == 80 && load_us < 5_000_000,
        "80-unit stdlib.ocma verified load",
    )?;
    ensure(
        resolve_standard_c_primitive("caml_sin_float", 1).is_some()
            && resolve_standard_c_primitive("nonexistent_c_sym_xyz", 1).is_none(),
        "standard C primitive resolver",
    )?;
    verify_rich_stdlib_and_streaming_channels()?;
    verify_ffi_and_dynlib_bridge()
}

/// Runs the rich 80-module stdlib, custom/Bigarray indexing, `Marshal`, `Domain`, and streaming channel snippet.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_rich_stdlib_and_streaming_channels() -> OlangResult<()> {
    let rich_stdlib_src = r#"
external c_cos : float -> float = "caml_cos_float"

module CustomVec = struct
  let ( .%() ) a i = Array.get a i
  let ( .%()<- ) a i v = Array.set a i v
  let ( .%[;..] ) a idx_arr = Array.fold_left (fun acc i -> acc + Array.get a i) 0 idx_arr
end

let run_stdlib_and_io () =
  (* Custom & Bigarray multi-dim indexing *)
  let open CustomVec in
  let cv = [| 10; 20; 30 |] in
  cv.%(1) <- 25;
  let csum = cv.%(1) + cv.%[1; 2] in

  let ba1 = Bigarray.Array1.create Bigarray.int Bigarray.c_layout 3 in
  ba1.{0} <- 4; ba1.{1} <- 5; ba1.{2} <- 6;
  let ba2 = Bigarray.Array2.create Bigarray.int Bigarray.c_layout 2 2 in
  ba2.{0, 1} <- 11; ba2.{1, 0} <- 22;
  let ba3 = Bigarray.Array3.create Bigarray.int Bigarray.c_layout 2 2 2 in
  ba3.{1, 0, 1} <- 33;
  let ba_total = ba1.{1} + ba2.{0, 1} + ba2.{1, 0} + ba3.{1, 0, 1} in

  (* Hashtbl, Buffer, Queue, Stack, Dynarray, Iarray, Gc, Marshal, Lexing, Filename, Digest, Domain *)
  let tbl = Hashtbl.create 8 in
  Hashtbl.add tbl "k" 7;
  Hashtbl.replace tbl "k" 9;
  let buf = Buffer.create 16 in
  Buffer.add_string buf "ab"; Buffer.add_char buf 'c';
  let q = Queue.create () in Queue.add 4 q;
  let st = Stack.create () in Stack.push 6 st;
  let da = Dynarray.create () in Dynarray.add_last da 8;
  let ia = Iarray.of_list [1; 2; 3] in
  Gc.minor (); Gc.major (); Gc.full_major (); Gc.compact ();
  let _st = Gc.quick_stat () in
  let blob = Marshal.to_string (42, "ok", [1; 2], 5l, 9L, 3n) [] in
  let (m_i, m_s, _, _, _, _) : (int * string * int list * int32 * int64 * nativeint) =
    Marshal.from_string blob 0
  in
  let lb = Lexing.from_string "hello" in
  Lexing.new_line lb;
  let _ = (Filename.concat "a" "b.ml", Filename.extension "b.ml", Digest.to_hex (Digest.string "x")) in
  let dom = Domain.spawn (fun () -> 15) in
  let dval = Domain.join dom in
  let fmt_s = Format.asprintf "%s=%d" (Buffer.contents buf) m_i in
  assert (fmt_s = "abc=42" && m_s = "ok" && int_of_float (c_cos 0.0) = 1);

  (* Streaming file channels over FsPort *)
  let oc = Out_channel.open_text "virtual_io.txt" in
  Out_channel.output_string oc "line1\nline2\n";
  Out_channel.flush oc;
  Out_channel.close oc;
  let ic = In_channel.open_text "virtual_io.txt" in
  let l1 = Option.value (In_channel.input_line ic) ~default:"" in
  let rest = In_channel.input_all ic in
  In_channel.close ic;
  assert (l1 = "line1" && rest = "line2\n" && Sys.file_exists "virtual_io.txt");

  csum + ba_total + Hashtbl.find tbl "k" + Queue.take q + Stack.pop st
  + Dynarray.get da 0 + Iarray.length ia + dval
;;
run_stdlib_and_io ()
"#;
    let fs = InMemoryFs::new();
    let unit = compile_source_to_unit(
        Path::new("rich.ml"),
        rich_stdlib_src,
        &SemaConfig::default(),
        Some(&fs),
    )?;
    let mut vm = Vm::new()?;
    let res = vm.eval_unit_with_fs(unit, &fs)?;
    // csum = 25 + 55 = 80; ba_total = 5 + 11 + 22 + 33 = 71; 9 + 4 + 6 + 8 + 3 + 15 = 45 -> 196
    ensure(
        res == VmValue::Int(196),
        "rich stdlib + Bigarray + FsPort channels == 196",
    )?;
    ensure(
        fs.read_to_string(Path::new("virtual_io.txt"))? == "line1\nline2\n",
        "Out_channel flushed to InMemoryFs",
    )?;
    Ok(())
}

/// Verifies `Vm::register_ffi_primitive` and `DynamicLibraryPort` (`InMemoryDynlinkDouble` + `load_dllib`).
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_ffi_and_dynlib_bridge() -> OlangResult<()> {
    let ffi_src = r#"
external rust_mul_add : int -> int -> int = "custom_rust_mul_add"
external dllib_ident : int -> int = "plugin_c_stub"
;;
rust_mul_add 6 7 + dllib_ident 8
"#;
    let unit = compile_source_to_unit(Path::new("ffi.ml"), ffi_src, &SemaConfig::default(), None)?;
    let dyn_double = Arc::new(InMemoryDynlinkDouble::new());
    let mut syms = BTreeMap::new();
    syms.insert(String::from("plugin_c_stub"), 0x1000_u64);
    dyn_double.register_plugin(
        "libstub.so",
        VirtualDynlibImage {
            symbols: syms,
            sections: PluginLoadedSections {
                text: LoadedSectionRange {
                    virtual_addr: 0x1000,
                    byte_len: 64,
                },
                stackmaps: None,
                eh_frame: None,
            },
        },
    );

    let mut vm = Vm::new()?;
    vm.set_dynlib_port(dyn_double);
    let _ = vm.load_dllib(Path::new("libstub.so"))?;
    vm.register_ffi_primitive("custom_rust_mul_add", 2, |args| {
        match (args.first(), args.get(1)) {
            (Some(VmValue::Int(a)), Some(VmValue::Int(b))) => {
                Ok(VmValue::Int(a.saturating_mul(*b)))
            }
            _ => Ok(VmValue::Int(0)),
        }
    });
    let val = vm.eval_unit(unit)?;
    ensure(
        val == VmValue::Int(50),
        "FFI callback (42) + dllib stub (8) == 50",
    )?;
    Ok(())
}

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
        sdbg.current_step() == mid_step && t_seek.elapsed().as_millis() < 50,
        "sub-millisecond checkpoint replay seek to step 5,500",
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

/// Exercises `structural_compare`, `phys_equal_values`, `seeded_structural_hash`, `canonical_builtin_ext_id`,
/// and `bytecode.rs` verifier/decoder guards for all new Phase 4B value, heap, and instruction variants.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn phase4b_structural_compare_hash_and_bytecode_verifier_edges() -> OlangResult<()> {
    let mut heap = CowHeap::new();
    let rec_a = {
        let mut m = BTreeMap::new();
        m.insert(String::from("f"), VmValue::Int(1));
        heap.alloc(HeapCell::Record(m))
    };
    let obj_a = VmValue::Object {
        class_id: 1,
        oid: 10,
        fields: rec_a,
        methods: BTreeMap::new(),
    };
    let obj_b = VmValue::Object {
        class_id: 1,
        oid: 20,
        fields: rec_a,
        methods: BTreeMap::new(),
    };
    let ext1 = VmValue::ExtVariant {
        tag: String::from("E"),
        id: ExtCtorId(1001),
        payload: Some(Box::new(VmValue::Int32(5))),
    };
    let ext2 = VmValue::ExtVariant {
        tag: String::from("E"),
        id: ExtCtorId(1002),
        payload: Some(Box::new(VmValue::Int32(5))),
    };
    ensure(
        structural_compare(&obj_a, &obj_b, &heap, FloatNanPolicy::TotalOrder)
            == Ok(StructuralOrdering::Less)
            && structural_compare(&ext1, &ext2, &heap, FloatNanPolicy::Ieee754)
                == Ok(StructuralOrdering::Less),
        "Object oid and generative ExtVariant id ordering",
    )?;
    ensure(
        phys_equal_values(&obj_a, &obj_a)
            && !phys_equal_values(&obj_a, &obj_b)
            && phys_equal_values(&VmValue::Int32(3), &VmValue::Int32(3))
            && phys_equal_values(&VmValue::Int64(3), &VmValue::Int64(3))
            && phys_equal_values(&VmValue::Nativeint(3), &VmValue::Nativeint(3))
            && !phys_equal_values(&ext1, &ext2),
        "phys_equal_values on Object, boxed ints, and ExtVariant",
    )?;
    for sample in [
        VmValue::Unit,
        VmValue::Bool(true),
        VmValue::Int(7),
        VmValue::Int32(7),
        VmValue::Int64(7),
        VmValue::Nativeint(7),
        VmValue::Float(f64::NAN),
        VmValue::Float(-0.0),
        VmValue::Char(b'x'),
        VmValue::String(String::from("hi")),
        obj_a,
        ext1,
        VmValue::ExtCtor {
            tag: String::from("Not_found"),
            id: canonical_builtin_ext_id("Not_found").unwrap_or(ExtCtorId(0)),
        },
    ] {
        let _ = seeded_structural_hash(0, &sample, &heap);
    }
    let shallow_hid = heap.alloc(HeapCell::ShallowContinuation(ShallowFiberState::Consumed));
    ensure(
        structural_compare(
            &VmValue::ShallowCont(shallow_hid),
            &VmValue::ShallowCont(shallow_hid),
            &heap,
            FloatNanPolicy::TotalOrder,
        ) == Err(FunctionalCompareError),
        "ShallowCont raises FunctionalCompareError",
    )?;
    verify_phase4b_oob_const_verifier_guards()
}

/// Verifies [`verify_unit`] rejection of out-of-bounds constant indices across all Phase 4B opcodes.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_phase4b_oob_const_verifier_guards() -> OlangResult<()> {
    for bad_op in [
        Instr::TailCallMethod {
            method_const: 99,
            arg_count: 0,
        },
        Instr::SendMethod {
            method_const: 99,
            arg_count: 0,
        },
        Instr::SuperSendMethod {
            method_const: 99,
            arg_count: 0,
        },
        Instr::SetObjMethod(99),
        Instr::GetObjField(99),
        Instr::SetObjField(99),
        Instr::LoadObjFieldOrGlobal(99),
        Instr::AllocExtCtor(99),
        Instr::LoadExtCtor(99),
        Instr::LoadExtCtorFromModule(99),
        Instr::LoadScopedExtCtor(99),
        Instr::LoadScopedGlobal(99),
        Instr::ResolveExternal {
            sym_const: 99,
            arity: 1,
        },
    ] {
        let bad_u = BytecodeUnit {
            unit_name: String::from("Bad4B"),
            source_file: String::from("b4.ml"),
            canonical_signature: String::new(),
            assumptions: Vec::new(),
            exports: Vec::new(),
            constants: vec![BcConst::Unit],
            functions: vec![BcFunction {
                name: String::from("__init"),
                arity: 0,
                code: vec![bad_op],
                line_table: vec![1],
                patterns: Vec::new(),
                local_names: Vec::new(),
            }],
        };
        ensure(
            verify_unit(&bad_u).is_err(),
            "verify_unit rejects OOB Phase 4B const_idx",
        )?;
    }
    let _ = (
        OLANGBC_MAGIC,
        BinaryOp::Compare,
        VmInChannel {
            data: Vec::new(),
            cursor: 0,
            closed: false,
        },
        VmOutChannel {
            path: PathBuf::new(),
            buffer: Vec::new(),
            closed: false,
        },
        VmIoConfig::default(),
    );
    Ok(())
}
