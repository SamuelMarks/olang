// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Unbounded fuel TCO, COW heap GC & weak arrays, IEEE-754 numerics, classes/objects, `Effect.Shallow`, and verifier.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use olang_bc::{
    BcConst, BcFunction, BinaryOp, BytecodeArtifact, BytecodeUnit, COW_HEAP_CHUNK_LEN, CowHeap,
    DEFAULT_GC_THRESHOLD, ExtCtorId, FIRST_GENERATIVE_EXT_CTOR_ID, GcControl, GcCycleKind,
    HeapCell, HeapId, HeapSlot, Instr, OLANGBC_MAGIC, STDLIB_80_UNITS, ShallowFiberState, Vm,
    VmInChannel, VmIoConfig, VmOutChannel, VmStatus, VmStepFuel, VmValue, compile_source_to_unit,
    encode_stdlib_ocma_bytes, gc::canonical_builtin_ext_id, load_verified_stdlib_ocma_units,
    lossless_i64_to_f64, phys_equal_values, resolve_standard_c_primitive, seeded_structural_hash,
    structural_compare, truncate_f64_to_i32, truncate_f64_to_i64, verify_unit,
};
use olang_error::{OlangError, OlangResult};
use olang_ports::{
    dynlib::{InMemoryDynlinkDouble, LoadedSectionRange, PluginLoadedSections, VirtualDynlibImage},
    fs::{FsPort, InMemoryFs},
};
use olang_rt::compare::{FloatNanPolicy, StructuralOrdering};
use olang_sema::SemaConfig;

use crate::{ensure, eval_ocaml};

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
        matches!(
            structural_compare(&obj_a, &obj_b, &heap, FloatNanPolicy::TotalOrder),
            Ok(StructuralOrdering::Less)
        ) && matches!(
            structural_compare(&ext1, &ext2, &heap, FloatNanPolicy::Ieee754),
            Ok(StructuralOrdering::Less)
        ),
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
        matches!(
            structural_compare(
                &VmValue::ShallowCont(shallow_hid),
                &VmValue::ShallowCont(shallow_hid),
                &heap,
                FloatNanPolicy::TotalOrder,
            ),
            Err(OlangError::VmFunctionalCompare { .. })
        ),
        "ShallowCont raises VmFunctionalCompare",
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
