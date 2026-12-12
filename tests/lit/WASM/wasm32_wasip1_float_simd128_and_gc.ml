(** End-to-end `wasm32-wasip1` flat `floatarray` `f64x2` `SIMD128` kernel, `BiBOP` minor/major GC, `Weak`, `Ephemeron`, and `Gc.finalise` under `Wasmtime`. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#flat-float-arrays-and-generational-write-barriers
   REQUIRES: wasmtime, wasm-rt-wasip1
   RUN: %olang --target wasm32-wasip1 -O3 %s -o %t.wasm
   RUN: %wasmtime run -W tail-call=y -W exceptions=y %t.wasm | %FileCheck %s
*)

(* CHECK: simd_dot=52838400 floatarray_sum=8256
   CHECK: weak_pinned=true weak_transient_cleared=true weak_dropped_cleared=true
   CHECK: eph_live=777 eph_cleared=0 finalised_count=2
*)

type tracked_box = { label : string; mutable payload : int }

module BoxKey = struct
  type t = tracked_box

  let equal (a : t) (b : t) : bool = a == b
  let hash (a : t) : int = Hashtbl.hash a.label
end

module EphTbl = Ephemeron.K1.Make (BoxKey)

let make_box (label : string) (payload : int) : tracked_box =
  { label; payload = Sys.opaque_identity payload }

let install_pinned_weak (w : tracked_box Weak.t) (holder : tracked_box option ref) : unit =
  Weak.set w 0 !holder

let install_pinned_ephemeron
    (tbl : int EphTbl.t)
    (holder : tracked_box option ref) : unit =
  match !holder with
  | Some k -> EphTbl.add tbl k 777
  | None -> ()

let lookup_pinned_ephemeron
    (tbl : int EphTbl.t)
    (holder : tracked_box option ref) : int =
  match !holder with
  | Some k -> (match EphTbl.find_opt tbl k with Some v -> v | None -> -1)
  | None -> -1

let register_transient_items
    (w : tracked_box Weak.t)
    (dead_tbl : int EphTbl.t)
    (final_hits : int ref) : unit =
  let transient_weak = make_box "ephemeral_weak" 101 in
  Weak.set w 1 (Some transient_weak);
  let transient_key = make_box "ephemeral_key" 202 in
  EphTbl.add dead_tbl transient_key 999;
  let fin_a = make_box "fin_a" 303 in
  let fin_b = make_box "fin_b" 404 in
  Gc.finalise (fun _ -> incr final_hits) fin_a;
  Gc.finalise_last (fun () -> incr final_hits) fin_b

let run_simd_f64x2_kernel () : int * int =
  let n = 128 in
  let xs : float array = Array.init n (fun i -> Float.of_int (i + 1) *. 0.5) in
  let ys : float array = Array.init n (fun i -> Float.of_int ((i * 3) + 2) *. 0.25) in
  let out : float array = Array.make n 0.0 in
  for _round = 1 to 200 do
    for i = 0 to n - 1 do
      out.(i) <- out.(i) +. (xs.(i) *. ys.(i))
    done
  done;
  let total = ref 0.0 in
  for i = 0 to n - 1 do
    total := !total +. out.(i)
  done;
  let fa = Float.Array.init n (fun i -> Float.of_int (i + 1)) in
  let fa_sum = ref 0.0 in
  for i = 0 to Float.Array.length fa - 1 do
    fa_sum := !fa_sum +. Float.Array.get fa i
  done;
  (Int.of_float (Float.round !total), Int.of_float (Float.round !fa_sum))

let () =
  let simd_dot, fa_sum = run_simd_f64x2_kernel () in
  Printf.printf "simd_dot=%d floatarray_sum=%d\n" simd_dot fa_sum;

  let w : tracked_box Weak.t = Weak.create 2 in
  let pinned = ref (Some (make_box "pinned" 42)) in
  (Sys.opaque_identity install_pinned_weak) w pinned;

  let live_tbl : int EphTbl.t = EphTbl.create 4 in
  let live_key = ref (Some (make_box "live_key" 7)) in
  (Sys.opaque_identity install_pinned_ephemeron) live_tbl live_key;

  let dead_tbl : int EphTbl.t = EphTbl.create 4 in
  let final_hits = ref 0 in
  (Sys.opaque_identity register_transient_items) w dead_tbl final_hits;

  for batch = 1 to 64 do
    let _churn = Array.init 128 (fun j -> (batch, j, batch + j)) in
    if batch land 7 = 0 then Gc.minor ()
  done;
  Gc.full_major ();
  Gc.full_major ();

  let weak_pinned = Weak.check w 0 in
  let weak_transient_cleared = not (Weak.check w 1) in
  let eph_live_val = (Sys.opaque_identity lookup_pinned_ephemeron) live_tbl live_key in
  EphTbl.clean dead_tbl;
  let eph_cleared = EphTbl.length dead_tbl in

  pinned := None;
  live_key := None;
  Gc.full_major ();
  Gc.full_major ();
  let weak_dropped_cleared = not (Weak.check w 0) in

  Printf.printf
    "weak_pinned=%b weak_transient_cleared=%b weak_dropped_cleared=%b\n"
    weak_pinned
    weak_transient_cleared
    weak_dropped_cleared;
  Printf.printf
    "eph_live=%d eph_cleared=%d finalised_count=%d\n"
    eph_live_val
    eph_cleared
    !final_hits
