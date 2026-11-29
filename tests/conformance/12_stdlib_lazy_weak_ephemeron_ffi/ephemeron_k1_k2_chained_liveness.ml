(** Clean-room conformance suite: `Ephemeron.K1` and `Ephemeron.K2` chained key-driven liveness. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#lazy-weak-ephemerons-and-finalisers
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type key_box = { mutable k_id : int; salt : string }

module KeyHash = struct
  type t = key_box
  let equal = ( == )
  let hash (k : key_box) = k.k_id
end

module Tbl1 = Ephemeron.K1.Make (KeyHash)
module Tbl2 = Ephemeron.K2.Make (KeyHash) (KeyHash)

type chain_payload =
  | Link of key_box
  | Leaf of int

let[@inline never] populate_chain (tbl : chain_payload Tbl1.t) (anchor : key_box option ref) : unit =
  let k1 = { k_id = 1; salt = String.concat "_" [ "k"; "1" ] } in
  let k2 = { k_id = 2; salt = String.concat "_" [ "k"; "2" ] } in
  (* `k2` is reachable SOLELY through `k1`'s ephemeron data slot! *)
  Tbl1.add tbl k1 (Link k2);
  Tbl1.add tbl k2 (Leaf 42);
  anchor := Some k1

let[@inline never] populate_k2
    (tbl : int Tbl2.t)
    (anchor_a : key_box option ref)
    (anchor_b : key_box option ref) : unit =
  let ka = { k_id = 10; salt = String.concat "_" [ "k"; "a" ] } in
  let kb = { k_id = 20; salt = String.concat "_" [ "k"; "b" ] } in
  Tbl2.add tbl (ka, kb) 777;
  anchor_a := Some ka;
  anchor_b := Some kb

let[@inline never] clear_ref (r : key_box option ref) : unit =
  r := None

let () =
  let direct_k = { k_id = 5; salt = "direct" } in
  let direct_e1 = Ephemeron.K1.make direct_k 100 in
  let direct_q = Ephemeron.K1.query direct_e1 direct_k in
  assert (direct_q = Some 100);
  ignore (Sys.opaque_identity direct_k);

  let tbl1 : chain_payload Tbl1.t = Tbl1.create 8 in
  let root_k1 : key_box option ref = Sys.opaque_identity (ref None) in
  populate_chain tbl1 root_k1;
  Gc.full_major ();
  Gc.full_major ();
  let chain_alive = (Tbl1.stats_alive tbl1).num_bindings = 2 in
  (* Keep `root_k1` observably live past the first GC check before clearing! *)
  assert (Option.is_some (Sys.opaque_identity !root_k1));

  clear_ref root_k1;
  Gc.full_major ();
  Gc.full_major ();
  let chain_cleared = (Tbl1.stats_alive tbl1).num_bindings = 0 in

  let tbl2 : int Tbl2.t = Tbl2.create 8 in
  let root_ka : key_box option ref = Sys.opaque_identity (ref None) in
  let root_kb : key_box option ref = Sys.opaque_identity (ref None) in
  populate_k2 tbl2 root_ka root_kb;
  Gc.full_major ();
  Gc.full_major ();
  let k2_both = (Tbl2.stats_alive tbl2).num_bindings = 1 in
  assert (Option.is_some (Sys.opaque_identity !root_ka));
  assert (Option.is_some (Sys.opaque_identity !root_kb));

  (* Dropping just ONE key (`kb`) clears the `K2` ephemeron entry across major GC! *)
  clear_ref root_kb;
  Gc.full_major ();
  Gc.full_major ();
  let k2_cleared = (Tbl2.stats_alive tbl2).num_bindings = 0 in
  assert (Option.is_some (Sys.opaque_identity !root_ka));

  print_endline
    (Printf.sprintf
       "chain_alive=%b chain_cleared=%b k2_both=%b k2_cleared=%b"
       chain_alive
       chain_cleared
       k2_both
       k2_cleared)
