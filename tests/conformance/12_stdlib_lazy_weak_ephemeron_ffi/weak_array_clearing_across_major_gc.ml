(** Clean-room conformance suite: `Weak` pointer array retention and clearing across major GC. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#lazy-weak-ephemerons-and-finalisers
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type node = { tag : string; num : int }

let populate_ephemeral (w : node Weak.t) (idx : int) : unit =
  let temp = { tag = "transient"; num = idx + 100 } in
  Weak.set w idx (Some temp)

let () =
  let w : node Weak.t = Weak.create 2 in
  let strong_anchor = ref (Some { tag = "pinned"; num = 1 }) in
  Weak.set w 0 !strong_anchor;
  (Sys.opaque_identity populate_ephemeral) w 1;

  Gc.full_major ();
  Gc.full_major ();

  let pinned_alive = Weak.check w 0 in
  let transient_cleared = not (Weak.check w 1) in

  strong_anchor := None;
  Gc.full_major ();
  Gc.full_major ();
  let pinned_cleared_after_drop = not (Weak.check w 0) in

  print_endline
    (Printf.sprintf
       "pinned_alive=%b transient_cleared=%b after_drop=%b"
       pinned_alive
       transient_cleared
       pinned_cleared_after_drop)
