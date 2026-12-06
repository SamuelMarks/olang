(** Clean-room conformance suite: 2-word inline method cache cold miss, warm hit, alternation, and GC invalidation. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/05-objects-and-classes.md#objects-and-method-dispatch
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type scorer = < eval : int -> int >

let make_alpha base : scorer =
  (object
     method pad_a = 10
     method eval x = (x * 3) + base
   end :> scorer)

let make_beta scale : scorer =
  (object
     method eval x = (x * scale) - 5
     method pad_x = 1
     method pad_y = 2
   end :> scorer)

let invoke_site (s : scorer) (x : int) : int =
  s#eval x

let () =
  (* 1. Cold miss followed by 999 warm monomorphic hits on the exact same vtable: *)
  let mono = make_alpha 7 in
  let sum_mono = ref 0 in
  for i = 0 to 999 do
    sum_mono := !sum_mono + invoke_site mono (i land 15)
  done;

  (* 2. Polymorphic alternation between two distinct vtable layouts at the same call site: *)
  let alt_a = make_alpha 11 in
  let alt_b = make_beta 5 in
  let sum_alt = ref 0 in
  for i = 0 to 511 do
    let recv = if (i land 1) = 0 then alt_a else alt_b in
    sum_alt := !sum_alt + invoke_site recv (i mod 13)
  done;

  (* 3. Ephemeral young objects interleaved with minor and full-major GC cycles: *)
  let sum_gc = ref 0 in
  for round = 0 to 23 do
    let eph = if (round mod 2) = 0 then make_alpha round else make_beta (round + 2) in
    sum_gc := !sum_gc + invoke_site eph (round + 1);
    if (round mod 6) = 5 then Gc.minor ();
    if round = 15 then Gc.full_major ()
  done;

  print_endline (Printf.sprintf "%d %d %d" !sum_mono !sum_alt !sum_gc)
