(** Clean-room conformance suite: immediate objects, mutable instance fields, and `self` dispatch. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/05-objects-and-classes.md#objects-and-method-dispatch
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let make_counter (start : int) =
  object (self)
    val mutable x = start
    method inc = x <- x + 1
    method add_steps n = for _ = 1 to n do self#inc done
    method get = x
  end

let () =
  let c1 = make_counter 10 in
  let c2 = make_counter 100 in
  c1#inc;
  c1#add_steps 4;
  c2#add_steps 3;
  (* Distinct immediate objects receive distinct runtime object IDs in slot 1. *)
  assert (Oo.id c1 <> Oo.id c2);
  print_endline (Printf.sprintf "%d %d %b" c1#get c2#get (Oo.id c1 < Oo.id c2))
