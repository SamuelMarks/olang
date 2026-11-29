(** Clean-room conformance suite: inline method cache thrashing across 16 distinct method tables. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/05-objects-and-classes.md#objects-and-method-dispatch
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type worker = < compute : int -> int >

let table : worker array =
  [|
    (object method m01 = 1 method compute x = x + 1 end :> worker);
    (object method a02 = 2 method compute x = x + 2 method z02 = 0 end :> worker);
    (object method compute x = x + 3 method z03 = 3 end :> worker);
    (object method a04 = 1 method b04 = 2 method compute x = x + 4 end :> worker);
    (object method b05 = 1 method compute x = x + 5 method y05 = 2 end :> worker);
    (object method a06 = 1 method b06 = 2 method c06 = 3 method compute x = x + 6 end :> worker);
    (object method compute x = x + 7 method x07 = 1 method y07 = 2 end :> worker);
    (object method d08 = 8 method compute x = x + 8 end :> worker);
    (object method a09 = 1 method e09 = 2 method compute x = x + 9 method z09 = 3 end :> worker);
    (object method compute x = x + 10 method p10 = 1 method q10 = 2 method r10 = 3 end :> worker);
    (object method a11 = 1 method b11 = 2 method c11 = 3 method d11 = 4 method compute x = x + 11 end :> worker);
    (object method f12 = 12 method compute x = x + 12 method w12 = 0 end :> worker);
    (object method a13 = 1 method g13 = 2 method compute x = x + 13 end :> worker);
    (object method compute x = x + 14 method u14 = 1 end :> worker);
    (object method a15 = 1 method b15 = 2 method compute x = x + 15 method v15 = 3 end :> worker);
    (object method a16 = 1 method b16 = 2 method c16 = 3 method compute x = x + 16 method z16 = 4 end :> worker);
  |]

let () =
  let acc = ref 0 in
  for iter = 0 to 1599 do
    let w = table.(iter land 15) in
    (* Single call site alternating across 16 distinct vtable layouts! *)
    acc := !acc + w#compute (iter mod 7)
  done;
  print_endline (Printf.sprintf "%d" !acc)
