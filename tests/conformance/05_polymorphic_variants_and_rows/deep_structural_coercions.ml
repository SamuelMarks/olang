(** Clean-room conformance suite: deep `(e : sub :> super)` variance coercions. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/03-gadts-and-polymorphic-variants.md#polymorphic-variants-and-row-polymorphism
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type narrow = [ `A | `B of int ]
type wide = [ `A | `B of int | `C of string ]

let () =
  let xs_narrow : narrow list = [ `A; `B 15 ] in
  let xs_wide = (xs_narrow : narrow list :> wide list) in
  let fn_wide : wide -> int = function
    | `A -> 1
    | `B n -> n
    | `C s -> String.length s
  in
  let fn_narrow = (fn_wide : wide -> int :> narrow -> int) in
  let sum_wide = List.fold_left (fun acc v -> acc + fn_wide v) 0 (`C "xyz" :: xs_wide) in
  print_endline (Printf.sprintf "%d %d" sum_wide (fn_narrow (`B 8)))
