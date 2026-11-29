(** Clean-room conformance suite: conjunctive payload types `&` in closed polymorphic variants. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/03-gadts-and-polymorphic-variants.md#polymorphic-variants-and-row-polymorphism
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let merge_narrow
    (choose_first : bool)
    (x : [< `Tag of int & int | `Empty ])
    (y : [< `Tag of int | `Empty ]) =
  match if choose_first then x else y with
  | `Tag n -> n + 1
  | `Empty -> 0

let accept_conj (v : [< `Item of [> `A ] & [< `A | `B ] ]) =
  match v with
  | `Item `A -> 10
  | `Item `B -> 20

let () =
  let r1 = merge_narrow true (`Tag 41) `Empty in
  let r2 = accept_conj (`Item `A) in
  print_endline (Printf.sprintf "%d %d" r1 r2)
