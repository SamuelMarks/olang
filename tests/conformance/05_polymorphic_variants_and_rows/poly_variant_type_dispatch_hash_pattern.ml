(** Clean-room conformance suite: `#type_abbrev` polymorphic variant dispatch patterns. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/03-gadts-and-polymorphic-variants.md#polymorphic-variants-and-row-polymorphism
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type base_event = [ `Ping | `Data of int ]
type ext_event = [ base_event | `Close of string ]

let handle_base : base_event -> int = function
  | `Ping -> 1
  | `Data n -> n * 10

let handle_ext : ext_event -> int = function
  | #base_event as b -> handle_base b
  | `Close reason -> String.length reason + 100

let () =
  let total = List.fold_left ( + ) 0 (List.map handle_ext [ `Ping; `Data 4; `Close "done" ]) in
  print_endline (Printf.sprintf "%d" total)
