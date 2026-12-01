(** Clean-room benchmark 02: OCaml 5.3 deep effect handler fast-path fusion (`match ... with effect`). *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)

type _ Effect.t += Ask_bias : int Effect.t

let guarded_step (x : int) (acc : int) : int =
  match ((x * 1103515245) + 12345 + acc) land 0x3fffffff with
  | v -> v lxor (x lsr 3)
  | effect Ask_bias, k -> Effect.Deep.continue k 42

let () =
  let acc = ref 7 in
  for i = 1 to 1_500_000 do
    acc := guarded_step i !acc
  done;
  print_int !acc;
  print_newline ()
