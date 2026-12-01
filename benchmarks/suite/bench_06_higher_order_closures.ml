(** Clean-room benchmark 06: higher-order curried combinators and indirect closure table dispatch. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)

let compose (f : int -> int) (g : int -> int) (x : int) : int = f (g x)

let affine (mul : int) (bias : int) (x : int) : int =
  ((x * mul) + bias) land 0x3fffffff

let build_stage_table () : (int -> int) array =
  Array.init 16 (fun idx ->
      let f1 = affine ((idx * 2) + 3) (idx + 7) in
      let f2 = affine (idx + 5) ((idx * 11) + 1) in
      compose f1 f2)

let () =
  let stages = build_stage_table () in
  let state = ref 19 in
  for step = 1 to 250_000 do
    let fn_slot = stages.(step land 15) in
    state := fn_slot (!state lxor step)
  done;
  print_int !state;
  print_newline ()
