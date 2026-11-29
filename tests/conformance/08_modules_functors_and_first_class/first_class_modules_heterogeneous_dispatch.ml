(** Clean-room conformance suite: first-class module packing, dynamic mutation, and heterogeneous lists. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/04-modules-and-functors.md#recursive-and-first-class-modules
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

module type OP = sig
  type a
  val seed : a
  val step : a -> int
end

module AddOp = struct
  type a = int
  let seed = 15
  let step n = n + 27
end

module MulOp = struct
  type a = int
  let seed = 6
  let step n = n * 9
end

let run_int_op (m : (module OP with type a = int)) (extra : int) : int =
  let module M = (val m : OP with type a = int) in
  M.step (M.seed + extra)

type any_op = Pack : (module OP with type a = 'x) * 'x -> any_op

let eval_any (Pack (m, v)) : int =
  let module M = (val m) in
  M.step v

module StrLenOp = struct
  type a = string
  let seed = ""
  let step s = String.length s
end

let () =
  let slot = ref (module AddOp : OP with type a = int) in
  let r1 = run_int_op !slot 3 in
  slot := (module MulOp : OP with type a = int);
  let r2 = run_int_op !slot 2 in
  let het =
    [
      Pack ((module AddOp), 10);
      Pack ((module StrLenOp), "first_class");
    ]
  in
  let r3 = List.fold_left (fun acc item -> acc + eval_any item) 0 het in
  print_endline (Printf.sprintf "%d %d %d" r1 r2 r3)
