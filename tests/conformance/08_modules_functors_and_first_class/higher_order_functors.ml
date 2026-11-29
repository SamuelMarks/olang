(** Clean-room conformance suite: higher-order functors taking and returning functors. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/04-modules-and-functors.md#applicative-and-generative-functors
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

module type MONOID = sig
  type t
  val zero : t
  val op : t -> t -> t
end

module type TRANSFORMER = functor (M : MONOID) -> MONOID with type t = M.t

module Twice : TRANSFORMER =
functor
  (M : MONOID)
  ->
  struct
    type t = M.t
    let zero = M.zero
    let op x y = M.op (M.op x y) y
  end

module Compose (F : TRANSFORMER) (G : TRANSFORMER) : TRANSFORMER =
functor
  (M : MONOID)
  ->
  F (G (M))

module IntSum = struct
  type t = int
  let zero = 0
  let op = ( + )
end

module Quad = Compose (Twice) (Twice) (IntSum)

let () =
  let res = Quad.op 10 3 in
  print_endline (Printf.sprintf "zero=%d res=%d" Quad.zero res)
