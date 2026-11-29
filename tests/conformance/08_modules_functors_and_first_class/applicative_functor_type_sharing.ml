(** Clean-room conformance suite: applicative functor path-dependent type sharing (`F(A).t = F(A).t`). *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/04-modules-and-functors.md#applicative-and-generative-functors
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

module type SEED = sig
  type key
  val base : int
  val encode : key -> int
end

module MakeStamped (S : SEED) : sig
  type t
  val mint : S.key -> t
  val combine : t -> t -> int
end = struct
  type t = int
  let mint k = S.base + S.encode k
  let combine a b = a + b
end

module SeedA = struct
  type key = string
  let base = 1000
  let encode = String.length
end

module Left = MakeStamped (SeedA)
module Right = MakeStamped (SeedA)

let () =
  (* Applicative functor equality permits passing `Right.t` directly to `Left.combine`! *)
  let x : Left.t = Left.mint "ocaml" in
  let y : Right.t = Right.mint "mlir" in
  let total = Left.combine x y in
  print_endline (Printf.sprintf "%d" total)
