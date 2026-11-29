(** Clean-room conformance suite: signature sealing, field reordering, and runtime block thinning. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/04-modules-and-functors.md#structures-and-signatures
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

module Raw = struct
  type token = int
  let secret = 100
  let beta x = x + secret
  let alpha = 7
  let unused_helper y = y * 2
end

module type SEALED = sig
  type token
  val alpha : token
  val beta : token -> int
end

(* Coercion drops `secret` and `unused_helper` and reverses `beta`/`alpha` field order! *)
module Sealed : SEALED = Raw

let () =
  let raw_words = Obj.size (Obj.repr Raw.alpha |> fun _ -> Obj.repr (module Raw : SEALED)) in
  let sealed_repr = Obj.repr (module Sealed : SEALED) in
  assert (Obj.size sealed_repr = 2);
  assert (raw_words = 2);
  let computed = Sealed.beta Sealed.alpha in
  print_endline (Printf.sprintf "size=%d res=%d unused=%d" (Obj.size sealed_repr) computed (Raw.unused_helper 3))
