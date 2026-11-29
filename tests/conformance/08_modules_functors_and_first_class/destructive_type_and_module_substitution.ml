(** Clean-room conformance suite: destructive `:=` type and module substitutions on signatures. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/04-modules-and-functors.md#structures-and-signatures
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

module InnerImpl = struct
  type u = string
  let describe n = string_of_int (n * 2)
end

module type FULL = sig
  type t
  module Sub : sig
    type u
    val describe : t -> u
  end
  val step : t -> Sub.u
end

module type REDUCED = FULL with type t := int and module Sub := InnerImpl

module Concrete : REDUCED = struct
  let step x = InnerImpl.describe (x + 5)
end

let () =
  print_endline (Concrete.step 16)
