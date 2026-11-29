(** Clean-room conformance suite: `include` shadowing and `module type of` signature extraction. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/04-modules-and-functors.md#structures-and-signatures
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

module Base = struct
  type t = int
  let offset = 10
  let eval x = x + offset
end

module type BASE_SIG = module type of Base

module Extended : sig
  include BASE_SIG
  val triple : t -> int
end = struct
  include Base
  let offset = 25
  let triple x = eval x * 3 + offset
end

let () =
  print_endline (Printf.sprintf "offset=%d triple=%d" Extended.offset (Extended.triple 4))
