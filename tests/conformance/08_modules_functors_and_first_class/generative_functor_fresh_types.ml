(** Clean-room conformance suite: generative functor `()` fresh exception and type identities. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/04-modules-and-functors.md#applicative-and-generative-functors
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

module MintFresh () = struct
  type t = int
  exception Tag of int
  let wrap n = Tag n
  let unwrap = function
    | Tag n -> Some n
    | _ -> None
end

module G1 = MintFresh ()
module G2 = MintFresh ()

let () =
  let e1 = G1.wrap 11 in
  let e2 = G2.wrap 11 in
  (* Distinct generative functor applications allocate distinct runtime exception slots. *)
  let g1_sees_e1 = G1.unwrap e1 in
  let g1_sees_e2 = G1.unwrap e2 in
  let g2_sees_e2 = G2.unwrap e2 in
  assert (g1_sees_e1 = Some 11);
  assert (g1_sees_e2 = None);
  assert (g2_sees_e2 = Some 11);
  print_endline "generative_distinct_ok"
