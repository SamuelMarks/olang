(** Clean-room conformance suite: generative local module exceptions have distinct tags. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/04-modules-and-functors.md#structures-and-signatures
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let make_exn_codec () =
  let module M = struct
    exception Local of int
  end in
  let inject n = M.Local n in
  let project = function
    | M.Local n -> Some n
    | _ -> None
  in
  (inject, project)

let () =
  let inj1, proj1 = make_exn_codec () in
  let inj2, proj2 = make_exn_codec () in
  let e1 = inj1 11 in
  let e2 = inj2 11 in
  assert (proj1 e1 = Some 11);
  assert (proj2 e2 = Some 11);
  assert (proj1 e2 = None);
  assert (proj2 e1 = None);
  assert (e1 <> e2);
  print_endline "generative_local_exn_ok"
