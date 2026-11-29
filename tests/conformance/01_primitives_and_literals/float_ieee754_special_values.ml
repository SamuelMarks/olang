(** Clean-room conformance suite: IEEE-754 signed zeros, infinities, and NaN order. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#scalar-and-arithmetic-semantics
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let () =
  let pz = 0.0 in
  let nz = Float.neg (Sys.opaque_identity 0.0) in
  let nan_v = 0.0 /. (Sys.opaque_identity 0.0) in
  assert (pz = nz);
  assert (1.0 /. pz = Float.infinity);
  assert (1.0 /. nz = Float.neg_infinity);
  assert (not (nan_v = nan_v) && Float.equal nan_v nan_v);
  assert (nan_v <> nan_v);
  assert (Float.sign_bit nz && not (Float.sign_bit pz) && Float.compare nz pz = 0);
  assert (Float.compare nan_v nan_v = 0);
  assert (Float.compare nan_v Float.neg_infinity < 0);
  print_endline
    (Printf.sprintf "%b %d %d"
       (Float.is_nan nan_v)
       (Float.compare nz pz)
       (Float.compare nan_v nan_v))
