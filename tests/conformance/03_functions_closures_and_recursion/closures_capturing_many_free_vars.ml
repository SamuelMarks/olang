(** Clean-room conformance suite: closures capturing 0, 1, 2, 8, and 32 mixed free variables. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#tagged-immediates-and-heap-headers
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let make_zero () = fun x -> x + 1

let make_one a = fun x -> x + a

let make_two a s = fun x -> x + a + String.length s

let make_eight v0 v1 v2 v3 v4 v5 v6 f7 =
  fun x -> x + v0 + v1 + v2 + v3 + v4 + v5 + v6 + Float.to_int f7

let make_thirty_two base =
  let c00 = base + 0 and c01 = base + 1 and c02 = base + 2 and c03 = base + 3 in
  let c04 = base + 4 and c05 = base + 5 and c06 = base + 6 and c07 = base + 7 in
  let c08 = base + 8 and c09 = base + 9 and c10 = base + 10 and c11 = base + 11 in
  let c12 = base + 12 and c13 = base + 13 and c14 = base + 14 and c15 = base + 15 in
  let c16 = Float.of_int (base + 16) and c17 = "s17" and c18 = Some (base + 18) and c19 = base + 19 in
  let c20 = base + 20 and c21 = base + 21 and c22 = base + 22 and c23 = base + 23 in
  let c24 = base + 24 and c25 = base + 25 and c26 = base + 26 and c27 = base + 27 in
  let c28 = base + 28 and c29 = base + 29 and c30 = base + 30 and c31 = base + 31 in
  fun x ->
    let opt_v = match c18 with Some n -> n | None -> 0 in
    x + c00 + c01 + c02 + c03 + c04 + c05 + c06 + c07
    + c08 + c09 + c10 + c11 + c12 + c13 + c14 + c15
    + Float.to_int c16 + String.length c17 + opt_v + c19
    + c20 + c21 + c22 + c23 + c24 + c25 + c26 + c27
    + c28 + c29 + c30 + c31

let () =
  let f0 = Sys.opaque_identity (make_zero ()) in
  let f1 = Sys.opaque_identity (make_one 5) in
  let f2 = Sys.opaque_identity (make_two 7 "abcd") in
  let f8 = Sys.opaque_identity (make_eight 1 2 3 4 5 6 7 8.0) in
  let f32 = Sys.opaque_identity (make_thirty_two 1) in
  print_endline (Printf.sprintf "%d %d %d %d %d" (f0 10) (f1 10) (f2 10) (f8 10) (f32 10))
