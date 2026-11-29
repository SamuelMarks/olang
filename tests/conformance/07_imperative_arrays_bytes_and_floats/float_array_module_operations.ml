(** Clean-room conformance suite: `Float.Array` creation, indexing, folds, and bounds checks. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#flat-float-arrays-and-generational-write-barriers
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let caught_oob (thunk : unit -> unit) : bool =
  try
    thunk ();
    false
  with Invalid_argument _ -> true

let () =
  let fa = Float.Array.create 5 in
  for i = 0 to 4 do
    Float.Array.set fa i (Float.of_int (i + 1) *. 1.5)
  done;
  let mapped = Float.Array.map (fun x -> (x *. 2.0) +. 0.5) fa in
  let total = Float.Array.fold_left ( +. ) 0.0 mapped in
  let neg_oob = caught_oob (fun () -> ignore (Float.Array.get fa (-1))) in
  let hi_oob = caught_oob (fun () -> Float.Array.set fa 5 0.0) in
  print_endline
    (Printf.sprintf
       "len=%d e2=%.2f total=%.2f oob=%b,%b"
       (Float.Array.length mapped)
       (Float.Array.get mapped 2)
       total
       neg_oob
       hi_oob)
