(** Clean-room benchmark 01: 63-bit tagged immediate algebraic linear-combination tail recursion. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)

let rec series_reduce (fuel : int) (acc : int) : int =
  if fuel = 0 then acc
  else
    (series_reduce [@tailcall])
      (fuel - 1)
      ((acc
       + (fuel * 2654435761)
       + (fuel * 40503)
       + (fuel * 65537)
       + (fuel * 1315423911)
       - (fuel * 31)
       + (fuel * 17)
       + (fuel * 33)
       + (fuel * 65)
       + (fuel * 129)
       + (fuel * 257)
       + (fuel * 513)
       + (fuel * 1025)
       - (fuel * 7)
       + (fuel * 19)
       + (fuel * 37)
       + (fuel * 73))
      land 0x3fffffff_fffffff)

let () =
  let ans = series_reduce 40_000_000 0x5a5a_5a5a in
  print_int ans;
  print_newline ()
