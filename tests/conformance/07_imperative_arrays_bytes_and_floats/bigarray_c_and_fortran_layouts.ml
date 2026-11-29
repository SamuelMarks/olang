(** Clean-room conformance suite: `Bigarray` C 0-based row-major vs Fortran 1-based column-major layouts. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#flat-float-arrays-and-generational-write-barriers
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

open Bigarray

let () =
  let a1 = Array1.init float64 c_layout 6 (fun i -> Float.of_int (i * 10)) in
  let sub1 = Array1.sub a1 2 3 in
  sub1.{1} <- 999.0;
  (* Zero-copy aliasing updates parent `a1` at index 3. *)
  assert (a1.{3} = 999.0);

  let mat_c = Array2.create int32 c_layout 2 3 in
  for r = 0 to 1 do
    for c = 0 to 2 do
      mat_c.{r, c} <- Int32.of_int ((r * 10) + c)
    done
  done;
  let row1 = Array2.slice_left mat_c 1 in
  row1.{2} <- 77l;

  let mat_f = Array2.create int32 fortran_layout 2 3 in
  for c = 1 to 3 do
    for r = 1 to 2 do
      mat_f.{r, c} <- Int32.of_int ((c * 100) + r)
    done
  done;
  let sub_f = Array2.sub_right mat_f 2 2 in
  sub_f.{2, 1} <- 888l;

  let gen = Genarray.create int64 c_layout [| 2; 2; 2 |] in
  Genarray.fill gen 5L;
  Genarray.set gen [| 1; 0; 1 |] 42L;

  print_endline
    (Printf.sprintf
       "%.0f %ld %ld %Ld"
       a1.{3}
       mat_c.{1, 2}
       mat_f.{2, 2}
       (Genarray.get gen [| 1; 0; 1 |]))
