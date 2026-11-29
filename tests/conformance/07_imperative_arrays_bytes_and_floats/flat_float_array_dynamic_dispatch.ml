(** Clean-room conformance suite: flat `float array` dynamic `Double_array_tag` dispatch. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#flat-float-arrays-and-generational-write-barriers
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let poly_swap_and_blit (arr : 'a array) (dst : 'a array) : 'a * 'a =
  let first = Array.get arr 0 in
  let last_idx = Array.length arr - 1 in
  let last = Array.get arr last_idx in
  Array.set arr 0 last;
  Array.set arr last_idx first;
  Array.blit arr 0 dst 0 (Array.length arr);
  (Array.get dst 0, Array.get dst last_idx)

let () =
  let flt_src = Array.make 4 1.5 in
  flt_src.(0) <- 2.25;
  flt_src.(3) <- 9.75;
  assert (Obj.tag (Obj.repr flt_src) = Obj.double_array_tag);
  let flt_dst = Array.make 4 0.0 in
  let f0, f3 = poly_swap_and_blit flt_src flt_dst in

  let int_src = [| 10; 20; 30; 40 |] in
  assert (Obj.tag (Obj.repr int_src) = 0);
  let int_dst = Array.make 4 0 in
  let i0, i3 = poly_swap_and_blit int_src int_dst in

  let opt_src : float option array = [| Some 3.5; None; Some 7.0 |] in
  assert (Obj.tag (Obj.repr opt_src) = 0);
  let opt_dst : float option array = Array.make 3 None in
  let o0, o2 = poly_swap_and_blit opt_src opt_dst in
  let opt_sum =
    (match o0 with Some v -> v | None -> 0.0)
    +. (match o2 with Some v -> v | None -> 0.0)
  in
  print_endline (Printf.sprintf "%.2f %.2f %d %d %.2f" f0 f3 i0 i3 opt_sum)
