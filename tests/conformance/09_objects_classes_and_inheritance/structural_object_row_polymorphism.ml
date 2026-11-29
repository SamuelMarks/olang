(** Clean-room conformance suite: open structural object row polymorphism (`< area : float; .. >`). *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/05-objects-and-classes.md#objects-and-method-dispatch
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let double_area (shape : < area : float ; .. >) : float = shape#area *. 2.0

let () =
  let rect =
    object
      method width = 4.0
      method height = 5.5
      method area = 22.0
    end
  in
  let disc =
    object
      method alpha = "circle"
      method area = 12.5
      method zoom = 3
    end
  in
  let total = double_area rect +. double_area disc in
  print_endline (Printf.sprintf "%.1f %s %.1f" total disc#alpha rect#width)
