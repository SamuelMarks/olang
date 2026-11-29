(** Clean-room conformance suite: virtual classes, private methods, and `initializer` ordering. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/05-objects-and-classes.md#classes-inheritance-and-functional-copy
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let trace : string list ref = ref []
let record s = trace := s :: !trace

class virtual shape (label : string) =
  object (self)
    val tag = label
    method virtual raw_measure : int
    method private scale_factor = 3
    method scaled_measure = self#raw_measure * self#scale_factor
    initializer record ("init_shape:" ^ tag)
  end

class box (w : int) (h : int) =
  object
    inherit shape "box"
    method raw_measure = w * h
    method! private scale_factor = 4
    initializer record "init_box"
  end

let () =
  let b = new box 5 7 in
  let ordered_trace = String.concat "," (List.rev !trace) in
  print_endline (Printf.sprintf "scaled=%d trace=%s" b#scaled_measure ordered_trace)
