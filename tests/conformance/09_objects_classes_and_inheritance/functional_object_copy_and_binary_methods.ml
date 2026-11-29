(** Clean-room conformance suite: `{< ... >}` functional object cloning and `'self` binary methods. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/05-objects-and-classes.md#classes-inheritance-and-functional-copy
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

class point1d (init_x : int) =
  object (_ : 'self)
    val x = init_x
    method x = x
    method shift dx = {< x = x + dx >}
    method equal (other : 'self) = x = other#x
  end

class colored_point1d (init_x : int) (c : string) =
  object (_ : 'self)
    inherit point1d init_x as super
    val color = c
    method color = color
    method! equal (other : 'self) = super#equal other && color = other#color
  end

let () =
  let p0 = new colored_point1d 10 "red" in
  (* Inherited `shift` uses `{< x = x + dx >}` preserving dynamic subclass `colored_point1d`! *)
  let p1 = p0#shift 5 in
  let p2 = new colored_point1d 15 "red" in
  let p3 = new colored_point1d 15 "blue" in
  assert (Oo.id p0 <> Oo.id p1);
  print_endline
    (Printf.sprintf
       "p0=%d p1=%d,%s eq12=%b eq13=%b"
       p0#x
       p1#x
       p1#color
       (p1#equal p2)
       (p1#equal p3))
