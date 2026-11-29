(** Clean-room conformance suite: 31-bit polymorphic variant tag hash runtime representation. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/03-gadts-and-polymorphic-variants.md#polymorphic-variants-and-row-polymorphism
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let poly_hash name =
  let acc = ref 0 in
  for i = 0 to String.length name - 1 do
    acc := ((!acc * 223) + Char.code name.[i]) land 0x7fff_ffff
  done;
  if !acc >= (1 lsl 30) then !acc - (1 lsl 31) else !acc

let () =
  let nullary = `Alpha in
  let unary = `Beta 77 in
  let tuple_arg = `Gamma (3, 4) in
  assert (Obj.is_int (Obj.repr nullary));
  assert ((Obj.magic nullary : int) = poly_hash "Alpha");
  let u_repr = Obj.repr unary in
  assert (Obj.is_block u_repr && Obj.tag u_repr = 0 && Obj.size u_repr = 2);
  assert ((Obj.obj (Obj.field u_repr 0) : int) = poly_hash "Beta");
  let t_repr = Obj.repr tuple_arg in
  assert (Obj.is_block t_repr && Obj.size t_repr = 2);
  assert ((Obj.obj (Obj.field t_repr 0) : int) = poly_hash "Gamma");
  print_endline (Printf.sprintf "%d %d" (poly_hash "Alpha") (poly_hash "Beta"))
