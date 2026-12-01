(** Clean-room benchmark 03: intra-module functor instantiation & first-class module dispatch. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)

module type RING = sig
  type a
  val zero : a
  val one : a
  val combine : a -> a -> a
  val scale : a -> a -> a
end

module MakeAccumulator (R : RING with type a = int) = struct
  let step (acc : int) (i : int) : int =
    R.combine acc (R.scale i (R.combine i R.one))
end

module ModRing = struct
  type a = int
  let zero = 0
  let one = 1
  let combine x y = (x + y) land 0x3fffffff
  let scale x y = (x * y) land 0x3fffffff
end

module XorRing = struct
  type a = int
  let zero = 0x55555
  let one = 0x10001
  let combine x y = (x lxor ((y lsl 5) + (y lsr 2))) land 0x3fffffff
  let scale x y = ((x + 3) * (y lxor 0x3d)) land 0x3fffffff
end

module AccMod = MakeAccumulator (ModRing)
module AccXor = MakeAccumulator (XorRing)

let apply_first_class (m : (module RING with type a = int)) (x : int) (y : int) : int =
  let module R = (val m : RING with type a = int) in
  R.combine (R.scale x y) R.one

let () =
  let packed_mod = (module ModRing : RING with type a = int) in
  let packed_xor = (module XorRing : RING with type a = int) in
  let a1 = ref ModRing.zero in
  let a2 = ref XorRing.zero in
  for i = 1 to 500_000 do
    let n1 = AccMod.step !a1 i in
    let n2 = AccXor.step !a2 n1 in
    let fc =
      if (i land 1) = 0 then apply_first_class packed_mod n1 i
      else apply_first_class packed_xor n2 i
    in
    a1 := n1 lxor fc;
    a2 := n2
  done;
  print_int (!a1 lxor !a2);
  print_newline ()
