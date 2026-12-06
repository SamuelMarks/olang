(** Clean-room conformance suite: multi-arg first-class module closures, functor specialization, and optional-arg cross-module calls. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/04-modules-and-functors.md#recursive-and-first-class-modules
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

(** Signature of an associative ring with two-argument [combine] and [scale] operations. *)
module type RING = sig
  (** Carrier element type. *)
  type a

  (** Additive identity element. *)
  val zero : a

  (** Multiplicative identity element. *)
  val one : a

  (** Binary associative ring combination.
      @param x Left ring element.
      @param y Right ring element.
      @return Combined ring element. *)
  val combine : a -> a -> a

  (** Scales ring element [x] by integer factor [k].
      @param x Input ring element.
      @param k Integer scaling factor.
      @return Scaled ring element. *)
  val scale : a -> int -> a
end

(** Positive 30-bit modular arithmetic ring implementation. *)
module ModRing : RING with type a = int = struct
  (** Concrete integer carrier. *)
  type a = int

  (** Zero constant. *)
  let zero = 0

  (** Unit constant. *)
  let one = 1

  (** Modular addition masked to 30 bits.
      @param x Left operand.
      @param y Right operand.
      @return Masked sum. *)
  let combine (x : int) (y : int) : int = (x + y) land 0x3fffffff

  (** Modular affine scaling.
      @param x Input value.
      @param k Scale multiplier.
      @return Masked scaled product. *)
  let scale (x : int) (k : int) : int = ((x * k) + 13) land 0x3fffffff
end

(** Bitwise XOR/rotate ring implementation. *)
module XorRing : RING with type a = int = struct
  (** Concrete integer carrier. *)
  type a = int

  (** Zero constant. *)
  let zero = 0

  (** Unit constant. *)
  let one = 5

  (** Bitwise XOR combination.
      @param x Left operand.
      @param y Right operand.
      @return Masked XOR result. *)
  let combine (x : int) (y : int) : int = (x lxor y) land 0x3fffffff

  (** Bitwise shifted mix scaling.
      @param x Input value.
      @param k Shift mix factor.
      @return Masked mixed value. *)
  let scale (x : int) (k : int) : int =
    ((x lsl 2) lxor (k * 17) lxor (x lsr 3)) land 0x3fffffff
end

(** Functor specializing multi-argument ring recurrence steps over [R]. *)
module MakeStepper (R : RING) = struct
  (** Advances accumulator [acc] by factor [k] using [R.scale] and [R.combine].
      @param acc Current ring accumulator.
      @param k Step index.
      @return Updated ring accumulator. *)
  let step (acc : R.a) (k : int) : R.a =
    let s = R.scale acc ((k land 7) + 1) in
    R.combine s R.one
end

(** Specialized stepper over [ModRing]. *)
module StepMod = MakeStepper (ModRing)

(** Specialized stepper over [XorRing]. *)
module StepXor = MakeStepper (XorRing)

(** Dispatches multi-argument calls (both unparenthesized and parenthesized curried) through an unpacked first-class module.
    @param m Packed [RING] first-class module with [type a = int].
    @param x Current integer state.
    @param k Scaling factor.
    @return Combined integer result. *)
let dispatch_first_class (m : (module RING with type a = int)) (x : int) (k : int) : int =
  let module R = (val m : RING with type a = int) in
  let direct_scaled = R.scale x ((k land 3) + 2) in
  let curried_scaled = (R.scale direct_scaled) ((k land 1) + 1) in
  ((R.combine direct_scaled) curried_scaled) lxor R.combine curried_scaled R.one

let () =
  let packed_mod : (module RING with type a = int) = (module ModRing) in
  let packed_xor : (module RING with type a = int) = (module XorRing) in
  let tbl : (int, int) Hashtbl.t = Hashtbl.create 64 in
  let tbl_explicit : (int, int) Hashtbl.t = Hashtbl.create ~random:false 32 in
  let q : int Queue.t = Queue.create () in
  let acc = ref 11 in
  for i = 1 to 48 do
    let s1 = StepMod.step !acc i in
    let s2 = StepXor.step s1 i in
    let fc =
      if (i land 1) = 0 then dispatch_first_class packed_mod s2 i
      else dispatch_first_class packed_xor s2 i
    in
    let next = (s1 lxor s2 lxor fc) land 0x3fffff in
    acc := next;
    Hashtbl.replace tbl (i land 15) next;
    Hashtbl.replace tbl_explicit (i land 7) (next + i);
    if (i land 3) = 0 then Queue.add next q
  done;
  let tbl_sum = Hashtbl.fold (fun k v s -> s + ((k lxor v) land 0xffff)) tbl 0 in
  let explicit_probe =
    match Hashtbl.find_opt tbl_explicit 3 with Some v -> v land 0xffff | None -> 0
  in
  let q_items = List.init (Queue.length q) (fun _ -> Queue.take q) in
  let q_sum = List.fold_left (fun s v -> s + (v land 0xffff)) 0 q_items in
  print_int ((!acc land 0xffff) + tbl_sum + explicit_probe + q_sum);
  print_newline ()
