(** Clean-room conformance suite: `Map.Make`/`Set.Make` associated-type sharing and packed `with type` modules. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/04-modules-and-functors.md#applicative-and-generative-functors
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

(** Signature carrying an associated type [a] and an unconstrained abstract type [tag]. *)
module type BOXED_VAL = sig
  (** Associated payload type exposed via [with type a = ...]. *)
  type a

  (** Internal opaque tag type remaining abstract across unpacking. *)
  type tag

  (** Exported value of associated type [a]. *)
  val x : a

  (** Converts [x] into an integer projection via [tag]. *)
  val tag_id : tag
end

(** Sealed implementation module exposing [with type a = int]. *)
module SealedInt : BOXED_VAL with type a = int = struct
  (** Concrete integer payload type. *)
  type a = int

  (** Concrete internal tag representation. *)
  type tag = int

  (** Exported integer constant. *)
  let x = 42

  (** Internal tag constant. *)
  let tag_id = 7
end

(** Local ordered key submodule with an algebraic key type. *)
module PairOrd = struct
  (** Two-component ordered key type. *)
  type t = Pair of int * int

  (** Lexicographic ordering over [t].
      @param k1 First key.
      @param k2 Second key.
      @return Negative, zero, or positive ordering indicator. *)
  let compare (Pair (a1, b1)) (Pair (a2, b2)) =
    let c = Int.compare a1 a2 in
    if c <> 0 then c else Int.compare b1 b2
end

(** Persistent map instantiated over local submodule [PairOrd]. *)
module PairMap = Map.Make (PairOrd)

(** Persistent set instantiated over local submodule [PairOrd]. *)
module PairSet = Set.Make (PairOrd)

(** Local hashed key submodule for [Hashtbl.Make]. *)
module IntKeyHash = struct
  (** Key type. *)
  type t = int

  (** Equality check on integer keys.
      @param a Left key.
      @param b Right key.
      @return [true] when equal. *)
  let equal (a : int) (b : int) = a = b

  (** Non-negative hash function.
      @param a Input key.
      @return Hash code. *)
  let hash (a : int) = a land 0x3fffffff
end

(** Monomorphic hash table instantiated over local submodule [IntKeyHash]. *)
module IntTbl = Hashtbl.Make (IntKeyHash)

(** Evaluates a first-class module packed with [with type a = int].
    @param pkg Packed [BOXED_VAL] module sharing [type a = int].
    @return Unpacked integer value incremented by [10]. *)
let eval_packed (pkg : (module BOXED_VAL with type a = int)) : int =
  let (module U : BOXED_VAL with type a = int) = pkg in
  U.x + 10

let () =
  let p_explicit = (module SealedInt : BOXED_VAL with type a = int) in
  let p_expected : (module BOXED_VAL with type a = int) = (module SealedInt) in
  let s_pkg =
    eval_packed p_explicit + eval_packed p_expected + eval_packed (module SealedInt)
  in
  let k1 = PairOrd.Pair (1, 2) in
  let k2 = PairOrd.Pair (3, 4) in
  let mp = PairMap.add k1 100 (PairMap.add k2 250 PairMap.empty) in
  let st = PairSet.add k1 (PairSet.add k2 PairSet.empty) in
  let tbl = IntTbl.create 8 in
  IntTbl.replace tbl 9 33;
  let v1 = match PairMap.find_opt k1 mp with Some v -> v | None -> 0 in
  let v2 = if PairSet.mem k2 st then 5 else 0 in
  let v3 = match IntTbl.find_opt tbl 9 with Some v -> v | None -> 0 in
  print_int (s_pkg + v1 + v2 + v3);
  print_newline ()
