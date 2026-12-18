(** Companion `.mli` interface sealing private vault representation and functors. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/04-modules-and-functors.md#compiled-module-interfaces
*)

(** Abstract vault handle hiding internal secret fields. *)
type t

(** Creates a sealed vault from an initial integer deposit. *)
val create : int -> t

(** Deposits [~amount] scaled by optional [?bonus] into the vault and returns updated balance. *)
val deposit : t -> amount:int -> ?bonus:int -> unit -> int

(** Module type for vault policy functors and modular explicits. *)
module type POLICY = sig
  val fee : int
end

(** Applicative functor computing net balance adjustment under a [POLICY]. *)
module ApplyPolicy (_ : POLICY) : sig
  val adjust : int -> int
end

(** Generative functor minting an isolated policy accumulator. *)
module MakeGenerative (_ : POLICY) () : sig
  val tick : unit -> int
end
