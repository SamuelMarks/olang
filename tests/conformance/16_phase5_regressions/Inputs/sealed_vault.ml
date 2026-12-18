(** Companion `.ml` implementation sealed by `sealed_vault.mli`. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/04-modules-and-functors.md#compiled-module-interfaces
*)

type t = {
  mutable balance : int;
  mutable tx_count : int;
  hidden_salt : int;
}

(* Internal helper intentionally omitted from `sealed_vault.mli` to test signature sealing. *)
let internal_audit v = v.balance + (v.hidden_salt - 101)

let create init = { balance = init; tx_count = 0; hidden_salt = 101 }

let deposit v ~amount ?(bonus = 1) () =
  v.tx_count <- v.tx_count + 1;
  v.balance <- internal_audit v + (amount * bonus) + v.tx_count;
  v.balance

module type POLICY = sig
  val fee : int
end

module ApplyPolicy (P : POLICY) = struct
  let adjust x = x - P.fee
end

module MakeGenerative (P : POLICY) () = struct
  let counter = ref P.fee
  let tick () =
    counter := !counter + 5;
    !counter
end
