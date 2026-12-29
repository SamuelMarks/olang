(** Phase 5 negative soundness fixture: abstract module signature sealing. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)

module Sealed : sig
  type t
  val make : int -> t
end = struct
  type t = { secret : int }
  let make n = { secret = n }
end

let read_hidden (x : Sealed.t) = x.Sealed.secret
