(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Bool] — boolean combinators, total ordering,
    numeric conversions, and hashing. *)

(** Boolean truth-value type alias (`false` or `true`). *)
type t = bool

(** Logical negation primitive. *)
external not : bool -> bool = "%boolnot"

(** Short-circuiting logical conjunction. *)
let ( && ) (a : bool) (b : bool) : bool = if a then b else false

(** Short-circuiting logical disjunction. *)
let ( || ) (a : bool) (b : bool) : bool = if a then true else b

(** Eager logical conjunction (OCaml 5.5+). *)
let logand (b1 : bool) (b2 : bool) : bool = if b1 then b2 else false

(** Eager logical disjunction (OCaml 5.5+). *)
let logor (b1 : bool) (b2 : bool) : bool = if b1 then true else b2

(** Logical exclusive-or (OCaml 5.5+). *)
let logxor (b1 : bool) (b2 : bool) : bool = if b1 then not b2 else b2

(** Boolean equality test. *)
let equal (b1 : bool) (b2 : bool) : bool = if b1 then b2 else not b2

(** Converts `false` to `0` and `true` to `1`. *)
let to_int (b : bool) : int = if b then 1 else 0

(** Total ordering with `false < true`. *)
let compare (b1 : bool) (b2 : bool) : int = to_int b1 - to_int b2

(** Converts `false` to `0.0` and `true` to `1.0`. *)
let to_float (b : bool) : float = if b then 1.0 else 0.0

(** Formats `false` as `"false"` and `true` as `"true"`. *)
let to_string (b : bool) : string = if b then "true" else "false"

(** Mixes a seed and boolean into a 30-bit Murmur-inspired hash integer. *)
let seeded_hash (seed : int) (b : bool) : int =
  let x = (seed lxor (if b then 0x9e3779b9 else 0x517cc1b7)) * 0x85ebca6b in
  (x lxor (x lsr 13)) land 0x3fffffff

(** Computes an unseeded non-negative hash for [b]. *)
let hash (b : bool) : int = seeded_hash 0 b
