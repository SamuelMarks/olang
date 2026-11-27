(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Unit] — operations on the singleton [unit] type. *)

(** Singleton unit type alias (`()`). *)
type t = unit

(** [equal u1 u2] always returns [true] since [()] is the sole inhabitant of {!t}.
    @param u1 first unit value.
    @param u2 second unit value.
    @return [true]. *)
val equal : t -> t -> bool

(** [compare u1 u2] always returns [0] since all unit values are equal.
    @param u1 first unit value.
    @param u2 second unit value.
    @return [0]. *)
val compare : t -> t -> int

(** [to_string u] formats [()] as `"()"`.
    @param u unit value.
    @return `"()"`. *)
val to_string : t -> string
