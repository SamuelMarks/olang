(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Unit] — singleton [unit] operations. *)

(** Singleton unit type alias (`()`). *)
type t = unit

(** [equal () ()] returns [true]. *)
let equal (() : t) (() : t) : bool = true

(** [compare () ()] returns [0]. *)
let compare (() : t) (() : t) : int = 0

(** [to_string ()] returns `"()"`. *)
let to_string (() : t) : string = "()"
