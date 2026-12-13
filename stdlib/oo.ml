(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Oo] — user-level object cloning,
    unique object identifier extraction, and public method tag hashing. *)

(** Shallow-clones object [o] with a fresh monotonic object ID via {!CamlinternalOO.copy}. *)
let copy : (< .. > as 'a) -> 'a = CamlinternalOO.copy

(** Reads field `1` (the unique object ID slot) from an `Object_tag` (`248`) heap block. *)
external id : < .. > -> int = "%field1"

(** Computes the canonical 31-bit method hash tag for [name]. *)
let new_method : string -> CamlinternalOO.tag = CamlinternalOO.public_method_label
