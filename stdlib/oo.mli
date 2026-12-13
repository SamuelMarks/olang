(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Oo] — user-level operations on
    objects: shallow functional cloning, unique object identifiers, and method tags. *)

(** [copy o] returns a shallow clone of object [o] with identical instance variable values
    and a fresh unique object identifier (`id (copy o) <> id o`).
    @param o Source object to clone.
    @return Shallow copy of [o] with a fresh object ID. *)
val copy : (< .. > as 'a) -> 'a

(** [id o] returns the unique integer identifier assigned to object [o] at allocation or {!copy} time.
    @param o Object to inspect.
    @return Monotonically increasing non-negative object ID. *)
val id : < .. > -> int

(** [new_method name] computes the internal 31-bit public method tag corresponding to [name].
    @param name Public method identifier.
    @return Canonical {!CamlinternalOO.tag} for [name]. *)
val new_method : string -> CamlinternalOO.tag
