(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Type] — Leibniz GADT type equality
    witnesses and dynamic injective type identifiers ([Type.Id]) (OCaml 5.1+). *)

(** GADT witness proving that types ['a] and ['b] are equal. Pattern-matching on [Equal]
    refines ['a = 'b] in the typing environment. *)
type (_, _) eq = Equal : ('a, 'a) eq

(** Unique runtime type identifiers supporting zero-overhead sound dynamic type equality tests. *)
module Id : sig
  (** Injective runtime identifier uniquely witnessing type ['a]. *)
  type !'a t

  (** [make ()] generates a fresh runtime type identifier distinct from all previously and
      subsequently created identifiers.
      @return Fresh unique ['a t] witness. *)
  val make : unit -> 'a t

  (** [uid id] returns an integer uniquely identifying [id] within the running process
      suitable for hashing and total ordering.
      @param id Type identifier.
      @return Unique integer UID. *)
  val uid : 'a t -> int

  (** [provably_equal id1 id2] returns [Some Equal] iff [id1] and [id2] are the exact same
      type identifier created by a single call to {!make}, refining ['a = 'b], or [None] otherwise.
      @param id1 First type identifier.
      @param id2 Second type identifier.
      @return Optional GADT equality proof. *)
  val provably_equal : 'a t -> 'b t -> ('a, 'b) eq option
end
