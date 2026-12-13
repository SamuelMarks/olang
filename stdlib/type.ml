(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Type] — GADT type equality witnesses
    and extensible-GADT-backed runtime type identifiers ([Type.Id]) without unsafe casts. *)

(** GADT equality proof witness. *)
type (_, _) eq = Equal : ('a, 'a) eq

(** Runtime type identifiers backed by an extensible GADT and atomic UID counter. *)
module Id = struct
  (** Open extensible GADT whose fresh constructors witness nominal type identity. *)
  type _ witness = ..

  (** Internal record pairing the integer UID, extensible GADT tag, and polymorphic equality prover. *)
  type 'a repr = {
    uid : int;
    tag : 'a witness;
    prove : 'b. 'b witness -> ('a, 'b) eq option;
  }

  (** Nominal injective wrapper around {!repr}. *)
  type !'a t = Id of 'a repr

  (** Process-wide atomic monotonic UID generator. *)
  let next_uid : int Atomic.t = Atomic.make 0

  (** Allocates a fresh generative extensible GADT constructor and unique integer UID for type [a]. *)
  let make (type a) () : a t =
    let module W = struct
      type _ witness += Tag : a witness
    end in
    let id_num = Atomic.fetch_and_add next_uid 1 in
    Id
      {
        uid = id_num;
        tag = W.Tag;
        prove =
          (fun (type b) (w : b witness) : (a, b) eq option ->
            match w with
            | W.Tag -> Some Equal
            | _ -> None);
      }

  (** Extracts the integer UID of [id]. *)
  let uid (Id r : 'a t) : int = r.uid

  (** Tests whether [id1] and [id2] share the exact same extensible GADT constructor. *)
  let provably_equal (Id r1 : 'a t) (Id r2 : 'b t) : ('a, 'b) eq option =
    r1.prove r2.tag
end
