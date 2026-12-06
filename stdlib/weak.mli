(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Weak] — weak pointer arrays cleared across
    major GC cycles and functorial weak hash sets ([Make]). *)

(** Mutable array of weak references to values of type ['a]. *)
type !'a t = [ `Weak_t of 'a option ]

(** [create len] allocates a weak pointer array of [len] slots initialized to [None].
    @param len Non-negative number of weak slots (`0 <= len <= Sys.max_array_length - 2`).
    @return Newly allocated weak array.
    @raise Invalid_argument if [len] is negative or exceeds maximum weak-array length. *)
val create : int -> 'a t

(** [length ar] returns the number of weak slots in [ar].
    @param ar Weak array to measure.
    @return Slot count of [ar]. *)
val length : 'a t -> int

(** [set ar n el] stores weak reference [el] (`Some v` or `None`) into slot [n] of [ar].
    @param ar Target weak array.
    @param n Zero-based slot index.
    @param el Optional target value.
    @raise Invalid_argument if [n < 0 || n >= length ar]. *)
val set : 'a t -> int -> 'a option -> unit

(** [get ar n] retrieves [Some v] if slot [n] of [ar] still holds a live target, promoting [v]
    into a strong reference, or [None] if empty/reclaimed.
    @param ar Source weak array.
    @param n Zero-based slot index.
    @return [Some v] if live, [None] otherwise.
    @raise Invalid_argument if [n < 0 || n >= length ar]. *)
val get : 'a t -> int -> 'a option

(** [get_copy ar n] returns a shallow copy of the heap block at slot [n] without darkening or
    retaining the original block across major GC.
    @param ar Source weak array.
    @param n Zero-based slot index.
    @return [Some copy] if slot [n] is live, [None] otherwise.
    @raise Invalid_argument if [n < 0 || n >= length ar]. *)
val get_copy : 'a t -> int -> 'a option

(** [check ar n] tests whether slot [n] of [ar] currently holds an uncollected value without
    creating a strong reference to it.
    @param ar Source weak array.
    @param n Zero-based slot index.
    @return [true] if slot [n] is populated, [false] if empty or collected.
    @raise Invalid_argument if [n < 0 || n >= length ar]. *)
val check : 'a t -> int -> bool

(** [fill ar ofs len el] sets [ar[ofs .. ofs + len - 1]] to [el].
    @param ar Target weak array.
    @param ofs Starting slot index.
    @param len Number of slots to overwrite.
    @param el Optional target value stored in each slot.
    @raise Invalid_argument if [ofs] and [len] do not designate a valid sub-range of [ar]. *)
val fill : 'a t -> int -> int -> 'a option -> unit

(** [blit src srcoff dst dstoff len] copies [len] weak references from [src[srcoff..]] into
    [dst[dstoff..]], handling overlapping ranges safely.
    @param src Source weak array.
    @param srcoff Starting slot index in [src].
    @param dst Destination weak array.
    @param dstoff Starting slot index in [dst].
    @param len Number of weak slots to copy.
    @raise Invalid_argument if either sub-range is out of bounds. *)
val blit : 'a t -> int -> 'a t -> int -> int -> unit

(** Output signature of the functor [Weak.Make] implementing weak hash-consing sets. *)
module type S = sig
  (** Element type stored weakly in the hash set. *)
  type data

  (** Mutable weak hash set of [data] elements. *)
  type t

  (** [create sz] allocates an empty weak hash set with initial capacity hint [sz].
      @param sz Initial bucket capacity hint.
      @return Empty weak hash set. *)
  val create : int -> t

  (** [clear tbl] removes all elements from [tbl].
      @param tbl Weak hash set to clear. *)
  val clear : t -> unit

  (** [merge tbl x] returns an existing element equal to [x] in [tbl] if one is live, or
      inserts [x] and returns [x].
      @param tbl Weak hash set.
      @param x Candidate element to canonicalize.
      @return Existing or newly inserted canonical element. *)
  val merge : t -> data -> data

  (** [add tbl x] inserts [x] into [tbl] without checking for prior duplicates.
      @param tbl Weak hash set.
      @param x Element to insert. *)
  val add : t -> data -> unit

  (** [remove tbl x] removes one live binding equal to [x] from [tbl] if present.
      @param tbl Weak hash set.
      @param x Element to remove. *)
  val remove : t -> data -> unit

  (** [find tbl x] returns a live element in [tbl] equal to [x].
      @param tbl Weak hash set.
      @param x Probe element.
      @return Matching element in [tbl].
      @raise Not_found if no live element equal to [x] exists. *)
  val find : t -> data -> data

  (** [find_opt tbl x] returns [Some d] for a live element equal to [x], or [None] if absent.
      @param tbl Weak hash set.
      @param x Probe element.
      @return Optional matching element. *)
  val find_opt : t -> data -> data option

  (** [find_all tbl x] returns all live elements in [tbl] equal to [x].
      @param tbl Weak hash set.
      @param x Probe element.
      @return List of matching live elements. *)
  val find_all : t -> data -> data list

  (** [mem tbl x] reports whether at least one live element equal to [x] resides in [tbl].
      @param tbl Weak hash set.
      @param x Probe element.
      @return [true] if present, [false] otherwise. *)
  val mem : t -> data -> bool

  (** [iter fn tbl] applies [fn] to every live element currently stored in [tbl].
      @param fn Visitor callback.
      @param tbl Weak hash set. *)
  val iter : (data -> unit) -> t -> unit

  (** [fold fn tbl init] folds [fn] over every live element currently stored in [tbl].
      @param fn Accumulator step function.
      @param tbl Weak hash set.
      @param init Initial accumulator value.
      @return Final accumulator value. *)
  val fold : (data -> 'acc -> 'acc) -> t -> 'acc -> 'acc

  (** [count tbl] counts the live elements currently retained in [tbl].
      @param tbl Weak hash set.
      @return Number of live elements. *)
  val count : t -> int

  (** [stats tbl] returns [(table_len, entries, sum_bucket_len, smallest_bucket, median_bucket, biggest_bucket)].
      @param tbl Weak hash set.
      @return Six-tuple of bucket distribution metrics. *)
  val stats : t -> int * int * int * int * int * int
end

(** Functor building a weak hash-consing set for an unseeded hashed element type. *)
module Make (H : Hashtbl.HashedType) : S with type data = H.t
