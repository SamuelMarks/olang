(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Dynarray] — dynamically
    resized mutable contiguous arrays (OCaml 5.3+/5.5) backed by an unallocated
    empty sentinel until first growth, with iteration-under-modification checks. *)

(** Mutable dynamic array storing elements of type ['a] at indices [0 .. length - 1]. *)
type 'a t = [ `Dynarray_t of 'a option array ]

(** Creates an empty dynamic array backed by an unallocated empty sentinel ([capacity = 0]).
    @return Fresh empty dynamic array. *)
val create : unit -> 'a t

(** Creates a dynamic array of length [n] with every slot initialized to [x].
    @param n Initial length (>= 0).
    @param x Initial fill value.
    @return Fresh dynamic array of length [n].
    @raise Invalid_argument if [n < 0]. *)
val make : int -> 'a -> 'a t

(** Creates a dynamic array of length [n] initialized left-to-right with [f i].
    @param n Initial length (>= 0).
    @param f Index-to-element generator.
    @return Fresh dynamic array of length [n].
    @raise Invalid_argument if [n < 0]. *)
val init : int -> (int -> 'a) -> 'a t

(** Returns the current number of live elements in [d].
    @param d Dynamic array.
    @return Element count (>= 0). *)
val length : 'a t -> int

(** Tests whether [d] currently holds zero elements.
    @param d Dynamic array.
    @return [true] iff [length d = 0]. *)
val is_empty : 'a t -> bool

(** Bounds-checked read of element [i] in [d].
    @param d Dynamic array.
    @param i Zero-based index in [0 .. length d - 1].
    @return Element at [i].
    @raise Invalid_argument if [i < 0 || i >= length d]. *)
val get : 'a t -> int -> 'a

(** Bounds-checked write replacing element [i] in [d] with [v].
    @param d Dynamic array.
    @param i Zero-based index in [0 .. length d - 1].
    @param v Replacement value.
    @raise Invalid_argument if [i < 0 || i >= length d]. *)
val set : 'a t -> int -> 'a -> unit

(** Returns the last element [get d (length d - 1)].
    @param d Dynamic array.
    @return Last element.
    @raise Invalid_argument if [is_empty d]. *)
val get_last : 'a t -> 'a

(** Returns [Some (get_last d)] when non-empty, or [None] when empty.
    @param d Dynamic array.
    @return Optional last element. *)
val find_last : 'a t -> 'a option

(** Returns a shallow independent copy of [d] with fitted capacity.
    @param d Dynamic array.
    @return Fresh dynamic array copy. *)
val copy : 'a t -> 'a t

(** Copies [len] elements from [src] starting at [src_pos] into [dst] starting
    at [dst_pos] (within existing live bounds of [dst]).
    @param src Source dynamic array.
    @param src_pos Starting index in [src].
    @param dst Destination dynamic array.
    @param dst_pos Starting index in [dst].
    @param len Number of elements to copy.
    @raise Invalid_argument if ranges exceed [length src] or [length dst]. *)
val blit : 'a t -> int -> 'a t -> int -> int -> unit

(** Appends [x] to the end of [d] in amortized [O(1)] time.
    @param d Target dynamic array.
    @param x Element to append. *)
val add_last : 'a t -> 'a -> unit

(** Appends all elements of mutable array [a] to [d] in order.
    @param d Target dynamic array.
    @param a Source array. *)
val append_array : 'a t -> 'a array -> unit

(** Appends all elements of immutable array [ia] to [d] in order (OCaml 5.5+).
    @param d Target dynamic array.
    @param ia Source immutable array. *)
val append_iarray : 'a t -> 'a iarray -> unit

(** Appends all elements of list [l] to [d] in order.
    @param d Target dynamic array.
    @param l Source list. *)
val append_list : 'a t -> 'a list -> unit

(** Appends all elements of lazy sequence [s] to [d] in order.
    @param d Target dynamic array.
    @param s Source sequence. *)
val append_seq : 'a t -> 'a Seq.t -> unit

(** Appends a snapshot of elements from [src] onto [dst] (safe even when [dst == src]).
    @param dst Destination dynamic array.
    @param src Source dynamic array. *)
val append : 'a t -> 'a t -> unit

(** Appends all elements yielded by higher-order iterator [iter_fn] over [c] onto [d].
    @param d Target dynamic array.
    @param iter_fn Higher-order iterator function.
    @param c Collection passed to [iter_fn]. *)
val append_iter : 'a t -> (('a -> unit) -> 'c -> unit) -> 'c -> unit

(** Removes and returns [Some last] in [O(1)] time (clearing its backing slot for GC),
    or [None] if [d] is empty.
    @param d Target dynamic array.
    @return Removed last element option. *)
val pop_last_opt : 'a t -> 'a option

(** Removes and returns the last element of [d] in [O(1)] time.
    @param d Target dynamic array.
    @return Removed last element.
    @raise Not_found if [is_empty d]. *)
val pop_last : 'a t -> 'a

(** Removes the last element of [d] if non-empty; no-op when [d] is empty.
    @param d Target dynamic array. *)
val remove_last : 'a t -> unit

(** Shrinks [d] to length [n] when [0 <= n < length d], clearing dropped slots for GC;
    no-op when [n >= length d].
    @param d Target dynamic array.
    @param n Maximum retained length (>= 0).
    @raise Invalid_argument if [n < 0]. *)
val truncate : 'a t -> int -> unit

(** Removes all elements from [d] while retaining its allocated capacity.
    @param d Target dynamic array. *)
val clear : 'a t -> unit

(** Removes all elements from [d] and releases its backing storage to the empty sentinel.
    @param d Target dynamic array. *)
val reset : 'a t -> unit

(** Applies [f] left-to-right, raising [Invalid_argument] if [f] changes [length d].
    @param f Element callback.
    @param d Source dynamic array.
    @raise Invalid_argument if [d] is resized during iteration. *)
val iter : ('a -> unit) -> 'a t -> unit

(** Applies [f i x] left-to-right, raising [Invalid_argument] if [f] changes [length d].
    @param f Indexed element callback.
    @param d Source dynamic array.
    @raise Invalid_argument if [d] is resized during iteration. *)
val iteri : (int -> 'a -> unit) -> 'a t -> unit

(** Maps [f] left-to-right into a fresh dynamic array, checking against concurrent resize.
    @param f Mapping function.
    @param d Source dynamic array.
    @return Mapped fresh dynamic array.
    @raise Invalid_argument if [d] is resized during iteration. *)
val map : ('a -> 'b) -> 'a t -> 'b t

(** Maps [f i x] left-to-right into a fresh dynamic array, checking against concurrent resize.
    @param f Indexed mapping function.
    @param d Source dynamic array.
    @return Mapped fresh dynamic array.
    @raise Invalid_argument if [d] is resized during iteration. *)
val mapi : (int -> 'a -> 'b) -> 'a t -> 'b t

(** Left-to-right fold over [d], checking against length changes during [f].
    @param f Accumulator step.
    @param init Initial accumulator.
    @param d Source dynamic array.
    @return Final accumulator.
    @raise Invalid_argument if [d] is resized during iteration. *)
val fold_left : ('acc -> 'a -> 'acc) -> 'acc -> 'a t -> 'acc

(** Right-to-left fold over [d], checking against length changes during [f].
    @param f Accumulator step.
    @param d Source dynamic array.
    @param init Initial accumulator.
    @return Final accumulator.
    @raise Invalid_argument if [d] is resized during iteration. *)
val fold_right : ('a -> 'acc -> 'acc) -> 'a t -> 'acc -> 'acc

(** Existential quantifier over [d], checking against length changes during [p].
    @param p Predicate.
    @param d Source dynamic array.
    @return [true] iff [p] holds for at least one element. *)
val exists : ('a -> bool) -> 'a t -> bool

(** Universal quantifier over [d], checking against length changes during [p].
    @param p Predicate.
    @param d Source dynamic array.
    @return [true] iff [p] holds for all elements. *)
val for_all : ('a -> bool) -> 'a t -> bool

(** Binary existential quantifier over equal-length dynamic arrays [a] and [b].
    @param p Binary predicate.
    @param a First dynamic array.
    @param b Second dynamic array.
    @return [true] iff [p] holds at some index.
    @raise Invalid_argument if lengths differ or change during iteration. *)
val exists2 : ('a -> 'b -> bool) -> 'a t -> 'b t -> bool

(** Binary universal quantifier over equal-length dynamic arrays [a] and [b].
    @param p Binary predicate.
    @param a First dynamic array.
    @param b Second dynamic array.
    @return [true] iff [p] holds at every index.
    @raise Invalid_argument if lengths differ or change during iteration. *)
val for_all2 : ('a -> 'b -> bool) -> 'a t -> 'b t -> bool

(** Returns a fresh dynamic array retaining elements satisfying [p].
    @param p Filter predicate.
    @param d Source dynamic array.
    @return Filtered dynamic array.
    @raise Invalid_argument if [d] is resized during iteration. *)
val filter : ('a -> bool) -> 'a t -> 'a t

(** Returns a fresh dynamic array collecting [y] for each [Some y] returned by [f].
    @param f Partial mapper.
    @param d Source dynamic array.
    @return Filtered and mapped dynamic array.
    @raise Invalid_argument if [d] is resized during iteration. *)
val filter_map : ('a -> 'b option) -> 'a t -> 'b t

(** Structural membership test ([=]).
    @param x Needle value.
    @param d Haystack dynamic array.
    @return [true] if found. *)
val mem : 'a -> 'a t -> bool

(** Physical membership test ([==]).
    @param x Needle value.
    @param d Haystack dynamic array.
    @return [true] if physically found. *)
val memq : 'a -> 'a t -> bool

(** Returns the first element satisfying [p], or [None].
    @param p Predicate.
    @param d Source dynamic array.
    @return Matching element option. *)
val find_opt : ('a -> bool) -> 'a t -> 'a option

(** Returns the first index [i] satisfying [p (get d i)], or [None].
    @param p Predicate.
    @param d Source dynamic array.
    @return Matching index option. *)
val find_index : ('a -> bool) -> 'a t -> int option

(** Returns the first [Some y] returned by [f], or [None].
    @param f Partial mapper.
    @param d Source dynamic array.
    @return First [Some] result or [None]. *)
val find_map : ('a -> 'b option) -> 'a t -> 'b option

(** Returns the first [Some y] returned by [f i (get d i)], or [None].
    @param f Indexed partial mapper.
    @param d Source dynamic array.
    @return First [Some] result or [None]. *)
val find_mapi : (int -> 'a -> 'b option) -> 'a t -> 'b option

(** Pointwise equality test over [a] and [b].
    @param eq Element equality predicate.
    @param a First dynamic array.
    @param b Second dynamic array.
    @return [true] iff lengths match and [eq] holds pointwise. *)
val equal : ('a -> 'b -> bool) -> 'a t -> 'b t -> bool

(** Lexicographic total-order comparison over [a] and [b].
    @param cmp Element comparator.
    @param a First dynamic array.
    @param b Second dynamic array.
    @return Negative, zero, or positive ordering integer. *)
val compare : ('a -> 'b -> int) -> 'a t -> 'b t -> int

(** Allocates a fresh dynamic array copied from mutable array [a].
    @param a Source array.
    @return Fresh dynamic array. *)
val of_array : 'a array -> 'a t

(** Allocates a fresh mutable array containing the live elements of [d].
    @param d Source dynamic array.
    @return Fresh mutable array. *)
val to_array : 'a t -> 'a array

(** Allocates a fresh dynamic array copied from immutable array [ia] (OCaml 5.5+).
    @param ia Source immutable array.
    @return Fresh dynamic array. *)
val of_iarray : 'a iarray -> 'a t

(** Allocates a fresh immutable array containing the live elements of [d] (OCaml 5.5+).
    @param d Source dynamic array.
    @return Fresh immutable array. *)
val to_iarray : 'a t -> 'a iarray

(** Allocates a fresh dynamic array containing the elements of list [l].
    @param l Source list.
    @return Fresh dynamic array. *)
val of_list : 'a list -> 'a t

(** Converts [d] into a list preserving element order.
    @param d Source dynamic array.
    @return Element list. *)
val to_list : 'a t -> 'a list

(** Materializes lazy sequence [s] into a fresh dynamic array.
    @param s Source sequence.
    @return Fresh dynamic array. *)
val of_seq : (unit -> unit -> 'a option) -> 'a t

(** Returns a lazy sequence over [d] that raises [Invalid_argument] if [length d]
    changes before completion.
    @param d Source dynamic array.
    @return Modification-checked lazy sequence. *)
val to_seq : 'a t -> unit -> unit -> 'a option

(** Returns a re-entrant lazy sequence over [d] tolerating growth/shrinkage by
    stopping once [i >= length d].
    @param d Source dynamic array.
    @return Re-entrant lazy sequence. *)
val to_seq_reentrant : 'a t -> unit -> unit -> 'a option

(** Returns an indexed lazy sequence over [d] with modification checking.
    @param d Source dynamic array.
    @return Modification-checked indexed lazy sequence. *)
val to_seqi : 'a t -> unit -> unit -> (int * 'a) option

(** Returns a re-entrant indexed lazy sequence over [d].
    @param d Source dynamic array.
    @return Re-entrant indexed lazy sequence. *)
val to_seqi_reentrant : 'a t -> unit -> unit -> (int * 'a) option

(** Returns the current allocated backing capacity of [d] (>= [length d]).
    @param d Dynamic array.
    @return Backing capacity. *)
val capacity : 'a t -> int

(** Ensures [capacity d >= n], growing amortized geometrically when needed.
    @param d Target dynamic array.
    @param n Minimum required total capacity (>= 0).
    @raise Invalid_argument if [n < 0]. *)
val ensure_capacity : 'a t -> int -> unit

(** Ensures [capacity d >= length d + extra] in amortized [O(1)] growth steps.
    @param d Target dynamic array.
    @param extra Additional free slots required (>= 0).
    @raise Invalid_argument if [extra < 0] or [length d + extra] overflows. *)
val ensure_extra_capacity : 'a t -> int -> unit

(** Shrinks the backing array of [d] so [capacity d = length d] (using the empty
    sentinel when [length d = 0]).
    @param d Target dynamic array. *)
val fit_capacity : 'a t -> unit

(** Sets the exact backing capacity of [d] to [n], truncating live elements if [n < length d].
    @param d Target dynamic array.
    @param n Exact target capacity (>= 0).
    @raise Invalid_argument if [n < 0]. *)
val set_capacity : 'a t -> int -> unit
