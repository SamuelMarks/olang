(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Stack] — mutable LIFO
    stacks with [O(1)] push, pop, top, and length queries. *)

(** Mutable last-in, first-out stack holding elements of type ['a]. *)
type 'a t = [ `Stack_t of 'a list ]

(** Raised when {!pop}, {!drop}, or {!top} is called on an empty stack. *)
exception Empty

(** Creates a fresh empty stack.
    @return Empty stack. *)
val create : unit -> 'a t

(** Pushes [x] onto the top of stack [s] in [O(1)] time.
    @param x Element to push.
    @param s Target stack. *)
val push : 'a -> 'a t -> unit

(** Removes and returns the top element of [s] in [O(1)] time.
    @param s Target stack.
    @return Topmost element.
    @raise Empty if [s] is empty. *)
val pop : 'a t -> 'a

(** Removes and returns [Some top] from [s], or [None] if [s] is empty.
    @param s Target stack.
    @return Optional top element. *)
val pop_opt : 'a t -> 'a option

(** Removes and discards the top element of [s].
    @param s Target stack.
    @raise Empty if [s] is empty. *)
val drop : 'a t -> unit

(** Returns the top element of [s] without removing it.
    @param s Source stack.
    @return Topmost element.
    @raise Empty if [s] is empty. *)
val top : 'a t -> 'a

(** Returns [Some top] without modifying [s], or [None] if [s] is empty.
    @param s Source stack.
    @return Optional top element. *)
val top_opt : 'a t -> 'a option

(** Discards all elements from [s] in [O(1)] time.
    @param s Target stack. *)
val clear : 'a t -> unit

(** Returns an independent shallow copy of [s] in [O(1)] time (sharing immutable list spine).
    @param s Source stack.
    @return Fresh stack header sharing current immutable list spine. *)
val copy : 'a t -> 'a t

(** Tests whether [s] contains zero elements.
    @param s Source stack.
    @return [true] iff [length s = 0]. *)
val is_empty : 'a t -> bool

(** Returns the number of elements in [s] in [O(1)] time.
    @param s Source stack.
    @return Element count (>= 0). *)
val length : 'a t -> int

(** Applies [f] from top (most recently pushed) to bottom of [s].
    @param f Element callback.
    @param s Source stack. *)
val iter : ('a -> unit) -> 'a t -> unit

(** Folds [f acc x] from top to bottom of [s].
    @param f Accumulator step.
    @param init Initial accumulator.
    @param s Source stack.
    @return Final accumulator. *)
val fold : ('acc -> 'a -> 'acc) -> 'acc -> 'a t -> 'acc

(** Returns a lazy sequence of elements from top to bottom of [s].
    @param s Source stack.
    @return Lazy sequence. *)
val to_seq : 'a t -> unit -> unit -> 'a option

(** Pushes elements of [seq] onto [s] in sequence order.
    @param s Target stack.
    @param seq Source sequence. *)
val add_seq : 'a t -> (unit -> unit -> 'a option) -> unit

(** Creates a fresh stack by pushing elements of [seq] in order.
    @param seq Source sequence.
    @return Fresh stack. *)
val of_seq : (unit -> unit -> 'a option) -> 'a t
