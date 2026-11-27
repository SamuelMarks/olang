(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Queue] — mutable FIFO
    queues with worst-case [O(1)] enqueue, dequeue, and constant-time transfer. *)

(** Mutable first-in, first-out queue holding elements of type ['a]. *)
type 'a t = [ `Queue_t of 'a option ]

(** Raised when {!take}, {!pop}, {!peek}, or {!top} is called on an empty queue. *)
exception Empty

(** Creates a fresh empty queue.
    @return Empty queue. *)
val create : unit -> 'a t

(** Appends [x] to the tail of queue [q] in [O(1)] time.
    @param x Element to enqueue.
    @param q Target queue. *)
val add : 'a -> 'a t -> unit

(** Synonym for {!add}.
    @param x Element to enqueue.
    @param q Target queue. *)
val push : 'a -> 'a t -> unit

(** Removes and returns the head element of [q] in [O(1)] time.
    @param q Target queue.
    @return Oldest element in [q].
    @raise Empty if [q] is empty. *)
val take : 'a t -> 'a

(** Removes and returns [Some head] from [q], or [None] if [q] is empty.
    @param q Target queue.
    @return Optional head element. *)
val take_opt : 'a t -> 'a option

(** Synonym for {!take}.
    @param q Target queue.
    @return Oldest element in [q].
    @raise Empty if [q] is empty. *)
val pop : 'a t -> 'a

(** Returns the head element of [q] without removing it.
    @param q Source queue.
    @return Oldest element in [q].
    @raise Empty if [q] is empty. *)
val peek : 'a t -> 'a

(** Returns [Some head] without modifying [q], or [None] if [q] is empty.
    @param q Source queue.
    @return Optional head element. *)
val peek_opt : 'a t -> 'a option

(** Synonym for {!peek}.
    @param q Source queue.
    @return Oldest element in [q].
    @raise Empty if [q] is empty. *)
val top : 'a t -> 'a

(** Discards the head element of [q] (OCaml 5.3+).
    @param q Target queue.
    @raise Empty if [q] is empty. *)
val drop : 'a t -> unit

(** Discards all elements from [q] in [O(1)] time.
    @param q Target queue. *)
val clear : 'a t -> unit

(** Returns a fresh independent queue containing the elements of [q] in order.
    @param q Source queue.
    @return Shallow copy of [q]. *)
val copy : 'a t -> 'a t

(** Tests whether [q] contains zero elements.
    @param q Source queue.
    @return [true] iff [length q = 0]. *)
val is_empty : 'a t -> bool

(** Returns the number of elements in [q] in [O(1)] time.
    @param q Source queue.
    @return Element count (>= 0). *)
val length : 'a t -> int

(** Applies [f] sequentially from head (oldest) to tail (newest) of [q].
    @param f Element callback.
    @param q Source queue. *)
val iter : ('a -> unit) -> 'a t -> unit

(** Folds [f acc x] from head to tail of [q].
    @param f Accumulator step.
    @param init Initial accumulator.
    @param q Source queue.
    @return Final accumulator. *)
val fold : ('acc -> 'a -> 'acc) -> 'acc -> 'a t -> 'acc

(** Appends all elements of [q1] onto the tail of [q2] in [O(1)] time and clears
    [q1] (no-op if [q1 == q2] or [is_empty q1]).
    @param q1 Donor queue (emptied unless [q1 == q2]).
    @param q2 Recipient queue. *)
val transfer : 'a t -> 'a t -> unit

(** Returns a lazy sequence traversing [q] from head to tail.
    @param q Source queue.
    @return Lazy sequence. *)
val to_seq : 'a t -> unit -> unit -> 'a option

(** Enqueues every element of [s] onto [q].
    @param q Target queue.
    @param s Source sequence. *)
val add_seq : 'a t -> (unit -> unit -> 'a option) -> unit

(** Creates a fresh queue populated from [s].
    @param s Source sequence.
    @return Fresh queue. *)
val of_seq : (unit -> unit -> 'a option) -> 'a t
