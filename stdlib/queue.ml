(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Queue] — mutable FIFO
    queues implemented as single-block inline-record cell chains with worst-case
    [O(1)] enqueue, dequeue, and splice transfer. *)

(** Raised when inspecting or popping an empty queue. *)
exception Empty

(** Singly-linked FIFO queue node storing element payload and mutable tail link inline. *)
type 'a cell =
  | Nil (** Empty queue chain sentinel. *)
  | Cons of {
      content : 'a; (** Queued element payload. *)
      mutable next : 'a cell; (** Next newer node toward the queue tail, or [Nil]. *)
    } (** Single-block queue cell with immutable payload and mutable tail pointer. *)

(** Mutable queue header maintaining [O(1)] length, head, and tail pointers. *)
type 'a t = [ `Queue_t of 'a option ] = {
  mutable length : int; (** Current number of elements in the queue. *)
  mutable first : 'a cell; (** Oldest cell at the front of the queue, or [Nil]. *)
  mutable last : 'a cell; (** Newest cell at the back of the queue, or [Nil]. *)
}

(** Creates an empty queue.
    @return Fresh empty queue. *)
let create () : 'a t =
  { length = 0; first = Nil; last = Nil }

(** Resets [q] to empty in [O(1)] time.
    @param q Target queue. *)
let clear (q : 'a t) : unit =
  q.length <- 0;
  q.first <- Nil;
  q.last <- Nil

(** Enqueues [x] at the tail of [q] in [O(1)] time using a single 1-block [Cons] cell.
    @param x Element to add.
    @param q Target queue. *)
let add (x : 'a) (q : 'a t) : unit =
  let cell = Cons { content = x; next = Nil } in
  match q.last with
  | Nil ->
    q.length <- 1;
    q.first <- cell;
    q.last <- cell
  | Cons last_cell ->
    q.length <- q.length + 1;
    last_cell.next <- cell;
    q.last <- cell

(** Synonym for {!add}. *)
let push : 'a -> 'a t -> unit = add

(** Returns the head element of [q] without removing it in a single field load.
    @param q Source queue.
    @return Head element. *)
let peek (q : 'a t) : 'a =
  match q.first with
  | Nil -> raise Empty
  | Cons { content; _ } -> content

(** Optional counterpart to {!peek}.
    @param q Source queue.
    @return Optional head element. *)
let peek_opt (q : 'a t) : 'a option =
  match q.first with
  | Nil -> None
  | Cons { content; _ } -> Some content

(** Synonym for {!peek}. *)
let top : 'a t -> 'a = peek

(** Dequeues and returns the head element of [q] in [O(1)] time.
    @param q Target queue.
    @return Removed head element. *)
let take (q : 'a t) : 'a =
  match q.first with
  | Nil -> raise Empty
  | Cons { content; next } -> (
    match next with
    | Nil ->
      q.length <- 0;
      q.first <- Nil;
      q.last <- Nil;
      content
    | Cons _ ->
      q.length <- q.length - 1;
      q.first <- next;
      content)

(** Optional counterpart to {!take}.
    @param q Target queue.
    @return Optional removed head element. *)
let take_opt (q : 'a t) : 'a option =
  match q.first with
  | Nil -> None
  | Cons { content; next } -> (
    match next with
    | Nil ->
      q.length <- 0;
      q.first <- Nil;
      q.last <- Nil;
      Some content
    | Cons _ ->
      q.length <- q.length - 1;
      q.first <- next;
      Some content)

(** Synonym for {!take}. *)
let pop : 'a t -> 'a = take

(** Removes and discards the head element of [q] (OCaml 5.3+).
    @param q Target queue. *)
let drop (q : 'a t) : unit =
  match q.first with
  | Nil -> raise Empty
  | Cons { next; _ } -> (
    match next with
    | Nil ->
      q.length <- 0;
      q.first <- Nil;
      q.last <- Nil
    | Cons _ ->
      q.length <- q.length - 1;
      q.first <- next)

(** Tail-recursively clones [src] cells after [prev] in a single pass, returning the tail cell.
    @param prev Newly allocated predecessor [Cons] cell.
    @param src Remaining source cell chain.
    @return Final cloned cell at the tail of the new chain. *)
let rec copy_cells (prev : 'a cell) (src : 'a cell) : 'a cell =
  match src with
  | Nil -> prev
  | Cons { content; next } ->
    let curr = Cons { content; next = Nil } in
    (match prev with
     | Nil -> ()
     | Cons prev_cell -> prev_cell.next <- curr);
    (copy_cells [@tailcall]) curr next

(** Clones [q] directly in a single tail-recursive pass without per-element empty checks.
    @param q Source queue.
    @return Independent shallow copy. *)
let copy (q : 'a t) : 'a t =
  match q.first with
  | Nil -> { length = 0; first = Nil; last = Nil }
  | Cons { content; next } ->
    let head = Cons { content; next = Nil } in
    let tail = copy_cells head next in
    { length = q.length; first = head; last = tail }

(** Tests whether [q] is empty.
    @param q Source queue.
    @return [true] iff [q.length = 0]. *)
let is_empty (q : 'a t) : bool =
  q.length = 0

(** Returns element count in [O(1)] time.
    @param q Source queue.
    @return Element count. *)
let length (q : 'a t) : int =
  q.length

(** Tail-recursively applies [f] along cell chain [c].
    @param f Element callback.
    @param c Current cell. *)
let rec iter_cells (f : 'a -> unit) (c : 'a cell) : unit =
  match c with
  | Nil -> ()
  | Cons { content; next } ->
    f content;
    (iter_cells [@tailcall]) f next

(** Applies [f] from head to tail of [q].
    @param f Element callback.
    @param q Source queue. *)
let iter (f : 'a -> unit) (q : 'a t) : unit =
  iter_cells f q.first

(** Tail-recursively folds [f] along cell chain [c].
    @param f Accumulator step.
    @param acc Running accumulator.
    @param c Current cell.
    @return Final accumulator. *)
let rec fold_cells (f : 'acc -> 'a -> 'acc) (acc : 'acc) (c : 'a cell) : 'acc =
  match c with
  | Nil -> acc
  | Cons { content; next } -> (fold_cells [@tailcall]) f (f acc content) next

(** Folds [f] from head to tail of [q].
    @param f Accumulator step.
    @param init Initial accumulator.
    @param q Source queue.
    @return Final accumulator. *)
let fold (f : 'acc -> 'a -> 'acc) (init : 'acc) (q : 'a t) : 'acc =
  fold_cells f init q.first

(** Splices [q1] onto the tail of [q2] in [O(1)] time and clears [q1].
    @param q1 Donor queue.
    @param q2 Recipient queue. *)
let transfer (q1 : 'a t) (q2 : 'a t) : unit =
  if q1 != q2 && q1.length > 0 then begin
    match q2.last with
    | Nil ->
      q2.length <- q1.length;
      q2.first <- q1.first;
      q2.last <- q1.last;
      clear q1
    | Cons last2 ->
      q2.length <- q2.length + q1.length;
      last2.next <- q1.first;
      q2.last <- q1.last;
      clear q1
  end

(** Returns a lazy sequence traversing [q] from head to tail.
    @param q Source queue.
    @return Lazy sequence. *)
let to_seq (q : 'a t) : 'a Seq.t =
  let head = q.first in
  fun () ->
    let cur = ref head in
    fun () ->
      match !cur with
      | Nil -> None
      | Cons { content; next } ->
        cur := next;
        Some content

(** Enqueues elements from [s] onto [q].
    @param q Target queue.
    @param s Source sequence. *)
let add_seq (q : 'a t) (s : 'a Seq.t) : unit =
  let next = s () in
  let rec loop () : unit =
    match next () with
    | None -> ()
    | Some x ->
      add x q;
      loop ()
  in
  loop ()

(** Builds a fresh queue from lazy sequence [s].
    @param s Source sequence.
    @return Fresh queue. *)
let of_seq (s : 'a Seq.t) : 'a t =
  let q = create () in
  add_seq q s;
  q
