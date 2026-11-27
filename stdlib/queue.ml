(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Queue] — mutable FIFO
    queues implemented as singly-linked head/tail cell chains. *)

(** Raised when inspecting or popping an empty queue. *)
exception Empty

(** Mutable singly-linked queue node payload. *)
type 'a cell_rec = {
  content : 'a;
  mutable next : 'a cell;
}

(** Singly-linked queue node. *)
and 'a cell =
  | Nil
  | Cons of 'a cell_rec

(** Mutable queue header maintaining [O(1)] length, head, and tail pointers. *)
type 'a t = [ `Queue_t of 'a option ] = {
  mutable length : int;
  mutable first : 'a cell;
  mutable last : 'a cell;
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

(** Enqueues [x] at the tail of [q] in [O(1)] time.
    @param x Element to add.
    @param q Target queue. *)
let add (x : 'a) (q : 'a t) : unit =
  let cell = Cons { content = x; next = Nil } in
  match q.last with
  | Nil ->
    q.length <- 1;
    q.first <- cell;
    q.last <- cell
  | Cons last_rec ->
    q.length <- q.length + 1;
    last_rec.next <- cell;
    q.last <- cell

(** Synonym for {!add}. *)
let push : 'a -> 'a t -> unit = add

(** Returns the head element of [q] without removing it.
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
      clear q;
      content
    | _ ->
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
      clear q;
      Some content
    | _ ->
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
    | Nil -> clear q
    | _ ->
      q.length <- q.length - 1;
      q.first <- next)

(** Clones [q] tail-recursively in [O(n)] time.
    @param q Source queue.
    @return Independent shallow copy. *)
let copy (q : 'a t) : 'a t =
  let q_res = create () in
  let rec loop (c : 'a cell) : unit =
    match c with
    | Nil -> ()
    | Cons { content; next } ->
      add content q_res;
      loop next
  in
  loop q.first;
  q_res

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

(** Applies [f] from head to tail of [q].
    @param f Element callback.
    @param q Source queue. *)
let iter (f : 'a -> unit) (q : 'a t) : unit =
  let rec loop (c : 'a cell) : unit =
    match c with
    | Nil -> ()
    | Cons { content; next } ->
      f content;
      loop next
  in
  loop q.first

(** Folds [f] from head to tail of [q].
    @param f Accumulator step.
    @param init Initial accumulator.
    @param q Source queue.
    @return Final accumulator. *)
let fold (f : 'acc -> 'a -> 'acc) (init : 'acc) (q : 'a t) : 'acc =
  let rec loop (acc : 'acc) (c : 'a cell) : 'acc =
    match c with
    | Nil -> acc
    | Cons { content; next } -> loop (f acc content) next
  in
  loop init q.first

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
  Seq.unfold
    (fun c ->
      match c with
      | Nil -> None
      | Cons { content; next } -> Some (content, next))
    q.first

(** Enqueues elements from [s] onto [q].
    @param q Target queue.
    @param s Source sequence. *)
let add_seq (q : 'a t) (s : 'a Seq.t) : unit =
  Seq.iter (fun x -> add x q) s

(** Builds a fresh queue from lazy sequence [s].
    @param s Source sequence.
    @return Fresh queue. *)
let of_seq (s : 'a Seq.t) : 'a t =
  let q = create () in
  add_seq q s;
  q
