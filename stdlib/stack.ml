(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Stack] — mutable LIFO
    stacks backed by an immutable cons-list spine and cached length counter. *)

(** Raised when popping or inspecting an empty stack. *)
exception Empty

(** Mutable stack record sharing persistent list tails across {!copy}. *)
type 'a t = [ `Stack_t of 'a list ] = {
  mutable c : 'a list;
  mutable len : int;
}

(** Creates an empty stack.
    @return Fresh empty stack. *)
let create () : 'a t =
  { c = []; len = 0 }

(** Empties [s] in [O(1)] time.
    @param s Target stack. *)
let clear (s : 'a t) : unit =
  s.c <- [];
  s.len <- 0

(** Clones [s] in [O(1)] time by sharing its persistent list spine.
    @param s Source stack.
    @return Independent stack handle. *)
let copy (s : 'a t) : 'a t =
  { c = s.c; len = s.len }

(** Pushes [x] onto [s] in [O(1)] time.
    @param x Element to push.
    @param s Target stack. *)
let push (x : 'a) (s : 'a t) : unit =
  s.c <- x :: s.c;
  s.len <- s.len + 1

(** Pops and returns the top element of [s].
    @param s Target stack.
    @return Popped top element. *)
let pop (s : 'a t) : 'a =
  match s.c with
  | hd :: tl ->
    s.c <- tl;
    s.len <- s.len - 1;
    hd
  | [] -> raise Empty

(** Optional counterpart to {!pop}.
    @param s Target stack.
    @return Optional popped element. *)
let pop_opt (s : 'a t) : 'a option =
  match s.c with
  | hd :: tl ->
    s.c <- tl;
    s.len <- s.len - 1;
    Some hd
  | [] -> None

(** Removes and discards the top element of [s].
    @param s Target stack. *)
let drop (s : 'a t) : unit =
  match s.c with
  | _ :: tl ->
    s.c <- tl;
    s.len <- s.len - 1
  | [] -> raise Empty

(** Returns the top element of [s] without modifying [s].
    @param s Source stack.
    @return Top element. *)
let top (s : 'a t) : 'a =
  match s.c with
  | hd :: _ -> hd
  | [] -> raise Empty

(** Optional counterpart to {!top}.
    @param s Source stack.
    @return Optional top element. *)
let top_opt (s : 'a t) : 'a option =
  match s.c with
  | hd :: _ -> Some hd
  | [] -> None

(** Tests whether [s] is empty.
    @param s Source stack.
    @return [true] iff [s.c = []]. *)
let is_empty (s : 'a t) : bool =
  match s.c with
  | [] -> true
  | _ :: _ -> false

(** Returns element count in [O(1)] time.
    @param s Source stack.
    @return Element count. *)
let length (s : 'a t) : int =
  s.len

(** Applies [f] from top to bottom of [s].
    @param f Element callback.
    @param s Source stack. *)
let iter (f : 'a -> unit) (s : 'a t) : unit =
  let rec loop (xs : 'a list) : unit =
    match xs with
    | [] -> ()
    | hd :: tl ->
      f hd;
      loop tl
  in
  loop s.c

(** Folds [f] from top to bottom of [s].
    @param f Accumulator step.
    @param init Initial accumulator.
    @param s Source stack.
    @return Final accumulator. *)
let fold (f : 'acc -> 'a -> 'acc) (init : 'acc) (s : 'a t) : 'acc =
  let rec loop (acc : 'acc) (xs : 'a list) : 'acc =
    match xs with
    | [] -> acc
    | hd :: tl -> loop (f acc hd) tl
  in
  loop init s.c

(** Produces a lazy sequence from top to bottom of [s].
    @param s Source stack.
    @return Lazy sequence. *)
let to_seq (s : 'a t) : 'a Seq.t =
  Seq.unfold
    (fun xs ->
      match xs with
      | [] -> None
      | hd :: tl -> Some (hd, tl))
    s.c

(** Pushes elements of [seq] onto [s].
    @param s Target stack.
    @param seq Source sequence. *)
let add_seq (s : 'a t) (seq : 'a Seq.t) : unit =
  Seq.iter (fun x -> push x s) seq

(** Builds a fresh stack from [seq].
    @param seq Source sequence.
    @return Fresh stack. *)
let of_seq (seq : 'a Seq.t) : 'a t =
  let s = create () in
  add_seq s seq;
  s
