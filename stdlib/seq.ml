(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Seq] — persistent and ephemeral delayed
    iterators, lazy ref-chain [memoize], single-traversal [once] guard, [zip], and [interleave]. *)

(** Covariant delayed sequence represented as a replayable pull-cursor factory. *)
type +'a t = unit -> unit -> 'a option

(** Evaluated one-step sequence view. *)
type +'a node = [ `Nil | `Cons of 'a * (unit -> unit -> 'a option) ]

(** Raised when an ephemeral {!once} sequence is traversed more than once. *)
exception Forced_twice

(** Internal lazy memoization cell state caching values and exceptions. *)
type 'a memo_cell =
  | Memo_thunk of (unit -> 'a memo_cell)
  | Memo_nil
  | Memo_exn of exn
  | Memo_cons of ('a * 'a memo_cell ref)

(** Empty sequence. *)
let empty () () : 'a option = None

(** Singleton sequence yielding [x]. *)
let return (x : 'a) () : unit -> 'a option =
  let done_flag = ref false in
  fun () ->
    if !done_flag then None
    else (
      done_flag := true;
      Some x)

(** Prepends [x] lazily onto [xs]. *)
let cons (x : 'a) (xs : 'a t) () : unit -> 'a option =
  let state = ref 0 in
  let tail_pull = ref (fun () -> None) in
  fun () ->
    if !state = 0 then (
      state := 1;
      Some x)
    else if !state = 1 then (
      state := 2;
      let p = xs () in
      tail_pull := p;
      p ())
    else !tail_pull ()

(** Lazily yields `f 0 .. f (n - 1)`. *)
let init (n : int) (f : int -> 'a) : 'a t =
  if n < 0 then invalid_arg "Seq.init"
  else
    fun () ->
      let idx = ref 0 in
      fun () ->
        let i = !idx in
        if i >= n then None
        else (
          idx := i + 1;
          Some (f i))

(** Lazily unfolds [seed] via [step]. *)
let unfold (step : 's -> ('a * 's) option) (seed : 's) : 'a t =
  fun () ->
    let cur = ref (Some seed) in
    fun () ->
      match !cur with
      | None -> None
      | Some s -> (
          match step s with
          | None ->
              cur := None;
              None
          | Some pair ->
              let v, s' = pair in
              cur := Some s';
              Some v)

(** Infinite constant sequence. *)
let repeat (x : 'a) () () : 'a option = Some x

(** Infinite generator calling `f ()` on each pull. *)
let forever (f : unit -> 'a) () () : 'a option = Some (f ())

(** Infinite iteration `x, f x, f (f x), ...`. *)
let iterate (f : 'a -> 'a) (x : 'a) : 'a t =
  fun () ->
    let first = ref true in
    let cur = ref x in
    fun () ->
      if !first then (
        first := false;
        Some x)
      else (
        let nxt = f !cur in
        cur := nxt;
        Some nxt)

(** Builds a persistent memoized sequence from a stateful pull function [pull]. *)
let memoize_pull (make_pull : unit -> unit -> 'a option) : 'a t =
  let rec make_cell (pull_ref : (unit -> 'a option) option ref) : 'a memo_cell ref =
    ref
      (Memo_thunk
         (fun () ->
           let pull =
             match !pull_ref with
             | Some p -> p
             | None ->
                 let p = make_pull () in
                 pull_ref := Some p;
                 p
           in
           match pull () with
           | None -> Memo_nil
           | Some v -> Memo_cons (v, make_cell pull_ref)
           | exception exn_v -> Memo_exn exn_v))
  in
  let shared_pull : (unit -> 'a option) option ref = ref None in
  let root = make_cell shared_pull in
  fun () ->
    let cursor = ref root in
    fun () ->
      let cell_ref = !cursor in
      let resolved =
        match !cell_ref with
        | Memo_thunk force_fn ->
            let st = force_fn () in
            cell_ref := st;
            st
        | other -> other
      in
      match resolved with
      | Memo_nil -> None
      | Memo_exn exn_v -> raise exn_v
      | Memo_cons payload ->
          let v, next_ref = payload in
          cursor := next_ref;
          Some v
      | Memo_thunk _ -> None

(** Memoizes [xs] so each element is computed at most once across all traversals. *)
let memoize (xs : 'a t) : 'a t = memoize_pull xs

(** Ephemeral wrapper raising {!Forced_twice} on a second traversal. *)
let once (xs : 'a t) : 'a t =
  let consumed = ref false in
  fun () ->
    if !consumed then raise Forced_twice
    else (
      consumed := true;
      xs ())

(** Repeats non-empty [xs] endlessly. *)
let cycle (xs : 'a t) : 'a t =
  let memo = memoize xs in
  fun () ->
    let cur = ref (memo ()) in
    let started = ref false in
    fun () ->
      match !cur () with
      | Some _ as hit ->
          started := true;
          hit
      | None ->
          if not !started then None
          else (
            let fresh = memo () in
            cur := fresh;
            fresh ())

(** Tests whether [xs] yields zero elements. *)
let is_empty (xs : 'a t) : bool =
  let pull = xs () in
  match pull () with None -> true | Some _ -> false

(** Splits [xs] into `Some (head, memoized_tail)` or `None`. *)
let uncons (xs : 'a t) : ('a * 'a t) option =
  let pull = xs () in
  match pull () with
  | None -> None
  | Some hd -> Some (hd, memoize_pull (fun () -> pull))

(** Counts elements of finite sequence [xs]. *)
let length (xs : 'a t) : int =
  let pull = xs () in
  let rec loop (n : int) : int =
    match pull () with None -> n | Some _ -> loop (n + 1)
  in
  loop 0

(** Eager left-to-right iteration. *)
let iter (f : 'a -> unit) (xs : 'a t) : unit =
  let pull = xs () in
  let rec loop () : unit =
    match pull () with
    | None -> ()
    | Some x ->
        f x;
        loop ()
  in
  loop ()

(** Eager left fold. *)
let fold_left (f : 'acc -> 'a -> 'acc) (init_acc : 'acc) (xs : 'a t) : 'acc =
  let pull = xs () in
  let rec loop (acc : 'acc) : 'acc =
    match pull () with None -> acc | Some x -> loop (f acc x)
  in
  loop init_acc

(** Eager indexed iteration. *)
let iteri (f : int -> 'a -> unit) (xs : 'a t) : unit =
  let pull = xs () in
  let rec loop (i : int) : unit =
    match pull () with
    | None -> ()
    | Some x ->
        f i x;
        loop (i + 1)
  in
  loop 0

(** Eager indexed left fold. *)
let fold_lefti (f : 'acc -> int -> 'a -> 'acc) (init_acc : 'acc) (xs : 'a t) : 'acc =
  let pull = xs () in
  let rec loop (i : int) (acc : 'acc) : 'acc =
    match pull () with None -> acc | Some x -> loop (i + 1) (f acc i x)
  in
  loop 0 init_acc

(** Short-circuiting universal quantifier. *)
let for_all (p : 'a -> bool) (xs : 'a t) : bool =
  let pull = xs () in
  let rec loop () : bool =
    match pull () with None -> true | Some x -> p x && loop ()
  in
  loop ()

(** Short-circuiting existential quantifier. *)
let exists (p : 'a -> bool) (xs : 'a t) : bool =
  let pull = xs () in
  let rec loop () : bool =
    match pull () with None -> false | Some x -> p x || loop ()
  in
  loop ()

(** Finds first element satisfying [p]. *)
let find (p : 'a -> bool) (xs : 'a t) : 'a option =
  let pull = xs () in
  let rec loop () : 'a option =
    match pull () with
    | None -> None
    | Some x -> if p x then Some x else loop ()
  in
  loop ()

(** Finds index of first element satisfying [p]. *)
let find_index (p : 'a -> bool) (xs : 'a t) : int option =
  let pull = xs () in
  let rec loop (i : int) : int option =
    match pull () with
    | None -> None
    | Some x -> if p x then Some i else loop (i + 1)
  in
  loop 0

(** Finds first `Some y` yielded by `f x`. *)
let find_map (f : 'a -> 'b option) (xs : 'a t) : 'b option =
  let pull = xs () in
  let rec loop () : 'b option =
    match pull () with
    | None -> None
    | Some x -> ( match f x with Some _ as hit -> hit | None -> loop ())
  in
  loop ()

(** Pairwise sequence equality. *)
let equal
    (eq : 'a -> 'b -> bool)
    (s1 : unit -> unit -> 'a option)
    (s2 : unit -> unit -> 'b option) : bool =
  let p1 = s1 () in
  let p2 = s2 () in
  let rec loop () : bool =
    match p1 () with
    | None -> ( match p2 () with None -> true | Some _ -> false)
    | Some x -> ( match p2 () with None -> false | Some y -> eq x y && loop ())
  in
  loop ()

(** Lexicographical sequence comparison. *)
let compare
    (cmp : 'a -> 'b -> int)
    (s1 : unit -> unit -> 'a option)
    (s2 : unit -> unit -> 'b option) : int =
  let p1 = s1 () in
  let p2 = s2 () in
  let rec loop () : int =
    match p1 () with
    | None -> ( match p2 () with None -> 0 | Some _ -> -1)
    | Some x -> (
        match p2 () with
        | None -> 1
        | Some y ->
            let c = cmp x y in
            if c <> 0 then c else loop ())
  in
  loop ()

(** Lazy map. *)
let map (f : 'a -> 'b) (xs : unit -> unit -> 'a option) : unit -> unit -> 'b option =
  fun () ->
    let pull = xs () in
    fun () -> match pull () with None -> None | Some x -> Some (f x)

(** Lazy indexed map. *)
let mapi (f : int -> 'a -> 'b) (xs : unit -> unit -> 'a option) : unit -> unit -> 'b option =
  fun () ->
    let pull = xs () in
    let idx = ref 0 in
    fun () ->
      match pull () with
      | None -> None
      | Some x ->
          let i = !idx in
          idx := i + 1;
          Some (f i x)

(** Lazy filter. *)
let filter (p : 'a -> bool) (xs : unit -> unit -> 'a option) : unit -> unit -> 'a option =
  fun () ->
    let pull = xs () in
    let rec next () : 'a option =
      match pull () with None -> None | Some x -> if p x then Some x else next ()
    in
    next

(** Lazy option-filtering map. *)
let filter_map (f : 'a -> 'b option) (xs : unit -> unit -> 'a option) : unit -> unit -> 'b option =
  fun () ->
    let pull = xs () in
    let rec next () : 'b option =
      match pull () with
      | None -> None
      | Some x -> ( match f x with Some _ as hit -> hit | None -> next ())
    in
    next

(** Lazy prefix scan yielding [init_acc] followed by folded states. *)
let scan (f : 'acc -> 'a -> 'acc) (init_acc : 'acc) (xs : unit -> unit -> 'a option) :
    unit -> unit -> 'acc option =
  fun () ->
    let first = ref true in
    let acc = ref init_acc in
    let pull_opt : (unit -> 'a option) option ref = ref None in
    fun () ->
      if !first then (
        first := false;
        Some !acc)
      else (
        let pull =
          match !pull_opt with
          | Some p -> p
          | None ->
              let p = xs () in
              pull_opt := Some p;
              p
        in
        match pull () with
        | None -> None
        | Some x ->
            let next_acc = f !acc x in
            acc := next_acc;
            Some next_acc)

(** Lazy prefix truncation to [n] elements. *)
let take (n : int) (xs : 'a t) : 'a t =
  if n < 0 then invalid_arg "Seq.take"
  else if n = 0 then empty
  else
    fun () ->
      let rem = ref n in
      let pull_opt : (unit -> 'a option) option ref = ref None in
      fun () ->
        if !rem <= 0 then None
        else (
          let pull =
            match !pull_opt with
            | Some p -> p
            | None ->
                let p = xs () in
                pull_opt := Some p;
                p
          in
          rem := !rem - 1;
          pull ())

(** Lazily skips [n] leading elements. *)
let drop (n : int) (xs : 'a t) : 'a t =
  if n < 0 then invalid_arg "Seq.drop"
  else if n = 0 then xs
  else
    fun () ->
      let dropped = ref false in
      let pull = xs () in
      let rec skip (k : int) : unit =
        if k > 0 then
          match pull () with None -> () | Some _ -> skip (k - 1)
      in
      fun () ->
        if not !dropped then (
          dropped := true;
          skip n);
        pull ()

(** Lazily yields longest prefix satisfying [p]. *)
let take_while (p : 'a -> bool) (xs : 'a t) : 'a t =
  fun () ->
    let pull = xs () in
    let finished = ref false in
    fun () ->
      if !finished then None
      else
        match pull () with
        | None ->
            finished := true;
            None
        | Some x ->
            if p x then Some x
            else (
              finished := true;
              None)

(** Lazily skips longest prefix satisfying [p]. *)
let drop_while (p : 'a -> bool) (xs : 'a t) : 'a t =
  fun () ->
    let pull = xs () in
    let dropping = ref true in
    let rec next () : 'a option =
      match pull () with
      | None -> None
      | Some x ->
          if !dropping && p x then next ()
          else (
            dropping := false;
            Some x)
    in
    next

(** Lazily concatenates [s1] followed by [s2]. *)
let append (s1 : 'a t) (s2 : 'a t) : 'a t =
  fun () ->
    let p1 = s1 () in
    let p2_opt : (unit -> 'a option) option ref = ref None in
    fun () ->
      match !p2_opt with
      | Some p2 -> p2 ()
      | None -> (
          match p1 () with
          | Some _ as hit -> hit
          | None ->
              let p2 = s2 () in
              p2_opt := Some p2;
              p2 ())

(** Lazily flattens a sequence of sequences. *)
let concat (xss : unit -> unit -> (unit -> unit -> 'a option) option) :
    unit -> unit -> 'a option =
  fun () ->
    let outer = xss () in
    let inner_opt : (unit -> 'a option) option ref = ref None in
    let rec next () : 'a option =
      match !inner_opt with
      | Some inner -> (
          match inner () with
          | Some _ as hit -> hit
          | None ->
              inner_opt := None;
              next ())
      | None -> (
          match outer () with
          | None -> None
          | Some sub_seq ->
              inner_opt := Some (sub_seq ());
              next ())
    in
    next

(** Lazy monadic flat-map. *)
let flat_map (f : 'a -> unit -> unit -> 'b option) (xs : unit -> unit -> 'a option) :
    unit -> unit -> 'b option =
  concat (map f xs)

(** Synonym for {!flat_map}. *)
let concat_map (f : 'a -> unit -> unit -> 'b option) (xs : unit -> unit -> 'a option) :
    unit -> unit -> 'b option =
  flat_map f xs

(** Lazily pairs elements until either sequence ends. *)
let zip (s1 : unit -> unit -> 'a option) (s2 : unit -> unit -> 'b option) :
    unit -> unit -> ('a * 'b) option =
  fun () ->
    let p1 = s1 () in
    let p2 = s2 () in
    let finished = ref false in
    fun () ->
      if !finished then None
      else
        match p1 () with
        | None ->
            finished := true;
            None
        | Some x -> (
            match p2 () with
            | None ->
                finished := true;
                None
            | Some y -> Some (x, y))

(** Lazily maps `f x y` pairwise. *)
let map2
    (f : 'a -> 'b -> 'c)
    (s1 : unit -> unit -> 'a option)
    (s2 : unit -> unit -> 'b option) : unit -> unit -> 'c option =
  fun () ->
    let p1 = s1 () in
    let p2 = s2 () in
    let finished = ref false in
    fun () ->
      if !finished then None
      else
        match p1 () with
        | None ->
            finished := true;
            None
        | Some x -> (
            match p2 () with
            | None ->
                finished := true;
                None
            | Some y -> Some (f x y))

(** Alternates elements from [s1] and [s2], draining whichever stream remains when one ends. *)
let interleave (s1 : 'a t) (s2 : 'a t) : 'a t =
  fun () ->
    let p1 = s1 () in
    let p2 = s2 () in
    let turn_left = ref true in
    let done1 = ref false in
    let done2 = ref false in
    let rec next () : 'a option =
      if !done1 && !done2 then None
      else if !done1 then (
        match p2 () with
        | Some _ as hit -> hit
        | None ->
            done2 := true;
            None)
      else if !done2 then (
        match p1 () with
        | Some _ as hit -> hit
        | None ->
            done1 := true;
            None)
      else if !turn_left then (
        turn_left := false;
        match p1 () with
        | Some _ as hit -> hit
        | None ->
            done1 := true;
            next ())
      else (
        turn_left := true;
        match p2 () with
        | Some _ as hit -> hit
        | None ->
            done2 := true;
            next ())
    in
    next

(** Lazily merges two sorted sequences under [cmp]. *)
let sorted_merge (cmp : 'a -> 'a -> int) (s1 : 'a t) (s2 : 'a t) : 'a t =
  fun () ->
    let p1 = s1 () in
    let p2 = s2 () in
    let peek1 : 'a option ref = ref None in
    let peek2 : 'a option ref = ref None in
    let done1 = ref false in
    let done2 = ref false in
    let fill1 () : 'a option =
      match !peek1 with
      | Some _ as v -> v
      | None ->
          if !done1 then None
          else (
            let v = p1 () in
            (match v with None -> done1 := true | Some _ -> peek1 := v);
            v)
    in
    let fill2 () : 'a option =
      match !peek2 with
      | Some _ as v -> v
      | None ->
          if !done2 then None
          else (
            let v = p2 () in
            (match v with None -> done2 := true | Some _ -> peek2 := v);
            v)
    in
    fun () ->
      match (fill1 (), fill2 ()) with
      | None, None -> None
      | (Some _ as v1), None ->
          peek1 := None;
          v1
      | None, (Some _ as v2) ->
          peek2 := None;
          v2
      | Some x1, Some x2 ->
          if cmp x1 x2 <= 0 then (
            peek1 := None;
            Some x1)
          else (
            peek2 := None;
            Some x2)

(** Infinite ascending integer sequence starting at [n]. *)
let ints (n : int) : int t =
  fun () ->
    let cur = ref n in
    fun () ->
      let v = !cur in
      cur := v + 1;
      Some v

(** Wraps stateful dispenser [disp] into a single-shot ephemeral sequence. *)
let of_dispenser (disp : unit -> 'a option) : 'a t = once (fun () -> disp)

(** Starts a fresh pull dispenser from [xs]. *)
let to_dispenser (xs : 'a t) : unit -> 'a option = xs ()
