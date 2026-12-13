(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Seq] — nominal delayed sequences
    (`unit -> 'a node`), per-node [memoize], single-traversal [once] guard, [transpose],
    [group], [product], and zip/unzip/partition combinators. *)

(** Evaluated one-step sequence view (`Nil` or `Cons (head, tail)`). *)
type +'a node = 'a Stdlib.Seq_base.node =
  | Nil
  | Cons of 'a * (unit -> 'a node)

(** Covariant delayed sequence represented as a thunk returning a {!node}. *)
type +'a t = unit -> 'a node

(** Raised when an ephemeral {!once} sequence node is forced more than once. *)
exception Forced_twice

(** Internal lazy memoization cell caching an evaluated node or raised exception. *)
type 'a memo_cell =
  | Memo_thunk of (unit -> 'a node)
  | Memo_val of 'a node
  | Memo_exn of exn

(** Empty sequence. *)
let empty () : 'a node = Nil

(** Singleton sequence yielding [x]. *)
let return (x : 'a) () : 'a node = Cons (x, empty)

(** Synonym for {!return}. *)
let singleton (x : 'a) : 'a t = return x

(** Prepends [x] lazily onto [xs]. *)
let cons (x : 'a) (xs : 'a t) () : 'a node = Cons (x, xs)

(** Suspends sequence construction until forced. *)
let delay (f : unit -> 'a t) () : 'a node = f () ()

(** Helper tail for {!init}. *)
let rec init_aux (f : int -> 'a) (n : int) (i : int) () : 'a node =
  if i >= n then Nil else Cons (f i, init_aux f n (i + 1))

(** Lazily yields `f 0 .. f (n - 1)`. *)
let init (n : int) (f : int -> 'a) : 'a t =
  if n < 0 then invalid_arg "Seq.init" else init_aux f n 0

(** Lazily unfolds [seed] via [step]. *)
let rec unfold (step : 's -> ('a * 's) option) (seed : 's) () : 'a node =
  match step seed with
  | None -> Nil
  | Some (v, next_seed) -> Cons (v, unfold step next_seed)

(** Infinite constant sequence. *)
let rec repeat (x : 'a) () : 'a node = Cons (x, repeat x)

(** Infinite generator calling `f ()` on each force. *)
let rec forever (f : unit -> 'a) () : 'a node = Cons (f (), forever f)

(** Infinite iteration `x, f x, f (f x), ...`. *)
let rec iterate_tail (f : 'a -> 'a) (prev : 'a) () : 'a node =
  let nxt = f prev in
  Cons (nxt, iterate_tail f nxt)

(** Infinite iteration starting with [x]. *)
let iterate (f : 'a -> 'a) (x : 'a) () : 'a node = Cons (x, iterate_tail f x)

(** Memoizes [xs] so each node is evaluated at most once across all traversals. *)
let rec memoize (xs : 'a t) : 'a t =
  let cell = ref (Memo_thunk xs) in
  fun () ->
    match !cell with
    | Memo_val n -> n
    | Memo_exn exn_v -> raise exn_v
    | Memo_thunk f -> (
        match f () with
        | Nil ->
            cell := Memo_val Nil;
            Nil
        | Cons (x, tl) ->
            let node = Cons (x, memoize tl) in
            cell := Memo_val node;
            node
        | exception exn_v ->
            cell := Memo_exn exn_v;
            raise exn_v)

(** Ephemeral wrapper raising {!Forced_twice} if any node is forced more than once. *)
let rec once (xs : 'a t) : 'a t =
  let forced = ref false in
  fun () ->
    if !forced then raise Forced_twice
    else (
      forced := true;
      match xs () with
      | Nil -> Nil
      | Cons (x, tl) -> Cons (x, once tl))

(** Helper loop appending [xs] endlessly once proven non-empty. *)
let rec cycle_nonempty (cur : 'a t) (full : 'a t) () : 'a node =
  match cur () with
  | Nil -> cycle_nonempty full full ()
  | Cons (x, tl) -> Cons (x, cycle_nonempty tl full)

(** Repeats non-empty [xs] endlessly, or yields [Nil] if [xs] is empty. *)
let cycle (xs : 'a t) : 'a t =
  fun () ->
    match xs () with
    | Nil -> Nil
    | Cons (x, tl) -> Cons (x, cycle_nonempty tl xs)

(** Tests whether [xs] yields zero elements. *)
let is_empty (xs : 'a t) : bool =
  match xs () with Nil -> true | Cons _ -> false

(** Splits [xs] into `Some (head, tail)` or `None`. *)
let uncons (xs : 'a t) : ('a * 'a t) option =
  match xs () with Nil -> None | Cons (hd, tl) -> Some (hd, tl)

(** Counts elements of finite sequence [xs]. *)
let length (xs : 'a t) : int =
  let rec loop (n : int) (cur : 'a t) : int =
    match cur () with Nil -> n | Cons (_, tl) -> loop (n + 1) tl
  in
  loop 0 xs

(** Eager left-to-right iteration. *)
let rec iter (f : 'a -> unit) (xs : 'a t) : unit =
  match xs () with
  | Nil -> ()
  | Cons (x, tl) ->
      f x;
      iter f tl

(** Eager left fold. *)
let rec fold_left (f : 'acc -> 'a -> 'acc) (acc : 'acc) (xs : 'a t) : 'acc =
  match xs () with
  | Nil -> acc
  | Cons (x, tl) -> fold_left f (f acc x) tl

(** Eager indexed iteration. *)
let iteri (f : int -> 'a -> unit) (xs : 'a t) : unit =
  let rec loop (i : int) (cur : 'a t) : unit =
    match cur () with
    | Nil -> ()
    | Cons (x, tl) ->
        f i x;
        loop (i + 1) tl
  in
  loop 0 xs

(** Eager indexed left fold. *)
let fold_lefti (f : 'acc -> int -> 'a -> 'acc) (init_acc : 'acc) (xs : 'a t) : 'acc =
  let rec loop (i : int) (acc : 'acc) (cur : 'a t) : 'acc =
    match cur () with
    | Nil -> acc
    | Cons (x, tl) -> loop (i + 1) (f acc i x) tl
  in
  loop 0 init_acc xs

(** Short-circuiting universal quantifier. *)
let rec for_all (p : 'a -> bool) (xs : 'a t) : bool =
  match xs () with Nil -> true | Cons (x, tl) -> p x && for_all p tl

(** Short-circuiting existential quantifier. *)
let rec exists (p : 'a -> bool) (xs : 'a t) : bool =
  match xs () with Nil -> false | Cons (x, tl) -> p x || exists p tl

(** Finds first element satisfying [p]. *)
let rec find (p : 'a -> bool) (xs : 'a t) : 'a option =
  match xs () with
  | Nil -> None
  | Cons (x, tl) -> if p x then Some x else find p tl

(** Finds index of first element satisfying [p]. *)
let find_index (p : 'a -> bool) (xs : 'a t) : int option =
  let rec loop (i : int) (cur : 'a t) : int option =
    match cur () with
    | Nil -> None
    | Cons (x, tl) -> if p x then Some i else loop (i + 1) tl
  in
  loop 0 xs

(** Finds first `Some y` yielded by `f x`. *)
let rec find_map (f : 'a -> 'b option) (xs : 'a t) : 'b option =
  match xs () with
  | Nil -> None
  | Cons (x, tl) -> ( match f x with Some _ as hit -> hit | None -> find_map f tl)

(** Finds first `Some y` yielded by `f i x`. *)
let find_mapi (f : int -> 'a -> 'b option) (xs : 'a t) : 'b option =
  let rec loop (i : int) (cur : 'a t) : 'b option =
    match cur () with
    | Nil -> None
    | Cons (x, tl) -> ( match f i x with Some _ as hit -> hit | None -> loop (i + 1) tl)
  in
  loop 0 xs

(** Pairwise iteration stopping when either sequence ends. *)
let rec iter2 (f : 'a -> 'b -> unit) (s1 : 'a t) (s2 : 'b t) : unit =
  match s1 () with
  | Nil -> ()
  | Cons (x, t1) -> (
      match s2 () with
      | Nil -> ()
      | Cons (y, t2) ->
          f x y;
          iter2 f t1 t2)

(** Pairwise left fold stopping when either sequence ends. *)
let rec fold_left2 (f : 'acc -> 'a -> 'b -> 'acc) (acc : 'acc) (s1 : 'a t) (s2 : 'b t) : 'acc =
  match s1 () with
  | Nil -> acc
  | Cons (x, t1) -> (
      match s2 () with
      | Nil -> acc
      | Cons (y, t2) -> fold_left2 f (f acc x y) t1 t2)

(** Pairwise universal quantifier stopping when either sequence ends. *)
let rec for_all2 (p : 'a -> 'b -> bool) (s1 : 'a t) (s2 : 'b t) : bool =
  match s1 () with
  | Nil -> true
  | Cons (x, t1) -> (
      match s2 () with
      | Nil -> true
      | Cons (y, t2) -> p x y && for_all2 p t1 t2)

(** Pairwise existential quantifier stopping when either sequence ends. *)
let rec exists2 (p : 'a -> 'b -> bool) (s1 : 'a t) (s2 : 'b t) : bool =
  match s1 () with
  | Nil -> false
  | Cons (x, t1) -> (
      match s2 () with
      | Nil -> false
      | Cons (y, t2) -> p x y || exists2 p t1 t2)

(** Pairwise sequence equality. *)
let rec equal (eq : 'a -> 'b -> bool) (s1 : 'a t) (s2 : 'b t) : bool =
  match (s1 (), s2 ()) with
  | Nil, Nil -> true
  | Nil, Cons _ | Cons _, Nil -> false
  | Cons (x, t1), Cons (y, t2) -> eq x y && equal eq t1 t2

(** Lexicographical sequence comparison. *)
let rec compare (cmp : 'a -> 'b -> int) (s1 : 'a t) (s2 : 'b t) : int =
  match (s1 (), s2 ()) with
  | Nil, Nil -> 0
  | Nil, Cons _ -> -1
  | Cons _, Nil -> 1
  | Cons (x, t1), Cons (y, t2) ->
      let c = cmp x y in
      if c <> 0 then c else compare cmp t1 t2

(** Lazy map. *)
let rec map (f : 'a -> 'b) (xs : 'a t) () : 'b node =
  match xs () with Nil -> Nil | Cons (x, tl) -> Cons (f x, map f tl)

(** Helper for {!mapi}. *)
let rec mapi_aux (f : int -> 'a -> 'b) (i : int) (xs : 'a t) () : 'b node =
  match xs () with Nil -> Nil | Cons (x, tl) -> Cons (f i x, mapi_aux f (i + 1) tl)

(** Lazy indexed map. *)
let mapi (f : int -> 'a -> 'b) (xs : 'a t) : 'b t = mapi_aux f 0 xs

(** Lazy filter. *)
let rec filter (p : 'a -> bool) (xs : 'a t) () : 'a node =
  match xs () with
  | Nil -> Nil
  | Cons (x, tl) -> if p x then Cons (x, filter p tl) else filter p tl ()

(** Helper for {!filteri}. *)
let rec filteri_aux (p : int -> 'a -> bool) (i : int) (xs : 'a t) () : 'a node =
  match xs () with
  | Nil -> Nil
  | Cons (x, tl) ->
      if p i x then Cons (x, filteri_aux p (i + 1) tl) else filteri_aux p (i + 1) tl ()

(** Lazy indexed filter. *)
let filteri (p : int -> 'a -> bool) (xs : 'a t) : 'a t = filteri_aux p 0 xs

(** Lazy option-filtering map. *)
let rec filter_map (f : 'a -> 'b option) (xs : 'a t) () : 'b node =
  match xs () with
  | Nil -> Nil
  | Cons (x, tl) -> (
      match f x with
      | None -> filter_map f tl ()
      | Some y -> Cons (y, filter_map f tl))

(** Tail of {!scan}. *)
let rec scan_tail (f : 'acc -> 'a -> 'acc) (acc : 'acc) (xs : 'a t) () : 'acc node =
  match xs () with
  | Nil -> Nil
  | Cons (x, tl) ->
      let acc' = f acc x in
      Cons (acc', scan_tail f acc' tl)

(** Lazy prefix scan yielding [init_acc] followed by folded states. *)
let scan (f : 'acc -> 'a -> 'acc) (init_acc : 'acc) (xs : 'a t) () : 'acc node =
  Cons (init_acc, scan_tail f init_acc xs)

(** Helper for {!take}. *)
let rec take_aux (n : int) (xs : 'a t) () : 'a node =
  if n <= 0 then Nil
  else
    match xs () with
    | Nil -> Nil
    | Cons (x, tl) -> Cons (x, take_aux (n - 1) tl)

(** Lazy prefix truncation to [n] elements. *)
let take (n : int) (xs : 'a t) : 'a t =
  if n < 0 then invalid_arg "Seq.take"
  else if n = 0 then empty
  else take_aux n xs

(** Helper skipping [n] elements when forced. *)
let rec drop_aux (n : int) (xs : 'a t) : 'a node =
  match xs () with
  | Nil -> Nil
  | Cons (_, tl) as node -> if n <= 0 then node else drop_aux (n - 1) tl

(** Lazily skips [n] leading elements. *)
let drop (n : int) (xs : 'a t) : 'a t =
  if n < 0 then invalid_arg "Seq.drop"
  else if n = 0 then xs
  else fun () -> drop_aux n xs

(** Lazily yields longest prefix satisfying [p]. *)
let rec take_while (p : 'a -> bool) (xs : 'a t) () : 'a node =
  match xs () with
  | Nil -> Nil
  | Cons (x, tl) -> if p x then Cons (x, take_while p tl) else Nil

(** Lazily skips longest prefix satisfying [p]. *)
let rec drop_while (p : 'a -> bool) (xs : 'a t) () : 'a node =
  match xs () with
  | Nil -> Nil
  | Cons (x, tl) as node -> if p x then drop_while p tl () else node

(** Lazily groups consecutive equal elements under [eq]. *)
let rec group (eq : 'a -> 'a -> bool) (xs : 'a t) () : 'a t node =
  match xs () with
  | Nil -> Nil
  | Cons (x, tl) ->
      Cons (cons x (take_while (eq x) tl), group eq (drop_while (eq x) tl))

(** Lazily transposes a 2D sequence of rows into columns. *)
let rec transpose (xss : 'a t t) () : 'a t node =
  let split_rows = memoize (filter_map uncons xss) in
  let heads = map fst split_rows in
  let tails = map snd split_rows in
  if is_empty heads then Nil else Cons (heads, transpose tails)

(** Lazily concatenates [s1] followed by [s2]. *)
let rec append (s1 : 'a t) (s2 : 'a t) () : 'a node =
  match s1 () with
  | Nil -> s2 ()
  | Cons (x, tl) -> Cons (x, append tl s2)

(** Lazily flattens a sequence of sequences. *)
let rec concat (xss : 'a t t) () : 'a node =
  match xss () with
  | Nil -> Nil
  | Cons (sub_seq, rest) -> append sub_seq (concat rest) ()

(** Lazy monadic flat-map. *)
let rec flat_map (f : 'a -> 'b t) (xs : 'a t) () : 'b node =
  match xs () with
  | Nil -> Nil
  | Cons (x, tl) -> append (f x) (flat_map f tl) ()

(** Synonym for {!flat_map}. *)
let concat_map (f : 'a -> 'b t) (xs : 'a t) : 'b t = flat_map f xs

(** Lazily pairs elements until either sequence ends. *)
let rec zip (s1 : 'a t) (s2 : 'b t) () : ('a * 'b) node =
  match s1 () with
  | Nil -> Nil
  | Cons (x, t1) -> (
      match s2 () with
      | Nil -> Nil
      | Cons (y, t2) -> Cons ((x, y), zip t1 t2))

(** Lazily maps `f x y` pairwise. *)
let rec map2 (f : 'a -> 'b -> 'c) (s1 : 'a t) (s2 : 'b t) () : 'c node =
  match s1 () with
  | Nil -> Nil
  | Cons (x, t1) -> (
      match s2 () with
      | Nil -> Nil
      | Cons (y, t2) -> Cons (f x y, map2 f t1 t2))

(** Alternates elements from [s1] and [s2], draining whichever stream remains when one ends. *)
let rec interleave (s1 : 'a t) (s2 : 'a t) () : 'a node =
  match s1 () with
  | Nil -> s2 ()
  | Cons (x, t1) -> Cons (x, interleave s2 t1)

(** Merge tail when head [x1] of [s1] has already been forced. *)
let rec merge_left (cmp : 'a -> 'a -> int) (x1 : 'a) (t1 : 'a t) (s2 : 'a t) () : 'a node =
  match s2 () with
  | Nil -> Cons (x1, t1)
  | Cons (x2, t2) ->
      if cmp x1 x2 <= 0 then Cons (x1, merge_right cmp t1 x2 t2)
      else Cons (x2, merge_left cmp x1 t1 t2)

(** Merge tail when head [x2] of [s2] has already been forced. *)
and merge_right (cmp : 'a -> 'a -> int) (s1 : 'a t) (x2 : 'a) (t2 : 'a t) () : 'a node =
  match s1 () with
  | Nil -> Cons (x2, t2)
  | Cons (x1, t1) ->
      if cmp x1 x2 <= 0 then Cons (x1, merge_right cmp t1 x2 t2)
      else Cons (x2, merge_left cmp x1 t1 t2)

(** Lazily merges two sorted sequences under [cmp]. *)
let sorted_merge (cmp : 'a -> 'a -> int) (s1 : 'a t) (s2 : 'a t) () : 'a node =
  match (s1 (), s2 ()) with
  | Nil, Nil -> Nil
  | Nil, (Cons _ as n2) -> n2
  | (Cons _ as n1), Nil -> n1
  | Cons (x1, t1), Cons (x2, t2) ->
      if cmp x1 x2 <= 0 then Cons (x1, merge_right cmp t1 x2 t2)
      else Cons (x2, merge_left cmp x1 t1 t2)

(** Maps `f x y` lazily over the Cartesian product of [s1] and memoized [s2]. *)
let map_product (f : 'a -> 'b -> 'c) (s1 : 'a t) (s2 : 'b t) : 'c t =
  let s2_memo = memoize s2 in
  flat_map (fun x -> map (fun y -> f x y) s2_memo) s1

(** Cartesian product of [s1] and memoized [s2]. *)
let product (s1 : 'a t) (s2 : 'b t) : ('a * 'b) t =
  map_product (fun x y -> (x, y)) s1 s2

(** Lazily splits a sequence of pairs into two memoized sequences. *)
let unzip (xs : ('a * 'b) t) : 'a t * 'b t =
  let memo = memoize xs in
  (map fst memo, map snd memo)

(** Synonym for {!unzip}. *)
let split (xs : ('a * 'b) t) : 'a t * 'b t = unzip xs

(** Splits [xs] according to [Either.t] results of [f]. *)
let partition_map (f : 'a -> ('b, 'c) Either.t) (xs : 'a t) : 'b t * 'c t =
  let tagged = memoize (map f xs) in
  (filter_map Either.find_left tagged, filter_map Either.find_right tagged)

(** Splits [xs] into satisfying and non-satisfying memoized sequences. *)
let partition (p : 'a -> bool) (xs : 'a t) : 'a t * 'a t =
  let memo = memoize xs in
  (filter p memo, filter (fun x -> not (p x)) memo)

(** Wraps stateful dispenser [disp] into an ephemeral sequence. *)
let of_dispenser (disp : unit -> 'a option) : 'a t =
  let rec next () : 'a node =
    match disp () with None -> Nil | Some x -> Cons (x, next)
  in
  next

(** Starts a stateful pull dispenser from [xs]. *)
let to_dispenser (xs : 'a t) : unit -> 'a option =
  let cur = ref xs in
  fun () ->
    match (!cur) () with
    | Nil -> None
    | Cons (x, tl) ->
        cur := tl;
        Some x

(** Infinite ascending integer sequence starting at [n]. *)
let rec ints (n : int) () : int node = Cons (n, ints (n + 1))
