(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [List] — stack-safe tail-recursive list
    algorithms and `O(n log n)` stable merge sort. *)

(** Covariant immutable singly linked list type alias. *)
type +'a t = 'a list

(** Tail-recursive list length. *)
let length (xs : 'a list) : int =
  let rec loop (acc : int) (rem : 'a list) : int =
    match rem with [] -> acc | _ :: tl -> loop (acc + 1) tl
  in
  loop 0 xs

(** Compares lengths in `O(min |l1| |l2|)` steps. *)
let rec compare_lengths (l1 : 'a list) (l2 : 'b list) : int =
  match l1 with
  | [] -> ( match l2 with [] -> 0 | _ :: _ -> -1)
  | _ :: t1 -> ( match l2 with [] -> 1 | _ :: t2 -> compare_lengths t1 t2)

(** Compares `length xs` against [n] without scanning past [n]. *)
let rec compare_length_with (xs : 'a list) (n : int) : int =
  if n < 0 then 1
  else
    match xs with
    | [] -> if n = 0 then 0 else -1
    | _ :: tl -> compare_length_with tl (n - 1)

(** Tests `xs = []`. *)
let is_empty (xs : 'a list) : bool = match xs with [] -> true | _ :: _ -> false

(** Prepends [x] to [xs]. *)
let cons (x : 'a) (xs : 'a list) : 'a list = x :: xs

(** Head of a non-empty list. *)
let hd (xs : 'a list) : 'a = match xs with [] -> failwith "hd" | x :: _ -> x

(** Tail of a non-empty list. *)
let tl (xs : 'a list) : 'a list = match xs with [] -> failwith "tl" | _ :: rest -> rest

(** Safe indexed lookup. *)
let nth_opt (xs : 'a list) (n : int) : 'a option =
  if n < 0 then invalid_arg "List.nth"
  else (
    let rec loop (rem : 'a list) (k : int) : 'a option =
      match rem with [] -> None | x :: tl -> if k = 0 then Some x else loop tl (k - 1)
    in
    loop xs n)

(** Indexed lookup raising [Failure "nth"] on short lists. *)
let nth (xs : 'a list) (n : int) : 'a =
  match nth_opt xs n with Some x -> x | None -> failwith "nth"

(** Prepends reversed [xs] onto [ys] in `O(|xs|)` time and `O(1)` stack space.
    @param xs Source list to reverse.
    @param ys Tail list appended after reversed [xs].
    @return Reversed [xs] prepended onto [ys]. *)
let rec rev_append (xs : 'a list) (ys : 'a list) : 'a list =
  match xs with [] -> ys | x :: tl -> (rev_append [@tailcall]) tl (x :: ys)

(** Tail-recursive list reversal in `O(|xs|)` time and `O(1)` stack space.
    @param xs Input list.
    @return Reversed list. *)
let rev (xs : 'a list) : 'a list = rev_append xs []

(** Tail-recursive list concatenation.
    @param xs Prefix list.
    @param ys Suffix list.
    @return Concatenated list [xs @ ys]. *)
let append (xs : 'a list) (ys : 'a list) : 'a list =
  match ys with [] -> xs | _ -> rev_append (rev xs) ys

(** Direct 4-way unrolled ascending initializer for bounded [len <= 4096],
    allocating exactly [len - i] cons cells in strict [f i .. f (len - 1)] order.
    @param i Current index.
    @param len Exclusive upper bound.
    @param f Element generator invoked in strict ascending index order.
    @return Suffix list [[f i; ...; f (len - 1)]]. *)
let rec init_direct (i : int) (len : int) (f : int -> 'a) : 'a list =
  let rem = len - i in
  if rem <= 0 then
    []
  else if rem = 1 then
    let x0 = f i in
    [ x0 ]
  else if rem = 2 then
    let x0 = f i in
    let x1 = f (i + 1) in
    [ x0; x1 ]
  else if rem = 3 then
    let x0 = f i in
    let x1 = f (i + 1) in
    let x2 = f (i + 2) in
    [ x0; x1; x2 ]
  else
    let x0 = f i in
    let x1 = f (i + 1) in
    let x2 = f (i + 2) in
    let x3 = f (i + 3) in
    x0 :: x1 :: x2 :: x3 :: init_direct (i + 4) len f

(** Stack-safe tail-recursive initializer for large [len > 4096], evaluating
    [f i] in strict ascending order.
    @param i Current index.
    @param len Exclusive upper bound.
    @param f Element generator.
    @param acc Reversed prefix accumulator.
    @return Initialized list [[f 0; ...; f (len - 1)]]. *)
let rec init_tail (i : int) (len : int) (f : int -> 'a) (acc : 'a list) : 'a list =
  if i >= len then
    rev acc
  else
    let x = f i in
    (init_tail [@tailcall]) (i + 1) len f (x :: acc)

(** Left-to-right list initialization raising [Invalid_argument "List.init"] when [len < 0],
    using single-pass 1x allocation for small/medium [len] and stack-safe tail recursion for large [len].
    @param len Target list length ([>= 0]).
    @param f Element generator called for [0 .. len - 1] in ascending order.
    @return Generated list of length [len]. *)
let init (len : int) (f : int -> 'a) : 'a list =
  if len < 0 then
    invalid_arg "List.init"
  else if len = 0 then
    []
  else if len <= 4096 then
    init_direct 0 len f
  else
    init_tail 0 len f []

(** Flattens a list of lists tail-recursively. *)
let concat (xss : 'a list list) : 'a list =
  let rec outer (rev_acc : 'a list) (rem_lists : 'a list list) : 'a list =
    match rem_lists with
    | [] -> rev rev_acc
    | sub :: rest -> outer (rev_append sub rev_acc) rest
  in
  outer [] xss

(** Synonym for {!concat}. *)
let flatten (xss : 'a list list) : 'a list = concat xss

(** Pairwise structural equality with custom predicate [eq]. *)
let rec equal (eq : 'a -> 'a -> bool) (l1 : 'a list) (l2 : 'a list) : bool =
  match l1 with
  | [] -> is_empty l2
  | x1 :: t1 -> (
      match l2 with [] -> false | x2 :: t2 -> eq x1 x2 && equal eq t1 t2)

(** Lexicographical comparison under [cmp]. *)
let rec compare (cmp : 'a -> 'a -> int) (l1 : 'a list) (l2 : 'a list) : int =
  match l1 with
  | [] -> ( match l2 with [] -> 0 | _ :: _ -> -1)
  | x1 :: t1 -> (
      match l2 with
      | [] -> 1
      | x2 :: t2 ->
          let c = cmp x1 x2 in
          if c <> 0 then c else compare cmp t1 t2)

(** Sequential iteration. *)
let rec iter (f : 'a -> unit) (xs : 'a list) : unit =
  match xs with
  | [] -> ()
  | x :: tl ->
      f x;
      iter f tl

(** Indexed sequential iteration. *)
let iteri (f : int -> 'a -> unit) (xs : 'a list) : unit =
  let rec loop (i : int) (rem : 'a list) : unit =
    match rem with
    | [] -> ()
    | x :: tl ->
        f i x;
        loop (i + 1) tl
  in
  loop 0 xs

(** Top-level tail-recursive reversed map loop without closure allocation.
    @param f Element mapper invoked left-to-right.
    @param acc Reversed output accumulator.
    @param rem Remaining input elements.
    @return Reversed mapped list. *)
let rec rev_map_loop (f : 'a -> 'b) (acc : 'b list) (rem : 'a list) : 'b list =
  match rem with
  | [] -> acc
  | x :: tl ->
      let y = f x in
      (rev_map_loop [@tailcall]) f (y :: acc) tl

(** Single-pass reversed map evaluating [f] left-to-right with zero closure allocation.
    @param f Element mapper.
    @param xs Input list.
    @return Reversed mapped list. *)
let rev_map (f : 'a -> 'b) (xs : 'a list) : 'b list = rev_map_loop f [] xs

(** Bounded 4-way unrolled left-to-right map allocating 1x cons cells up to [fuel] chunks
    before switching to stack-safe {!rev_map_loop}.
    @param f Element mapper invoked strictly left-to-right.
    @param xs Input list.
    @param fuel Remaining stack-frame budget.
    @return Mapped list preserving order. *)
let rec map_direct (f : 'a -> 'b) (xs : 'a list) (fuel : int) : 'b list =
  match xs with
  | [] -> []
  | [ x0 ] ->
      let y0 = f x0 in
      [ y0 ]
  | [ x0; x1 ] ->
      let y0 = f x0 in
      let y1 = f x1 in
      [ y0; y1 ]
  | [ x0; x1; x2 ] ->
      let y0 = f x0 in
      let y1 = f x1 in
      let y2 = f x2 in
      [ y0; y1; y2 ]
  | x0 :: x1 :: x2 :: x3 :: rest ->
      let y0 = f x0 in
      let y1 = f x1 in
      let y2 = f x2 in
      let y3 = f x3 in
      let tail_mapped =
        if fuel <= 0 then rev (rev_map_loop f [] rest)
        else map_direct f rest (fuel - 1)
      in
      y0 :: y1 :: y2 :: y3 :: tail_mapped

(** Stack-safe left-to-right map with 1x cons allocation for small/medium lists
    and zero helper closure allocations.
    @param f Element mapper.
    @param xs Input list.
    @return Mapped list. *)
let map (f : 'a -> 'b) (xs : 'a list) : 'b list = map_direct f xs 1024

(** Tail-recursive indexed map. *)
let mapi (f : int -> 'a -> 'b) (xs : 'a list) : 'b list =
  let rec loop (i : int) (acc : 'b list) (rem : 'a list) : 'b list =
    match rem with
    | [] -> rev acc
    | x :: tl ->
        let y = f i x in
        loop (i + 1) (y :: acc) tl
  in
  loop 0 [] xs

(** Direct [@tailcall] left fold with zero helper closures.
    @param f Accumulator step.
    @param acc Initial accumulator.
    @param xs Input list.
    @return Final accumulator. *)
let rec fold_left (f : 'acc -> 'a -> 'acc) (acc : 'acc) (xs : 'a list) : 'acc =
  match xs with [] -> acc | x :: tl -> (fold_left [@tailcall]) f (f acc x) tl

(** Stack-safe right fold via reverse-then-fold. *)
let fold_right (f : 'a -> 'acc -> 'acc) (xs : 'a list) (init_acc : 'acc) : 'acc =
  fold_left (fun acc x -> f x acc) init_acc (rev xs)

(** Tail-recursive state-threading map. *)
let fold_left_map (f : 'acc -> 'a -> 'acc * 'b) (init_acc : 'acc) (xs : 'a list) :
    'acc * 'b list =
  let rec loop (acc : 'acc) (rev_ys : 'b list) (rem : 'a list) : 'acc * 'b list =
    match rem with
    | [] -> (acc, rev rev_ys)
    | x :: tl ->
        let acc', y = f acc x in
        loop acc' (y :: rev_ys) tl
  in
  loop init_acc [] xs

(** Pairwise iteration raising [Invalid_argument] on length mismatch. *)
let rec iter2 (f : 'a -> 'b -> unit) (l1 : 'a list) (l2 : 'b list) : unit =
  match l1 with
  | [] -> ( match l2 with [] -> () | _ :: _ -> invalid_arg "List.iter2")
  | x :: t1 -> (
      match l2 with
      | [] -> invalid_arg "List.iter2"
      | y :: t2 ->
          f x y;
          iter2 f t1 t2)

(** Single-pass reversed pairwise map. *)
let rev_map2 (f : 'a -> 'b -> 'c) (l1 : 'a list) (l2 : 'b list) : 'c list =
  let rec loop (acc : 'c list) (r1 : 'a list) (r2 : 'b list) : 'c list =
    match r1 with
    | [] -> ( match r2 with [] -> acc | _ :: _ -> invalid_arg "List.rev_map2")
    | x :: t1 -> (
        match r2 with
        | [] -> invalid_arg "List.rev_map2"
        | y :: t2 ->
            let z = f x y in
            loop (z :: acc) t1 t2)
  in
  loop [] l1 l2

(** Tail-recursive pairwise map. *)
let map2 (f : 'a -> 'b -> 'c) (l1 : 'a list) (l2 : 'b list) : 'c list =
  let rec loop (acc : 'c list) (r1 : 'a list) (r2 : 'b list) : 'c list =
    match r1 with
    | [] -> ( match r2 with [] -> rev acc | _ :: _ -> invalid_arg "List.map2")
    | x :: t1 -> (
        match r2 with
        | [] -> invalid_arg "List.map2"
        | y :: t2 ->
            let z = f x y in
            loop (z :: acc) t1 t2)
  in
  loop [] l1 l2

(** Tail-recursive pairwise left fold. *)
let rec fold_left2 (f : 'acc -> 'a -> 'b -> 'acc) (acc : 'acc) (l1 : 'a list) (l2 : 'b list) : 'acc =
  match l1 with
  | [] -> ( match l2 with [] -> acc | _ :: _ -> invalid_arg "List.fold_left2")
  | x :: t1 -> (
      match l2 with
      | [] -> invalid_arg "List.fold_left2"
      | y :: t2 -> fold_left2 f (f acc x y) t1 t2)

(** Stack-safe pairwise right fold. *)
let fold_right2 (f : 'a -> 'b -> 'acc -> 'acc) (l1 : 'a list) (l2 : 'b list) (init_acc : 'acc) :
    'acc =
  let rev_pairs =
    let rec zip_rev (acc : ('a * 'b) list) (r1 : 'a list) (r2 : 'b list) : ('a * 'b) list =
      match r1 with
      | [] -> ( match r2 with [] -> acc | _ :: _ -> invalid_arg "List.fold_right2")
      | x :: t1 -> (
          match r2 with
          | [] -> invalid_arg "List.fold_right2"
          | y :: t2 -> zip_rev ((x, y) :: acc) t1 t2)
    in
    zip_rev [] l1 l2
  in
  fold_left (fun acc (x, y) -> f x y acc) init_acc rev_pairs

(** Universal quantifier. *)
let rec for_all (p : 'a -> bool) (xs : 'a list) : bool =
  match xs with [] -> true | x :: tl -> p x && for_all p tl

(** Existential quantifier. *)
let rec exists (p : 'a -> bool) (xs : 'a list) : bool =
  match xs with [] -> false | x :: tl -> p x || exists p tl

(** Pairwise universal quantifier. *)
let rec for_all2 (p : 'a -> 'b -> bool) (l1 : 'a list) (l2 : 'b list) : bool =
  match l1 with
  | [] -> ( match l2 with [] -> true | _ :: _ -> invalid_arg "List.for_all2")
  | x :: t1 -> (
      match l2 with
      | [] -> invalid_arg "List.for_all2"
      | y :: t2 -> p x y && for_all2 p t1 t2)

(** Pairwise existential quantifier. *)
let rec exists2 (p : 'a -> 'b -> bool) (l1 : 'a list) (l2 : 'b list) : bool =
  match l1 with
  | [] -> ( match l2 with [] -> false | _ :: _ -> invalid_arg "List.exists2")
  | x :: t1 -> (
      match l2 with
      | [] -> invalid_arg "List.exists2"
      | y :: t2 -> p x y || exists2 p t1 t2)

(** Structural membership test. *)
let rec mem (target : 'a) (xs : 'a list) : bool =
  match xs with [] -> false | x :: tl -> x = target || mem target tl

(** Physical membership test. *)
let rec memq (target : 'a) (xs : 'a list) : bool =
  match xs with [] -> false | x :: tl -> x == target || memq target tl

(** First element matching [p] as option. *)
let rec find_opt (p : 'a -> bool) (xs : 'a list) : 'a option =
  match xs with [] -> None | x :: tl -> if p x then Some x else find_opt p tl

(** First element matching [p], raising [Not_found] if absent. *)
let find (p : 'a -> bool) (xs : 'a list) : 'a =
  match find_opt p xs with Some x -> x | None -> raise Not_found

(** Index of first element matching [p]. *)
let find_index (p : 'a -> bool) (xs : 'a list) : int option =
  let rec loop (i : int) (rem : 'a list) : int option =
    match rem with [] -> None | x :: tl -> if p x then Some i else loop (i + 1) tl
  in
  loop 0 xs

(** First `Some y` returned by [f]. *)
let rec find_map (f : 'a -> 'b option) (xs : 'a list) : 'b option =
  match xs with
  | [] -> None
  | x :: tl -> ( match f x with Some _ as hit -> hit | None -> find_map f tl)

(** First `Some y` returned by `f i x`. *)
let find_mapi (f : int -> 'a -> 'b option) (xs : 'a list) : 'b option =
  let rec loop (i : int) (rem : 'a list) : 'b option =
    match rem with
    | [] -> None
    | x :: tl -> ( match f i x with Some _ as hit -> hit | None -> loop (i + 1) tl)
  in
  loop 0 xs

(** Tail-recursive filter. *)
let filter (p : 'a -> bool) (xs : 'a list) : 'a list =
  let rec loop (acc : 'a list) (rem : 'a list) : 'a list =
    match rem with
    | [] -> rev acc
    | x :: tl -> if p x then loop (x :: acc) tl else loop acc tl
  in
  loop [] xs

(** Synonym for {!filter}. *)
let find_all (p : 'a -> bool) (xs : 'a list) : 'a list = filter p xs

(** Tail-recursive indexed filter. *)
let filteri (p : int -> 'a -> bool) (xs : 'a list) : 'a list =
  let rec loop (i : int) (acc : 'a list) (rem : 'a list) : 'a list =
    match rem with
    | [] -> rev acc
    | x :: tl -> if p i x then loop (i + 1) (x :: acc) tl else loop (i + 1) acc tl
  in
  loop 0 [] xs

(** Tail-recursive option-filtering map. *)
let filter_map (f : 'a -> 'b option) (xs : 'a list) : 'b list =
  let rec loop (acc : 'b list) (rem : 'a list) : 'b list =
    match rem with
    | [] -> rev acc
    | x :: tl -> ( match f x with Some y -> loop (y :: acc) tl | None -> loop acc tl)
  in
  loop [] xs

(** Tail-recursive flat-map. *)
let concat_map (f : 'a -> 'b list) (xs : 'a list) : 'b list =
  let rec loop (rev_acc : 'b list) (rem : 'a list) : 'b list =
    match rem with
    | [] -> rev rev_acc
    | x :: tl ->
        let sub = f x in
        loop (rev_append sub rev_acc) tl
  in
  loop [] xs

(** Tail-recursive boolean partition. *)
let partition (p : 'a -> bool) (xs : 'a list) : 'a list * 'a list =
  let rec loop (yes : 'a list) (no : 'a list) (rem : 'a list) : 'a list * 'a list =
    match rem with
    | [] -> (rev yes, rev no)
    | x :: tl -> if p x then loop (x :: yes) no tl else loop yes (x :: no) tl
  in
  loop [] [] xs

(** Tail-recursive Either-tagged partition. *)
let partition_map (f : 'a -> ('b, 'c) Either.t) (xs : 'a list) :
    'b list * 'c list =
  let rec loop (ls : 'b list) (rs : 'c list) (rem : 'a list) : 'b list * 'c list =
    match rem with
    | [] -> (rev ls, rev rs)
    | x :: tl -> (
        match f x with
        | Either.Left b -> loop (b :: ls) rs tl
        | Either.Right c -> loop ls (c :: rs) tl)
  in
  loop [] [] xs

(** Structural association lookup option. *)
let rec assoc_opt (key : 'a) (pairs : ('a * 'b) list) : 'b option =
  match pairs with
  | [] -> None
  | (k, v) :: tl -> if k = key then Some v else assoc_opt key tl

(** Structural association lookup raising [Not_found]. *)
let assoc (key : 'a) (pairs : ('a * 'b) list) : 'b =
  match assoc_opt key pairs with Some v -> v | None -> raise Not_found

(** Physical association lookup option. *)
let rec assq_opt (key : 'a) (pairs : ('a * 'b) list) : 'b option =
  match pairs with
  | [] -> None
  | (k, v) :: tl -> if k == key then Some v else assq_opt key tl

(** Physical association lookup raising [Not_found]. *)
let assq (key : 'a) (pairs : ('a * 'b) list) : 'b =
  match assq_opt key pairs with Some v -> v | None -> raise Not_found

(** Structural association key membership. *)
let mem_assoc (key : 'a) (pairs : ('a * 'b) list) : bool =
  match assoc_opt key pairs with Some _ -> true | None -> false

(** Physical association key membership. *)
let mem_assq (key : 'a) (pairs : ('a * 'b) list) : bool =
  match assq_opt key pairs with Some _ -> true | None -> false

(** Tail-recursive removal of first structural key match. *)
let remove_assoc (key : 'a) (pairs : ('a * 'b) list) : ('a * 'b) list =
  let rec loop (acc : ('a * 'b) list) (rem : ('a * 'b) list) : ('a * 'b) list =
    match rem with
    | [] -> pairs
    | ((k, _) as hd) :: tl -> if k = key then rev_append acc tl else loop (hd :: acc) tl
  in
  loop [] pairs

(** Tail-recursive removal of first physical key match. *)
let remove_assq (key : 'a) (pairs : ('a * 'b) list) : ('a * 'b) list =
  let rec loop (acc : ('a * 'b) list) (rem : ('a * 'b) list) : ('a * 'b) list =
    match rem with
    | [] -> pairs
    | ((k, _) as hd) :: tl -> if k == key then rev_append acc tl else loop (hd :: acc) tl
  in
  loop [] pairs

(** Tail-recursive unzip. *)
let split (pairs : ('a * 'b) list) : 'a list * 'b list =
  let rec loop (as_acc : 'a list) (bs_acc : 'b list) (rem : ('a * 'b) list) : 'a list * 'b list =
    match rem with
    | [] -> (rev as_acc, rev bs_acc)
    | (a, b) :: tl -> loop (a :: as_acc) (b :: bs_acc) tl
  in
  loop [] [] pairs

(** Tail-recursive zip raising [Invalid_argument] on unequal lengths. *)
let combine (l1 : 'a list) (l2 : 'b list) : ('a * 'b) list =
  let rec loop (acc : ('a * 'b) list) (r1 : 'a list) (r2 : 'b list) : ('a * 'b) list =
    match r1 with
    | [] -> ( match r2 with [] -> rev acc | _ :: _ -> invalid_arg "List.combine")
    | a :: t1 -> (
        match r2 with
        | [] -> invalid_arg "List.combine"
        | b :: t2 -> loop ((a, b) :: acc) t1 t2)
  in
  loop [] l1 l2

(** Takes up to `max 0 n` leading elements tail-recursively. *)
let take (n : int) (xs : 'a list) : 'a list =
  let rec loop (k : int) (acc : 'a list) (rem : 'a list) : 'a list =
    if k <= 0 then rev acc
    else
      match rem with [] -> rev acc | x :: tl -> loop (k - 1) (x :: acc) tl
  in
  loop n [] xs

(** Drops up to `max 0 n` leading elements tail-recursively. *)
let rec drop (n : int) (xs : 'a list) : 'a list =
  if n <= 0 then xs else match xs with [] -> [] | _ :: tl -> drop (n - 1) tl

(** Takes longest leading prefix satisfying [p] tail-recursively. *)
let take_while (p : 'a -> bool) (xs : 'a list) : 'a list =
  let rec loop (acc : 'a list) (rem : 'a list) : 'a list =
    match rem with
    | [] -> rev acc
    | x :: tl -> if p x then loop (x :: acc) tl else rev acc
  in
  loop [] xs

(** Drops longest leading prefix satisfying [p] tail-recursively. *)
let rec drop_while (p : 'a -> bool) (xs : 'a list) : 'a list =
  match xs with [] -> [] | x :: tl -> if p x then drop_while p tl else xs

(** Tail-recursive stable merge of two sorted lists (`cmp x y <= 0` favors [l1]). *)
let merge (cmp : 'a -> 'a -> int) (l1 : 'a list) (l2 : 'a list) : 'a list =
  let rec loop (acc : 'a list) (r1 : 'a list) (r2 : 'a list) : 'a list =
    match r1 with
    | [] -> rev_append acc r2
    | x1 :: t1 -> (
        match r2 with
        | [] -> rev_append acc r1
        | x2 :: t2 ->
            if cmp x1 x2 <= 0 then loop (x1 :: acc) t1 r2 else loop (x2 :: acc) r1 t2)
  in
  loop [] l1 l2

(** Length-indexed top-down balanced stable merge sort consuming [n] elements from [xs]. *)
let sort (cmp : 'a -> 'a -> int) (xs : 'a list) : 'a list =
  let rec sort_slice (n : int) (rem : 'a list) : 'a list * 'a list =
    if n <= 0 then ([], rem)
    else if n = 1 then
      match rem with [] -> ([], []) | x :: tl -> ([ x ], tl)
    else if n = 2 then
      match rem with
      | x1 :: x2 :: tl ->
          if cmp x1 x2 <= 0 then ([ x1; x2 ], tl) else ([ x2; x1 ], tl)
      | _ -> (rem, [])
    else (
      let left_n = n lsr 1 in
      let right_n = n - left_n in
      let sorted_l, after_l = sort_slice left_n rem in
      let sorted_r, after_r = sort_slice right_n after_l in
      (merge cmp sorted_l sorted_r, after_r))
  in
  let total = length xs in
  if total <= 1 then xs
  else (
    let sorted, _ = sort_slice total xs in
    sorted)

(** Stable merge sort. *)
let stable_sort (cmp : 'a -> 'a -> int) (xs : 'a list) : 'a list = sort cmp xs

(** Fast stable merge sort. *)
let fast_sort (cmp : 'a -> 'a -> int) (xs : 'a list) : 'a list = sort cmp xs

(** Sorts [xs] and deduplicates adjacent equal elements (`cmp x y = 0`). *)
let sort_uniq (cmp : 'a -> 'a -> int) (xs : 'a list) : 'a list =
  match sort cmp xs with
  | [] -> []
  | first :: rest ->
      let rec dedup (prev : 'a) (acc : 'a list) (rem : 'a list) : 'a list =
        match rem with
        | [] -> rev acc
        | x :: tl -> if cmp prev x = 0 then dedup prev acc tl else dedup x (x :: acc) tl
      in
      dedup first [ first ] rest

(** Lazily traverses [xs] as a {!Stdlib.Seq_base.t}. *)
let rec to_seq (xs : 'a list) : 'a Stdlib.Seq_base.t =
  match xs with
  | [] -> fun () -> Stdlib.Seq_base.Nil
  | x :: tl -> fun () -> Stdlib.Seq_base.Cons (x, to_seq tl)

(** Materializes [seq] into a list tail-recursively. *)
let of_seq (seq : 'a Stdlib.Seq_base.t) : 'a list =
  let rec loop (acc : 'a list) (cur : 'a Stdlib.Seq_base.t) : 'a list =
    match cur () with
    | Stdlib.Seq_base.Nil -> rev acc
    | Stdlib.Seq_base.Cons (x, tl) -> loop (x :: acc) tl
  in
  loop [] seq
