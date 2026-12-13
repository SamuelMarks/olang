(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Set] — persistent
    height-balanced AVL sets (balance factor [<= 2]). *)

(** Input signature of {!Make}. *)
module type OrderedType = sig
  (** Element type. *)
  type t
  (** Total-order comparator. *)
  val compare : t -> t -> int
end

(** Output signature of {!Make}. *)
module type S = sig
  (** Element type. *)
  type elt
  (** Persistent set type. *)
  type t
  (** Empty set. *)
  val empty : t
  (** Tests whether set is empty. *)
  val is_empty : t -> bool
  (** Tests whether set has exactly one element. *)
  val is_singleton : t -> bool
  (** Element membership test. *)
  val mem : elt -> t -> bool
  (** Inserts element. *)
  val add : elt -> t -> t
  (** Singleton set. *)
  val singleton : elt -> t
  (** Removes element. *)
  val remove : elt -> t -> t
  (** Set union. *)
  val union : t -> t -> t
  (** Set intersection. *)
  val inter : t -> t -> t
  (** Disjointness test. *)
  val disjoint : t -> t -> bool
  (** Set difference. *)
  val diff : t -> t -> t
  (** Lexicographic set comparison. *)
  val compare : t -> t -> int
  (** Set equality test. *)
  val equal : t -> t -> bool
  (** Subset test. *)
  val subset : t -> t -> bool
  (** Iterates in increasing order. *)
  val iter : (elt -> unit) -> t -> unit
  (** Maps elements. *)
  val map : (elt -> elt) -> t -> t
  (** Folds in increasing order. *)
  val fold : (elt -> 'acc -> 'acc) -> t -> 'acc -> 'acc
  (** Universal predicate. *)
  val for_all : (elt -> bool) -> t -> bool
  (** Existential predicate. *)
  val exists : (elt -> bool) -> t -> bool
  (** Filters elements. *)
  val filter : (elt -> bool) -> t -> t
  (** Filters and maps elements. *)
  val filter_map : (elt -> elt option) -> t -> t
  (** Partitions set by predicate. *)
  val partition : (elt -> bool) -> t -> t * t
  (** Element count. *)
  val cardinal : t -> int
  (** Increasing element list. *)
  val elements : t -> elt list
  (** Minimum element. *)
  val min_elt : t -> elt
  (** Optional minimum element. *)
  val min_elt_opt : t -> elt option
  (** Maximum element. *)
  val max_elt : t -> elt
  (** Optional maximum element. *)
  val max_elt_opt : t -> elt option
  (** Arbitrary element. *)
  val choose : t -> elt
  (** Optional arbitrary element. *)
  val choose_opt : t -> elt option
  (** Splits around pivot element. *)
  val split : elt -> t -> t * bool * t
  (** Finds equal element or raises [Not_found]. *)
  val find : elt -> t -> elt
  (** Optional element lookup. *)
  val find_opt : elt -> t -> elt option
  (** First element satisfying monotone predicate. *)
  val find_first : (elt -> bool) -> t -> elt
  (** Optional first element satisfying monotone predicate. *)
  val find_first_opt : (elt -> bool) -> t -> elt option
  (** Last element satisfying anti-monotone predicate. *)
  val find_last : (elt -> bool) -> t -> elt
  (** Optional last element satisfying anti-monotone predicate. *)
  val find_last_opt : (elt -> bool) -> t -> elt option
  (** Builds set from list. *)
  val of_list : elt list -> t
  (** Increasing element list. *)
  val to_list : t -> elt list
  (** Increasing lazy sequence from lower bound. *)
  val to_seq_from : elt -> t -> elt Seq.t
  (** Increasing lazy sequence. *)
  val to_seq : t -> elt Seq.t
  (** Decreasing lazy sequence. *)
  val to_rev_seq : t -> elt Seq.t
  (** Adds elements from lazy sequence. *)
  val add_seq : elt Seq.t -> t -> t
  (** Builds set from lazy sequence. *)
  val of_seq : elt Seq.t -> t
end

(** Functor building a persistent height-balanced AVL set over [Ord]. *)
module Make (Ord : OrderedType) : S with type elt = Ord.t = struct
  (** Element type alias. *)
  type elt = Ord.t

  (** Height-balanced AVL tree node storing cached subtree height. *)
  type t =
    | Empty (** Empty AVL subtree sentinel. *)
    | Node of {
        l : t; (** Left subtree containing strictly smaller elements. *)
        v : elt; (** Pivot element. *)
        r : t; (** Right subtree containing strictly greater elements. *)
        h : int; (** Cached subtree height ([>= 1]). *)
      } (** Single-block AVL interior node. *)

  (** Returns cached height of subtree [s]. *)
  let height (s : t) : int =
    match s with
    | Empty -> 0
    | Node { h; _ } -> h

  (** Smart constructor computing [1 + max (height l) (height r)]. *)
  let create (l : t) (v : elt) (r : t) : t =
    let hl = height l in
    let hr = height r in
    Node { l; v; r; h = (if hl >= hr then hl + 1 else hr + 1) }

  (** Rebalances [l, v, r] when heights differ by up to 3. *)
  let bal (l : t) (v : elt) (r : t) : t =
    let hl = height l in
    let hr = height r in
    if hl > hr + 2 then
      match l with
      | Empty -> invalid_arg "Set.bal"
      | Node { l = ll; v = lv; r = lr; _ } ->
        if height ll >= height lr then
          create ll lv (create lr v r)
        else
          (match lr with
           | Empty -> invalid_arg "Set.bal"
           | Node { l = lrl; v = lrv; r = lrr; _ } ->
             create (create ll lv lrl) lrv (create lrr v r))
    else if hr > hl + 2 then
      match r with
      | Empty -> invalid_arg "Set.bal"
      | Node { l = rl; v = rv; r = rr; _ } ->
        if height rr >= height rl then
          create (create l v rl) rv rr
        else
          (match rl with
           | Empty -> invalid_arg "Set.bal"
           | Node { l = rll; v = rlv; r = rlr; _ } ->
             create (create l v rll) rlv (create rlr rv rr))
    else
      create l v r

  (** Empty set. *)
  let empty : t = Empty

  (** Tests whether [s] is empty. *)
  let is_empty (s : t) : bool =
    match s with
    | Empty -> true
    | Node _ -> false

  (** Tests whether [s] has exactly one element in [O(1)] time. *)
  let is_singleton (s : t) : bool =
    match s with
    | Node { l = Empty; r = Empty; _ } -> true
    | _ -> false

  (** Singleton set containing [x]. *)
  let singleton (x : elt) : t =
    Node { l = Empty; v = x; r = Empty; h = 1 }

  (** Inserts [x] into [s] with physical sharing when already present. *)
  let rec add (x : elt) (s : t) : t =
    match s with
    | Empty -> singleton x
    | Node { l; v; r; _ } ->
      let c = Ord.compare x v in
      if c = 0 then
        s
      else if c < 0 then begin
        let ll = add x l in
        if l == ll then s else bal ll v r
      end else begin
        let rr = add x r in
        if r == rr then s else bal l v rr
      end

  (** Joins arbitrary-height ordered subtrees [l] and [r] around [v]. *)
  let rec join (l : t) (v : elt) (r : t) : t =
    match (l, r) with
    | (Empty, _) -> add v r
    | (_, Empty) -> add v l
    | (Node { l = ll; v = lv; r = lr; h = lh },
       Node { l = rl; v = rv; r = rr; h = rh }) ->
      if lh > rh + 2 then
        bal ll lv (join lr v r)
      else if rh > lh + 2 then
        bal (join l v rl) rv rr
      else
        create l v r

  (** Returns the minimum element in [s], raising [Not_found] if empty. *)
  let rec min_elt (s : t) : elt =
    match s with
    | Empty -> raise Not_found
    | Node { l; v; _ } -> (match l with Empty -> v | _ -> min_elt l)

  (** Optional counterpart to {!min_elt}. *)
  let rec min_elt_opt (s : t) : elt option =
    match s with
    | Empty -> None
    | Node { l; v; _ } -> (match l with Empty -> Some v | _ -> min_elt_opt l)

  (** Returns the maximum element in [s], raising [Not_found] if empty. *)
  let rec max_elt (s : t) : elt =
    match s with
    | Empty -> raise Not_found
    | Node { v; r; _ } -> (match r with Empty -> v | _ -> max_elt r)

  (** Optional counterpart to {!max_elt}. *)
  let rec max_elt_opt (s : t) : elt option =
    match s with
    | Empty -> None
    | Node { v; r; _ } -> (match r with Empty -> Some v | _ -> max_elt_opt r)

  (** Removes the minimum element from non-empty [s]. *)
  let rec remove_min_elt (s : t) : t =
    match s with
    | Empty -> invalid_arg "Set.remove_min_elt"
    | Node { l; v; r; _ } -> (
        match l with Empty -> r | _ -> bal (remove_min_elt l) v r)

  (** Merges adjacent subtrees whose heights differ by at most 2. *)
  let internal_merge (t1 : t) (t2 : t) : t =
    match (t1, t2) with
    | (Empty, t) -> t
    | (t, Empty) -> t
    | (_, _) -> bal t1 (min_elt t2) (remove_min_elt t2)

  (** Concatenates arbitrary-height ordered subtrees [t1] and [t2]. *)
  let concat (t1 : t) (t2 : t) : t =
    match (t1, t2) with
    | (Empty, t) -> t
    | (t, Empty) -> t
    | (_, _) -> join t1 (min_elt t2) (remove_min_elt t2)

  (** Splits [s] around [x] into [(lt_set, mem_x, gt_set)] in [O(log n)] time. *)
  let rec split (x : elt) (s : t) : t * bool * t =
    match s with
    | Empty -> (Empty, false, Empty)
    | Node { l; v; r; _ } ->
      let c = Ord.compare x v in
      if c = 0 then
        (l, true, r)
      else if c < 0 then begin
        let (ll, pres, rl) = split x l in
        (ll, pres, join rl v r)
      end else begin
        let (lr, pres, rr) = split x r in
        (join l v lr, pres, rr)
      end

  (** Tests whether [x] belongs to [s] via a zero-allocation [@tailcall] BST descent.
      @param x Candidate element.
      @param s Source set.
      @return [true] if [x] belongs to [s]. *)
  let rec mem (x : elt) (s : t) : bool =
    match s with
    | Empty -> false
    | Node { l; v; r; _ } ->
      let c = Ord.compare x v in
      if c = 0 then true else (mem [@tailcall]) x (if c < 0 then l else r)

  (** Removes [x] from [s] with physical sharing when absent. *)
  let rec remove (x : elt) (s : t) : t =
    match s with
    | Empty -> Empty
    | Node { l; v; r; _ } ->
      let c = Ord.compare x v in
      if c = 0 then
        internal_merge l r
      else if c < 0 then begin
        let ll = remove x l in
        if l == ll then s else bal ll v r
      end else begin
        let rr = remove x r in
        if r == rr then s else bal l v rr
      end

  (** Set union of [s1] and [s2]. *)
  let rec union (s1 : t) (s2 : t) : t =
    match (s1, s2) with
    | (Empty, t2) -> t2
    | (t1, Empty) -> t1
    | (Node { l = l1; v = v1; r = r1; h = h1 },
       Node { l = l2; v = v2; r = r2; h = h2 }) ->
      if h1 >= h2 then
        if h2 = 1 then
          add v2 s1
        else begin
          let (l2s, _, r2s) = split v1 s2 in
          join (union l1 l2s) v1 (union r1 r2s)
        end
      else if h1 = 1 then
        add v1 s2
      else begin
        let (l1s, _, r1s) = split v2 s1 in
        join (union l1s l2) v2 (union r1s r2)
      end

  (** Set intersection of [s1] and [s2]. *)
  let rec inter (s1 : t) (s2 : t) : t =
    match (s1, s2) with
    | (Empty, _) -> Empty
    | (_, Empty) -> Empty
    | (Node { l = l1; v = v1; r = r1; _ }, t2) ->
      (match split v1 t2 with
       | (l2, false, r2) -> concat (inter l1 l2) (inter r1 r2)
       | (l2, true, r2) -> join (inter l1 l2) v1 (inter r1 r2))

  (** Tests whether [s1] and [s2] share zero common elements without allocating
      an intermediate intersection tree when possible. *)
  let rec disjoint (s1 : t) (s2 : t) : bool =
    match (s1, s2) with
    | (Empty, _) -> true
    | (_, Empty) -> true
    | (Node { l = l1; v = v1; r = r1; _ }, t2) ->
      if s1 == t2 then
        false
      else
        let (l2, pres, r2) = split v1 t2 in
        (not pres) && disjoint l1 l2 && disjoint r1 r2

  (** Set difference [s1 \ s2]. *)
  let rec diff (s1 : t) (s2 : t) : t =
    match (s1, s2) with
    | (Empty, _) -> Empty
    | (t1, Empty) -> t1
    | (Node { l = l1; v = v1; r = r1; _ }, t2) ->
      (match split v1 t2 with
       | (l2, false, r2) -> join (diff l1 l2) v1 (diff r1 r2)
       | (l2, true, r2) -> concat (diff l1 l2) (diff r1 r2))

  (** Zipper spine for lazy [O(1)] amortized element enumeration. *)
  type enumeration =
    | End
    | More of elt * t * enumeration

  (** Pushes left spine of [s] onto forward enumeration [e]. *)
  let rec cons_enum (s : t) (e : enumeration) : enumeration =
    match s with
    | Empty -> e
    | Node { l; v; r; _ } -> cons_enum l (More (v, r, e))

  (** Pushes right spine of [s] onto reverse enumeration [e]. *)
  let rec rev_cons_enum (s : t) (e : enumeration) : enumeration =
    match s with
    | Empty -> e
    | Node { l; v; r; _ } -> rev_cons_enum r (More (v, l, e))

  (** Lexicographic total-order comparison of sets [s1] and [s2]. *)
  let compare (s1 : t) (s2 : t) : int =
    let rec compare_aux (e1 : enumeration) (e2 : enumeration) : int =
      match (e1, e2) with
      | (End, End) -> 0
      | (End, _) -> -1
      | (_, End) -> 1
      | (More (v1, r1, t1), More (v2, r2, t2)) ->
        let c = Ord.compare v1 v2 in
        if c <> 0 then c else compare_aux (cons_enum r1 t1) (cons_enum r2 t2)
    in
    compare_aux (cons_enum s1 End) (cons_enum s2 End)

  (** Structural set equality ([compare s1 s2 = 0]). *)
  let equal (s1 : t) (s2 : t) : bool =
    compare s1 s2 = 0

  (** Tests whether every element of [s1] belongs to [s2]. *)
  let rec subset (s1 : t) (s2 : t) : bool =
    match (s1, s2) with
    | (Empty, _) -> true
    | (_, Empty) -> false
    | (Node { l = l1; v = v1; r = r1; _ }, Node { l = l2; v = v2; r = r2; _ }) ->
      let c = Ord.compare v1 v2 in
      if c = 0 then
        subset l1 l2 && subset r1 r2
      else if c < 0 then
        subset (Node { l = l1; v = v1; r = Empty; h = 0 }) l2 && subset r1 s2
      else
        subset (Node { l = Empty; v = v1; r = r1; h = 0 }) r2 && subset l1 s2

  (** Applies [f] in increasing element order. *)
  let rec iter (f : elt -> unit) (s : t) : unit =
    match s with
    | Empty -> ()
    | Node { l; v; r; _ } ->
      iter f l;
      f v;
      iter f r

  (** Folds [f] in increasing element order. *)
  let rec fold (f : elt -> 'acc -> 'acc) (s : t) (accu : 'acc) : 'acc =
    match s with
    | Empty -> accu
    | Node { l; v; r; _ } -> fold f r (f v (fold f l accu))

  (** Universal quantifier over [s]. *)
  let rec for_all (p : elt -> bool) (s : t) : bool =
    match s with
    | Empty -> true
    | Node { l; v; r; _ } -> p v && for_all p l && for_all p r

  (** Existential quantifier over [s]. *)
  let rec exists (p : elt -> bool) (s : t) : bool =
    match s with
    | Empty -> false
    | Node { l; v; r; _ } -> p v || exists p l || exists p r

  (** Retains elements satisfying [p] with physical sharing when all match. *)
  let rec filter (p : elt -> bool) (s : t) : t =
    match s with
    | Empty -> Empty
    | Node { l; v; r; _ } ->
      let l' = filter p l in
      let pv = p v in
      let r' = filter p r in
      if pv then
        if l == l' && r == r' then s else join l' v r'
      else
        concat l' r'

  (** Maps and filters [s] in increasing order into a fresh set. *)
  let filter_map (f : elt -> elt option) (s : t) : t =
    fold
      (fun v acc ->
        match f v with
        | None -> acc
        | Some v' -> add v' acc)
      s
      Empty

  (** Maps [f] over [s] in increasing order. *)
  let map (f : elt -> elt) (s : t) : t =
    fold (fun v acc -> add (f v) acc) s Empty

  (** Partitions [s] into [(satisfying_p, falsifying_p)]. *)
  let rec partition (p : elt -> bool) (s : t) : t * t =
    match s with
    | Empty -> (Empty, Empty)
    | Node { l; v; r; _ } ->
      let (lt, lf) = partition p l in
      let pv = p v in
      let (rt, rf) = partition p r in
      if pv then (join lt v rt, concat lf rf) else (concat lt rt, join lf v rf)

  (** Returns the cardinality of [s]. *)
  let rec cardinal (s : t) : int =
    match s with
    | Empty -> 0
    | Node { l; r; _ } -> cardinal l + 1 + cardinal r

  (** Accumulates elements right-to-left into [accu]. *)
  let rec elements_aux (accu : elt list) (s : t) : elt list =
    match s with
    | Empty -> accu
    | Node { l; v; r; _ } -> elements_aux (v :: elements_aux accu r) l

  (** Returns elements of [s] in strictly increasing order. *)
  let elements (s : t) : elt list =
    elements_aux [] s

  (** Alias for {!elements} (OCaml 5.1+). *)
  let to_list : t -> elt list = elements

  (** Alias for {!min_elt}. *)
  let choose : t -> elt = min_elt

  (** Alias for {!min_elt_opt}. *)
  let choose_opt : t -> elt option = min_elt_opt

  (** Finds the element equal to [x] under [Ord.compare] via [@tailcall] descent, raising [Not_found] if absent.
      @param x Lookup element.
      @param s Source set.
      @return Matching element stored in [s]. *)
  let rec find (x : elt) (s : t) : elt =
    match s with
    | Empty -> raise Not_found
    | Node { l; v; r; _ } ->
      let c = Ord.compare x v in
      if c = 0 then v else (find [@tailcall]) x (if c < 0 then l else r)

  (** Optional counterpart to {!find} with zero allocations along the descent path.
      @param x Lookup element.
      @param s Source set.
      @return Optional matching element. *)
  let rec find_opt (x : elt) (s : t) : elt option =
    match s with
    | Empty -> None
    | Node { l; v; r; _ } ->
      let c = Ord.compare x v in
      if c = 0 then Some v else (find_opt [@tailcall]) x (if c < 0 then l else r)

  (** Helper for {!find_first}. *)
  let rec find_first_aux (v0 : elt) (f : elt -> bool) (s : t) : elt =
    match s with
    | Empty -> v0
    | Node { l; v; r; _ } ->
      if f v then find_first_aux v f l else find_first_aux v0 f r

  (** Returns the smallest element satisfying monotonically increasing [f]. *)
  let rec find_first (f : elt -> bool) (s : t) : elt =
    match s with
    | Empty -> raise Not_found
    | Node { l; v; r; _ } ->
      if f v then find_first_aux v f l else find_first f r

  (** Helper for {!find_first_opt}. *)
  let rec find_first_opt_aux (v0 : elt) (f : elt -> bool) (s : t) : elt option =
    match s with
    | Empty -> Some v0
    | Node { l; v; r; _ } ->
      if f v then find_first_opt_aux v f l else find_first_opt_aux v0 f r

  (** Optional counterpart to {!find_first}. *)
  let rec find_first_opt (f : elt -> bool) (s : t) : elt option =
    match s with
    | Empty -> None
    | Node { l; v; r; _ } ->
      if f v then find_first_opt_aux v f l else find_first_opt f r

  (** Helper for {!find_last}. *)
  let rec find_last_aux (v0 : elt) (f : elt -> bool) (s : t) : elt =
    match s with
    | Empty -> v0
    | Node { l; v; r; _ } ->
      if f v then find_last_aux v f r else find_last_aux v0 f l

  (** Returns the largest element satisfying monotonically decreasing [f]. *)
  let rec find_last (f : elt -> bool) (s : t) : elt =
    match s with
    | Empty -> raise Not_found
    | Node { l; v; r; _ } ->
      if f v then find_last_aux v f r else find_last f l

  (** Helper for {!find_last_opt}. *)
  let rec find_last_opt_aux (v0 : elt) (f : elt -> bool) (s : t) : elt option =
    match s with
    | Empty -> Some v0
    | Node { l; v; r; _ } ->
      if f v then find_last_opt_aux v f r else find_last_opt_aux v0 f l

  (** Optional counterpart to {!find_last}. *)
  let rec find_last_opt (f : elt -> bool) (s : t) : elt option =
    match s with
    | Empty -> None
    | Node { l; v; r; _ } ->
      if f v then find_last_opt_aux v f r else find_last_opt f l

  (** Builds a set from list [l]. *)
  let of_list (l : elt list) : t =
    let rec loop (acc : t) (xs : elt list) : t =
      match xs with
      | [] -> acc
      | x :: tl -> loop (add x acc) tl
    in
    loop Empty l

  (** Converts forward enumeration [e] to a lazy {!Seq.t}. *)
  let seq_of_enum (e : enumeration) : elt Seq.t =
    Seq.unfold
      (fun cur ->
        match cur with
        | End -> None
        | More (x, r, rest) -> Some (x, cons_enum r rest))
      e

  (** Converts reverse enumeration [e] to a lazy {!Seq.t}. *)
  let rev_seq_of_enum (e : enumeration) : elt Seq.t =
    Seq.unfold
      (fun cur ->
        match cur with
        | End -> None
        | More (x, l, rest) -> Some (x, rev_cons_enum l rest))
      e

  (** Returns an increasing lazy sequence over [s]. *)
  let to_seq (s : t) : elt Seq.t =
    seq_of_enum (cons_enum s End)

  (** Returns a decreasing lazy sequence over [s]. *)
  let to_rev_seq (s : t) : elt Seq.t =
    rev_seq_of_enum (rev_cons_enum s End)

  (** Returns an increasing lazy sequence of elements [>= low] in [s]. *)
  let to_seq_from (low : elt) (s : t) : elt Seq.t =
    let rec aux (low_e : elt) (sub : t) (c : enumeration) : enumeration =
      match sub with
      | Empty -> c
      | Node { l; v; r; _ } ->
        let cmp = Ord.compare v low_e in
        if cmp = 0 then
          More (v, r, c)
        else if cmp < 0 then
          aux low_e r c
        else
          aux low_e l (More (v, r, c))
    in
    seq_of_enum (aux low s End)

  (** Adds elements of [i] to [s]. *)
  let add_seq (i : elt Seq.t) (s : t) : t =
    Seq.fold_left (fun acc x -> add x acc) s i

  (** Builds a set from lazy sequence [i]. *)
  let of_seq (i : elt Seq.t) : t =
    add_seq i Empty
end
