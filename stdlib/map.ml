(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Map] — persistent
    height-balanced AVL association trees (balance factor [<= 2]). *)

(** Input signature of {!Make}. *)
module type OrderedType = sig
  (** Key type. *)
  type t
  (** Total-order key comparator. *)
  val compare : t -> t -> int
end

(** Output signature of {!Make}. *)
module type S = sig
  (** Key type. *)
  type key
  (** Covariant persistent map type. *)
  type +'a t = [ `Map_t of 'a option ]
  (** Empty map. *)
  val empty : 'a t
  (** Tests whether map is empty. *)
  val is_empty : 'a t -> bool
  (** Tests whether map has exactly one binding. *)
  val is_singleton : 'a t -> bool
  (** Key membership test. *)
  val mem : key -> 'a t -> bool
  (** Inserts or replaces a binding. *)
  val add : key -> 'a -> 'a t -> 'a t
  (** Updates or removes a binding. *)
  val update : key -> ('a option -> 'a option) -> 'a t -> 'a t
  (** Singleton map. *)
  val singleton : key -> 'a -> 'a t
  (** Removes key binding. *)
  val remove : key -> 'a t -> 'a t
  (** Merges two maps. *)
  val merge : (key -> 'a option -> 'b option -> 'c option) -> 'a t -> 'b t -> 'c t
  (** Union of two maps with collision resolver. *)
  val union : (key -> 'a -> 'a -> 'a option) -> 'a t -> 'a t -> 'a t
  (** Binding count. *)
  val cardinal : 'a t -> int
  (** Increasing association list. *)
  val bindings : 'a t -> (key * 'a) list
  (** Smallest-key binding. *)
  val min_binding : 'a t -> key * 'a
  (** Optional smallest-key binding. *)
  val min_binding_opt : 'a t -> (key * 'a) option
  (** Largest-key binding. *)
  val max_binding : 'a t -> key * 'a
  (** Optional largest-key binding. *)
  val max_binding_opt : 'a t -> (key * 'a) option
  (** Arbitrary binding. *)
  val choose : 'a t -> key * 'a
  (** Optional arbitrary binding. *)
  val choose_opt : 'a t -> (key * 'a) option
  (** Looks up key or raises [Not_found]. *)
  val find : key -> 'a t -> 'a
  (** Optional lookup. *)
  val find_opt : key -> 'a t -> 'a option
  (** First binding satisfying monotone predicate. *)
  val find_first : (key -> bool) -> 'a t -> key * 'a
  (** Optional first binding satisfying monotone predicate. *)
  val find_first_opt : (key -> bool) -> 'a t -> (key * 'a) option
  (** Last binding satisfying anti-monotone predicate. *)
  val find_last : (key -> bool) -> 'a t -> key * 'a
  (** Optional last binding satisfying anti-monotone predicate. *)
  val find_last_opt : (key -> bool) -> 'a t -> (key * 'a) option
  (** Iterates in increasing key order. *)
  val iter : (key -> 'a -> unit) -> 'a t -> unit
  (** Folds in increasing key order. *)
  val fold : (key -> 'a -> 'acc -> 'acc) -> 'a t -> 'acc -> 'acc
  (** Maps values. *)
  val map : ('a -> 'b) -> 'a t -> 'b t
  (** Maps values with keys. *)
  val mapi : (key -> 'a -> 'b) -> 'a t -> 'b t
  (** Filters bindings. *)
  val filter : (key -> 'a -> bool) -> 'a t -> 'a t
  (** Filters and maps bindings. *)
  val filter_map : (key -> 'a -> 'b option) -> 'a t -> 'b t
  (** Partitions bindings by predicate. *)
  val partition : (key -> 'a -> bool) -> 'a t -> 'a t * 'a t
  (** Splits around pivot key. *)
  val split : key -> 'a t -> 'a t * 'a option * 'a t
  (** Universal predicate over bindings. *)
  val for_all : (key -> 'a -> bool) -> 'a t -> bool
  (** Existential predicate over bindings. *)
  val exists : (key -> 'a -> bool) -> 'a t -> bool
  (** Lexicographic map comparison. *)
  val compare : ('a -> 'a -> int) -> 'a t -> 'a t -> int
  (** Map equality test. *)
  val equal : ('a -> 'a -> bool) -> 'a t -> 'a t -> bool
  (** Prepends element to list bound at key. *)
  val add_to_list : key -> 'a -> 'a list t -> 'a list t
  (** Increasing association list. *)
  val to_list : 'a t -> (key * 'a) list
  (** Builds map from association list. *)
  val of_list : (key * 'a) list -> 'a t
  (** Increasing lazy sequence. *)
  val to_seq : 'a t -> (key * 'a) Seq.t
  (** Decreasing lazy sequence. *)
  val to_rev_seq : 'a t -> (key * 'a) Seq.t
  (** Increasing lazy sequence from lower bound. *)
  val to_seq_from : key -> 'a t -> (key * 'a) Seq.t
  (** Adds bindings from lazy sequence. *)
  val add_seq : (key * 'a) Seq.t -> 'a t -> 'a t
  (** Builds map from lazy sequence. *)
  val of_seq : (key * 'a) Seq.t -> 'a t
end

(** Functor building a persistent height-balanced AVL map over [Ord]. *)
module Make (Ord : OrderedType) : S with type key = Ord.t = struct
  (** Key type alias. *)
  type key = Ord.t

  (** Height-balanced AVL tree node storing subtrees, key, value, and cached height inline. *)
  type +'a t = [ `Map_t of 'a option ] =
    | Empty (** Empty AVL subtree sentinel. *)
    | Node of {
        l : 'a t; (** Left subtree containing strictly smaller keys. *)
        v : key; (** Pivot key. *)
        d : 'a; (** Value bound to [v]. *)
        r : 'a t; (** Right subtree containing strictly greater keys. *)
        h : int; (** Cached subtree height ([>= 1]). *)
      } (** Single-block AVL interior node. *)

  (** Returns the cached height of subtree [m].
      @param m Subtree.
      @return Height (>= 0). *)
  let height (m : 'a t) : int =
    match m with
    | Empty -> 0
    | Node { h; _ } -> h

  (** Smart constructor computing [1 + max (height l) (height r)].
      @param l Left subtree.
      @param x Pivot key.
      @param d Pivot value.
      @param r Right subtree.
      @return Balanced node when [|height l - height r| <= 2]. *)
  let create (l : 'a t) (x : key) (d : 'a) (r : 'a t) : 'a t =
    let hl = height l in
    let hr = height r in
    Node { l; v = x; d; r; h = (if hl >= hr then hl + 1 else hr + 1) }

  (** Creates a single-binding leaf node.
      @param x Key.
      @param d Associated value.
      @return Singleton AVL tree. *)
  let singleton (x : key) (d : 'a) : 'a t =
    Node { l = Empty; v = x; d; r = Empty; h = 1 }

  (** Rebalances [l, x, d, r] when heights differ by up to 3 via single/double rotations.
      @param l Left subtree.
      @param x Pivot key.
      @param d Pivot value.
      @param r Right subtree.
      @return Height-balanced AVL subtree. *)
  let bal (l : 'a t) (x : key) (d : 'a) (r : 'a t) : 'a t =
    let hl = height l in
    let hr = height r in
    if hl > hr + 2 then
      match l with
      | Empty -> invalid_arg "Map.bal"
      | Node { l = ll; v = lv; d = ld; r = lr; _ } ->
        if height ll >= height lr then
          create ll lv ld (create lr x d r)
        else
          (match lr with
           | Empty -> invalid_arg "Map.bal"
           | Node { l = lrl; v = lrv; d = lrd; r = lrr; _ } ->
             create (create ll lv ld lrl) lrv lrd (create lrr x d r))
    else if hr > hl + 2 then
      match r with
      | Empty -> invalid_arg "Map.bal"
      | Node { l = rl; v = rv; d = rd; r = rr; _ } ->
        if height rr >= height rl then
          create (create l x d rl) rv rd rr
        else
          (match rl with
           | Empty -> invalid_arg "Map.bal"
           | Node { l = rll; v = rlv; d = rld; r = rlr; _ } ->
             create (create l x d rll) rlv rld (create rlr rv rd rr))
    else
      create l x d r

  (** Empty persistent map. *)
  let empty : 'a t = Empty

  (** Tests whether [m] has zero bindings.
      @param m Map.
      @return [true] iff [m] is [Empty]. *)
  let is_empty (m : 'a t) : bool =
    match m with
    | Empty -> true
    | Node _ -> false

  (** Tests whether [m] has exactly one binding in [O(1)] time.
      @param m Map.
      @return [true] iff [m] is a leaf [Node]. *)
  let is_singleton (m : 'a t) : bool =
    match m with
    | Node { l = Empty; r = Empty; _ } -> true
    | _ -> false

  (** Inserts or replaces [(x, data)] in [m] with physical sharing when unchanged.
      @param x Key.
      @param data Value.
      @param m Source map.
      @return Updated map. *)
  let rec add (x : key) (data : 'a) (m : 'a t) : 'a t =
    match m with
    | Empty -> singleton x data
    | Node { l; v; d; r; h } ->
      let c = Ord.compare x v in
      if c = 0 then
        if d == data then m else Node { l; v = x; d = data; r; h }
      else if c < 0 then begin
        let ll = add x data l in
        if l == ll then m else bal ll v d r
      end else begin
        let rr = add x data r in
        if r == rr then m else bal l v d rr
      end

  (** Looks up [x] in [m] with zero allocations along the search path, raising [Not_found] if absent.
      @param x Key.
      @param m Source map.
      @return Bound value. *)
  let rec find (x : key) (m : 'a t) : 'a =
    match m with
    | Empty -> raise Not_found
    | Node { l; v; d; r; _ } ->
      let c = Ord.compare x v in
      if c = 0 then d else (find [@tailcall]) x (if c < 0 then l else r)

  (** Looks up [Some d] for [x] in [m] with zero allocations along the descent path, or [None] if absent.
      @param x Key.
      @param m Source map.
      @return Optional bound value. *)
  let rec find_opt (x : key) (m : 'a t) : 'a option =
    match m with
    | Empty -> None
    | Node { l; v; d; r; _ } ->
      let c = Ord.compare x v in
      if c = 0 then Some d else (find_opt [@tailcall]) x (if c < 0 then l else r)

  (** Tests whether [x] is bound in [m] via a zero-allocation [@tailcall] BST descent.
      @param x Key.
      @param m Source map.
      @return [true] if bound. *)
  let rec mem (x : key) (m : 'a t) : bool =
    match m with
    | Empty -> false
    | Node { l; v; r; _ } ->
      let c = Ord.compare x v in
      if c = 0 then true else (mem [@tailcall]) x (if c < 0 then l else r)

  (** Returns the minimum [(key, value)] binding in [m], raising [Not_found] if empty.
      @param m Source map.
      @return Smallest key binding. *)
  let rec min_binding (m : 'a t) : key * 'a =
    match m with
    | Empty -> raise Not_found
    | Node { l; v; d; _ } -> (match l with Empty -> (v, d) | _ -> min_binding l)

  (** Optional counterpart to {!min_binding}.
      @param m Source map.
      @return Optional smallest binding. *)
  let rec min_binding_opt (m : 'a t) : (key * 'a) option =
    match m with
    | Empty -> None
    | Node { l; v; d; _ } -> (
        match l with Empty -> Some (v, d) | _ -> min_binding_opt l)

  (** Returns the maximum [(key, value)] binding in [m], raising [Not_found] if empty.
      @param m Source map.
      @return Largest key binding. *)
  let rec max_binding (m : 'a t) : key * 'a =
    match m with
    | Empty -> raise Not_found
    | Node { v; d; r; _ } -> (match r with Empty -> (v, d) | _ -> max_binding r)

  (** Optional counterpart to {!max_binding}.
      @param m Source map.
      @return Optional largest binding. *)
  let rec max_binding_opt (m : 'a t) : (key * 'a) option =
    match m with
    | Empty -> None
    | Node { v; d; r; _ } -> (
        match r with Empty -> Some (v, d) | _ -> max_binding_opt r)

  (** Removes the minimum binding from non-empty [m].
      @param m Non-empty subtree.
      @return Subtree without its minimum binding. *)
  let rec remove_min_binding (m : 'a t) : 'a t =
    match m with
    | Empty -> invalid_arg "Map.remove_min_binding"
    | Node { l; v; d; r; _ } -> (
        match l with Empty -> r | _ -> bal (remove_min_binding l) v d r)

  (** Merges two subtrees [t1] and [t2] where all keys in [t1] precede those in [t2]
      and their heights differ by at most 2.
      @param t1 Left subtree.
      @param t2 Right subtree.
      @return Balanced merged subtree. *)
  let internal_merge (t1 : 'a t) (t2 : 'a t) : 'a t =
    match (t1, t2) with
    | (Empty, t) -> t
    | (t, Empty) -> t
    | (_, _) ->
      let (x, d) = min_binding t2 in
      bal t1 x d (remove_min_binding t2)

  (** Removes [x] from [m], preserving physical sharing when [x] is absent.
      @param x Key to remove.
      @param m Source map.
      @return Map without [x]. *)
  let rec remove (x : key) (m : 'a t) : 'a t =
    match m with
    | Empty -> Empty
    | Node { l; v; d; r; _ } ->
      let c = Ord.compare x v in
      if c = 0 then
        internal_merge l r
      else if c < 0 then begin
        let ll = remove x l in
        if l == ll then m else bal ll v d r
      end else begin
        let rr = remove x r in
        if r == rr then m else bal l v d rr
      end

  (** Updates binding at [x] using [f (find_opt x m)].
      @param x Target key.
      @param f Optional value transformer.
      @param m Source map.
      @return Updated map. *)
  let rec update (x : key) (f : 'a option -> 'a option) (m : 'a t) : 'a t =
    match m with
    | Empty ->
      (match f None with
       | None -> Empty
       | Some data -> singleton x data)
    | Node { l; v; d; r; h } ->
      let c = Ord.compare x v in
      if c = 0 then
        match f (Some d) with
        | None -> internal_merge l r
        | Some data ->
          if d == data then m else Node { l; v = x; d = data; r; h }
      else if c < 0 then begin
        let ll = update x f l in
        if l == ll then m else bal ll v d r
      end else begin
        let rr = update x f r in
        if r == rr then m else bal l v d rr
      end

  (** Prepends [data] onto the list bound at [x] (or binds [[data]] if absent).
      @param x Target key.
      @param data Element to prepend.
      @param m Map of lists.
      @return Updated map of lists. *)
  let add_to_list (x : key) (data : 'a) (m : 'a list t) : 'a list t =
    update
      x
      (fun prev ->
        match prev with
        | None -> Some [data]
        | Some xs -> Some (data :: xs))
      m

  (** Joins arbitrary-height subtrees [l] and [r] around pivot [(v, d)].
      @param l Left subtree (all keys [< v]).
      @param v Pivot key.
      @param d Pivot value.
      @param r Right subtree (all keys [> v]).
      @return Height-balanced AVL tree. *)
  let rec join (l : 'a t) (v : key) (d : 'a) (r : 'a t) : 'a t =
    match (l, r) with
    | (Empty, _) -> add v d r
    | (_, Empty) -> add v d l
    | (Node { l = ll; v = lv; d = ld; r = lr; h = lh },
       Node { l = rl; v = rv; d = rd; r = rr; h = rh }) ->
      if lh > rh + 2 then
        bal ll lv ld (join lr v d r)
      else if rh > lh + 2 then
        bal (join l v d rl) rv rd rr
      else
        create l v d r

  (** Concatenates arbitrary-height ordered subtrees [t1] and [t2].
      @param t1 Left subtree.
      @param t2 Right subtree.
      @return Height-balanced concatenation. *)
  let concat (t1 : 'a t) (t2 : 'a t) : 'a t =
    match (t1, t2) with
    | (Empty, t) -> t
    | (t, Empty) -> t
    | (_, _) ->
      let (x, d) = min_binding t2 in
      join t1 x d (remove_min_binding t2)

  (** Joins or concatenates [t1] and [t2] depending on optional pivot [d].
      @param t1 Left subtree.
      @param v Pivot key.
      @param d Optional pivot value.
      @param t2 Right subtree.
      @return Height-balanced result. *)
  let concat_or_join (t1 : 'a t) (v : key) (d : 'a option) (t2 : 'a t) : 'a t =
    match d with
    | Some data -> join t1 v data t2
    | None -> concat t1 t2

  (** Splits [m] around [x] into [(lt_map, opt_val_at_x, gt_map)] in [O(log n)] time.
      @param x Split key.
      @param m Source map.
      @return Triple [(left, present_value, right)]. *)
  let rec split (x : key) (m : 'a t) : 'a t * 'a option * 'a t =
    match m with
    | Empty -> (Empty, None, Empty)
    | Node { l; v; d; r; _ } ->
      let c = Ord.compare x v in
      if c = 0 then
        (l, Some d, r)
      else if c < 0 then begin
        let (ll, pres, rl) = split x l in
        (ll, pres, join rl v d r)
      end else begin
        let (lr, pres, rr) = split x r in
        (join l v d lr, pres, rr)
      end

  (** General two-map merge driven by [f].
      @param f Combining function over [(key, v1_opt, v2_opt)].
      @param s1 First map.
      @param s2 Second map.
      @return Merged map. *)
  let rec merge
      (f : key -> 'a option -> 'b option -> 'c option)
      (s1 : 'a t)
      (s2 : 'b t) : 'c t =
    match (s1, s2) with
    | (Empty, Empty) -> Empty
    | (Node { l = l1; v = v1; d = d1; r = r1; h = h1 }, _) when h1 >= height s2 ->
      let (l2, d2, r2) = split v1 s2 in
      concat_or_join (merge f l1 l2) v1 (f v1 (Some d1) d2) (merge f r1 r2)
    | (_, Node { l = l2; v = v2; d = d2; r = r2; _ }) ->
      let (l1, d1, r1) = split v2 s1 in
      concat_or_join (merge f l1 l2) v2 (f v2 d1 (Some d2)) (merge f r1 r2)
    | _ -> Empty

  (** Fast AVL union combining colliding keys via [f key v1 v2].
      @param f Collision resolver.
      @param s1 First map.
      @param s2 Second map.
      @return Union map. *)
  let rec union (f : key -> 'a -> 'a -> 'a option) (s1 : 'a t) (s2 : 'a t) : 'a t =
    match (s1, s2) with
    | (Empty, s) -> s
    | (s, Empty) -> s
    | (Node { l = l1; v = v1; d = d1; r = r1; h = h1 },
       Node { l = l2; v = v2; d = d2; r = r2; h = h2 }) ->
      if h1 >= h2 then begin
        let (l2s, d2_opt, r2s) = split v1 s2 in
        let l = union f l1 l2s in
        let r = union f r1 r2s in
        match d2_opt with
        | None -> join l v1 d1 r
        | Some d2v -> concat_or_join l v1 (f v1 d1 d2v) r
      end else begin
        let (l1s, d1_opt, r1s) = split v2 s1 in
        let l = union f l1s l2 in
        let r = union f r1s r2 in
        match d1_opt with
        | None -> join l v2 d2 r
        | Some d1v -> concat_or_join l v2 (f v2 d1v d2) r
      end

  (** Alias for {!min_binding}. *)
  let choose : 'a t -> key * 'a = min_binding

  (** Alias for {!min_binding_opt}. *)
  let choose_opt : 'a t -> (key * 'a) option = min_binding_opt

  (** Finds the smallest key satisfying monotonically increasing predicate [f].
      @param f Monotonically increasing key predicate.
      @param m Source map.
      @return First [(k, v)] with [f k = true].
      @raise Not_found if no key satisfies [f]. *)
  let rec find_first_aux (v0 : key) (d0 : 'a) (f : key -> bool) (m : 'a t) : key * 'a =
    match m with
    | Empty -> (v0, d0)
    | Node { l; v; d; r; _ } ->
      if f v then find_first_aux v d f l else find_first_aux v0 d0 f r

  (** Finds the smallest key satisfying monotonically increasing predicate [f]. *)
  let rec find_first (f : key -> bool) (m : 'a t) : key * 'a =
    match m with
    | Empty -> raise Not_found
    | Node { l; v; d; r; _ } ->
      if f v then find_first_aux v d f l else find_first f r

  (** Optional counterpart to {!find_first}. *)
  let rec find_first_opt_aux
      (v0 : key)
      (d0 : 'a)
      (f : key -> bool)
      (m : 'a t) : (key * 'a) option =
    match m with
    | Empty -> Some (v0, d0)
    | Node { l; v; d; r; _ } ->
      if f v then find_first_opt_aux v d f l else find_first_opt_aux v0 d0 f r

  (** Optional counterpart to {!find_first}. *)
  let rec find_first_opt (f : key -> bool) (m : 'a t) : (key * 'a) option =
    match m with
    | Empty -> None
    | Node { l; v; d; r; _ } ->
      if f v then find_first_opt_aux v d f l else find_first_opt f r

  (** Helper for {!find_last} over monotonically decreasing predicate [f]. *)
  let rec find_last_aux (v0 : key) (d0 : 'a) (f : key -> bool) (m : 'a t) : key * 'a =
    match m with
    | Empty -> (v0, d0)
    | Node { l; v; d; r; _ } ->
      if f v then find_last_aux v d f r else find_last_aux v0 d0 f l

  (** Finds the largest key satisfying monotonically decreasing predicate [f]. *)
  let rec find_last (f : key -> bool) (m : 'a t) : key * 'a =
    match m with
    | Empty -> raise Not_found
    | Node { l; v; d; r; _ } ->
      if f v then find_last_aux v d f r else find_last f l

  (** Helper for {!find_last_opt}. *)
  let rec find_last_opt_aux
      (v0 : key)
      (d0 : 'a)
      (f : key -> bool)
      (m : 'a t) : (key * 'a) option =
    match m with
    | Empty -> Some (v0, d0)
    | Node { l; v; d; r; _ } ->
      if f v then find_last_opt_aux v d f r else find_last_opt_aux v0 d0 f l

  (** Optional counterpart to {!find_last}. *)
  let rec find_last_opt (f : key -> bool) (m : 'a t) : (key * 'a) option =
    match m with
    | Empty -> None
    | Node { l; v; d; r; _ } ->
      if f v then find_last_opt_aux v d f r else find_last_opt f l

  (** Applies [f key data] in increasing key order.
      @param f Callback.
      @param m Source map. *)
  let rec iter (f : key -> 'a -> unit) (m : 'a t) : unit =
    match m with
    | Empty -> ()
    | Node { l; v; d; r; _ } ->
      iter f l;
      f v d;
      iter f r

  (** Maps [f] over values preserving tree structure and heights identically.
      @param f Value mapper.
      @param m Source map.
      @return Mapped map. *)
  let rec map (f : 'a -> 'b) (m : 'a t) : 'b t =
    match m with
    | Empty -> Empty
    | Node { l; v; d; r; h } ->
      let l' = map f l in
      let d' = f d in
      let r' = map f r in
      Node { l = l'; v; d = d'; r = r'; h }

  (** Maps [f key data] in increasing key order preserving tree structure.
      @param f Key-value mapper.
      @param m Source map.
      @return Mapped map. *)
  let rec mapi (f : key -> 'a -> 'b) (m : 'a t) : 'b t =
    match m with
    | Empty -> Empty
    | Node { l; v; d; r; h } ->
      let l' = mapi f l in
      let d' = f v d in
      let r' = mapi f r in
      Node { l = l'; v; d = d'; r = r'; h }

  (** Folds [f key data acc] in increasing key order.
      @param f Accumulator step.
      @param m Source map.
      @param accu Initial accumulator.
      @return Final accumulator. *)
  let rec fold (f : key -> 'a -> 'acc -> 'acc) (m : 'a t) (accu : 'acc) : 'acc =
    match m with
    | Empty -> accu
    | Node { l; v; d; r; _ } ->
      fold f r (f v d (fold f l accu))

  (** Universal quantifier over bindings in [m].
      @param p Predicate.
      @param m Source map.
      @return [true] iff [p] holds for all bindings. *)
  let rec for_all (p : key -> 'a -> bool) (m : 'a t) : bool =
    match m with
    | Empty -> true
    | Node { l; v; d; r; _ } -> p v d && for_all p l && for_all p r

  (** Existential quantifier over bindings in [m].
      @param p Predicate.
      @param m Source map.
      @return [true] iff [p] holds for at least one binding. *)
  let rec exists (p : key -> 'a -> bool) (m : 'a t) : bool =
    match m with
    | Empty -> false
    | Node { l; v; d; r; _ } -> p v d || exists p l || exists p r

  (** Retains bindings satisfying [p] with physical sharing when all match.
      @param p Filter predicate.
      @param m Source map.
      @return Filtered map. *)
  let rec filter (p : key -> 'a -> bool) (m : 'a t) : 'a t =
    match m with
    | Empty -> Empty
    | Node { l; v; d; r; _ } ->
      let l' = filter p l in
      let pvd = p v d in
      let r' = filter p r in
      if pvd then
        if l == l' && r == r' then m else join l' v d r'
      else
        concat l' r'

  (** Filters and maps bindings in increasing key order.
      @param f Partial mapper.
      @param m Source map.
      @return Filtered and mapped map. *)
  let rec filter_map (f : key -> 'a -> 'b option) (m : 'a t) : 'b t =
    match m with
    | Empty -> Empty
    | Node { l; v; d; r; _ } ->
      let l' = filter_map f l in
      let fvd = f v d in
      let r' = filter_map f r in
      concat_or_join l' v fvd r'

  (** Partitions [m] into [(satisfying_p, falsifying_p)].
      @param p Predicate.
      @param m Source map.
      @return Pair of partitioned maps. *)
  let rec partition (p : key -> 'a -> bool) (m : 'a t) : 'a t * 'a t =
    match m with
    | Empty -> (Empty, Empty)
    | Node { l; v; d; r; _ } ->
      let (lt, lf) = partition p l in
      let pvd = p v d in
      let (rt, rf) = partition p r in
      if pvd then (join lt v d rt, concat lf rf) else (concat lt rt, join lf v d rf)

  (** Returns the total number of bindings in [m].
      @param m Source map.
      @return Binding count. *)
  let rec cardinal (m : 'a t) : int =
    match m with
    | Empty -> 0
    | Node { l; r; _ } -> cardinal l + 1 + cardinal r

  (** Helper accumulating bindings right-to-left into [accu]. *)
  let rec bindings_aux (accu : (key * 'a) list) (m : 'a t) : (key * 'a) list =
    match m with
    | Empty -> accu
    | Node { l; v; d; r; _ } -> bindings_aux ((v, d) :: bindings_aux accu r) l

  (** Returns bindings of [m] in strictly increasing key order.
      @param m Source map.
      @return Sorted association list. *)
  let bindings (m : 'a t) : (key * 'a) list =
    bindings_aux [] m

  (** Alias for {!bindings} (OCaml 5.1+). *)
  let to_list : 'a t -> (key * 'a) list = bindings

  (** Builds a map from association list [bs] (later entries override earlier ones).
      @param bs Association list.
      @return Persistent map. *)
  let of_list (bs : (key * 'a) list) : 'a t =
    let rec loop (acc : 'a t) (xs : (key * 'a) list) : 'a t =
      match xs with
      | [] -> acc
      | (k, v) :: tl -> loop (add k v acc) tl
    in
    loop Empty bs

  (** Zipper spine for lazy [O(1)] amortized in-order sequence enumeration. *)
  type 'a enumeration =
    | End
    | More of key * 'a * 'a t * 'a enumeration

  (** Pushes left spine of [m] onto enumeration [e]. *)
  let rec cons_enum (m : 'a t) (e : 'a enumeration) : 'a enumeration =
    match m with
    | Empty -> e
    | Node { l; v; d; r; _ } -> cons_enum l (More (v, d, r, e))

  (** Pushes right spine of [m] onto reverse enumeration [e]. *)
  let rec rev_cons_enum (m : 'a t) (e : 'a enumeration) : 'a enumeration =
    match m with
    | Empty -> e
    | Node { l; v; d; r; _ } -> rev_cons_enum r (More (v, d, l, e))

  (** Lexicographic total-order comparison of [m1] and [m2] using [cmp] on values.
      @param cmp Value comparator.
      @param m1 First map.
      @param m2 Second map.
      @return Signed comparison integer. *)
  let compare (cmp : 'a -> 'a -> int) (m1 : 'a t) (m2 : 'a t) : int =
    let rec compare_aux (e1 : 'a enumeration) (e2 : 'a enumeration) : int =
      match e1 with
      | End -> (match e2 with End -> 0 | More _ -> -1)
      | More (v1, d1, r1, t1) -> (
          match e2 with
          | End -> 1
          | More (v2, d2, r2, t2) ->
              let c = Ord.compare v1 v2 in
              if c <> 0 then
                c
              else (
                let cv = cmp d1 d2 in
                if cv <> 0 then cv else compare_aux (cons_enum r1 t1) (cons_enum r2 t2)))
    in
    compare_aux (cons_enum m1 End) (cons_enum m2 End)

  (** Equality predicate over [m1] and [m2] using [cmp] on values.
      @param cmp Value equality predicate.
      @param m1 First map.
      @param m2 Second map.
      @return [true] iff both maps bind equal keys to [cmp]-equal values. *)
  let equal (cmp : 'a -> 'a -> bool) (m1 : 'a t) (m2 : 'a t) : bool =
    let rec equal_aux (e1 : 'a enumeration) (e2 : 'a enumeration) : bool =
      match e1 with
      | End -> (match e2 with End -> true | More _ -> false)
      | More (v1, d1, r1, t1) -> (
          match e2 with
          | End -> false
          | More (v2, d2, r2, t2) ->
              Ord.compare v1 v2 = 0
              && cmp d1 d2
              && equal_aux (cons_enum r1 t1) (cons_enum r2 t2))
    in
    equal_aux (cons_enum m1 End) (cons_enum m2 End)

  (** Converts forward enumeration [e] into a lazy {!Seq.t}. *)
  let seq_of_enum (e : 'a enumeration) : (key * 'a) Seq.t =
    Seq.unfold
      (fun cur ->
        match cur with
        | End -> None
        | More (x, d, r, rest) -> Some ((x, d), cons_enum r rest))
      e

  (** Converts reverse enumeration [e] into a lazy {!Seq.t}. *)
  let rev_seq_of_enum (e : 'a enumeration) : (key * 'a) Seq.t =
    Seq.unfold
      (fun cur ->
        match cur with
        | End -> None
        | More (x, d, l, rest) -> Some ((x, d), rev_cons_enum l rest))
      e

  (** Returns an increasing lazy sequence of bindings in [m].
      @param m Source map.
      @return Increasing lazy sequence. *)
  let to_seq (m : 'a t) : (key * 'a) Seq.t =
    seq_of_enum (cons_enum m End)

  (** Returns a decreasing lazy sequence of bindings in [m].
      @param m Source map.
      @return Decreasing lazy sequence. *)
  let to_rev_seq (m : 'a t) : (key * 'a) Seq.t =
    rev_seq_of_enum (rev_cons_enum m End)

  (** Returns an increasing lazy sequence of bindings with keys [>= low].
      @param low Inclusive lower key bound.
      @param m Source map.
      @return Filtered increasing lazy sequence. *)
  let to_seq_from (low : key) (m : 'a t) : (key * 'a) Seq.t =
    let rec aux (low_k : key) (sub : 'a t) (c : 'a enumeration) : 'a enumeration =
      match sub with
      | Empty -> c
      | Node { l; v; d; r; _ } ->
        let cmp = Ord.compare v low_k in
        if cmp = 0 then
          More (v, d, r, c)
        else if cmp < 0 then
          aux low_k r c
        else
          aux low_k l (More (v, d, r, c))
    in
    seq_of_enum (aux low m End)

  (** Adds bindings from [s] into [m].
      @param s Source binding sequence.
      @param m Initial map.
      @return Updated map. *)
  let add_seq (s : (key * 'a) Seq.t) (m : 'a t) : 'a t =
    Seq.fold_left (fun acc (k, v) -> add k v acc) m s

  (** Builds a map from lazy binding sequence [s].
      @param s Source binding sequence.
      @return Persistent map. *)
  let of_seq (s : (key * 'a) Seq.t) : 'a t =
    add_seq s Empty
end
