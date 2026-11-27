(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Pqueue] — functorial
    minimum and maximum binary-heap priority queues (OCaml 5.4+) backed by
    {!Dynarray} storage. *)

(** Input signature for monomorphic priority queues. *)
module type OrderedType = sig
  (** Priority queue element type. *)
  type t

  (** Total-order comparator. *)
  val compare : t -> t -> int
end

(** Input signature for polymorphic priority queues. *)
module type OrderedPolyType = sig
  (** Parameterized priority queue element type. *)
  type 'a t = [ `Pqueue_poly_elt of 'a ]

  (** Total-order comparator over equal-parameter elements. *)
  val compare : 'a t -> 'a t -> int
end

(** Alias for {!OrderedPolyType}. *)
module type PolyType = OrderedPolyType

(** Output signature of {!MakeMin}. *)
module type Min = sig
  (** Mutable priority queue type. *)
  type t
  (** Priority queue element type. *)
  type elt
  (** Creates an empty priority queue. *)
  val create : unit -> t
  (** Returns element count. *)
  val length : t -> int
  (** Tests whether empty. *)
  val is_empty : t -> bool
  (** Inserts an element. *)
  val add : t -> elt -> unit
  (** Inserts elements from an iterator. *)
  val add_iter : t -> ((elt -> unit) -> 'c -> unit) -> 'c -> unit
  (** Optional minimal element. *)
  val min_elt : t -> elt option
  (** Minimal element or [Invalid_argument]. *)
  val get_min_elt : t -> elt
  (** Removes and returns optional minimal element. *)
  val pop_min : t -> elt option
  (** Removes minimal element if present. *)
  val remove_min : t -> unit
  (** Clears all elements. *)
  val clear : t -> unit
  (** Clones a priority queue. *)
  val copy : t -> t
  (** Builds a queue from an array. *)
  val of_array : elt array -> t
  (** Builds a queue from a list. *)
  val of_list : elt list -> t
  (** Builds a queue from an iterator. *)
  val of_iter : ((elt -> unit) -> 'c -> unit) -> 'c -> t
  (** Iterates in unspecified heap order. *)
  val iter_unordered : (elt -> unit) -> t -> unit
  (** Folds in unspecified heap order. *)
  val fold_unordered : ('acc -> elt -> 'acc) -> 'acc -> t -> 'acc
end

(** Output signature of {!MakeMax}. *)
module type Max = sig
  (** Mutable priority queue type. *)
  type t
  (** Priority queue element type. *)
  type elt
  (** Creates an empty priority queue. *)
  val create : unit -> t
  (** Returns element count. *)
  val length : t -> int
  (** Tests whether empty. *)
  val is_empty : t -> bool
  (** Inserts an element. *)
  val add : t -> elt -> unit
  (** Inserts elements from an iterator. *)
  val add_iter : t -> ((elt -> unit) -> 'c -> unit) -> 'c -> unit
  (** Optional maximal element. *)
  val max_elt : t -> elt option
  (** Maximal element or [Invalid_argument]. *)
  val get_max_elt : t -> elt
  (** Removes and returns optional maximal element. *)
  val pop_max : t -> elt option
  (** Removes maximal element if present. *)
  val remove_max : t -> unit
  (** Clears all elements. *)
  val clear : t -> unit
  (** Clones a priority queue. *)
  val copy : t -> t
  (** Builds a queue from an array. *)
  val of_array : elt array -> t
  (** Builds a queue from a list. *)
  val of_list : elt list -> t
  (** Builds a queue from an iterator. *)
  val of_iter : ((elt -> unit) -> 'c -> unit) -> 'c -> t
  (** Iterates in unspecified heap order. *)
  val iter_unordered : (elt -> unit) -> t -> unit
  (** Folds in unspecified heap order. *)
  val fold_unordered : ('acc -> elt -> 'acc) -> 'acc -> t -> 'acc
end

(** Output signature of {!MakeMinPoly}. *)
module type MinPoly = sig
  (** Parameterized mutable priority queue type. *)
  type 'a t
  (** Parameterized priority queue element type. *)
  type 'a elt
  (** Creates an empty priority queue. *)
  val create : unit -> 'a t
  (** Returns element count. *)
  val length : 'a t -> int
  (** Tests whether empty. *)
  val is_empty : 'a t -> bool
  (** Inserts an element. *)
  val add : 'a t -> 'a elt -> unit
  (** Inserts elements from an iterator. *)
  val add_iter : 'a t -> (('a elt -> unit) -> 'c -> unit) -> 'c -> unit
  (** Optional minimal element. *)
  val min_elt : 'a t -> 'a elt option
  (** Minimal element or [Invalid_argument]. *)
  val get_min_elt : 'a t -> 'a elt
  (** Removes and returns optional minimal element. *)
  val pop_min : 'a t -> 'a elt option
  (** Removes minimal element if present. *)
  val remove_min : 'a t -> unit
  (** Clears all elements. *)
  val clear : 'a t -> unit
  (** Clones a priority queue. *)
  val copy : 'a t -> 'a t
  (** Builds a queue from an array. *)
  val of_array : 'a elt array -> 'a t
  (** Builds a queue from a list. *)
  val of_list : 'a elt list -> 'a t
  (** Builds a queue from an iterator. *)
  val of_iter : (('a elt -> unit) -> 'c -> unit) -> 'c -> 'a t
  (** Iterates in unspecified heap order. *)
  val iter_unordered : ('a elt -> unit) -> 'a t -> unit
  (** Folds in unspecified heap order. *)
  val fold_unordered : ('acc -> 'a elt -> 'acc) -> 'acc -> 'a t -> 'acc
end

(** Output signature of {!MakeMaxPoly}. *)
module type MaxPoly = sig
  (** Parameterized mutable priority queue type. *)
  type 'a t
  (** Parameterized priority queue element type. *)
  type 'a elt
  (** Creates an empty priority queue. *)
  val create : unit -> 'a t
  (** Returns element count. *)
  val length : 'a t -> int
  (** Tests whether empty. *)
  val is_empty : 'a t -> bool
  (** Inserts an element. *)
  val add : 'a t -> 'a elt -> unit
  (** Inserts elements from an iterator. *)
  val add_iter : 'a t -> (('a elt -> unit) -> 'c -> unit) -> 'c -> unit
  (** Optional maximal element. *)
  val max_elt : 'a t -> 'a elt option
  (** Maximal element or [Invalid_argument]. *)
  val get_max_elt : 'a t -> 'a elt
  (** Removes and returns optional maximal element. *)
  val pop_max : 'a t -> 'a elt option
  (** Removes maximal element if present. *)
  val remove_max : 'a t -> unit
  (** Clears all elements. *)
  val clear : 'a t -> unit
  (** Clones a priority queue. *)
  val copy : 'a t -> 'a t
  (** Builds a queue from an array. *)
  val of_array : 'a elt array -> 'a t
  (** Builds a queue from a list. *)
  val of_list : 'a elt list -> 'a t
  (** Builds a queue from an iterator. *)
  val of_iter : (('a elt -> unit) -> 'c -> unit) -> 'c -> 'a t
  (** Iterates in unspecified heap order. *)
  val iter_unordered : ('a elt -> unit) -> 'a t -> unit
  (** Folds in unspecified heap order. *)
  val fold_unordered : ('acc -> 'a elt -> 'acc) -> 'acc -> 'a t -> 'acc
end

(** Shared binary-heap operations parameterized by a strict priority predicate [higher]. *)

(** Sifts element at [idx] upward toward the root while [higher x parent] holds.
    @param higher Returns [true] if its first argument has strictly higher priority.
    @param h Backing {!Dynarray.t}.
    @param idx Newly appended leaf index. *)
let heap_sift_up (higher : 'e -> 'e -> bool) (h : 'e Dynarray.t) (idx : int) : unit =
  let x = Dynarray.get h idx in
  let cur = ref idx in
  let cont = ref (!cur > 0) in
  while !cont do
    let parent = (!cur - 1) lsr 1 in
    let pval = Dynarray.get h parent in
    if higher x pval then begin
      Dynarray.set h !cur pval;
      cur := parent;
      cont := !cur > 0
    end else
      cont := false
  done;
  Dynarray.set h !cur x

(** Sifts element at [root] downward until heap order under [higher] is restored.
    @param higher Strict priority predicate.
    @param h Backing {!Dynarray.t}.
    @param root Subtree root index. *)
let heap_sift_down (higher : 'e -> 'e -> bool) (h : 'e Dynarray.t) (root : int) : unit =
  let n = Dynarray.length h in
  if root < n then begin
    let x = Dynarray.get h root in
    let cur = ref root in
    let cont = ref true in
    while !cont do
      let left = (!cur lsl 1) + 1 in
      if left >= n then
        cont := false
      else begin
        let right = left + 1 in
        let best_child =
          if right < n && higher (Dynarray.get h right) (Dynarray.get h left) then
            right
          else
            left
        in
        let cval = Dynarray.get h best_child in
        if higher cval x then begin
          Dynarray.set h !cur cval;
          cur := best_child
        end else
          cont := false
      end
    done;
    Dynarray.set h !cur x
  end

(** Restores heap order across an arbitrary {!Dynarray.t} in [O(n)] Floyd time.
    @param higher Strict priority predicate.
    @param h Backing {!Dynarray.t} modified in place. *)
let heapify_in_place (higher : 'e -> 'e -> bool) (h : 'e Dynarray.t) : unit =
  let n = Dynarray.length h in
  for i = (n lsr 1) - 1 downto 0 do
    heap_sift_down higher h i
  done

(** Pops the root element from [h] in [O(log n)] time, or returns [None] when empty.
    @param higher Strict priority predicate.
    @param h Backing {!Dynarray.t}.
    @return Optional popped root element. *)
let heap_pop_root (higher : 'e -> 'e -> bool) (h : 'e Dynarray.t) : 'e option =
  let n = Dynarray.length h in
  if n = 0 then
    None
  else if n = 1 then
    Dynarray.pop_last_opt h
  else begin
    let top = Dynarray.get h 0 in
    let tail = Dynarray.pop_last h in
    Dynarray.set h 0 tail;
    heap_sift_down higher h 0;
    Some top
  end

(** Polymorphic minimum priority queue implementation over [E]. *)
module MakeMinPoly (E : PolyType) = struct
  (** Underlying binary min-heap stored in a {!Dynarray.t}. *)
  type 'a t = 'a E.t Dynarray.t

  (** Element type alias. *)
  type 'a elt = 'a E.t

  (** Strict min-priority predicate ([E.compare a b < 0]).
      @param a First element.
      @param b Second element.
      @return [true] iff [a] strictly precedes [b]. *)
  let higher (a : 'a elt) (b : 'a elt) : bool =
    E.compare a b < 0

  (** Creates an empty priority queue.
      @return Fresh empty priority queue. *)
  let create () : 'a t =
    Dynarray.create ()

  (** Returns the number of elements in [q].
      @param q Priority queue.
      @return Element count. *)
  let length (q : 'a t) : int =
    Dynarray.length q

  (** Tests whether [q] is empty.
      @param q Priority queue.
      @return [true] iff [length q = 0]. *)
  let is_empty (q : 'a t) : bool =
    Dynarray.is_empty q

  (** Inserts [x] into [q] in amortized [O(log n)] time.
      @param q Target priority queue.
      @param x Element to insert. *)
  let add (q : 'a t) (x : 'a elt) : unit =
    let idx = Dynarray.length q in
    Dynarray.add_last q x;
    heap_sift_up higher q idx

  (** Inserts all elements yielded by [iter_fn] over [c] into [q].
      @param q Target priority queue.
      @param iter_fn Higher-order iterator.
      @param c Source collection. *)
  let add_iter (q : 'a t) (iter_fn : ('a elt -> unit) -> 'c -> unit) (c : 'c) : unit =
    iter_fn (fun x -> add q x) c

  (** Returns [Some min] in [O(1)] time, or [None] when empty.
      @param q Priority queue.
      @return Optional minimal element. *)
  let min_elt (q : 'a t) : 'a elt option =
    if Dynarray.is_empty q then None else Some (Dynarray.get q 0)

  (** Returns a minimal element in [O(1)] time, raising [Invalid_argument] if empty.
      @param q Priority queue.
      @return Minimal element. *)
  let get_min_elt (q : 'a t) : 'a elt =
    if Dynarray.is_empty q then
      invalid_arg "Pqueue.get_min_elt: empty priority queue"
    else
      Dynarray.get q 0

  (** Removes and returns [Some min] in [O(log n)] time, or [None] when empty.
      @param q Target priority queue.
      @return Optional removed minimal element. *)
  let pop_min (q : 'a t) : 'a elt option =
    heap_pop_root higher q

  (** Removes a minimal element if non-empty; no-op when empty.
      @param q Target priority queue. *)
  let remove_min (q : 'a t) : unit =
    ignore (heap_pop_root higher q)

  (** Removes all elements from [q].
      @param q Target priority queue. *)
  let clear (q : 'a t) : unit =
    Dynarray.clear q

  (** Returns an independent shallow copy of [q].
      @param q Source priority queue.
      @return Fresh priority queue copy. *)
  let copy (q : 'a t) : 'a t =
    Dynarray.copy q

  (** Builds a priority queue from array [a] in [O(n)] time.
      @param a Source array.
      @return Fresh priority queue. *)
  let of_array (a : 'a elt array) : 'a t =
    let q = Dynarray.of_array a in
    heapify_in_place higher q;
    q

  (** Builds a priority queue from list [l] in [O(n)] time.
      @param l Source list.
      @return Fresh priority queue. *)
  let of_list (l : 'a elt list) : 'a t =
    let q = Dynarray.of_list l in
    heapify_in_place higher q;
    q

  (** Builds a priority queue from [iter_fn] over [c] in [O(n)] heapification time.
      @param iter_fn Higher-order iterator.
      @param c Source collection.
      @return Fresh priority queue. *)
  let of_iter (iter_fn : ('a elt -> unit) -> 'c -> unit) (c : 'c) : 'a t =
    let q = Dynarray.create () in
    Dynarray.append_iter q iter_fn c;
    heapify_in_place higher q;
    q

  (** Iterates [f] over [q] in unspecified heap order.
      @param f Element callback.
      @param q Source priority queue. *)
  let iter_unordered (f : 'a elt -> unit) (q : 'a t) : unit =
    Dynarray.iter f q

  (** Folds [f] over [q] in unspecified heap order.
      @param f Accumulator step.
      @param acc Initial accumulator.
      @param q Source priority queue.
      @return Final accumulator. *)
  let fold_unordered (f : 'acc -> 'a elt -> 'acc) (acc : 'acc) (q : 'a t) : 'acc =
    Dynarray.fold_left f acc q
end

(** Polymorphic maximum priority queue implementation over [E]. *)
module MakeMaxPoly (E : PolyType) = struct
  (** Underlying binary max-heap stored in a {!Dynarray.t}. *)
  type 'a t = 'a E.t Dynarray.t

  (** Element type alias. *)
  type 'a elt = 'a E.t

  (** Strict max-priority predicate ([E.compare a b > 0]).
      @param a First element.
      @param b Second element.
      @return [true] iff [a] is strictly greater than [b]. *)
  let higher (a : 'a elt) (b : 'a elt) : bool =
    E.compare a b > 0

  (** Creates an empty priority queue.
      @return Fresh empty priority queue. *)
  let create () : 'a t =
    Dynarray.create ()

  (** Returns the number of elements in [q].
      @param q Priority queue.
      @return Element count. *)
  let length (q : 'a t) : int =
    Dynarray.length q

  (** Tests whether [q] is empty.
      @param q Priority queue.
      @return [true] iff [length q = 0]. *)
  let is_empty (q : 'a t) : bool =
    Dynarray.is_empty q

  (** Inserts [x] into [q] in amortized [O(log n)] time.
      @param q Target priority queue.
      @param x Element to insert. *)
  let add (q : 'a t) (x : 'a elt) : unit =
    let idx = Dynarray.length q in
    Dynarray.add_last q x;
    heap_sift_up higher q idx

  (** Inserts all elements yielded by [iter_fn] over [c] into [q].
      @param q Target priority queue.
      @param iter_fn Higher-order iterator.
      @param c Source collection. *)
  let add_iter (q : 'a t) (iter_fn : ('a elt -> unit) -> 'c -> unit) (c : 'c) : unit =
    iter_fn (fun x -> add q x) c

  (** Returns [Some max] in [O(1)] time, or [None] when empty.
      @param q Priority queue.
      @return Optional maximal element. *)
  let max_elt (q : 'a t) : 'a elt option =
    if Dynarray.is_empty q then None else Some (Dynarray.get q 0)

  (** Returns a maximal element in [O(1)] time, raising [Invalid_argument] if empty.
      @param q Priority queue.
      @return Maximal element. *)
  let get_max_elt (q : 'a t) : 'a elt =
    if Dynarray.is_empty q then
      invalid_arg "Pqueue.get_max_elt: empty priority queue"
    else
      Dynarray.get q 0

  (** Removes and returns [Some max] in [O(log n)] time, or [None] when empty.
      @param q Target priority queue.
      @return Optional removed maximal element. *)
  let pop_max (q : 'a t) : 'a elt option =
    heap_pop_root higher q

  (** Removes a maximal element if non-empty; no-op when empty.
      @param q Target priority queue. *)
  let remove_max (q : 'a t) : unit =
    ignore (heap_pop_root higher q)

  (** Removes all elements from [q].
      @param q Target priority queue. *)
  let clear (q : 'a t) : unit =
    Dynarray.clear q

  (** Returns an independent shallow copy of [q].
      @param q Source priority queue.
      @return Fresh priority queue copy. *)
  let copy (q : 'a t) : 'a t =
    Dynarray.copy q

  (** Builds a priority queue from array [a] in [O(n)] time.
      @param a Source array.
      @return Fresh priority queue. *)
  let of_array (a : 'a elt array) : 'a t =
    let q = Dynarray.of_array a in
    heapify_in_place higher q;
    q

  (** Builds a priority queue from list [l] in [O(n)] time.
      @param l Source list.
      @return Fresh priority queue. *)
  let of_list (l : 'a elt list) : 'a t =
    let q = Dynarray.of_list l in
    heapify_in_place higher q;
    q

  (** Builds a priority queue from [iter_fn] over [c] in [O(n)] heapification time.
      @param iter_fn Higher-order iterator.
      @param c Source collection.
      @return Fresh priority queue. *)
  let of_iter (iter_fn : ('a elt -> unit) -> 'c -> unit) (c : 'c) : 'a t =
    let q = Dynarray.create () in
    Dynarray.append_iter q iter_fn c;
    heapify_in_place higher q;
    q

  (** Iterates [f] over [q] in unspecified heap order.
      @param f Element callback.
      @param q Source priority queue. *)
  let iter_unordered (f : 'a elt -> unit) (q : 'a t) : unit =
    Dynarray.iter f q

  (** Folds [f] over [q] in unspecified heap order.
      @param f Accumulator step.
      @param acc Initial accumulator.
      @param q Source priority queue.
      @return Final accumulator. *)
  let fold_unordered (f : 'acc -> 'a elt -> 'acc) (acc : 'acc) (q : 'a t) : 'acc =
    Dynarray.fold_left f acc q
end

(** Monomorphic minimum priority queue implementation over [E]. *)
module MakeMin (E : OrderedType) = struct
  (** Underlying binary min-heap stored in a {!Dynarray.t}. *)
  type t = E.t Dynarray.t

  (** Element type alias. *)
  type elt = E.t

  (** Strict min-priority predicate ([E.compare a b < 0]).
      @param a First element.
      @param b Second element.
      @return [true] iff [a] strictly precedes [b]. *)
  let higher (a : elt) (b : elt) : bool =
    E.compare a b < 0

  (** Creates an empty priority queue.
      @return Fresh empty priority queue. *)
  let create () : t =
    Dynarray.create ()

  (** Returns the number of elements in [q].
      @param q Priority queue.
      @return Element count. *)
  let length (q : t) : int =
    Dynarray.length q

  (** Tests whether [q] is empty.
      @param q Priority queue.
      @return [true] iff [length q = 0]. *)
  let is_empty (q : t) : bool =
    Dynarray.is_empty q

  (** Inserts [x] into [q] in amortized [O(log n)] time.
      @param q Target priority queue.
      @param x Element to insert. *)
  let add (q : t) (x : elt) : unit =
    let idx = Dynarray.length q in
    Dynarray.add_last q x;
    heap_sift_up higher q idx

  (** Inserts all elements yielded by [iter_fn] over [c] into [q].
      @param q Target priority queue.
      @param iter_fn Higher-order iterator.
      @param c Source collection. *)
  let add_iter (q : t) (iter_fn : (elt -> unit) -> 'c -> unit) (c : 'c) : unit =
    iter_fn (fun x -> add q x) c

  (** Returns [Some min] in [O(1)] time, or [None] when empty.
      @param q Priority queue.
      @return Optional minimal element. *)
  let min_elt (q : t) : elt option =
    if Dynarray.is_empty q then None else Some (Dynarray.get q 0)

  (** Returns a minimal element in [O(1)] time, raising [Invalid_argument] if empty.
      @param q Priority queue.
      @return Minimal element. *)
  let get_min_elt (q : t) : elt =
    if Dynarray.is_empty q then
      invalid_arg "Pqueue.get_min_elt: empty priority queue"
    else
      Dynarray.get q 0

  (** Removes and returns [Some min] in [O(log n)] time, or [None] when empty.
      @param q Target priority queue.
      @return Optional removed minimal element. *)
  let pop_min (q : t) : elt option =
    heap_pop_root higher q

  (** Removes a minimal element if non-empty; no-op when empty.
      @param q Target priority queue. *)
  let remove_min (q : t) : unit =
    ignore (heap_pop_root higher q)

  (** Removes all elements from [q].
      @param q Target priority queue. *)
  let clear (q : t) : unit =
    Dynarray.clear q

  (** Returns an independent shallow copy of [q].
      @param q Source priority queue.
      @return Fresh priority queue copy. *)
  let copy (q : t) : t =
    Dynarray.copy q

  (** Builds a priority queue from array [a] in [O(n)] time.
      @param a Source array.
      @return Fresh priority queue. *)
  let of_array (a : elt array) : t =
    let q = Dynarray.of_array a in
    heapify_in_place higher q;
    q

  (** Builds a priority queue from list [l] in [O(n)] time.
      @param l Source list.
      @return Fresh priority queue. *)
  let of_list (l : elt list) : t =
    let q = Dynarray.of_list l in
    heapify_in_place higher q;
    q

  (** Builds a priority queue from [iter_fn] over [c] in [O(n)] heapification time.
      @param iter_fn Higher-order iterator.
      @param c Source collection.
      @return Fresh priority queue. *)
  let of_iter (iter_fn : (elt -> unit) -> 'c -> unit) (c : 'c) : t =
    let q = Dynarray.create () in
    Dynarray.append_iter q iter_fn c;
    heapify_in_place higher q;
    q

  (** Iterates [f] over [q] in unspecified heap order.
      @param f Element callback.
      @param q Source priority queue. *)
  let iter_unordered (f : elt -> unit) (q : t) : unit =
    Dynarray.iter f q

  (** Folds [f] over [q] in unspecified heap order.
      @param f Accumulator step.
      @param acc Initial accumulator.
      @param q Source priority queue.
      @return Final accumulator. *)
  let fold_unordered (f : 'acc -> elt -> 'acc) (acc : 'acc) (q : t) : 'acc =
    Dynarray.fold_left f acc q
end

(** Monomorphic maximum priority queue implementation over [E]. *)
module MakeMax (E : OrderedType) = struct
  (** Underlying binary max-heap stored in a {!Dynarray.t}. *)
  type t = E.t Dynarray.t

  (** Element type alias. *)
  type elt = E.t

  (** Strict max-priority predicate ([E.compare a b > 0]).
      @param a First element.
      @param b Second element.
      @return [true] iff [a] is strictly greater than [b]. *)
  let higher (a : elt) (b : elt) : bool =
    E.compare a b > 0

  (** Creates an empty priority queue.
      @return Fresh empty priority queue. *)
  let create () : t =
    Dynarray.create ()

  (** Returns the number of elements in [q].
      @param q Priority queue.
      @return Element count. *)
  let length (q : t) : int =
    Dynarray.length q

  (** Tests whether [q] is empty.
      @param q Priority queue.
      @return [true] iff [length q = 0]. *)
  let is_empty (q : t) : bool =
    Dynarray.is_empty q

  (** Inserts [x] into [q] in amortized [O(log n)] time.
      @param q Target priority queue.
      @param x Element to insert. *)
  let add (q : t) (x : elt) : unit =
    let idx = Dynarray.length q in
    Dynarray.add_last q x;
    heap_sift_up higher q idx

  (** Inserts all elements yielded by [iter_fn] over [c] into [q].
      @param q Target priority queue.
      @param iter_fn Higher-order iterator.
      @param c Source collection. *)
  let add_iter (q : t) (iter_fn : (elt -> unit) -> 'c -> unit) (c : 'c) : unit =
    iter_fn (fun x -> add q x) c

  (** Returns [Some max] in [O(1)] time, or [None] when empty.
      @param q Priority queue.
      @return Optional maximal element. *)
  let max_elt (q : t) : elt option =
    if Dynarray.is_empty q then None else Some (Dynarray.get q 0)

  (** Returns a maximal element in [O(1)] time, raising [Invalid_argument] if empty.
      @param q Priority queue.
      @return Maximal element. *)
  let get_max_elt (q : t) : elt =
    if Dynarray.is_empty q then
      invalid_arg "Pqueue.get_max_elt: empty priority queue"
    else
      Dynarray.get q 0

  (** Removes and returns [Some max] in [O(log n)] time, or [None] when empty.
      @param q Target priority queue.
      @return Optional removed maximal element. *)
  let pop_max (q : t) : elt option =
    heap_pop_root higher q

  (** Removes a maximal element if non-empty; no-op when empty.
      @param q Target priority queue. *)
  let remove_max (q : t) : unit =
    ignore (heap_pop_root higher q)

  (** Removes all elements from [q].
      @param q Target priority queue. *)
  let clear (q : t) : unit =
    Dynarray.clear q

  (** Returns an independent shallow copy of [q].
      @param q Source priority queue.
      @return Fresh priority queue copy. *)
  let copy (q : t) : t =
    Dynarray.copy q

  (** Builds a priority queue from array [a] in [O(n)] time.
      @param a Source array.
      @return Fresh priority queue. *)
  let of_array (a : elt array) : t =
    let q = Dynarray.of_array a in
    heapify_in_place higher q;
    q

  (** Builds a priority queue from list [l] in [O(n)] time.
      @param l Source list.
      @return Fresh priority queue. *)
  let of_list (l : elt list) : t =
    let q = Dynarray.of_list l in
    heapify_in_place higher q;
    q

  (** Builds a priority queue from [iter_fn] over [c] in [O(n)] heapification time.
      @param iter_fn Higher-order iterator.
      @param c Source collection.
      @return Fresh priority queue. *)
  let of_iter (iter_fn : (elt -> unit) -> 'c -> unit) (c : 'c) : t =
    let q = Dynarray.create () in
    Dynarray.append_iter q iter_fn c;
    heapify_in_place higher q;
    q

  (** Iterates [f] over [q] in unspecified heap order.
      @param f Element callback.
      @param q Source priority queue. *)
  let iter_unordered (f : elt -> unit) (q : t) : unit =
    Dynarray.iter f q

  (** Folds [f] over [q] in unspecified heap order.
      @param f Accumulator step.
      @param acc Initial accumulator.
      @param q Source priority queue.
      @return Final accumulator. *)
  let fold_unordered (f : 'acc -> elt -> 'acc) (acc : 'acc) (q : t) : 'acc =
    Dynarray.fold_left f acc q
end
