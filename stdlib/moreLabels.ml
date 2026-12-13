(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [MoreLabels] — labeled-argument
    adapters over {!Hashtbl}, {!Map}, and {!Set}. *)

(** Labeled mutable hash tables delegating directly to {!Stdlib.Hashtbl}. *)
module Hashtbl = struct
  (** Polymorphic mutable hash table alias. *)
  type ('a, 'b) t = ('a, 'b) Hashtbl.t

  (** Bucket distribution diagnostics record alias. *)
  type statistics = [ `Hashtbl_statistics of int ] = {
    num_bindings : int;
    num_buckets : int;
    max_bucket_length : int;
    bucket_histogram : int array;
  }

  (** Zero-cost projection from {!Stdlib.Hashtbl.statistics} to {!statistics}. *)
  external of_stats : Hashtbl.statistics -> statistics = "%identity"

  let create = Hashtbl.create
  let clear = Hashtbl.clear
  let reset = Hashtbl.reset
  let copy = Hashtbl.copy
  let add tbl ~key ~data = Hashtbl.add tbl key data
  let remove = Hashtbl.remove
  let find_and_remove = Hashtbl.find_and_remove
  let find = Hashtbl.find
  let find_opt = Hashtbl.find_opt
  let find_all = Hashtbl.find_all
  let replace tbl ~key ~data = Hashtbl.replace tbl key data
  let find_and_replace tbl ~key ~data = Hashtbl.find_and_replace tbl key data
  let mem = Hashtbl.mem
  let iter ~f tbl = Hashtbl.iter (fun key data -> f ~key ~data) tbl
  let filter_map_inplace ~f tbl = Hashtbl.filter_map_inplace (fun key data -> f ~key ~data) tbl
  let fold ~f tbl ~init = Hashtbl.fold (fun key data acc -> f ~key ~data acc) tbl init
  let length = Hashtbl.length
  let randomize = Hashtbl.randomize
  let is_randomized = Hashtbl.is_randomized
  let rebuild = Hashtbl.rebuild
  let stats tbl = of_stats (Hashtbl.stats tbl)
  let to_seq = Hashtbl.to_seq
  let to_seq_keys = Hashtbl.to_seq_keys
  let to_seq_values = Hashtbl.to_seq_values
  let add_seq = Hashtbl.add_seq
  let replace_seq = Hashtbl.replace_seq
  let of_seq = Hashtbl.of_seq
  let hash = Hashtbl.hash
  let seeded_hash = Hashtbl.seeded_hash
  let hash_param = Hashtbl.hash_param
  let seeded_hash_param = Hashtbl.seeded_hash_param

  module type HashedType = sig
    type t
    val equal : t -> t -> bool
    val hash : t -> int
  end

  module type S = sig
    type key
    type 'a t = [ `Hashtbl_mono_t of 'a option ]
    val create : int -> 'a t
    val clear : 'a t -> unit
    val reset : 'a t -> unit
    val copy : 'a t -> 'a t
    val add : 'a t -> key:key -> data:'a -> unit
    val remove : 'a t -> key -> unit
    val find_and_remove : 'a t -> key -> 'a option
    val find : 'a t -> key -> 'a
    val find_opt : 'a t -> key -> 'a option
    val find_all : 'a t -> key -> 'a list
    val replace : 'a t -> key:key -> data:'a -> unit
    val find_and_replace : 'a t -> key:key -> data:'a -> 'a option
    val mem : 'a t -> key -> bool
    val iter : f:(key:key -> data:'a -> unit) -> 'a t -> unit
    val filter_map_inplace : f:(key:key -> data:'a -> 'a option) -> 'a t -> unit
    val fold : f:(key:key -> data:'a -> 'acc -> 'acc) -> 'a t -> init:'acc -> 'acc
    val length : 'a t -> int
    val stats : 'a t -> statistics
    val to_seq : 'a t -> (key * 'a) Seq.t
    val to_seq_keys : 'a t -> key Seq.t
    val to_seq_values : 'a t -> 'a Seq.t
    val add_seq : 'a t -> (key * 'a) Seq.t -> unit
    val replace_seq : 'a t -> (key * 'a) Seq.t -> unit
    val of_seq : (key * 'a) Seq.t -> 'a t
  end

  module Make (H : HashedType) : S with type key = H.t = struct
    module B = Hashtbl.Make (H)
    type key = B.key
    type 'a t = 'a B.t
    let create = B.create
    let clear = B.clear
    let reset = B.reset
    let copy = B.copy
    let add tbl ~key ~data = B.add tbl key data
    let remove = B.remove
    let find_and_remove = B.find_and_remove
    let find = B.find
    let find_opt = B.find_opt
    let find_all = B.find_all
    let replace tbl ~key ~data = B.replace tbl key data
    let find_and_replace tbl ~key ~data = B.find_and_replace tbl key data
    let mem = B.mem
    let iter ~f tbl = B.iter (fun key data -> f ~key ~data) tbl
    let filter_map_inplace ~f tbl = B.filter_map_inplace (fun key data -> f ~key ~data) tbl
    let fold ~f tbl ~init = B.fold (fun key data acc -> f ~key ~data acc) tbl init
    let length = B.length
    let stats tbl = of_stats (B.stats tbl)
    let to_seq = B.to_seq
    let to_seq_keys = B.to_seq_keys
    let to_seq_values = B.to_seq_values
    let add_seq = B.add_seq
    let replace_seq = B.replace_seq
    let of_seq = B.of_seq
  end

  module type SeededHashedType = sig
    type t
    val equal : t -> t -> bool
    val seeded_hash : int -> t -> int
  end

  module type SeededS = sig
    type key
    type 'a t = [ `Hashtbl_mono_t of 'a option ]
    val create : ?random:bool -> int -> 'a t
    val clear : 'a t -> unit
    val reset : 'a t -> unit
    val copy : 'a t -> 'a t
    val add : 'a t -> key:key -> data:'a -> unit
    val remove : 'a t -> key -> unit
    val find_and_remove : 'a t -> key -> 'a option
    val find : 'a t -> key -> 'a
    val find_opt : 'a t -> key -> 'a option
    val find_all : 'a t -> key -> 'a list
    val replace : 'a t -> key:key -> data:'a -> unit
    val find_and_replace : 'a t -> key:key -> data:'a -> 'a option
    val mem : 'a t -> key -> bool
    val iter : f:(key:key -> data:'a -> unit) -> 'a t -> unit
    val filter_map_inplace : f:(key:key -> data:'a -> 'a option) -> 'a t -> unit
    val fold : f:(key:key -> data:'a -> 'acc -> 'acc) -> 'a t -> init:'acc -> 'acc
    val length : 'a t -> int
    val stats : 'a t -> statistics
    val to_seq : 'a t -> (key * 'a) Seq.t
    val to_seq_keys : 'a t -> key Seq.t
    val to_seq_values : 'a t -> 'a Seq.t
    val add_seq : 'a t -> (key * 'a) Seq.t -> unit
    val replace_seq : 'a t -> (key * 'a) Seq.t -> unit
    val of_seq : (key * 'a) Seq.t -> 'a t
  end

  module MakeSeeded (H : SeededHashedType) : SeededS with type key = H.t = struct
    module B = Hashtbl.MakeSeeded (H)
    type key = B.key
    type 'a t = 'a B.t
    let create = B.create
    let clear = B.clear
    let reset = B.reset
    let copy = B.copy
    let add tbl ~key ~data = B.add tbl key data
    let remove = B.remove
    let find_and_remove = B.find_and_remove
    let find = B.find
    let find_opt = B.find_opt
    let find_all = B.find_all
    let replace tbl ~key ~data = B.replace tbl key data
    let find_and_replace tbl ~key ~data = B.find_and_replace tbl key data
    let mem = B.mem
    let iter ~f tbl = B.iter (fun key data -> f ~key ~data) tbl
    let filter_map_inplace ~f tbl = B.filter_map_inplace (fun key data -> f ~key ~data) tbl
    let fold ~f tbl ~init = B.fold (fun key data acc -> f ~key ~data acc) tbl init
    let length = B.length
    let stats tbl = of_stats (B.stats tbl)
    let to_seq = B.to_seq
    let to_seq_keys = B.to_seq_keys
    let to_seq_values = B.to_seq_values
    let add_seq = B.add_seq
    let replace_seq = B.replace_seq
    let of_seq = B.of_seq
  end
end

(** Labeled persistent AVL maps delegating directly to {!Stdlib.Map}. *)
module Map = struct
  module type OrderedType = sig
    type t
    val compare : t -> t -> int
  end

  module type S = sig
    type key
    type +'a t = [ `Map_t of 'a option ]
    val empty : 'a t
    val is_empty : 'a t -> bool
    val is_singleton : 'a t -> bool
    val mem : key -> 'a t -> bool
    val add : key:key -> data:'a -> 'a t -> 'a t
    val update : key:key -> f:('a option -> 'a option) -> 'a t -> 'a t
    val singleton : key -> 'a -> 'a t
    val remove : key -> 'a t -> 'a t
    val merge : f:(key -> 'a option -> 'b option -> 'c option) -> 'a t -> 'b t -> 'c t
    val union : f:(key -> 'a -> 'a -> 'a option) -> 'a t -> 'a t -> 'a t
    val cardinal : 'a t -> int
    val bindings : 'a t -> (key * 'a) list
    val min_binding : 'a t -> key * 'a
    val min_binding_opt : 'a t -> (key * 'a) option
    val max_binding : 'a t -> key * 'a
    val max_binding_opt : 'a t -> (key * 'a) option
    val choose : 'a t -> key * 'a
    val choose_opt : 'a t -> (key * 'a) option
    val find : key -> 'a t -> 'a
    val find_opt : key -> 'a t -> 'a option
    val find_first : f:(key -> bool) -> 'a t -> key * 'a
    val find_first_opt : f:(key -> bool) -> 'a t -> (key * 'a) option
    val find_last : f:(key -> bool) -> 'a t -> key * 'a
    val find_last_opt : f:(key -> bool) -> 'a t -> (key * 'a) option
    val iter : f:(key:key -> data:'a -> unit) -> 'a t -> unit
    val fold : f:(key:key -> data:'a -> 'acc -> 'acc) -> 'a t -> init:'acc -> 'acc
    val map : f:('a -> 'b) -> 'a t -> 'b t
    val mapi : f:(key -> 'a -> 'b) -> 'a t -> 'b t
    val filter : f:(key -> 'a -> bool) -> 'a t -> 'a t
    val filter_map : f:(key -> 'a -> 'b option) -> 'a t -> 'b t
    val partition : f:(key -> 'a -> bool) -> 'a t -> 'a t * 'a t
    val split : key -> 'a t -> 'a t * 'a option * 'a t
    val for_all : f:(key -> 'a -> bool) -> 'a t -> bool
    val exists : f:(key -> 'a -> bool) -> 'a t -> bool
    val compare : cmp:('a -> 'a -> int) -> 'a t -> 'a t -> int
    val equal : cmp:('a -> 'a -> bool) -> 'a t -> 'a t -> bool
    val add_to_list : key:key -> data:'a -> 'a list t -> 'a list t
    val to_list : 'a t -> (key * 'a) list
    val of_list : (key * 'a) list -> 'a t
    val to_seq : 'a t -> (key * 'a) Seq.t
    val to_rev_seq : 'a t -> (key * 'a) Seq.t
    val to_seq_from : key -> 'a t -> (key * 'a) Seq.t
    val add_seq : (key * 'a) Seq.t -> 'a t -> 'a t
    val of_seq : (key * 'a) Seq.t -> 'a t
  end

  module Make (Ord : OrderedType) : S with type key = Ord.t = struct
    module B = Map.Make (Ord)
    type key = B.key
    type +'a t = 'a B.t
    let empty = B.empty
    let is_empty = B.is_empty
    let is_singleton = B.is_singleton
    let mem = B.mem
    let add ~key ~data m = B.add key data m
    let update ~key ~f m = B.update key f m
    let singleton = B.singleton
    let remove = B.remove
    let merge ~f m1 m2 = B.merge f m1 m2
    let union ~f m1 m2 = B.union f m1 m2
    let cardinal = B.cardinal
    let bindings = B.bindings
    let min_binding = B.min_binding
    let min_binding_opt = B.min_binding_opt
    let max_binding = B.max_binding
    let max_binding_opt = B.max_binding_opt
    let choose = B.choose
    let choose_opt = B.choose_opt
    let find = B.find
    let find_opt = B.find_opt
    let find_first ~f m = B.find_first f m
    let find_first_opt ~f m = B.find_first_opt f m
    let find_last ~f m = B.find_last f m
    let find_last_opt ~f m = B.find_last_opt f m
    let iter ~f m = B.iter (fun key data -> f ~key ~data) m
    let fold ~f m ~init = B.fold (fun key data acc -> f ~key ~data acc) m init
    let map ~f m = B.map f m
    let mapi ~f m = B.mapi f m
    let filter ~f m = B.filter f m
    let filter_map ~f m = B.filter_map f m
    let partition ~f m = B.partition f m
    let split = B.split
    let for_all ~f m = B.for_all f m
    let exists ~f m = B.exists f m
    let compare ~cmp m1 m2 = B.compare cmp m1 m2
    let equal ~cmp m1 m2 = B.equal cmp m1 m2
    let add_to_list ~key ~data m = B.add_to_list key data m
    let to_list = B.to_list
    let of_list = B.of_list
    let to_seq = B.to_seq
    let to_rev_seq = B.to_rev_seq
    let to_seq_from = B.to_seq_from
    let add_seq = B.add_seq
    let of_seq = B.of_seq
  end
end

(** Labeled persistent AVL sets delegating directly to {!Stdlib.Set}. *)
module Set = struct
  module type OrderedType = sig
    type t
    val compare : t -> t -> int
  end

  module type S = sig
    type elt
    type t
    val empty : t
    val is_empty : t -> bool
    val is_singleton : t -> bool
    val mem : elt -> t -> bool
    val add : elt -> t -> t
    val singleton : elt -> t
    val remove : elt -> t -> t
    val union : t -> t -> t
    val inter : t -> t -> t
    val disjoint : t -> t -> bool
    val diff : t -> t -> t
    val compare : t -> t -> int
    val equal : t -> t -> bool
    val subset : t -> t -> bool
    val iter : f:(elt -> unit) -> t -> unit
    val map : f:(elt -> elt) -> t -> t
    val fold : f:(elt -> 'acc -> 'acc) -> t -> init:'acc -> 'acc
    val for_all : f:(elt -> bool) -> t -> bool
    val exists : f:(elt -> bool) -> t -> bool
    val filter : f:(elt -> bool) -> t -> t
    val filter_map : f:(elt -> elt option) -> t -> t
    val partition : f:(elt -> bool) -> t -> t * t
    val cardinal : t -> int
    val elements : t -> elt list
    val min_elt : t -> elt
    val min_elt_opt : t -> elt option
    val max_elt : t -> elt
    val max_elt_opt : t -> elt option
    val choose : t -> elt
    val choose_opt : t -> elt option
    val split : elt -> t -> t * bool * t
    val find : elt -> t -> elt
    val find_opt : elt -> t -> elt option
    val find_first : f:(elt -> bool) -> t -> elt
    val find_first_opt : f:(elt -> bool) -> t -> elt option
    val find_last : f:(elt -> bool) -> t -> elt
    val find_last_opt : f:(elt -> bool) -> t -> elt option
    val of_list : elt list -> t
    val to_list : t -> elt list
    val to_seq_from : elt -> t -> elt Seq.t
    val to_seq : t -> elt Seq.t
    val to_rev_seq : t -> elt Seq.t
    val add_seq : elt Seq.t -> t -> t
    val of_seq : elt Seq.t -> t
  end

  module Make (Ord : OrderedType) : S with type elt = Ord.t = struct
    module B = Set.Make (Ord)
    type elt = B.elt
    type t = B.t
    let empty = B.empty
    let is_empty = B.is_empty
    let is_singleton = B.is_singleton
    let mem = B.mem
    let add = B.add
    let singleton = B.singleton
    let remove = B.remove
    let union = B.union
    let inter = B.inter
    let disjoint = B.disjoint
    let diff = B.diff
    let compare = B.compare
    let equal = B.equal
    let subset = B.subset
    let iter ~f s = B.iter f s
    let map ~f s = B.map f s
    let fold ~f s ~init = B.fold f s init
    let for_all ~f s = B.for_all f s
    let exists ~f s = B.exists f s
    let filter ~f s = B.filter f s
    let filter_map ~f s = B.filter_map f s
    let partition ~f s = B.partition f s
    let cardinal = B.cardinal
    let elements = B.elements
    let min_elt = B.min_elt
    let min_elt_opt = B.min_elt_opt
    let max_elt = B.max_elt
    let max_elt_opt = B.max_elt_opt
    let choose = B.choose
    let choose_opt = B.choose_opt
    let split = B.split
    let find = B.find
    let find_opt = B.find_opt
    let find_first ~f s = B.find_first f s
    let find_first_opt ~f s = B.find_first_opt f s
    let find_last ~f s = B.find_last f s
    let find_last_opt ~f s = B.find_last_opt f s
    let of_list = B.of_list
    let to_list = B.to_list
    let to_seq_from = B.to_seq_from
    let to_seq = B.to_seq
    let to_rev_seq = B.to_rev_seq
    let add_seq = B.add_seq
    let of_seq = B.of_seq
  end
end
