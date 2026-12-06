(** Clean-room conformance suite: single-block inline-record `Hashtbl`, `Make`/`MakeSeeded`, `Queue`, and `List.init` parity. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/09-stdlib-and-system-libraries.md#core-primitives-and-two-way-string-algorithms
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

(** Instrumented key record for functorial [Hashtbl.Make] and [Hashtbl.MakeSeeded] tests. *)
type tracked_key = {
  id : int; (** Logical key identifier compared by custom [equal]. *)
  label : string; (** Witness tag verifying key-slot update semantics on [replace]. *)
}

(** Counter tracking custom [HashedType.equal] invocations. *)
let make_eq_calls : int ref = ref 0

(** Counter tracking custom [HashedType.hash] invocations. *)
let make_hash_calls : int ref = ref 0

(** Counter tracking custom [SeededHashedType.equal] invocations. *)
let seeded_eq_calls : int ref = ref 0

(** Counter tracking custom [SeededHashedType.seeded_hash] invocations. *)
let seeded_hash_calls : int ref = ref 0

(** Custom unseeded [HashedType] forcing multi-node bucket collisions modulo 8. *)
module TrackedHash = struct
  (** Key type. *)
  type t = tracked_key

  (** Compares keys by [id] while recording invocation count.
      @param a First key.
      @param b Second key.
      @return [true] iff [a.id = b.id]. *)
  let equal (a : t) (b : t) : bool =
    incr make_eq_calls;
    a.id = b.id

  (** Hashes keys into 8 buckets to exercise 1st, 2nd, and deeper chain probes.
      @param k Key to hash.
      @return Bucket hash in [0 .. 7]. *)
  let hash (k : t) : int =
    incr make_hash_calls;
    k.id land 7
end

(** Custom seeded [SeededHashedType] mixing per-table seed with [id]. *)
module TrackedSeededHash = struct
  (** Key type. *)
  type t = tracked_key

  (** Compares keys by [id] while recording invocation count.
      @param a First key.
      @param b Second key.
      @return [true] iff [a.id = b.id]. *)
  let equal (a : t) (b : t) : bool =
    incr seeded_eq_calls;
    a.id = b.id

  (** Mixes [seed] and [k.id] while recording invocation count.
      @param seed Per-table seed.
      @param k Key to hash.
      @return Non-negative mixed hash. *)
  let seeded_hash (seed : int) (k : t) : int =
    incr seeded_hash_calls;
    ((seed * 31) lxor (k.id * 17)) land 0x3fffffff
end

(** Unseeded functorial hash table under test. *)
module TblMake = Hashtbl.Make (TrackedHash)

(** Seeded functorial hash table under test. *)
module TblSeeded = Hashtbl.MakeSeeded (TrackedSeededHash)

(** Ordered integer key module for [Map.Make] and [Set.Make]. *)
module IntOrd = struct
  (** Key type. *)
  type t = int

  (** Total-order integer comparator.
      @param a First integer.
      @param b Second integer.
      @return Signed comparison result. *)
  let compare (a : int) (b : int) : int = Int.compare a b
end

(** Ordered integer map instantiated via [Map.Make]. *)
module IntMap = Map.Make (IntOrd)

(** Ordered integer set instantiated via [Set.Make]. *)
module IntSet = Set.Make (IntOrd)

(** Formats an integer list as comma-separated text for deterministic oracle comparison.
    @param xs Integer list.
    @return Formatted string. *)
let format_ints (xs : int list) : string =
  String.concat "," (List.map string_of_int xs)

(** Exercises polymorphic [Hashtbl] shadowing, resize relinking across 4,000 entries,
    in-place [replace], head/middle [remove], [filter_map_inplace], [copy], and [stats]. *)
let test_polymorphic_hashtbl () : unit =
  let tbl : (int, int) Hashtbl.t = Hashtbl.create ~random:false 16 in
  (* Populate multi-key shadow chain on key 42 before and across multiple doublings. *)
  Hashtbl.add tbl 42 100;
  Hashtbl.add tbl 42 200;
  for i = 0 to 3_999 do
    Hashtbl.add tbl (i + 1_000) (i * 3)
  done;
  Hashtbl.add tbl 42 300;
  Hashtbl.add tbl 42 400;
  assert (Hashtbl.length tbl = 4_004);
  assert (Hashtbl.find tbl 42 = 400);
  assert (Hashtbl.find_opt tbl 42 = Some 400);
  assert (Hashtbl.find_opt tbl (-77) = None);
  let missed =
    try
      ignore (Hashtbl.find tbl (-77));
      false
    with Not_found -> true
  in
  assert missed;

  (* Verify exact newest-to-oldest shadow order survived multiple resize doublings. *)
  let shadows_before = Hashtbl.find_all tbl 42 in
  assert (shadows_before = [ 400; 300; 200; 100 ]);

  (* Verify all 4,000 bulk bindings remained intact across zero-alloc in-place resizes. *)
  let bulk_sum = ref 0 in
  for i = 0 to 3_999 do
    match Hashtbl.find_opt tbl (i + 1_000) with
    | Some v ->
        assert (v = i * 3);
        bulk_sum := !bulk_sum + v
    | None -> assert false
  done;
  assert (!bulk_sum = 3 * (3_999 * 4_000 / 2));

  (* Verify replace mutates ONLY the newest binding while leaving shadowed bindings intact. *)
  Hashtbl.replace tbl 42 450;
  assert (Hashtbl.length tbl = 4_004);
  assert (Hashtbl.find_all tbl 42 = [ 450; 300; 200; 100 ]);

  (* Verify copy isolation prior to destructive mutations on original. *)
  let cloned = Hashtbl.copy tbl in
  Hashtbl.remove tbl 42;
  assert (Hashtbl.find_all tbl 42 = [ 300; 200; 100 ]);
  assert (Hashtbl.find_all cloned 42 = [ 450; 300; 200; 100 ]);
  Hashtbl.replace cloned 42 999;
  assert (Hashtbl.find tbl 42 = 300);
  assert (Hashtbl.find cloned 42 = 999);

  (* Exercise head, middle, and tail chain removals on colliding string keys. *)
  let stbl : (string, int) Hashtbl.t = Hashtbl.create ~random:false 16 in
  for i = 1 to 40 do
    Hashtbl.add stbl ("k_" ^ string_of_int i) i
  done;
  (* Remove middle/head/tail entries across buckets and verify remaining ones. *)
  for i = 1 to 20 do
    Hashtbl.remove stbl ("k_" ^ string_of_int (i * 2))
  done;
  assert (Hashtbl.length stbl = 20);
  assert (Seq.length (Hashtbl.to_seq stbl) = 20);
  assert (Seq.length (Hashtbl.to_seq_keys stbl) = 20);
  assert (Seq.length (Hashtbl.to_seq_values stbl) = 20);
  let stbl_roundtrip = Hashtbl.of_seq (Hashtbl.to_seq stbl) in
  assert (Hashtbl.length stbl_roundtrip = 20);
  for i = 1 to 40 do
    let key = "k_" ^ string_of_int i in
    if i mod 2 = 0 then assert (not (Hashtbl.mem stbl key))
    else assert (Hashtbl.find stbl key = i)
  done;

  (* Exercise filter_map_inplace keeping odd entries doubled and dropping even entries. *)
  Hashtbl.filter_map_inplace
    (fun k v ->
      if k = 42 then
        if v = 200 then None else Some (v + 1)
      else if k mod 2 = 0 then None
      else Some (v * 2))
    tbl;
  assert (Hashtbl.find_all tbl 42 = [ 301; 101 ]);
  assert (Hashtbl.length tbl = 2_002);

  (* Verify stats invariants on filtered table. *)
  let st = Hashtbl.stats tbl in
  let bucket_total = Array.fold_left ( + ) 0 st.bucket_histogram in
  let weighted = ref 0 in
  Array.iteri (fun len count -> weighted := !weighted + (len * count)) st.bucket_histogram;
  assert (st.num_bindings = 2_002);
  assert (bucket_total = st.num_buckets);
  assert (!weighted = st.num_bindings);
  assert (Array.length st.bucket_histogram = st.max_bucket_length + 1);
  Printf.printf "poly_hashtbl: shadows=%s cloned_top=%d filtered_42=%s len=%d buckets=%d"
    (format_ints shadows_before)
    (Hashtbl.find cloned 42)
    (format_ints (Hashtbl.find_all tbl 42))
    st.num_bindings
    st.num_buckets;
  print_newline ()

(** Exercises [Hashtbl.Make] and [Hashtbl.MakeSeeded] with custom [equal]/[hash] counters,
    deep bucket collision chains, key-replacement semantics, and [stats] parity. *)
let test_functor_hashtbls () : unit =
  make_eq_calls := 0;
  make_hash_calls := 0;
  let mt : int TblMake.t = TblMake.create 16 in
  (* Insert 24 distinct keys colliding into buckets 0..7 (3 nodes per bucket: 1st, 2nd, 3rd probe!). *)
  for i = 0 to 23 do
    TblMake.add mt { id = i; label = "init_" ^ string_of_int i } (i * 10)
  done;
  assert (!make_hash_calls = 24);
  assert (!make_eq_calls = 0);

  (* Probe 1st node (id=16), 2nd node (id=8), 3rd node (id=0), and miss (id=96) in bucket 0. *)
  make_eq_calls := 0;
  make_hash_calls := 0;
  let v_first = TblMake.find mt { id = 16; label = "q" } in
  let eq_after_1st = !make_eq_calls in
  let v_second = TblMake.find mt { id = 8; label = "q" } in
  let eq_after_2nd = !make_eq_calls in
  let v_third = TblMake.find mt { id = 0; label = "q" } in
  let eq_after_3rd = !make_eq_calls in
  let v_miss = TblMake.find_opt mt { id = 96; label = "q" } in
  let eq_after_miss = !make_eq_calls in
  assert (v_first = 160 && v_second = 80 && v_third = 0 && v_miss = None);
  assert (!make_hash_calls = 4);
  assert (eq_after_1st = 1 && eq_after_2nd = 3 && eq_after_3rd = 6 && eq_after_miss = 9);

  (* Replace middle node (id=8) and verify both key label and value update in place. *)
  TblMake.add mt { id = 8; label = "shadow_top" } 888;
  TblMake.replace mt { id = 8; label = "replaced_top" } 999;
  assert (TblMake.find_all mt { id = 8; label = "q" } = [ 999; 80 ]);
  let top_label =
    TblMake.fold
      (fun k v acc -> if k.id = 8 && v = 999 then k.label else acc)
      mt ""
  in
  assert (top_label = "replaced_top");

  (* Remove middle chain node (id=8's newest, then id=8's older) and verify chain integrity. *)
  TblMake.remove mt { id = 8; label = "q" };
  assert (TblMake.find mt { id = 8; label = "q" } = 80);
  TblMake.remove mt { id = 8; label = "q" };
  assert (not (TblMake.mem mt { id = 8; label = "q" }));
  assert (TblMake.find mt { id = 16; label = "q" } = 160);
  assert (TblMake.find mt { id = 0; label = "q" } = 0);

  let mst = TblMake.stats mt in
  assert (Seq.length (TblMake.to_seq mt) = mst.num_bindings);
  assert (Seq.length (TblMake.to_seq_keys mt) = mst.num_bindings);
  assert (Seq.length (TblMake.to_seq_values mt) = mst.num_bindings);
  let histo_str = format_ints (Array.to_list mst.bucket_histogram) in

  (* Exercise MakeSeeded across resize doublings and filter_map_inplace. *)
  seeded_eq_calls := 0;
  seeded_hash_calls := 0;
  let st : int TblSeeded.t = TblSeeded.create ~random:false 16 in
  for i = 0 to 199 do
    TblSeeded.add st { id = i; label = "s" } (i + 1)
  done;
  TblSeeded.add st { id = 7; label = "s2" } 700;
  assert (TblSeeded.find_all st { id = 7; label = "q" } = [ 700; 8 ]);
  let st_copy = TblSeeded.copy st in
  TblSeeded.filter_map_inplace
    (fun k v -> if k.id mod 2 = 0 then None else Some (v * 3))
    st;
  assert (TblSeeded.length st = 101);
  assert (TblSeeded.length st_copy = 201);
  assert (TblSeeded.find_all st { id = 7; label = "q" } = [ 2100; 24 ]);
  assert (!seeded_hash_calls > 200 && !seeded_eq_calls > 0);
  Printf.printf "functor_hashtbl: eq=%d,%d,%d,%d label=%s histo=[%s] seeded=%s"
    eq_after_1st eq_after_2nd eq_after_3rd eq_after_miss top_label histo_str
    (format_ints (TblSeeded.find_all st { id = 7; label = "q" }));
  print_newline ()

(** Exercises 1-block [Queue] operations, [Empty] exceptions, [copy], [transfer],
    [fold], and [List.init (Queue.length q) (fun _ -> Queue.take q)] FIFO ordering. *)
let test_queue_and_list_init () : unit =
  let q : int Queue.t = Queue.create () in
  assert (Queue.is_empty q);
  assert (Queue.peek_opt q = None);
  assert (Queue.take_opt q = None);
  let empty_peek = try ignore (Queue.peek q); false with Queue.Empty -> true in
  let empty_take = try ignore (Queue.take q); false with Queue.Empty -> true in
  let empty_drop = try Queue.drop q; false with Queue.Empty -> true in
  assert (empty_peek && empty_take && empty_drop);

  for i = 1 to 8 do
    Queue.add (i * 10) q
  done;
  assert (Queue.length q = 8);
  assert (Queue.peek q = 10);
  assert (Queue.take q = 10);
  assert (Queue.take_opt q = Some 20);
  Queue.drop q;
  assert (Queue.peek q = 40);
  assert (Queue.length q = 5);

  (* Verify single-pass Queue.copy independence. *)
  let q_copy = Queue.copy q in
  Queue.add 90 q_copy;
  assert (Queue.take q_copy = 40);
  assert (Queue.length q = 5 && Queue.length q_copy = 5);
  let q_seq_rt = Queue.of_seq (Queue.to_seq q_copy) in
  let q_seq_list = List.rev (Seq.fold_left (fun acc x -> x :: acc) [] (Queue.to_seq q_seq_rt)) in
  assert (q_seq_list = [ 50; 60; 70; 80; 90 ]);

  (* Verify O(1) Queue.transfer tail-to-head splice. *)
  let q2 : int Queue.t = Queue.create () in
  Queue.add 1 q2;
  Queue.add 2 q2;
  Queue.transfer q q2;
  assert (Queue.is_empty q && Queue.length q = 0);
  assert (Queue.length q2 = 7);
  let fold_acc = Queue.fold (fun acc x -> (acc * 31) + x) 0 q2 in

  (* Drain q2 via List.init confirming strict ascending evaluation order! *)
  let drained = List.init (Queue.length q2) (fun _ -> Queue.take q2) in
  assert (Queue.is_empty q2);
  assert (drained = [ 1; 2; 40; 50; 60; 70; 80 ]);

  (* Verify negative List.init raises Invalid_argument "List.init". *)
  let neg_ok =
    try
      ignore (List.init (-1) (fun i -> i));
      false
    with Invalid_argument msg -> msg = "List.init"
  in
  assert neg_ok;
  assert (List.init 0 (fun _ -> assert false) = []);

  (* Verify large List.init 50_000 stack-safety and strict 0 .. 49_999 evaluation order. *)
  let step = ref 0 in
  let big =
    List.init 50_000 (fun i ->
      assert (!step = i);
      incr step;
      (i * 7) land 0xffff)
  in
  assert (!step = 50_000);
  assert (List.length big = 50_000);
  let big_checksum = List.fold_left (fun acc x -> (acc + x) land 0x3fffffff) 0 big in
  Printf.printf "queue_and_list: fold=%d drained=[%s] copy_len=%d big_checksum=%d"
    fold_acc (format_ints drained) (Queue.length q_copy) big_checksum;
  print_newline ()

(** Exercises 1-block [Map.Make] and [Set.Make] [{mem, find, find_opt}] AVL descents. *)
let test_map_and_set_hotpaths () : unit =
  let m = ref IntMap.empty in
  let s = ref IntSet.empty in
  for i = 1 to 500 do
    let k = (i * 37) mod 503 in
    m := IntMap.add k (k * 5) !m;
    s := IntSet.add k !s
  done;
  assert (IntMap.mem 37 !m && not (IntMap.mem 9999 !m));
  assert (IntMap.find 37 !m = 185);
  assert (IntMap.find_opt 37 !m = Some 185 && IntMap.find_opt 9999 !m = None);
  let map_miss = try ignore (IntMap.find 9999 !m); false with Not_found -> true in
  assert map_miss;
  assert (IntSet.mem 37 !s && not (IntSet.mem 9999 !s));
  assert (IntSet.find 37 !s = 37);
  assert (IntSet.find_opt 37 !s = Some 37 && IntSet.find_opt 9999 !s = None);
  let set_miss = try ignore (IntSet.find 9999 !s); false with Not_found -> true in
  assert set_miss;
  Printf.printf "map_and_set: map_card=%d set_card=%d"
    (IntMap.cardinal !m) (IntSet.cardinal !s);
  print_newline ()

let () =
  test_polymorphic_hashtbl ();
  test_functor_hashtbls ();
  test_queue_and_list_init ();
  test_map_and_set_hotpaths ()
