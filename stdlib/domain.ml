(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Domain] — multicore domain spawning,
    idempotent joining, [before_first_spawn]/[at_exit] hooks, and [DLS] state splitting. *)

(** Unique non-negative integer identifier assigned to an execution domain. *)
type id = int

(** Outcome cached once a spawned domain finishes executing its entry thunk. *)
type 'a outcome =
  | Running
  | Returned of 'a
  | Raised of exn

(** Low-level OS domain handle managed by [olang-rt]. *)
type raw_domain

(** Spawns a new OS thread + minor-heap domain in [olang-rt] running [entry ()].
    @param entry Zero-argument closure executed on the child OS thread.
    @return Pair [(raw_handle, domain_id)] for the newly launched domain. *)
external raw_spawn : (unit -> unit) -> raw_domain * id = "caml_domain_spawn"

(** Blocks until the underlying OS thread of [raw_domain] exits cleanly.
    @param dom Low-level [olang-rt] domain handle. *)
external raw_join : raw_domain -> unit = "caml_domain_join"

(** Returns the integer identifier of the calling domain (`0` for the main domain).
    @param () Unit argument.
    @return Calling domain's integer [id]. *)
external self : unit -> id = "caml_domain_self" [@@noalloc]

(** Emits a CPU spin-wait hint (`PAUSE`/`YIELD`) and checks the domain's safepoint poll word.
    @param () Unit argument. *)
external cpu_relax : unit -> unit = "caml_ml_domain_cpu_relax"

(** Queries the hardware logical processor count bounded to valid domain limits (`>= 1`).
    @param () Unit argument.
    @return Recommended parallel domain count. *)
external recommended_domain_count : unit -> int = "caml_recommended_domain_count" [@@noalloc]

(** Reads the calling domain's raw DLS array from its [Domain_state] slot.
    @param () Unit argument.
    @return Calling domain's current [Obj.t array] DLS vector. *)
external get_dls_state : unit -> Obj.t array = "caml_domain_dls_get"

(** Installs [arr] as the calling domain's DLS array in [Domain_state].
    @param arr Replacement [Obj.t array] DLS vector. *)
external set_dls_state : Obj.t array -> unit = "caml_domain_dls_set"

(** [is_main_domain ()] checks whether [self ()] equals root domain [0].
    @return [true] on the main domain, [false] otherwise. *)
let is_main_domain () : bool = self () = 0

(** Unique heap sentinel marking uninitialized DLS slots (physically distinct from all user values). *)
let uninitialized_slot : Obj.t = Obj.new_block Obj.abstract_tag 1

(** Registry entry describing how to split an initialized parent DLS slot for a child domain. *)
type split_entry = {
  slot_idx : int;
  splitter : Obj.t -> Obj.t;
}

(** Isolated per-domain storage slots with optional parent-to-child splitting. *)
module DLS = struct
  (** Internal DLS key representation storing dense slot index and lazy initializer thunk. *)
  type 'a key_repr = {
    idx : int;
    init : unit -> 'a;
  }

  (** Typed DLS key matching [domain.mli]. *)
  type 'a key = [ `Domain_dls_key of 'a option ]

  (** Zero-cost projection from internal key record to ['a key]. *)
  external to_key : 'a key_repr -> 'a key = "%identity"

  (** Zero-cost projection from ['a key] to internal key record. *)
  external of_key : 'a key -> 'a key_repr = "%identity"

  (** Monotonic counter assigning dense indices (`0, 1, 2, ...`) to [new_key] registrations. *)
  let next_idx : int Atomic.t = Atomic.make 0

  (** Lock-free Treiber list of registered [split_from_parent] transformers. *)
  let split_registry : split_entry list Atomic.t = Atomic.make []

  (** Atomically pushes [entry] onto [split_registry].
      @param entry Split descriptor for a newly created key. *)
  let rec register_splitter (entry : split_entry) : unit =
    let old = Atomic.get split_registry in
    if not (Atomic.compare_and_set split_registry old (entry :: old)) then (
      cpu_relax ();
      register_splitter entry)

  (** Ensures the calling domain's DLS vector has length strictly greater than [idx],
      doubling capacity and filling new positions with [uninitialized_slot].
      @param idx Target slot index.
      @return Calling domain's DLS array guaranteed to cover [idx]. *)
  let ensure_capacity (idx : int) : Obj.t array =
    let cur = get_dls_state () in
    let len = Obj.size (Obj.repr cur) in
    if idx < len then
      cur
    else
      let rec grow cap = if idx < cap then cap else grow (cap * 2) in
      let new_len = grow (if len < 8 then 8 else len * 2) in
      let expanded : Obj.t array = Obj.obj (Obj.new_block 0 new_len) in
      for i = 0 to len - 1 do
        expanded.(i) <- cur.(i)
      done;
      for i = len to new_len - 1 do
        expanded.(i) <- uninitialized_slot
      done;
      set_dls_state expanded;
      expanded

  (** [new_key ?split_from_parent init] allocates a fresh DLS key and records any parent splitter.
      @param split_from_parent Optional parent-to-child value transformer.
      @param init Lazy per-domain initializer thunk.
      @return Newly allocated ['a key]. *)
  let new_key ?(split_from_parent : ('a -> 'a) option) (init : unit -> 'a) : 'a key =
    let idx = Atomic.fetch_and_add next_idx 1 in
    (match split_from_parent with
    | None -> ()
    | Some split_fn ->
        let untyped_split (raw_v : Obj.t) : Obj.t =
          Obj.repr (split_fn (Obj.obj raw_v : 'a))
        in
        register_splitter { slot_idx = idx; splitter = untyped_split });
    to_key { idx; init }

  (** [get k] reads slot [k.idx] on the calling domain, computing [k.init ()] if uninitialized.
      @param k DLS key to read.
      @return Domain-local value for [k]. *)
  let get (k : 'a key) : 'a =
    let kr = of_key k in
    let arr = ensure_capacity kr.idx in
    let raw = arr.(kr.idx) in
    if raw == uninitialized_slot then (
      let computed = kr.init () in
      let refreshed = ensure_capacity kr.idx in
      refreshed.(kr.idx) <- Obj.repr computed;
      computed)
    else
      (Obj.obj raw : 'a)

  (** [set k v] writes [v] into slot [k.idx] of the calling domain's DLS array.
      @param k DLS key to update.
      @param v New domain-local value. *)
  let set (k : 'a key) (v : 'a) : unit =
    let kr = of_key k in
    let arr = ensure_capacity kr.idx in
    arr.(kr.idx) <- Obj.repr v

  (** Snapshots all initialized [split_from_parent] keys on the parent domain prior to [spawn].
      @return Newly allocated child DLS array pre-populated with split values. *)
  let snapshot_for_child () : Obj.t array =
    let parent_arr = get_dls_state () in
    let parent_len = Obj.size (Obj.repr parent_arr) in
    let total_keys = Atomic.get next_idx in
    let child_len = if total_keys > parent_len then total_keys else parent_len in
    if child_len = 0 then
      [||]
    else (
      let child_arr : Obj.t array = Obj.obj (Obj.new_block 0 child_len) in
      for i = 0 to child_len - 1 do
        child_arr.(i) <- uninitialized_slot
      done;
      let rec apply_splits = function
        | [] -> ()
        | entry :: rest ->
            if entry.slot_idx < parent_len then (
              let pv = parent_arr.(entry.slot_idx) in
              if pv != uninitialized_slot then
                child_arr.(entry.slot_idx) <- entry.splitter pv);
            apply_splits rest
      in
      apply_splits (Atomic.get split_registry);
      child_arr)
end

(** Per-domain LIFO stack of [at_exit] cleanup callbacks stored in an isolated DLS slot. *)
let at_exit_key : (unit -> unit) list ref DLS.key = DLS.new_key (fun () -> ref [])

(** [at_exit fn] pushes [fn] onto the calling domain's exit callback stack.
    @param fn Cleanup callback run when the calling domain exits. *)
let at_exit (fn : unit -> unit) : unit =
  let stack = DLS.get at_exit_key in
  stack := fn :: !stack

(** Drains and runs all registered [at_exit] callbacks on the calling domain in LIFO order. *)
let rec run_domain_at_exit () : unit =
  let stack = DLS.get at_exit_key in
  match !stack with
  | [] -> ()
  | fn :: rest ->
      stack := rest;
      fn ();
      run_domain_at_exit ()

(** Mutex serializing [before_first_spawn] registration and dense index recycling. *)
let spawn_gate_mtx : Mutex.t = Mutex.create ()

(** Tracks whether [spawn] has ever been invoked (`false` until the first [spawn]). *)
let has_spawned : bool ref = ref false

(** Reversed queue of [before_first_spawn] callbacks awaiting first [spawn]. *)
let pre_spawn_hooks : (unit -> unit) list ref = ref []

(** Atomic count of currently executing domains (`1` initially for the main domain). *)
let active_domains : int Atomic.t = Atomic.make 1

(** Next unallocated dense domain index (`0` is permanently assigned to the main domain). *)
let next_dense_index : int ref = ref 1

(** Recycled dense indices released by terminated child domains. *)
let free_dense_indices : int list ref = ref []

(** Per-domain DLS slot holding the calling domain's dense index (`0` by default on main). *)
let self_index_key : int DLS.key = DLS.new_key (fun () -> 0)

(** [self_index ()] returns a dense 0-based index unique among currently running domains. *)
let self_index () : int = DLS.get self_index_key

(** [count ()] returns the number of currently running execution domains (`>= 1`). *)
let count () : int = Atomic.get active_domains

(** Acquires the lowest available dense domain index and increments [active_domains]. *)
let acquire_domain_index () : int =
  let idx =
    Mutex.protect spawn_gate_mtx (fun () ->
        match !free_dense_indices with
        | hd :: tl ->
            free_dense_indices := tl;
            hd
        | [] ->
            let cur = !next_dense_index in
            next_dense_index := cur + 1;
            cur)
  in
  Atomic.incr active_domains;
  idx

(** Releases [idx] back to [free_dense_indices] and decrements [active_domains]. *)
let release_domain_index (idx : int) : unit =
  Atomic.decr active_domains;
  Mutex.protect spawn_gate_mtx (fun () ->
      free_dense_indices := idx :: !free_dense_indices)

(** [before_first_spawn fn] appends [fn] to run before the first child domain is created.
    @param fn Hook function. *)
let before_first_spawn (fn : unit -> unit) : unit =
  Mutex.protect spawn_gate_mtx (fun () ->
      if !has_spawned then
        invalid_arg "Domain.before_first_spawn: a domain has already been spawned";
      pre_spawn_hooks := fn :: !pre_spawn_hooks)

(** Executes all queued [before_first_spawn] hooks in FIFO registration order exactly once. *)
let trigger_first_spawn_hooks () : unit =
  let hooks_rev =
    Mutex.protect spawn_gate_mtx (fun () ->
        if !has_spawned then
          []
        else (
          has_spawned := true;
          let h = !pre_spawn_hooks in
          pre_spawn_hooks := [];
          h))
  in
  let rec rev_acc acc = function
    | [] -> acc
    | x :: xs -> rev_acc (x :: acc) xs
  in
  let rec run_all = function
    | [] -> ()
    | h :: hs ->
        h ();
        run_all hs
  in
  run_all (rev_acc [] hooks_rev)

(** Internal spawned domain descriptor caching OS handle, id, join mutex, and completion outcome. *)
type 'a domain_repr = {
  dom_id : id;
  raw : raw_domain;
  join_mtx : Mutex.t;
  mutable joined_os : bool;
  outcome_cell : 'a outcome Atomic.t;
}

(** Spawned domain handle matching compiler built-in ['a Domain.t]. *)
type !'a t = 'a Domain.t

(** Zero-cost projection from internal domain descriptor to ['a t]. *)
external to_domain : 'a domain_repr -> 'a t = "%identity"

(** Zero-cost projection from ['a t] to internal domain descriptor. *)
external of_domain : 'a t -> 'a domain_repr = "%identity"

(** [get_id d] returns the domain identifier assigned to [d].
    @param d Domain handle.
    @return Unique [id] of [d]. *)
let get_id (d : 'a t) : id = (of_domain d).dom_id

(** [spawn f] runs first-spawn hooks, snapshots split DLS state, and launches [f] concurrently.
    @param f Entry thunk executed on the spawned domain.
    @return Handle to the spawned domain. *)
let spawn (f : unit -> 'a) : 'a t =
  trigger_first_spawn_hooks ();
  let initial_dls = DLS.snapshot_for_child () in
  let child_idx = acquire_domain_index () in
  let outcome_cell : 'a outcome Atomic.t = Atomic.make Running in
  let entry () =
    set_dls_state initial_dls;
    DLS.set self_index_key child_idx;
    let res =
      match f () with
      | v -> (
          match run_domain_at_exit () with
          | () -> Returned v
          | exception exn_exit -> Raised exn_exit)
      | exception exn_body ->
          (try run_domain_at_exit () with _ -> ());
          Raised exn_body
    in
    Atomic.set outcome_cell res;
    release_domain_index child_idx
  in
  let raw, dom_id =
    match raw_spawn entry with
    | pair -> pair
    | exception exn_spawn ->
        release_domain_index child_idx;
        raise exn_spawn
  in
  to_domain
    {
      dom_id;
      raw;
      join_mtx = Mutex.create ();
      joined_os = false;
      outcome_cell;
    }

(** [join d] awaits completion of [d] once under [d.join_mtx] and replays its return value or exception.
    @param d Domain handle to await.
    @return Result of [d], or re-raises [d]'s uncaught exception. *)
let join (d : 'a t) : 'a =
  let dr = of_domain d in
  Mutex.protect dr.join_mtx (fun () ->
      if not dr.joined_os then (
        raw_join dr.raw;
        dr.joined_os <- true));
  match Atomic.get dr.outcome_cell with
  | Returned v -> v
  | Raised exn_val -> raise exn_val
  | Running -> failwith "Domain.join: domain exited without recording outcome"

(** Registers [spawn], [join], [DLS.get], and [DLS.set] closures with [olang-rt] so direct
    intrinsic call sites share DLS [~split_from_parent] inheritance and lifecycle hooks. *)
external register_rt_domain_hooks : 's -> 'j -> 'g -> 'u -> unit = "caml_domain_register_hooks"

let () = register_rt_domain_hooks spawn join DLS.get DLS.set
