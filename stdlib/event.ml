(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 bundled companion library: [Event] — Reppy's Concurrent ML
    first-class synchronous rendezvous channels with multicore-safe atomic PRNG arm shuffling
    and [O(1)] intrusive doubly-linked waiter queues over {!Mutex} and {!Condition}. *)

(** Intrusive doubly-linked queue node storing a waiter offer with [O(1)] removal. *)
type 'x dll_node = {
  value : 'x;
  mutable prev : 'x dll_node option;
  mutable next : 'x dll_node option;
  mutable linked : bool;
}

(** Intrusive FIFO doubly-linked waiter queue supporting [O(1)] push-back and arbitrary node unlinking. *)
type 'x dll_queue = {
  mutable head : 'x dll_node option;
  mutable tail : 'x dll_node option;
}

(** Allocates an empty intrusive doubly-linked waiter queue. *)
let dll_create () : 'x dll_queue = { head = None; tail = None }

(** Appends [v] to the tail of [q] in [O(1)] time and returns its linked node handle. *)
let dll_push_back (q : 'x dll_queue) (v : 'x) : 'x dll_node =
  let node = { value = v; prev = q.tail; next = None; linked = true } in
  (match q.tail with
  | Some old_tail -> old_tail.next <- Some node
  | None -> q.head <- Some node);
  q.tail <- Some node;
  node

(** Unlinks [node] from [q] in [O(1)] time; idempotent when [not node.linked]. *)
let dll_unlink (q : 'x dll_queue) (node : 'x dll_node) : unit =
  if node.linked then (
    (match node.prev with
    | Some p -> p.next <- node.next
    | None -> q.head <- node.next);
    (match node.next with
    | Some n -> n.prev <- node.prev
    | None -> q.tail <- node.prev);
    node.prev <- None;
    node.next <- None;
    node.linked <- false)

(** Shared synchronization group identifying one active {!sync} or {!poll} call across all
    branches of a {!choose} tree. *)
type sync_group = {
  mutable committed_branch : int option;
  cond : Condition.t;
}

(** Waiting sender offer queued on a channel while its owning {!sync_group} remains uncommitted. *)
type 'a send_offer = {
  s_group : sync_group;
  s_branch : int;
  s_value : 'a;
}

(** Waiting receiver offer queued on a channel while its owning {!sync_group} remains uncommitted. *)
type 'a recv_offer = {
  r_group : sync_group;
  r_branch : int;
  mutable r_received : 'a option;
}

(** Synchronous unbuffered rendezvous channel maintaining [O(1)] doubly-linked FIFO waiter queues. *)
type 'a channel = {
  senders : 'a send_offer dll_queue;
  receivers : 'a recv_offer dll_queue;
}

(** First-class composable CML event AST. *)
type +'a event =
  | Ev_always : 'a -> 'a event
  | Ev_send : 'x channel * 'x * (unit -> 'a) -> 'a event
  | Ev_recv : 'x channel * ('x -> 'a) -> 'a event
  | Ev_choose : 'a event list -> 'a event
  | Ev_wrap : 'x event * ('x -> 'a) -> 'a event
  | Ev_abort : 'a event * (unit -> unit) -> 'a event
  | Ev_guard : (unit -> 'a event) -> 'a event

(** Flattened base communication arm produced after evaluating all {!Ev_guard} thunks for one {!sync}/{!poll}. *)
type 'a flat_arm =
  | Arm_always : int * (unit -> 'a) -> 'a flat_arm
  | Arm_send : int * 'x channel * 'x * (unit -> 'a) -> 'a flat_arm
  | Arm_recv : int * 'x channel * ('x -> 'a) -> 'a flat_arm

(** Abort callback paired with the half-open `[lo .. hi)` branch ID interval covered by its subtree. *)
type abort_entry = {
  lo_branch : int;
  hi_branch : int;
  abort_fn : unit -> unit;
}

(** Global CML rendezvous coordinator mutex preventing lock-ordering deadlocks across multi-channel {!choose}. *)
let cml_mtx : Mutex.t = Mutex.create ()

(** Multicore-safe atomic PRNG state for fair arm shuffling across {!choose} / {!select}. *)
let rng_state : int Atomic.t = Atomic.make 0x5eed_cafe_1234_567

(** Steps {!rng_state} atomically and mixes bits to draw a non-negative index in `[0 .. bound - 1]`. *)
let next_rand (bound : int) : int =
  if bound <= 1 then
    0
  else (
    let s0 = Atomic.fetch_and_add rng_state 0x1e37_79b9_7f4a_7c15 in
    let z1 = (s0 lxor (s0 lsr 30)) * 0x1f58_476d_1ce4_e5b9 in
    let z2 = (z1 lxor (z1 lsr 27)) * 0x14d0_49bb_1331_11eb in
    let mixed = (z2 lxor (z2 lsr 31)) land (-1 lsr 1) in
    mixed mod bound)

(** Performs an in-place Fisher-Yates shuffle on flattened arms array [arr]. *)
let shuffle_arms (arr : 'a flat_arm array) : unit =
  let n = Array.length arr in
  for i = n - 1 downto 1 do
    let j = next_rand (i + 1) in
    if j <> i then (
      let tmp = arr.(i) in
      arr.(i) <- arr.(j);
      arr.(j) <- tmp)
  done

(** Allocates a fresh synchronous rendezvous channel with empty doubly-linked waiter queues. *)
let new_channel () : 'a channel =
  { senders = dll_create (); receivers = dll_create () }

(** Constructs a synchronous send event on [ch]. *)
let send (ch : 'a channel) (v : 'a) : unit event = Ev_send (ch, v, fun () -> ())

(** Constructs a synchronous receive event on [ch]. *)
let receive (ch : 'a channel) : 'a event = Ev_recv (ch, fun x -> x)

(** Constructs an immediately-ready pure value event. *)
let always (v : 'a) : 'a event = Ev_always v

(** Constructs a non-deterministic choice event across [evs]. *)
let choose (evs : 'a event list) : 'a event = Ev_choose evs

(** Post-composes transformation [fn] onto [ev]. *)
let wrap (ev : 'a event) (fn : 'a -> 'b) : 'b event = Ev_wrap (ev, fn)

(** Attaches [abort_fn] to run if synchronization commits to an arm outside [ev]. *)
let wrap_abort (ev : 'a event) (abort_fn : unit -> unit) : 'a event = Ev_abort (ev, abort_fn)

(** Wraps pre-synchronization guard [thunk] into an event. *)
let guard (thunk : unit -> 'a event) : 'a event = Ev_guard thunk

(** Evaluates guards and flattens [ev] into indexed base arms and subtree abort ranges. *)
let flatten_event (root_ev : 'a event) : 'a flat_arm list * abort_entry list =
  let next_id = ref 0 in
  let arms_rev = ref [] in
  let aborts_rev = ref [] in
  let rec visit : type x. x event -> (x -> 'a) -> unit =
   fun ev k ->
    match ev with
    | Ev_always v ->
        let bid = !next_id in
        incr next_id;
        arms_rev := Arm_always (bid, fun () -> k v) :: !arms_rev
    | Ev_send (ch, v, step) ->
        let bid = !next_id in
        incr next_id;
        arms_rev := Arm_send (bid, ch, v, fun () -> k (step ())) :: !arms_rev
    | Ev_recv (ch, step) ->
        let bid = !next_id in
        incr next_id;
        arms_rev := Arm_recv (bid, ch, fun msg -> k (step msg)) :: !arms_rev
    | Ev_choose subs -> List.iter (fun sub -> visit sub k) subs
    | Ev_wrap (sub, fn) -> visit sub (fun x -> k (fn x))
    | Ev_abort (sub, afn) ->
        let lo = !next_id in
        visit sub k;
        let hi = !next_id in
        aborts_rev := { lo_branch = lo; hi_branch = hi; abort_fn = afn } :: !aborts_rev
    | Ev_guard thunk -> visit (thunk ()) k
  in
  visit root_ev (fun x -> x);
  (List.rev !arms_rev, List.rev !aborts_rev)

(** Runs every abort callback whose branch interval `[lo_branch .. hi_branch)` excludes [chosen_opt]. *)
let run_aborts (aborts : abort_entry list) (chosen_opt : int option) : unit =
  List.iter
    (fun entry ->
      let inside =
        match chosen_opt with
        | None -> false
        | Some b -> b >= entry.lo_branch && b < entry.hi_branch
      in
      if not inside then entry.abort_fn ())
    aborts

(** Scans [q] unlinking stale committed nodes in [O(1)] and unlinks and returns the first
    uncommitted receiver belonging to a distinct {!sync_group}. *)
let take_partner_receiver (my_grp : sync_group) (q : 'x recv_offer dll_queue) :
    'x recv_offer option =
  let rec scan = function
    | None -> None
    | Some node ->
        let next_opt = node.next in
        let r = node.value in
        if Option.is_some r.r_group.committed_branch then (
          dll_unlink q node;
          (scan [@tailcall]) next_opt)
        else if r.r_group == my_grp then
          (scan [@tailcall]) next_opt
        else (
          dll_unlink q node;
          Some r)
  in
  scan q.head

(** Scans [q] unlinking stale committed nodes in [O(1)] and unlinks and returns the first
    uncommitted sender belonging to a distinct {!sync_group}. *)
let take_partner_sender (my_grp : sync_group) (q : 'x send_offer dll_queue) :
    'x send_offer option =
  let rec scan = function
    | None -> None
    | Some node ->
        let next_opt = node.next in
        let s = node.value in
        if Option.is_some s.s_group.committed_branch then (
          dll_unlink q node;
          (scan [@tailcall]) next_opt)
        else if s.s_group == my_grp then
          (scan [@tailcall]) next_opt
        else (
          dll_unlink q node;
          Some s)
  in
  scan q.head

(** Attempts an immediate non-blocking commit across shuffled [arms] starting at [idx] under [cml_mtx]. *)
let rec try_immediate (grp : sync_group) (arms : 'a flat_arm array) (idx : int) :
    (int * (unit -> 'a)) option =
  if idx >= Array.length arms then
    None
  else
    match arms.(idx) with
    | Arm_always (bid, finish) ->
        grp.committed_branch <- Some bid;
        Some (bid, finish)
    | Arm_send (bid, ch, v, finish) -> (
        match take_partner_receiver grp ch.receivers with
        | Some r ->
            r.r_received <- Some v;
            r.r_group.committed_branch <- Some r.r_branch;
            grp.committed_branch <- Some bid;
            Condition.broadcast r.r_group.cond;
            Some (bid, finish)
        | None -> (try_immediate [@tailcall]) grp arms (idx + 1))
    | Arm_recv (bid, ch, finish) -> (
        match take_partner_sender grp ch.senders with
        | Some s ->
            s.s_group.committed_branch <- Some s.s_branch;
            grp.committed_branch <- Some bid;
            Condition.broadcast s.s_group.cond;
            let msg = s.s_value in
            Some (bid, fun () -> finish msg)
        | None -> (try_immediate [@tailcall]) grp arms (idx + 1))

(** Non-blocking attempt to commit [ev]; shuffles flattened arms before probing and executes
    post-commit `wrap` and `wrap_abort` outside [cml_mtx]. *)
let poll (ev : 'a event) : 'a option =
  let arms_list, aborts = flatten_event ev in
  let arms = Array.of_list arms_list in
  shuffle_arms arms;
  let grp = { committed_branch = None; cond = Condition.create () } in
  let outcome = Mutex.protect cml_mtx (fun () -> try_immediate grp arms 0) in
  match outcome with
  | Some (bid, finish) ->
      run_aborts aborts (Some bid);
      Some (finish ())
  | None ->
      run_aborts aborts None;
      None

(** Synchronizes on [ev], shuffling flattened arms before immediate probing and [O(1)] waiter
    registration, blocking until one branch commits, unlinking remaining offers in [O(1)],
    and returning the post-wrapped value. *)
let sync (ev : 'a event) : 'a =
  let arms_list, aborts = flatten_event ev in
  let arms = Array.of_list arms_list in
  shuffle_arms arms;
  let grp = { committed_branch = None; cond = Condition.create () } in
  let bid, finish =
    Mutex.protect cml_mtx (fun () ->
        match try_immediate grp arms 0 with
        | Some ready -> ready
        | None ->
            let resolvers : (int * (unit -> 'a)) list ref = ref [] in
            let cleanups : (unit -> unit) list ref = ref [] in
            Array.iter
              (function
                | Arm_always (b, fn) -> resolvers := (b, fn) :: !resolvers
                | Arm_send (b, ch, v, fn) ->
                    let offer = { s_group = grp; s_branch = b; s_value = v } in
                    let node = dll_push_back ch.senders offer in
                    resolvers := (b, fn) :: !resolvers;
                    cleanups := (fun () -> dll_unlink ch.senders node) :: !cleanups
                | Arm_recv (b, ch, fn) ->
                    let offer = { r_group = grp; r_branch = b; r_received = None } in
                    let node = dll_push_back ch.receivers offer in
                    resolvers :=
                      ( b,
                        fun () ->
                          match offer.r_received with
                          | Some msg -> fn msg
                          | None -> failwith "Event.sync: committed receiver missing payload" )
                      :: !resolvers;
                    cleanups := (fun () -> dll_unlink ch.receivers node) :: !cleanups)
              arms;
            while Option.is_none grp.committed_branch do
              Condition.wait grp.cond cml_mtx
            done;
            List.iter (fun cl -> cl ()) !cleanups;
            let chosen_b =
              match grp.committed_branch with
              | Some b -> b
              | None -> -1
            in
            let chosen_fn = List.assoc chosen_b !resolvers in
            (chosen_b, chosen_fn))
  in
  run_aborts aborts (Some bid);
  finish ()

(** Synchronizes on non-deterministic choice `choose evs`. *)
let select (evs : 'a event list) : 'a = sync (choose evs)
