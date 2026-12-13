(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 bundled companion library: [Event] — Reppy's Concurrent ML
    first-class synchronous rendezvous channels implemented over {!Mutex} and {!Condition}. *)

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
  s_done : (unit -> unit) ref;
}

(** Waiting receiver offer queued on a channel while its owning {!sync_group} remains uncommitted. *)
type 'a recv_offer = {
  r_group : sync_group;
  r_branch : int;
  mutable r_received : 'a option;
}

(** Synchronous unbuffered rendezvous channel maintaining FIFO queues of active offers. *)
type 'a channel = {
  mutable senders : 'a send_offer list;
  mutable receivers : 'a recv_offer list;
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

(** Abort callback paired with the inclusive `[lo .. hi)` branch ID interval covered by its subtree. *)
type abort_entry = {
  lo_branch : int;
  hi_branch : int;
  abort_fn : unit -> unit;
}

(** Global CML rendezvous coordinator mutex preventing lock-ordering deadlocks across multi-channel {!choose}. *)
let cml_mtx : Mutex.t = Mutex.create ()

(** Allocates a fresh synchronous rendezvous channel. *)
let new_channel () : 'a channel = { senders = []; receivers = [] }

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

(** Finds and removes the first uncommitted receiver on [ch] belonging to a distinct [sync_group]. *)
let rec take_partner_receiver (my_grp : sync_group) (xs : 'x recv_offer list) :
    'x recv_offer option * 'x recv_offer list =
  match xs with
  | [] -> (None, [])
  | r :: rest ->
      if Option.is_some r.r_group.committed_branch then
        take_partner_receiver my_grp rest
      else if r.r_group == my_grp then
        let found, tail = take_partner_receiver my_grp rest in
        (found, r :: tail)
      else
        (Some r, rest)

(** Finds and removes the first uncommitted sender on [ch] belonging to a distinct [sync_group]. *)
let rec take_partner_sender (my_grp : sync_group) (xs : 'x send_offer list) :
    'x send_offer option * 'x send_offer list =
  match xs with
  | [] -> (None, [])
  | s :: rest ->
      if Option.is_some s.s_group.committed_branch then
        take_partner_sender my_grp rest
      else if s.s_group == my_grp then
        let found, tail = take_partner_sender my_grp rest in
        (found, s :: tail)
      else
        (Some s, rest)

(** Attempts an immediate non-blocking commit across [arms] under [cml_mtx]. *)
let rec try_immediate (grp : sync_group) (arms : 'a flat_arm list) : (int * (unit -> 'a)) option =
  match arms with
  | [] -> None
  | Arm_always (bid, finish) :: _ ->
      grp.committed_branch <- Some bid;
      Some (bid, finish)
  | Arm_send (bid, ch, v, finish) :: rest -> (
      let partner_opt, remaining = take_partner_receiver grp ch.receivers in
      ch.receivers <- remaining;
      match partner_opt with
      | Some r ->
          r.r_received <- Some v;
          r.r_group.committed_branch <- Some r.r_branch;
          grp.committed_branch <- Some bid;
          Condition.broadcast r.r_group.cond;
          Some (bid, finish)
      | None -> try_immediate grp rest)
  | Arm_recv (bid, ch, finish) :: rest -> (
      let partner_opt, remaining = take_partner_sender grp ch.senders in
      ch.senders <- remaining;
      match partner_opt with
      | Some s ->
          s.s_group.committed_branch <- Some s.s_branch;
          grp.committed_branch <- Some bid;
          Condition.broadcast s.s_group.cond;
          let msg = s.s_value in
          Some (bid, fun () -> finish msg)
      | None -> try_immediate grp rest)

(** Non-blocking attempt to commit [ev]; executes post-commit `wrap` and `wrap_abort` outside [cml_mtx]. *)
let poll (ev : 'a event) : 'a option =
  let arms, aborts = flatten_event ev in
  let grp = { committed_branch = None; cond = Condition.create () } in
  let outcome = Mutex.protect cml_mtx (fun () -> try_immediate grp arms) in
  match outcome with
  | Some (bid, finish) ->
      run_aborts aborts (Some bid);
      Some (finish ())
  | None ->
      run_aborts aborts None;
      None

(** Synchronizes on [ev], blocking until one branch commits and returning its post-wrapped value. *)
let sync (ev : 'a event) : 'a =
  let arms, aborts = flatten_event ev in
  let grp = { committed_branch = None; cond = Condition.create () } in
  let bid, finish =
    Mutex.protect cml_mtx (fun () ->
        match try_immediate grp arms with
        | Some ready -> ready
        | None ->
            let resolvers : (int * (unit -> 'a)) list ref = ref [] in
            let cleanups : (unit -> unit) list ref = ref [] in
            List.iter
              (function
                | Arm_always (b, fn) -> resolvers := (b, fn) :: !resolvers
                | Arm_send (b, ch, v, fn) ->
                    let offer =
                      { s_group = grp; s_branch = b; s_value = v; s_done = ref (fun () -> ()) }
                    in
                    ch.senders <- ch.senders @ [ offer ];
                    resolvers := (b, fn) :: !resolvers;
                    cleanups :=
                      (fun () ->
                        ch.senders <-
                          List.filter
                            (fun x -> Option.is_none x.s_group.committed_branch)
                            ch.senders)
                      :: !cleanups
                | Arm_recv (b, ch, fn) ->
                    let offer = { r_group = grp; r_branch = b; r_received = None } in
                    ch.receivers <- ch.receivers @ [ offer ];
                    resolvers :=
                      ( b,
                        fun () ->
                          match offer.r_received with
                          | Some msg -> fn msg
                          | None -> failwith "Event.sync: committed receiver missing payload" )
                      :: !resolvers;
                    cleanups :=
                      (fun () ->
                        ch.receivers <-
                          List.filter
                            (fun x -> Option.is_none x.r_group.committed_branch)
                            ch.receivers)
                      :: !cleanups)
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
