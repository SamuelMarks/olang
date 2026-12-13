(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 bundled companion library: [Event] — John Reppy's
    first-class synchronous Concurrent ML (CML) communication channels and events. *)

(** Synchronous typed rendezvous channel carrying values of type ['a]. *)
type 'a channel

(** First-class composable synchronous communication event yielding a value of type ['a] when synchronized. *)
type +'a event

(** [new_channel ()] creates a fresh unbuffered synchronous rendezvous channel. *)
val new_channel : unit -> 'a channel

(** [send ch v] returns an event that, when synchronized, blocks until a matching {!receive}
    on [ch] rendezvous to accept [v]. *)
val send : 'a channel -> 'a -> unit event

(** [receive ch] returns an event that, when synchronized, blocks until a matching {!send}
    on [ch] rendezvous to deliver a value. *)
val receive : 'a channel -> 'a event

(** [always v] returns an event that is immediately ready and yields [v] without communication. *)
val always : 'a -> 'a event

(** [choose evs] returns an event representing non-deterministic choice among [evs]
    (`choose []` never becomes ready). *)
val choose : 'a event list -> 'a event

(** [wrap ev fn] post-composes [fn] onto the value yielded when [ev] is selected and synchronized. *)
val wrap : 'a event -> ('a -> 'b) -> 'b event

(** [wrap_abort ev abort_fn] registers [abort_fn] to run if a synchronization involving [ev]
    commits to a different branch instead of [ev]. *)
val wrap_abort : 'a event -> (unit -> unit) -> 'a event

(** [guard thunk] delays construction of an event until synchronization time by evaluating
    [thunk ()] each time the guarded event is synchronized or polled. *)
val guard : (unit -> 'a event) -> 'a event

(** [sync ev] blocks the calling thread until event [ev] commits and returns its result. *)
val sync : 'a event -> 'a

(** [select evs] synchronizes on `choose evs` (`select evs = sync (choose evs)`). *)
val select : 'a event list -> 'a

(** [poll ev] attempts to commit [ev] immediately without blocking, returning [Some v] on
    immediate rendezvous or [None] if no branch of [ev] is currently ready. *)
val poll : 'a event -> 'a option
