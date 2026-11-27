(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 companion system library module: [Runtime_events] — low-overhead
    per-domain ring-buffer tracing, custom [User] events, and [OSEC-2026-25]/[OSEC-2026-26]-hardened [read_poll]. *)

(** Built-in GC and allocator counter metrics emitted into ring buffers. *)
type runtime_counter = [ `Ev_runtime_counter of int ] =
  | EV_C_FORCE_MINOR_ALLOC_SMALL
  | EV_C_FORCE_MINOR_MAKE_VECT
  | EV_C_FORCE_MINOR_SET_MINOR_HEAP_SIZE
  | EV_C_FORCE_MINOR_MEMPROF
  | EV_C_MINOR_PROMOTED
  | EV_C_MINOR_ALLOCATED
  | EV_C_REQUEST_MAJOR_ALLOC_SHR
  | EV_C_REQUEST_MAJOR_ADJUST_GC_SPEED
  | EV_C_REQUEST_MINOR_REALLOC_REF_TABLE
  | EV_C_REQUEST_MINOR_REALLOC_EPHE_REF_TABLE
  | EV_C_REQUEST_MINOR_REALLOC_CUSTOM_TABLE
  | EV_C_MAJOR_HEAP_POOL_WORDS
  | EV_C_MAJOR_HEAP_POOL_LIVE_WORDS
  | EV_C_MAJOR_HEAP_LARGE_WORDS
  | EV_C_MAJOR_HEAP_POOL_FRAG_WORDS
  | EV_C_MAJOR_HEAP_POOL_LIVE_BLOCKS
  | EV_C_MAJOR_HEAP_LARGE_BLOCKS

(** Built-in GC, STW, and runtime execution phase spans. *)
type runtime_phase = [ `Ev_runtime_phase of int ] =
  | EV_EXPLICIT_GC_SET
  | EV_EXPLICIT_GC_STAT
  | EV_EXPLICIT_GC_MINOR
  | EV_EXPLICIT_GC_MAJOR
  | EV_EXPLICIT_GC_FULL_MAJOR
  | EV_EXPLICIT_GC_COMPACT
  | EV_MAJOR
  | EV_MAJOR_SWEEP
  | EV_MAJOR_MARK_ROOTS
  | EV_MAJOR_MARK
  | EV_MINOR
  | EV_MINOR_LOCAL_ROOTS
  | EV_MINOR_FINALIZED
  | EV_EXPLICIT_GC_MAJOR_SLICE
  | EV_FINALISE_UPDATE_FIRST
  | EV_FINALISE_UPDATE_LAST
  | EV_INTERRUPT_REMOTE
  | EV_MAJOR_EPHE_MARK
  | EV_MAJOR_EPHE_SWEEP
  | EV_MAJOR_FINISH_MARKING
  | EV_MAJOR_GC_CYCLE_DOMAINS
  | EV_MAJOR_GC_PHASE_CHANGE
  | EV_MAJOR_GC_STW
  | EV_MAJOR_MARK_OPPORTUNISTIC
  | EV_MAJOR_SLICE
  | EV_MAJOR_FINISH_CYCLE
  | EV_MINOR_CLEAR
  | EV_MINOR_FINALIZERS_OLDIFY
  | EV_MINOR_GLOBAL_ROOTS
  | EV_MINOR_LEAVE_BARRIER
  | EV_STW_API_BARRIER
  | EV_STW_HANDLER
  | EV_STW_LEADER
  | EV_MAJOR_FINISH_SWEEPING
  | EV_MINOR_FINALIZERS_ADMIN
  | EV_MINOR_REMEMBERED_SET
  | EV_MINOR_REMEMBERED_SET_PROMOTE
  | EV_MINOR_LOCAL_ROOTS_PROMOTE
  | EV_DOMAIN_CONDITION_WAIT
  | EV_DOMAIN_RESIZE_HEAP_RESERVATION
  | EV_COMPACT
  | EV_COMPACT_EVACUATE
  | EV_COMPACT_FORWARD
  | EV_COMPACT_RELEASE
  | EV_MAJOR_MEMPROF_ROOTS
  | EV_MAJOR_MEMPROF_CLEAN

(** Domain and ring-buffer lifecycle state transitions. *)
type lifecycle = [ `Ev_lifecycle of int ] =
  | EV_RING_START
  | EV_RING_STOP
  | EV_RING_PAUSE
  | EV_RING_RESUME
  | EV_FORK_PARENT
  | EV_FORK_CHILD
  | EV_DOMAIN_SPAWN
  | EV_DOMAIN_TERMINATE

(** [lifecycle_name ev] returns the symbolic ASCII identifier of [ev]. *)
val lifecycle_name : lifecycle -> string

(** [runtime_phase_name ph] returns the symbolic ASCII identifier of [ph]. *)
val runtime_phase_name : runtime_phase -> string

(** [runtime_counter_name ctr] returns the symbolic ASCII identifier of [ctr]. *)
val runtime_counter_name : runtime_counter -> string

(** Monotonic nanosecond timestamps recorded on ring-buffer events. *)
module rec Timestamp : sig
  (** Monotonic nanosecond timestamp (`int64` nanoseconds). *)
  type t = int64

  (** [to_int64 ts] converts [ts] into its raw 64-bit nanosecond count. *)
  val to_int64 : t -> int64
end

(** Typed payload serializers for custom [User] events. *)
module rec Type : sig
  (** Codec descriptor for user event payloads of type ['a]. *)
  type 'a t = [ `Runtime_events_type of 'a option ]

  (** Zero-byte [unit] event payload codec. *)
  val unit : unit t

  (** Signed 63-bit [int] event payload codec (`8` bytes). *)
  val int : int t

  (** Begin/end span boundary payload (`Begin` | `End`). *)
  type span =
    | Begin
    | End

  (** Codec for [span] begin/end markers. *)
  val span : span t

  (** [register ~encode ~decode] registers a custom binary codec (`encode buf v -> byte_len`,
      `decode buf byte_len -> v`) up to `1024` bytes per payload. *)
  val register : encode:(bytes -> 'a -> int) -> decode:(bytes -> int -> 'a) -> 'a t

  (** [id ty] returns the unique integer codec identifier of [ty]. *)
  val id : 'a t -> int
end

(** User-defined application tracing events. *)
module rec User : sig
  (** Extensible tag classifying registered user events. *)
  type tag = ..

  (** Handle to a registered user event carrying payload ['a]. *)
  type 'a t = [ `Runtime_events_user of 'a option ]

  (** [register name tag ty] registers a user event named [name] with [tag] and payload codec [ty]. *)
  val register : string -> tag -> 'a Type.t -> 'a t

  (** [write ev v] serializes and writes `(ev, v)` into the calling domain's ring buffer if active. *)
  val write : 'a t -> 'a -> unit

  (** [name ev] returns the symbolic name of [ev]. *)
  val name : 'a t -> string

  (** [tag ev] returns the extensible [tag] of [ev], or raises if unknown. *)
  val tag : 'a t -> tag
end

(** Consumer callback suites passed to [read_poll]. *)
module rec Callbacks : sig
  (** Immutable or extensible consumer callback registry. *)
  type t = [ `Runtime_events_callbacks of int ]

  (** [create ?runtime_begin ?runtime_end ?runtime_counter ?alloc ?lifecycle ?lost_events ()]
      builds a callback suite for built-in runtime events. *)
  val create :
    ?runtime_begin:(int -> Timestamp.t -> runtime_phase -> unit) ->
    ?runtime_end:(int -> Timestamp.t -> runtime_phase -> unit) ->
    ?runtime_counter:(int -> Timestamp.t -> runtime_counter -> int -> unit) ->
    ?alloc:(int -> Timestamp.t -> int array -> unit) ->
    ?lifecycle:(int -> Timestamp.t -> lifecycle -> int option -> unit) ->
    ?lost_events:(int -> int -> unit) ->
    unit ->
    t

  (** [add_user_event ty handler cbs] returns an extended callback suite dispatching user events
      of payload type [ty] to `handler domain_id ts ev payload`. *)
  val add_user_event :
    'a Type.t ->
    (int -> Timestamp.t -> 'a User.t -> 'a -> unit) ->
    t ->
    t
end

(** Handle to a local or external-process ring-buffer consumer cursor. *)
type cursor

(** [start ()] initializes and activates per-domain runtime-events ring buffers. *)
val start : unit -> unit

(** [pause ()] temporarily suspends event emission without freeing ring buffers. *)
val pause : unit -> unit

(** [resume ()] resumes event emission after [pause ()]. *)
val resume : unit -> unit

(** [create_cursor target] opens a consumer cursor for the current process (`None`) or external
    `(dir, pid)` ring file (`Some (dir, pid)`). *)
val create_cursor : (string * int) option -> cursor

(** [free_cursor cur] closes and releases resources associated with [cur]. *)
val free_cursor : cursor -> unit

(** [read_poll cur cbs max_events] consumes available events from [cur] up to optional [max_events],
    enforcing OCaml 5.5.2 [OSEC-2026-25] ring-buffer head/tail/frame bounds validation and
    [OSEC-2026-26] strictly positive cursor advancement & guaranteed loop termination.
    @param cur Active ring-buffer cursor.
    @param cbs Consumer callbacks invoked per decoded event.
    @param max_events Optional cap on total events processed in this poll call.
    @return Number of events decoded and dispatched. *)
val read_poll : cursor -> Callbacks.t -> int option -> int
