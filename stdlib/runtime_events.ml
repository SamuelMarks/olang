(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 companion system library module: [Runtime_events] — ring-buffer
    tracing, custom [Type]/[User] codecs, and [OSEC-2026-25]/[OSEC-2026-26]-hardened [read_poll]. *)

(** Built-in GC and allocator counter metrics. *)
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

(** [lifecycle_name ev] maps [ev] to its canonical string name. *)
let lifecycle_name : lifecycle -> string = function
  | EV_RING_START -> "EV_RING_START"
  | EV_RING_STOP -> "EV_RING_STOP"
  | EV_RING_PAUSE -> "EV_RING_PAUSE"
  | EV_RING_RESUME -> "EV_RING_RESUME"
  | EV_FORK_PARENT -> "EV_FORK_PARENT"
  | EV_FORK_CHILD -> "EV_FORK_CHILD"
  | EV_DOMAIN_SPAWN -> "EV_DOMAIN_SPAWN"
  | EV_DOMAIN_TERMINATE -> "EV_DOMAIN_TERMINATE"

(** [runtime_phase_name ph] maps [ph] to its canonical string name. *)
let runtime_phase_name : runtime_phase -> string = function
  | EV_EXPLICIT_GC_SET -> "explicit_gc_set"
  | EV_EXPLICIT_GC_STAT -> "explicit_gc_stat"
  | EV_EXPLICIT_GC_MINOR -> "explicit_gc_minor"
  | EV_EXPLICIT_GC_MAJOR -> "explicit_gc_major"
  | EV_EXPLICIT_GC_FULL_MAJOR -> "explicit_gc_full_major"
  | EV_EXPLICIT_GC_COMPACT -> "explicit_gc_compact"
  | EV_MAJOR -> "major"
  | EV_MAJOR_SWEEP -> "major_sweep"
  | EV_MAJOR_MARK_ROOTS -> "major_mark_roots"
  | EV_MAJOR_MARK -> "major_mark"
  | EV_MINOR -> "minor"
  | EV_MINOR_LOCAL_ROOTS -> "minor_local_roots"
  | EV_MINOR_FINALIZED -> "minor_finalized"
  | EV_EXPLICIT_GC_MAJOR_SLICE -> "explicit_gc_major_slice"
  | EV_FINALISE_UPDATE_FIRST -> "finalise_update_first"
  | EV_FINALISE_UPDATE_LAST -> "finalise_update_last"
  | EV_INTERRUPT_REMOTE -> "interrupt_remote"
  | EV_MAJOR_EPHE_MARK -> "major_ephe_mark"
  | EV_MAJOR_EPHE_SWEEP -> "major_ephe_sweep"
  | EV_MAJOR_FINISH_MARKING -> "major_finish_marking"
  | EV_MAJOR_GC_CYCLE_DOMAINS -> "major_gc_cycle_domains"
  | EV_MAJOR_GC_PHASE_CHANGE -> "major_gc_phase_change"
  | EV_MAJOR_GC_STW -> "major_gc_stw"
  | EV_MAJOR_MARK_OPPORTUNISTIC -> "major_mark_opportunistic"
  | EV_MAJOR_SLICE -> "major_slice"
  | EV_MAJOR_FINISH_CYCLE -> "major_finish_cycle"
  | EV_MINOR_CLEAR -> "minor_clear"
  | EV_MINOR_FINALIZERS_OLDIFY -> "minor_finalizers_oldify"
  | EV_MINOR_GLOBAL_ROOTS -> "minor_global_roots"
  | EV_MINOR_LEAVE_BARRIER -> "minor_leave_barrier"
  | EV_STW_API_BARRIER -> "stw_api_barrier"
  | EV_STW_HANDLER -> "stw_handler"
  | EV_STW_LEADER -> "stw_leader"
  | EV_MAJOR_FINISH_SWEEPING -> "major_finish_sweeping"
  | EV_MINOR_FINALIZERS_ADMIN -> "minor_finalizers_admin"
  | EV_MINOR_REMEMBERED_SET -> "minor_remembered_set"
  | EV_MINOR_REMEMBERED_SET_PROMOTE -> "minor_remembered_set_promote"
  | EV_MINOR_LOCAL_ROOTS_PROMOTE -> "minor_local_roots_promote"
  | EV_DOMAIN_CONDITION_WAIT -> "domain_condition_wait"
  | EV_DOMAIN_RESIZE_HEAP_RESERVATION -> "domain_resize_heap_reservation"
  | EV_COMPACT -> "compact"
  | EV_COMPACT_EVACUATE -> "compact_evacuate"
  | EV_COMPACT_FORWARD -> "compact_forward"
  | EV_COMPACT_RELEASE -> "compact_release"
  | EV_MAJOR_MEMPROF_ROOTS -> "major_memprof_roots"
  | EV_MAJOR_MEMPROF_CLEAN -> "major_memprof_clean"

(** [runtime_counter_name ctr] maps [ctr] to its canonical string name. *)
let runtime_counter_name : runtime_counter -> string = function
  | EV_C_FORCE_MINOR_ALLOC_SMALL -> "force_minor_alloc_small"
  | EV_C_FORCE_MINOR_MAKE_VECT -> "force_minor_make_vect"
  | EV_C_FORCE_MINOR_SET_MINOR_HEAP_SIZE -> "force_minor_set_minor_heap_size"
  | EV_C_FORCE_MINOR_MEMPROF -> "force_minor_memprof"
  | EV_C_MINOR_PROMOTED -> "minor_promoted"
  | EV_C_MINOR_ALLOCATED -> "minor_allocated"
  | EV_C_REQUEST_MAJOR_ALLOC_SHR -> "request_major_alloc_shr"
  | EV_C_REQUEST_MAJOR_ADJUST_GC_SPEED -> "request_major_adjust_gc_speed"
  | EV_C_REQUEST_MINOR_REALLOC_REF_TABLE -> "request_minor_realloc_ref_table"
  | EV_C_REQUEST_MINOR_REALLOC_EPHE_REF_TABLE -> "request_minor_realloc_ephe_ref_table"
  | EV_C_REQUEST_MINOR_REALLOC_CUSTOM_TABLE -> "request_minor_realloc_custom_table"
  | EV_C_MAJOR_HEAP_POOL_WORDS -> "major_heap_pool_words"
  | EV_C_MAJOR_HEAP_POOL_LIVE_WORDS -> "major_heap_pool_live_words"
  | EV_C_MAJOR_HEAP_LARGE_WORDS -> "major_heap_large_words"
  | EV_C_MAJOR_HEAP_POOL_FRAG_WORDS -> "major_heap_pool_frag_words"
  | EV_C_MAJOR_HEAP_POOL_LIVE_BLOCKS -> "major_heap_pool_live_blocks"
  | EV_C_MAJOR_HEAP_LARGE_BLOCKS -> "major_heap_large_blocks"

(** Monotonic nanosecond timestamps. *)
module Timestamp = struct
  (** Monotonic 64-bit nanosecond count. *)
  type t = int64

  (** [to_int64 ts] returns [ts]. *)
  let to_int64 (ts : t) : int64 = ts
end

(** Starts runtime-events ring buffers in [olang-rt]. *)
external rt_start : unit -> unit = "caml_runtime_events_start"

(** Pauses runtime-events emission in [olang-rt]. *)
external rt_pause : unit -> unit = "caml_runtime_events_pause"

(** Resumes runtime-events emission in [olang-rt]. *)
external rt_resume : unit -> unit = "caml_runtime_events_resume"

(** Emits serialized user event `(ev_id, type_id, buf, byte_len)` into calling domain's ring. *)
external rt_write_user_event : int -> int -> bytes -> int -> unit = "caml_runtime_events_user_write"

(** Raw ring snapshot `(domain_id, capacity_words, tail_word, head_word, ring_bytes)` read from [olang-rt]. *)
type raw_ring_view = {
  dom_id : int;
  cap_words : int;
  tail_word : int64;
  head_word : int64;
  payload : bytes;
}

(** Low-level cursor handle managed by [olang-rt]. *)
type raw_cursor

(** Opens a local or external-process ring cursor in [olang-rt]. *)
external rt_create_cursor : (string * int) option -> raw_cursor = "caml_runtime_events_create_cursor"

(** Frees [raw_cursor] in [olang-rt]. *)
external rt_free_cursor : raw_cursor -> unit = "caml_runtime_events_free_cursor"

(** Fetches snapshots of active domain rings and advances kernel/shm read pointers after validation. *)
external rt_snapshot_rings : raw_cursor -> raw_ring_view array = "caml_runtime_events_snapshot_rings"

(** Commits validated consumer read cursor [new_tail] for domain [dom_id] on [raw_cursor]. *)
external rt_advance_cursor : raw_cursor -> int -> int64 -> unit = "caml_runtime_events_advance_cursor"

(** Maximum user event payload size in bytes (`1024`). *)
let max_user_payload_bytes : int = 1024

(** Typed payload serializers for custom [User] events. *)
module Type = struct
  (** Begin/end span boundary payload. *)
  type span =
    | Begin
    | End

  (** Internal codec descriptor bundling unique [codec_id], [encode], and [decode]. *)
  type 'a codec_repr = {
    codec_id : int;
    encode : bytes -> 'a -> int;
    decode : bytes -> int -> 'a;
  }

  (** Codec descriptor handle matching [runtime_events.mli]. *)
  type 'a t = [ `Runtime_events_type of 'a option ]

  (** Zero-cost projection from internal codec record to ['a t]. *)
  external to_ty : 'a codec_repr -> 'a t = "%identity"

  (** Zero-cost projection from ['a t] to internal codec record. *)
  external of_ty : 'a t -> 'a codec_repr = "%identity"

  (** Monotonic counter for custom codec registrations (`>= 3`). *)
  let next_codec_id : int Atomic.t = Atomic.make 3

  (** [id ty] returns [ty.codec_id]. *)
  let id (ty : 'a t) : int = (of_ty ty).codec_id

  (** Encodes [v] using [ty]. *)
  let encode_val (ty : 'a t) (buf : bytes) (v : 'a) : int = (of_ty ty).encode buf v

  (** Decodes [len] bytes from [buf] using [ty]. *)
  let decode_val (ty : 'a t) (buf : bytes) (len : int) : 'a = (of_ty ty).decode buf len

  (** Writes 64-bit little-endian integer [v] at [buf[ofs..ofs+7]]. *)
  let put_le64 (buf : bytes) (ofs : int) (v : int64) : unit =
    for k = 0 to 7 do
      let byte_v = Int64.to_int (Int64.logand (Int64.shift_right_logical v (k * 8)) 0xFFL) in
      Bytes.set buf (ofs + k) (Char.chr byte_v)
    done

  (** Reads 64-bit little-endian integer from [buf[ofs..ofs+7]]. *)
  let get_le64 (buf : bytes) (ofs : int) : int64 =
    let acc = ref 0L in
    for k = 7 downto 0 do
      let b = Int64.of_int (Char.code (Bytes.get buf (ofs + k))) in
      acc := Int64.logor (Int64.shift_left !acc 8) b
    done;
    !acc

  (** Zero-byte [unit] codec (`codec_id = 0`). *)
  let unit : unit t =
    to_ty
      {
        codec_id = 0;
        encode = (fun _ () -> 0);
        decode = (fun _ _ -> ());
      }

  (** 8-byte little-endian [int] codec (`codec_id = 1`). *)
  let int : int t =
    to_ty
      {
        codec_id = 1;
        encode =
          (fun buf n ->
            put_le64 buf 0 (Int64.of_int n);
            8);
        decode =
          (fun buf len ->
            if len < 8 then failwith "Runtime_events.Type.int: truncated payload (OSEC-2026-25)";
            Int64.to_int (get_le64 buf 0));
      }

  (** 1-byte [span] codec (`codec_id = 2`). *)
  let span : span t =
    to_ty
      {
        codec_id = 2;
        encode =
          (fun buf sp ->
            Bytes.set buf 0 (match sp with Begin -> Char.chr 0 | End -> Char.chr 1);
            1);
        decode =
          (fun buf len ->
            if len < 1 then failwith "Runtime_events.Type.span: truncated payload (OSEC-2026-25)";
            if Char.code (Bytes.get buf 0) = 0 then Begin else End);
      }

  (** [register ~encode ~decode] allocates a fresh codec ID and wraps [encode]/[decode]. *)
  let register ~(encode : bytes -> 'a -> int) ~(decode : bytes -> int -> 'a) : 'a t =
    let cid = Atomic.fetch_and_add next_codec_id 1 in
    to_ty { codec_id = cid; encode; decode }
end

(** Untyped registry entry so [read_poll] can reconstruct registered [User.t] descriptors safely. *)
type any_user_desc = {
  u_id : int;
  u_codec_id : int;
  u_repr : Obj.t;
}

(** Global lock-free list of registered user event descriptors. *)
let user_registry : any_user_desc list Atomic.t = Atomic.make []

(** User-defined application tracing events. *)
module User = struct
  (** Extensible tag classifying registered user events. *)
  type tag = ..

  (** Internal registered user event descriptor. *)
  type 'a ev_repr = {
    ev_id : int;
    ev_name : string;
    ev_tag : tag;
    ev_type : 'a Type.t;
  }

  (** Registered user event handle matching [runtime_events.mli]. *)
  type 'a t = [ `Runtime_events_user of 'a option ]

  (** Zero-cost projection from internal descriptor to ['a t]. *)
  external to_ev : 'a ev_repr -> 'a t = "%identity"

  (** Zero-cost projection from ['a t] to internal descriptor. *)
  external of_ev : 'a t -> 'a ev_repr = "%identity"

  (** Monotonic event ID allocator (`0, 1, 2, ...`). *)
  let next_ev_id : int Atomic.t = Atomic.make 0

  (** [register name tag ty] registers a new user event and publishes it in [user_registry]. *)
  let register (ev_name : string) (ev_tag : tag) (ev_type : 'a Type.t) : 'a t =
    let ev_id = Atomic.fetch_and_add next_ev_id 1 in
    let desc = to_ev { ev_id; ev_name; ev_tag; ev_type } in
    let entry =
      {
        u_id = ev_id;
        u_codec_id = Type.id ev_type;
        u_repr = Obj.repr desc;
      }
    in
    let rec push () =
      let old = Atomic.get user_registry in
      if not (Atomic.compare_and_set user_registry old (entry :: old)) then push ()
    in
    push ();
    desc

  (** [write ev v] encodes [v] into a bounded 1024-byte scratch buffer and emits it to [olang-rt]. *)
  let write (ev_h : 'a t) (v : 'a) : unit =
    let ev = of_ev ev_h in
    let scratch = Bytes.create max_user_payload_bytes in
    let nbytes = Type.encode_val ev.ev_type scratch v in
    if nbytes < 0 || nbytes > max_user_payload_bytes then
      invalid_arg "Runtime_events.User.write: encoded length out of [0..1024] bounds";
    rt_write_user_event ev.ev_id (Type.id ev.ev_type) scratch nbytes

  (** [name ev] returns [ev.ev_name]. *)
  let name (ev : 'a t) : string = (of_ev ev).ev_name

  (** [tag ev] returns [ev.ev_tag]. *)
  let tag (ev : 'a t) : tag = (of_ev ev).ev_tag
end

(** Untyped user-event dispatcher invoked by [read_poll] when `codec_id` matches. *)
type user_cb_entry = {
  cb_codec_id : int;
  cb_invoke : int -> Timestamp.t -> Obj.t -> bytes -> int -> unit;
}

(** Internal immutable consumer callback record. *)
type callbacks_repr = {
  on_begin : (int -> Timestamp.t -> runtime_phase -> unit) option;
  on_end : (int -> Timestamp.t -> runtime_phase -> unit) option;
  on_counter : (int -> Timestamp.t -> runtime_counter -> int -> unit) option;
  on_alloc : (int -> Timestamp.t -> int array -> unit) option;
  on_lifecycle : (int -> Timestamp.t -> lifecycle -> int option -> unit) option;
  on_lost : (int -> int -> unit) option;
  user_cbs : user_cb_entry list;
}

(** Consumer callback suites passed to [read_poll]. *)
module Callbacks = struct
  (** Immutable consumer callback handle matching [runtime_events.mli]. *)
  type t = [ `Runtime_events_callbacks of int ]

  (** Zero-cost projection from internal callback suite to {!t}. *)
  external to_cbs : callbacks_repr -> t = "%identity"

  (** Zero-cost projection from {!t} to internal callback suite. *)
  external of_cbs : t -> callbacks_repr = "%identity"

  (** [create ?runtime_begin ... ()] builds an immutable callback suite. *)
  let create
      ?(runtime_begin : (int -> Timestamp.t -> runtime_phase -> unit) option)
      ?(runtime_end : (int -> Timestamp.t -> runtime_phase -> unit) option)
      ?(runtime_counter : (int -> Timestamp.t -> runtime_counter -> int -> unit) option)
      ?(alloc : (int -> Timestamp.t -> int array -> unit) option)
      ?(lifecycle : (int -> Timestamp.t -> lifecycle -> int option -> unit) option)
      ?(lost_events : (int -> int -> unit) option)
      () : t =
    to_cbs
      {
        on_begin = runtime_begin;
        on_end = runtime_end;
        on_counter = runtime_counter;
        on_alloc = alloc;
        on_lifecycle = lifecycle;
        on_lost = lost_events;
        user_cbs = [];
      }

  (** [add_user_event ty handler cbs] prepends a typed user-event callback for [ty]. *)
  let add_user_event
      (ty : 'a Type.t)
      (handler : int -> Timestamp.t -> 'a User.t -> 'a -> unit)
      (cbs_h : t) : t =
    let cbs = of_cbs cbs_h in
    let entry =
      {
        cb_codec_id = Type.id ty;
        cb_invoke =
          (fun dom ts raw_ev payload_buf payload_len ->
            let ev : 'a User.t = Obj.obj raw_ev in
            let decoded = Type.decode_val ty payload_buf payload_len in
            handler dom ts ev decoded);
      }
    in
    to_cbs { cbs with user_cbs = entry :: cbs.user_cbs }
end

(** Managed ring-buffer cursor tracking closed state and per-domain monotonic read positions. *)
type cursor = {
  raw : raw_cursor;
  mutable is_closed : bool;
  last_tails : (int * int64) list ref;
}

(** [start ()] starts ring buffers in [olang-rt]. *)
let start () : unit = rt_start ()

(** [pause ()] pauses ring buffers in [olang-rt]. *)
let pause () : unit = rt_pause ()

(** [resume ()] resumes ring buffers in [olang-rt]. *)
let resume () : unit = rt_resume ()

(** [create_cursor target] opens a new validated [cursor]. *)
let create_cursor (target : (string * int) option) : cursor =
  { raw = rt_create_cursor target; is_closed = false; last_tails = ref [] }

(** [free_cursor cur] idempotently closes [cur]. *)
let free_cursor (cur : cursor) : unit =
  if not cur.is_closed then (
    cur.is_closed <- true;
    rt_free_cursor cur.raw)

(** Reads 64-bit little-endian word at validated byte offset [ofs] inside [buf]. *)
let read_word64 (buf : bytes) (ofs : int) : int64 =
  let acc = ref 0L in
  for k = 7 downto 0 do
    let b = Int64.of_int (Char.code (Bytes.get buf (ofs + k))) in
    acc := Int64.logor (Int64.shift_left !acc 8) b
  done;
  !acc

(** Decodes built-in `lifecycle` ordinal (`0..7`) safely (`None` if out of range). *)
let decode_lifecycle (code : int) : lifecycle option =
  match code with
  | 0 -> Some EV_RING_START
  | 1 -> Some EV_RING_STOP
  | 2 -> Some EV_RING_PAUSE
  | 3 -> Some EV_RING_RESUME
  | 4 -> Some EV_FORK_PARENT
  | 5 -> Some EV_FORK_CHILD
  | 6 -> Some EV_DOMAIN_SPAWN
  | 7 -> Some EV_DOMAIN_TERMINATE
  | _ -> None

(** Decodes built-in `runtime_phase` ordinal (`0..46`) safely (`None` if out of range). *)
let phases_table : runtime_phase array =
  [|
    EV_EXPLICIT_GC_SET; EV_EXPLICIT_GC_STAT; EV_EXPLICIT_GC_MINOR; EV_EXPLICIT_GC_MAJOR;
    EV_EXPLICIT_GC_FULL_MAJOR; EV_EXPLICIT_GC_COMPACT; EV_MAJOR; EV_MAJOR_SWEEP;
    EV_MAJOR_MARK_ROOTS; EV_MAJOR_MARK; EV_MINOR; EV_MINOR_LOCAL_ROOTS; EV_MINOR_FINALIZED;
    EV_EXPLICIT_GC_MAJOR_SLICE; EV_FINALISE_UPDATE_FIRST; EV_FINALISE_UPDATE_LAST;
    EV_INTERRUPT_REMOTE; EV_MAJOR_EPHE_MARK; EV_MAJOR_EPHE_SWEEP; EV_MAJOR_FINISH_MARKING;
    EV_MAJOR_GC_CYCLE_DOMAINS; EV_MAJOR_GC_PHASE_CHANGE; EV_MAJOR_GC_STW;
    EV_MAJOR_MARK_OPPORTUNISTIC; EV_MAJOR_SLICE; EV_MAJOR_FINISH_CYCLE; EV_MINOR_CLEAR;
    EV_MINOR_FINALIZERS_OLDIFY; EV_MINOR_GLOBAL_ROOTS; EV_MINOR_LEAVE_BARRIER;
    EV_STW_API_BARRIER; EV_STW_HANDLER; EV_STW_LEADER; EV_MAJOR_FINISH_SWEEPING;
    EV_MINOR_FINALIZERS_ADMIN; EV_MINOR_REMEMBERED_SET; EV_MINOR_REMEMBERED_SET_PROMOTE;
    EV_MINOR_LOCAL_ROOTS_PROMOTE; EV_DOMAIN_CONDITION_WAIT;
    EV_DOMAIN_RESIZE_HEAP_RESERVATION; EV_COMPACT; EV_COMPACT_EVACUATE; EV_COMPACT_FORWARD;
    EV_COMPACT_RELEASE; EV_MAJOR_MEMPROF_ROOTS; EV_MAJOR_MEMPROF_CLEAN;
  |]

(** Decodes built-in `runtime_counter` ordinal (`0..16`) safely (`None` if out of range). *)
let counters_table : runtime_counter array =
  [|
    EV_C_FORCE_MINOR_ALLOC_SMALL; EV_C_FORCE_MINOR_MAKE_VECT;
    EV_C_FORCE_MINOR_SET_MINOR_HEAP_SIZE; EV_C_FORCE_MINOR_MEMPROF; EV_C_MINOR_PROMOTED;
    EV_C_MINOR_ALLOCATED; EV_C_REQUEST_MAJOR_ALLOC_SHR; EV_C_REQUEST_MAJOR_ADJUST_GC_SPEED;
    EV_C_REQUEST_MINOR_REALLOC_REF_TABLE; EV_C_REQUEST_MINOR_REALLOC_EPHE_REF_TABLE;
    EV_C_REQUEST_MINOR_REALLOC_CUSTOM_TABLE; EV_C_MAJOR_HEAP_POOL_WORDS;
    EV_C_MAJOR_HEAP_POOL_LIVE_WORDS; EV_C_MAJOR_HEAP_LARGE_WORDS;
    EV_C_MAJOR_HEAP_POOL_FRAG_WORDS; EV_C_MAJOR_HEAP_POOL_LIVE_BLOCKS;
    EV_C_MAJOR_HEAP_LARGE_BLOCKS;
  |]

(** Looks up previously observed tail for domain [dom] (`None` on first poll). *)
let rec lookup_prev_tail (dom : int) : (int * int64) list -> int64 option = function
  | [] -> None
  | (d, t) :: rest -> if d = dom then Some t else lookup_prev_tail dom rest

(** Updates stored tail for domain [dom]. *)
let rec update_prev_tail (dom : int) (nt : int64) : (int * int64) list -> (int * int64) list =
  function
  | [] -> [ (dom, nt) ]
  | (d, t) :: rest ->
      if d = dom then (dom, nt) :: rest else (d, t) :: update_prev_tail dom nt rest

(** [read_poll cur cbs max_events] consumes events across all active domain rings while enforcing:
    - [OSEC-2026-25]: power-of-two capacity validation, `0 <= tail <= head`, `head - tail <= cap`,
      and strict frame byte bounds (`ofs >= 0 && frame_bytes >= 16 && ofs <= blen - frame_bytes`)
      before any buffer read or payload copy;
    - [OSEC-2026-26]: strictly positive word step (`ev_words >= 2`) on every iteration and hard
      upper bound on loop steps so corrupted shared-memory headers can never loop infinitely. *)
let read_poll (cur : cursor) (cbs_h : Callbacks.t) (max_events : int option) : int =
  let cbs = Callbacks.of_cbs cbs_h in
  if cur.is_closed then failwith "Runtime_events.read_poll: cursor is closed";
  let budget =
    match max_events with
    | None -> -1 lsr 1
    | Some m ->
        if m < 0 then invalid_arg "Runtime_events.read_poll: negative max_events" else m
  in
  if budget = 0 then
    0
  else (
    let views = rt_snapshot_rings cur.raw in
    let consumed = ref 0 in
    for vi = 0 to Array.length views - 1 do
      if !consumed < budget then (
        let v = views.(vi) in
        let cap = v.cap_words in
        let blen = Bytes.length v.payload in
        (* OSEC-2026-25: Validate power-of-two capacity and backing buffer byte size. *)
        if cap < 2 || cap land (cap - 1) <> 0 || blen < cap * 8 then
          failwith "Runtime_events.read_poll: corrupted ring buffer geometry (OSEC-2026-25)";
        let cap64 = Int64.of_int cap in
        let mask64 = Int64.sub cap64 1L in
        if Int64.compare v.tail_word 0L < 0 || Int64.compare v.head_word v.tail_word < 0 then
          failwith "Runtime_events.read_poll: inverted head/tail cursors (OSEC-2026-25)";
        let span_words = Int64.sub v.head_word v.tail_word in
        if Int64.compare span_words cap64 > 0 then
          failwith "Runtime_events.read_poll: ring span exceeds capacity (OSEC-2026-25)";
        (* Report lost events if producer overwrote unread slots since our previous poll. *)
        (match lookup_prev_tail v.dom_id !(cur.last_tails) with
        | Some prev_t when Int64.compare v.tail_word prev_t > 0 -> (
            let lost = Int64.to_int (Int64.sub v.tail_word prev_t) in
            match cbs.on_lost with
            | Some fn -> fn v.dom_id lost
            | None -> ())
        | _ -> ());
        let pos =
          ref
            (match lookup_prev_tail v.dom_id !(cur.last_tails) with
            | Some prev_t when Int64.compare prev_t v.tail_word > 0 -> prev_t
            | _ -> v.tail_word)
        in
        let halted = ref false in
        (* OSEC-2026-26: Loop strictly advances !pos by >= 2 words per step up to v.head_word. *)
        while (not !halted) && !consumed < budget && Int64.compare !pos v.head_word < 0 do
          let rem_words = Int64.sub v.head_word !pos in
          if Int64.compare rem_words 2L < 0 then
            halted := true
          else (
            let slot_idx = Int64.to_int (Int64.logand !pos mask64) in
            let byte_ofs = slot_idx * 8 in
            if byte_ofs < 0 || byte_ofs > blen - 16 then
              failwith "Runtime_events.read_poll: header out of bounds (OSEC-2026-25)";
            let hdr = read_word64 v.payload byte_ofs in
            let ts = read_word64 v.payload (byte_ofs + 8) in
            (* Header wire layout: [ev_words : 10 bits (54..63) | kind : 4 bits (50..53) | sub_id : 20 bits (30..49) | byte_arg : 30 bits (0..29)]. *)
            let ev_words = Int64.to_int (Int64.shift_right_logical hdr 54) in
            let ev_kind = Int64.to_int (Int64.logand (Int64.shift_right_logical hdr 50) 0xFL) in
            let sub_id =
              Int64.to_int (Int64.logand (Int64.shift_right_logical hdr 30) 0xFFFFFL)
            in
            let low_arg = Int64.to_int (Int64.logand hdr 0x3FFFFFFFL) in
            (* OSEC-2026-25 & OSEC-2026-26: Reject zero/under-sized or wrapping/truncated frames! *)
            if ev_words < 2 || Int64.compare (Int64.of_int ev_words) rem_words > 0 then
              failwith
                "Runtime_events.read_poll: invalid or non-advancing event length (OSEC-2026-26)";
            let frame_bytes = ev_words * 8 in
            if byte_ofs > blen - frame_bytes then (
              (* Padding wrap record at end of ring: advance past padding without reading out of bounds. *)
              if ev_kind = 15 then
                pos := Int64.add !pos (Int64.of_int ev_words)
              else
                failwith "Runtime_events.read_poll: frame crosses ring end (OSEC-2026-25)")
            else (
              (match ev_kind with
              | 0 -> (
                  match (cbs.on_lifecycle, decode_lifecycle sub_id) with
                  | Some fn, Some lc ->
                      let opt_arg = if low_arg = 0 then None else Some low_arg in
                      fn v.dom_id ts lc opt_arg
                  | _ -> ())
              | 1 -> (
                  if sub_id >= 0 && sub_id < Array.length phases_table then
                    match cbs.on_begin with
                    | Some fn -> fn v.dom_id ts phases_table.(sub_id)
                    | None -> ())
              | 2 -> (
                  if sub_id >= 0 && sub_id < Array.length phases_table then
                    match cbs.on_end with
                    | Some fn -> fn v.dom_id ts phases_table.(sub_id)
                    | None -> ())
              | 3 -> (
                  if sub_id >= 0 && sub_id < Array.length counters_table then
                    let ctr_val =
                      if ev_words >= 3 then Int64.to_int (read_word64 v.payload (byte_ofs + 16))
                      else low_arg
                    in
                    match cbs.on_counter with
                    | Some fn -> fn v.dom_id ts counters_table.(sub_id) ctr_val
                    | None -> ())
              | 4 -> (
                  let count = ev_words - 2 in
                  let buckets =
                    Array.init count (fun k ->
                        Int64.to_int (read_word64 v.payload (byte_ofs + 16 + (k * 8))))
                  in
                  match cbs.on_alloc with
                  | Some fn -> fn v.dom_id ts buckets
                  | None -> ())
              | 5 ->
                  let payload_len = low_arg in
                  if payload_len < 0 || payload_len > max_user_payload_bytes
                     || 16 + payload_len > frame_bytes
                  then
                    failwith
                      "Runtime_events.read_poll: user payload exceeds frame (OSEC-2026-25)";
                  let rec find_ev = function
                    | [] -> None
                    | u :: rest -> if u.u_id = sub_id then Some u else find_ev rest
                  in
                  (match find_ev (Atomic.get user_registry) with
                  | None -> ()
                  | Some udesc ->
                      let sub_buf = Bytes.sub v.payload (byte_ofs + 16) payload_len in
                      List.iter
                        (fun ucb ->
                          if ucb.cb_codec_id = udesc.u_codec_id then
                            ucb.cb_invoke v.dom_id ts udesc.u_repr sub_buf payload_len)
                        cbs.user_cbs)
              | _ -> ());
              incr consumed;
              pos := Int64.add !pos (Int64.of_int ev_words)))
        done;
        cur.last_tails := update_prev_tail v.dom_id !pos !(cur.last_tails);
        rt_advance_cursor cur.raw v.dom_id !pos)
    done;
    !consumed)
