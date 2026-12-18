(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Gc] — [olang-rt] minor/major GC bindings,
    finalisers, alarms, and OCaml 5.3 [Memprof] statistical memory profiler. *)

(** Heap and collection statistics snapshot. *)
type stat = {
  minor_words : float;
  promoted_words : float;
  major_words : float;
  minor_collections : int;
  major_collections : int;
  heap_words : int;
  heap_chunks : int;
  live_words : int;
  live_blocks : int;
  free_words : int;
  free_blocks : int;
  largest_free : int;
  fragments : int;
  compactions : int;
  top_heap_words : int;
  stack_size : int;
  forced_major_collections : int;
  live_stacks_words : int;
}

(** Tunable GC pacing and minor-heap sizing parameters. *)
type control = {
  minor_heap_size : int;
  major_heap_increment : int;
  space_overhead : int;
  verbose : int;
  max_overhead : int;
  stack_limit : int;
  allocation_policy : int;
  window_size : int;
  custom_major_ratio : int;
  custom_minor_ratio : int;
  custom_minor_max_size : int;
}

(** Scans the heap and returns exact GC statistics.
    @param () Unit argument.
    @return Exact [stat] record. *)
external stat : unit -> stat = "caml_gc_stat"

(** Returns cached GC statistics in [O(1)] time.
    @param () Unit argument.
    @return Cached [stat] record. *)
external quick_stat : unit -> stat = "caml_gc_quick_stat"

(** Returns [(minor_words, promoted_words, major_words)].
    @param () Unit argument.
    @return Cumulative word allocation counters. *)
external counters : unit -> float * float * float = "caml_gc_counters"

(** Returns cumulative words allocated on minor heaps.
    @param () Unit argument.
    @return Cumulative minor-heap words. *)
external minor_words : unit -> float = "caml_gc_minor_words"

(** Queries current GC tuning parameters.
    @param () Unit argument.
    @return Active [control] record. *)
external get : unit -> control = "caml_gc_get"

(** Applies new GC tuning parameters.
    @param ctrl Desired [control] record. *)
external set : control -> unit = "caml_gc_set"

(** Triggers a stop-the-world minor GC across active domains.
    @param () Unit argument. *)
external minor : unit -> unit = "caml_gc_minor"

(** Performs an incremental major GC slice.
    @param work Work budget (`0` for automatic).
    @return Remaining budget estimate. *)
external major_slice : int -> int = "caml_gc_major_slice"

(** Completes the current major GC cycle.
    @param () Unit argument. *)
external major : unit -> unit = "caml_gc_major"

(** Finishes the active major cycle and runs one complete additional major cycle.
    @param () Unit argument. *)
external full_major : unit -> unit = "caml_gc_full_major"

(** Runs a full major collection and releases empty major-heap pools.
    @param () Unit argument. *)
external compact : unit -> unit = "caml_gc_compaction"

(** Returns remaining free words in the calling domain's minor heap.
    @param () Unit argument.
    @return Free minor-heap words. *)
external get_minor_free : unit -> int = "caml_get_minor_free" [@@noalloc]

(** Registers a first-class resurrecting finaliser on heap block [v].
    @param fn Finalisation callback taking [v].
    @param v Heap block to monitor. *)
external finalise : ('a -> unit) -> 'a -> unit = "caml_final_register"

(** Registers a non-resurrecting finaliser on heap block [v].
    @param fn Zero-argument finalisation callback.
    @param v Heap block to monitor. *)
external finalise_last : (unit -> unit) -> 'a -> unit = "caml_final_register_called_without_value"

(** Releases the running-finaliser guard in [olang-rt].
    @param () Unit argument. *)
external finalise_release : unit -> unit = "caml_final_release"

(** Pauses runtime eventlog emission.
    @param () Unit argument. *)
external eventlog_pause : unit -> unit = "caml_eventlog_pause"

(** Resumes runtime eventlog emission.
    @param () Unit argument. *)
external eventlog_resume : unit -> unit = "caml_eventlog_resume"

(** Begins an OCaml 5.4+ [ramp_up] major-GC suspension window and returns baseline major words.
    @param () Unit argument.
    @return Baseline cumulative major-allocated words. *)
external raw_ramp_up_begin : unit -> int = "caml_gc_ramp_up_begin"

(** Ends an OCaml 5.4+ [ramp_up] window started at [base_words] and returns deferred words.
    @param base_words Baseline major words returned by [raw_ramp_up_begin].
    @return Deferred major words accumulated during the ramp-up callback. *)
external raw_ramp_up_end : int -> int = "caml_gc_ramp_up_end"

(** Releases [words] of deferred major-GC ramp-up debt (OCaml 5.4+ [ramp_down]).
    @param words Deferred word count returned by [ramp_up]. *)
external ramp_down : int -> unit = "caml_gc_ramp_down"

(** Writes a substring to an [out_channel] for [print_stat].
    @param oc Output channel.
    @param s String buffer.
    @param pos Byte offset.
    @param len Byte length. *)
external raw_output : Stdlib.out_channel -> string -> int -> int -> unit = "caml_ml_output"

(** Formats a signed integer for [print_stat].
    @param fmt Format string.
    @param n Integer value.
    @return Formatted decimal string. *)
external fmt_int : string -> int -> string = "caml_format_int"

(** Formats a float for [print_stat].
    @param fmt Format string.
    @param x Float value.
    @return Formatted float string. *)
external fmt_float : string -> float -> string = "caml_format_float"

(** [allocated_bytes ()] computes total bytes allocated (`(minor + major - promoted) * 8.0`).
    @return Cumulative allocated byte count. *)
let allocated_bytes () : float =
  let min_w, prom_w, maj_w = counters () in
  let bytes_per_word = float_of_int (Sys.word_size / 8) in
  (min_w +. maj_w -. prom_w) *. bytes_per_word

(** [print_stat oc] emits a human-readable summary of [stat ()] to [oc].
    @param oc Destination output channel. *)
let print_stat (oc : Stdlib.out_channel) : unit =
  let st = stat () in
  let nl = String.make 1 (Char.chr 10) in
  let emit s = raw_output oc s 0 (String.length s) in
  emit ("minor_collections: " ^ fmt_int "%d" st.minor_collections ^ nl);
  emit ("major_collections: " ^ fmt_int "%d" st.major_collections ^ nl);
  emit ("compactions:       " ^ fmt_int "%d" st.compactions ^ nl);
  emit ("minor_words:       " ^ fmt_float "%.0f" st.minor_words ^ nl);
  emit ("promoted_words:    " ^ fmt_float "%.0f" st.promoted_words ^ nl);
  emit ("major_words:       " ^ fmt_float "%.0f" st.major_words ^ nl);
  emit ("heap_words:        " ^ fmt_int "%d" st.heap_words ^ nl);
  emit ("live_words:        " ^ fmt_int "%d" st.live_words ^ nl);
  emit ("free_words:        " ^ fmt_int "%d" st.free_words ^ nl);
  emit ("live_stacks_words: " ^ fmt_int "%d" st.live_stacks_words ^ nl)

(** [ramp_up fn] suspends automatic major-GC pacing across [fn ()] and returns [(res, deferred_words)].
    @param fn Ramp-up allocation thunk.
    @return Pair of [fn ()] result and deferred major word count. *)
let ramp_up (fn : unit -> 'a) : 'a * int =
  let base = raw_ramp_up_begin () in
  match fn () with
  | res ->
      let deferred = raw_ramp_up_end base in
      (res, deferred)
  | exception exn ->
      let _ = raw_ramp_up_end base in
      raise exn

(** Periodic major-GC alarm re-arming itself via [finalise_last] on a fresh sentinel ref. *)
type alarm = bool Atomic.t

(** [create_alarm fn] arms a self-renewing [finalise_last] sentinel until [delete_alarm] clears it.
    @param fn Callback invoked at the end of each major GC cycle.
    @return Cancellation handle. *)
let create_alarm (fn : unit -> unit) : alarm =
  let active = Atomic.make true in
  let rec arm () =
    if Atomic.get active then (
      let sentinel = ref 0 in
      finalise_last
        (fun () ->
          if Atomic.get active then (
            arm ();
            fn ()))
        sentinel)
  in
  arm ();
  active

(** [delete_alarm a] atomically disables [a] so subsequent major cycles stop invoking its callback.
    @param a Alarm handle to cancel. *)
let delete_alarm (a : alarm) : unit = Atomic.set a false

(** OCaml 5.5+ runtime GC tunable parameters ([Gc.Tweak]). *)
module Tweak = struct
  (** Updates named GC tunable parameter [name] to [value].
      @param name Canonical GC tweak parameter identifier.
      @param value Replacement integer value. *)
  external set : string -> int -> unit = "caml_gc_tweak_set"

  (** Queries the current integer value of named GC tunable parameter [name].
      @param name Canonical GC tweak parameter identifier.
      @return Current integer value. *)
  external get : string -> int = "caml_gc_tweak_get"

  (** Lists all GC tweak parameters currently modified away from their defaults.
      @param () Unit argument.
      @return Association list [(name, value)] of active tweaks. *)
  external list_active : unit -> (string * int) list = "caml_gc_tweak_list_active"
end

(** OCaml 5.3+ statistical memory profiler interface backed by per-domain [olang-rt] sampling hooks. *)
module Memprof = struct
  (** Origin of a sampled heap allocation. *)
  type allocation_source =
    | Normal
    | Marshal
    | Custom
    | Map_file

  (** Metadata describing a sampled heap allocation event. *)
  type allocation = {
    n_samples : int;
    size : int;
    source : allocation_source;
    callstack : int array;
  }

  (** Callback suite tracking sampled minor blocks, promotions, major blocks, and deallocations. *)
  type ('minor, 'major) tracker = {
    alloc_minor : allocation -> 'minor option;
    alloc_major : allocation -> 'major option;
    promote : 'minor -> 'major option;
    dealloc_minor : 'minor -> unit;
    dealloc_major : 'major -> unit;
  }

  (** Low-level [olang-rt] memprof session handle. *)
  type raw_session

  (** Starts statistical profiling on the calling domain in [olang-rt].
      @param rate Sampling rate in [[0.0, 1.0]].
      @param stack_depth Maximum callstack frames per sample.
      @param tracker Callback suite.
      @return Raw session handle. *)
  external raw_start :
    float -> int -> ('minor, 'major) tracker -> raw_session = "caml_memprof_start"

  (** Stops the active memprof session on the calling domain in [olang-rt], raising [Failure] if none is active.
      @param () Unit argument. *)
  external raw_stop_checked : unit -> unit = "caml_memprof_stop_checked"

  (** Discards all remaining tracked entries associated with stopped [raw_session].
      @param sess Stopped raw session handle. *)
  external raw_discard : raw_session -> unit = "caml_memprof_discard"

  (** Per-domain managed session handle backed by [olang-rt]'s session registry. *)
  type t = {
    raw : raw_session;
    discarded : bool Atomic.t;
  }

  (** Default no-op tracker ignoring all sampled allocations. *)
  let null_tracker : ('minor, 'major) tracker =
    {
      alloc_minor = (fun _ -> None);
      alloc_major = (fun _ -> None);
      promote = (fun _ -> None);
      dealloc_minor = (fun _ -> ());
      dealloc_major = (fun _ -> ());
    }

  (** [start ~sampling_rate ?callstack_size tracker] validates parameters and starts profiling on
      the calling domain (inheriting into child domains spawned while active).
      @param sampling_rate Sampling probability per word in [[0.0, 1.0]].
      @param callstack_size Maximum captured stack frames (default `max_int`).
      @param tracker Tracker callback suite.
      @return Active [Memprof.t] handle. *)
  let start
      ~(sampling_rate : float)
      ?(callstack_size : int = -1 lsr 1)
      (tracker : ('minor, 'major) tracker) : t =
    if sampling_rate <> sampling_rate || sampling_rate < 0.0 || sampling_rate > 1.0 then
      invalid_arg "Gc.Memprof.start: sampling_rate out of [0.0, 1.0] range";
    if callstack_size < 0 then
      invalid_arg "Gc.Memprof.start: negative callstack_size";
    let raw = raw_start sampling_rate callstack_size tracker in
    {
      raw;
      discarded = Atomic.make false;
    }

  (** [stop ()] halts the currently active profiling session on the calling domain. *)
  let stop () : unit = raw_stop_checked ()

  (** [discard sess] releases remaining callbacks on a stopped session.
      @param sess Stopped [Memprof.t] session. *)
  let discard (sess : t) : unit =
    if not (Atomic.get sess.discarded) then (
      raw_discard sess.raw;
      Atomic.set sess.discarded true)
end
