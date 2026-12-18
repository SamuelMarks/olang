(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Gc] — generational & non-moving major
    garbage collector statistics, pacing controls, finalisers, alarms, and OCaml 5.3 [Memprof]. *)

(** Heap and collection statistics snapshot returned by [stat] and [quick_stat]. *)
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

(** Tunable GC pacing and minor-heap sizing parameters returned by [get] and updated via [set]. *)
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

(** [stat ()] triggers a full heap scan to compute exact live/free word and block counts.
    @return Exact [stat] snapshot across all active domains. *)
val stat : unit -> stat

(** [quick_stat ()] returns cached GC statistics in [O(1)] time without scanning the major heap.
    @return Cached [stat] snapshot. *)
val quick_stat : unit -> stat

(** [counters ()] returns [(minor_words, promoted_words, major_words)] in [O(1)] time.
    @return Triple of cumulative word allocation counters. *)
val counters : unit -> float * float * float

(** [minor_words ()] returns cumulative words allocated in minor heaps since program start.
    @return Cumulative minor-heap word count as a [float]. *)
val minor_words : unit -> float

(** [get ()] returns the current GC tuning [control] record.
    @return Active GC [control] configuration. *)
val get : unit -> control

(** [set ctrl] applies new GC tuning parameters from [ctrl].
    @param ctrl Desired GC [control] configuration. *)
val set : control -> unit

(** [minor ()] triggers an immediate stop-the-world minor collection across active domains. *)
val minor : unit -> unit

(** [major_slice work] performs an incremental slice of major mark/sweep work.
    @param work Requested work budget (`0` for automatic slice sizing).
    @return Remaining major-cycle budget estimate. *)
val major_slice : int -> int

(** [major ()] completes the current major GC cycle. *)
val major : unit -> unit

(** [full_major ()] finishes the current major cycle and runs a complete additional major cycle
    so newly unreachable weak slots, ephemerons, and finalisers are processed. *)
val full_major : unit -> unit

(** [compact ()] runs a full major collection and releases empty major-heap pools/arenas. *)
val compact : unit -> unit

(** [print_stat oc] writes a formatted summary of [stat ()] to output channel [oc].
    @param oc Destination output channel. *)
val print_stat : Stdlib.out_channel -> unit

(** [allocated_bytes ()] returns total bytes allocated since program startup.
    @return Cumulative allocated byte count as a [float]. *)
val allocated_bytes : unit -> float

(** [get_minor_free ()] returns the remaining free words in the calling domain's minor arena.
    @return Remaining free minor-heap words. *)
val get_minor_free : unit -> int

(** [finalise fn v] registers [fn] to run with [v] once heap block [v] becomes unreachable
    (supporting safe resurrection of [v] during [fn]).
    @param fn Finalisation callback receiving [v].
    @param v Heap-allocated non-lazy value to monitor.
    @raise Invalid_argument if [v] is a tagged immediate or static non-collectible block. *)
val finalise : ('a -> unit) -> 'a -> unit

(** [finalise_last fn v] registers [fn ()] to run after [v] becomes unreachable and all
    resurrecting [finalise] callbacks have completed (without passing [v] so [v] cannot resurrect).
    @param fn Zero-argument finalisation callback.
    @param v Heap-allocated value to monitor.
    @raise Invalid_argument if [v] is a tagged immediate or static block. *)
val finalise_last : (unit -> unit) -> 'a -> unit

(** [finalise_release ()] notifies the GC that a running finaliser may safely allow subsequent
    finalisers to execute concurrently or re-entrantly. *)
val finalise_release : unit -> unit

(** Handle to a periodic major-GC completion alarm. *)
type alarm

(** [create_alarm fn] schedules [fn ()] to run at the end of every major GC cycle until deleted.
    @param fn Alarm callback invoked after each major collection.
    @return Handle used to cancel the alarm via [delete_alarm]. *)
val create_alarm : (unit -> unit) -> alarm

(** [delete_alarm a] permanently cancels major-GC alarm [a].
    @param a Alarm handle previously returned by [create_alarm]. *)
val delete_alarm : alarm -> unit

(** [eventlog_pause ()] pauses runtime tracing emission (legacy alias for [Runtime_events.pause]). *)
val eventlog_pause : unit -> unit

(** [eventlog_resume ()] resumes runtime tracing emission (legacy alias for [Runtime_events.resume]). *)
val eventlog_resume : unit -> unit

(** [ramp_up fn] suspends automatic major-GC pacing during the allocation burst in [fn ()]
    (OCaml 5.4+), returning [(result, deferred_ramp_words)] for later [ramp_down].
    @param fn Callback performing a bulk initialization or ramp-up allocation phase.
    @return Pair [(res, suspended_words)] of [fn ()]'s result and deferred major words. *)
val ramp_up : (unit -> 'a) -> 'a * int

(** [ramp_down words] resumes normal major-GC pacing for [words] previously deferred by [ramp_up]
    (OCaml 5.4+).
    @param words Deferred word count returned by [ramp_up]. *)
val ramp_down : int -> unit

(** OCaml 5.5+ runtime GC tunable parameters ([Gc.Tweak]) for experimental/diagnostic pacing. *)
module Tweak : sig
  (** [set name value] updates named GC tunable parameter [name] to [value].
      @param name Canonical GC tweak parameter identifier.
      @param value Replacement integer parameter value.
      @raise Invalid_argument if [name] is not a recognized GC tweak parameter. *)
  val set : string -> int -> unit

  (** [get name] returns the current integer value of named GC tunable parameter [name].
      @param name Canonical GC tweak parameter identifier.
      @return Current integer value of [name].
      @raise Invalid_argument if [name] is not a recognized GC tweak parameter. *)
  val get : string -> int

  (** [list_active ()] returns [(name, value)] pairs for all GC tweak parameters currently set to
      non-default values.
      @return Association list of active non-default GC tweak parameters. *)
  val list_active : unit -> (string * int) list
end

(** OCaml 5.3+ statistical memory profiler tracking sampled minor/major allocations, promotions,
    and deallocations per domain with Bernoulli Poisson-approximated sampling. *)
module rec Memprof : sig
  (** Handle to an active or stopped statistical profiling session. *)
  type t

  (** Origin of a sampled heap allocation. *)
  type allocation_source =
    | Normal
    | Marshal
    | Custom
    | Map_file

  (** Metadata describing a sampled heap allocation event. *)
  type allocation = private {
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

  (** Default no-op tracker ignoring all sampled allocations. *)
  val null_tracker : ('minor, 'major) tracker

  (** [start ~sampling_rate ?callstack_size tracker] begins statistical memory profiling on the
      calling domain (and inherited child domains) at expected rate [sampling_rate] samples/word.
      @param sampling_rate Probability in [[0.0, 1.0]] of sampling each allocated word.
      @param callstack_size Maximum callstack frames captured per sample (defaults to [max_int]).
      @param tracker Allocation/promotion/deallocation callback record.
      @return Active [Memprof.t] session handle.
      @raise Invalid_argument if [sampling_rate] is outside [[0.0, 1.0]] or [callstack_size < 0].
      @raise Failure if a [Memprof] session is already running on the calling domain. *)
  val start :
    sampling_rate:float ->
    ?callstack_size:int ->
    ('minor, 'major) tracker ->
    t

  (** [stop ()] stops the active [Memprof] session on the calling domain while retaining pending
      promotion/deallocation callbacks for already-sampled blocks until [discard] is called.
      @raise Failure if no [Memprof] session is currently active on the calling domain. *)
  val stop : unit -> unit

  (** [discard session] discards all remaining tracked-block callbacks belonging to a stopped
      [session].
      @param session Stopped [Memprof.t] handle.
      @raise Failure if [session] has not yet been stopped. *)
  val discard : t -> unit
end
