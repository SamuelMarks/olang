(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Domain] — parallel OS execution domains,
    lifecycle hooks, CPU spin-wait relaxation, and isolated Domain-Local Storage ([DLS]). *)

(** Handle representing a spawned parallel execution domain computing a result of type ['a]. *)
type !'a t = 'a Domain.t

(** Unique non-negative integer identifier assigned to an execution domain (`0` for main). *)
type id = private int

(** [spawn f] creates a new parallel OS execution domain with its own minor heap arena,
    propagating split [DLS] keys from the parent domain and evaluating [f ()] concurrently.
    @param f Entry thunk executed on the newly spawned domain.
    @return Handle to the running child domain. *)
val spawn : (unit -> 'a) -> 'a t

(** [join d] blocks the caller until domain [d] terminates, returning its normal result or
    re-raising the uncaught exception that terminated [d].
    @param d Domain handle to await.
    @return Result produced by [d], safe to call multiple times on the same handle. *)
val join : 'a t -> 'a

(** [get_id d] returns the unique domain identifier of [d].
    @param d Domain handle to query.
    @return Unique [id] of domain [d]. *)
val get_id : 'a t -> id

(** [self ()] returns the unique domain identifier of the currently executing domain.
    @return Current domain's [id]. *)
val self : unit -> id

(** [self_index ()] returns a dense 0-based integer index unique among currently running
    domains (`0` on the main domain), recycling indices of terminated domains (OCaml 5.3+).
    @return Dense non-negative index for domain-partitioned tables. *)
val self_index : unit -> int

(** [count ()] returns the number of currently active execution domains (`>= 1`) (OCaml 5.5+).
    @return Live running domain count. *)
val count : unit -> int

(** [cpu_relax ()] emits an architecture pause/yield hint (`YIELD` on AArch64, `PAUSE` on x86_64)
    and polls for pending STW GC safepoints inside spin-wait loops. *)
val cpu_relax : unit -> unit

(** [is_main_domain ()] returns [true] iff the caller is executing on the initial root domain.
    @return [true] on domain [0], [false] on spawned child domains. *)
val is_main_domain : unit -> bool

(** [recommended_domain_count ()] queries hardware concurrency bounds to suggest a default
    domain pool size (`>= 1`).
    @return Positive recommended maximum domain count for CPU-bound workloads. *)
val recommended_domain_count : unit -> int

(** [before_first_spawn fn] registers a one-time initialization hook executed sequentially
    before the first call to [spawn].
    @param fn Initialization callback invoked at most once prior to multicore execution.
    @raise Invalid_argument if [spawn] has already been called at least once. *)
val before_first_spawn : (unit -> unit) -> unit

(** [at_exit fn] registers a LIFO cleanup callback executed on the calling domain immediately
    before that domain terminates.
    @param fn Per-domain termination callback. *)
val at_exit : (unit -> unit) -> unit

(** Isolated per-domain storage slots with optional parent-to-child state splitting. *)
module rec DLS : sig
  (** Typed handle indexing an isolated slot in each domain's local storage array. *)
  type 'a key = [ `Domain_dls_key of 'a option ]

  (** [new_key ?split_from_parent init] allocates a fresh domain-local storage key initialized
      lazily on first access via [init ()], or derived eagerly from an initialized parent slot
      via [split_from_parent] when spawning a child domain.
      @param split_from_parent Optional parent-value transformer invoked on the parent domain
             during [Domain.spawn] whenever the parent has already initialized this key.
      @param init Default initializer invoked lazily on domains without a pre-populated value.
      @return Newly registered ['a key]. *)
  val new_key : ?split_from_parent:('a -> 'a) -> (unit -> 'a) -> 'a key

  (** [get k] retrieves the calling domain's value for [k], computing and caching [init ()]
      if this domain has not yet initialized [k].
      @param k Domain-local storage key to read.
      @return Calling domain's value associated with [k]. *)
  val get : 'a key -> 'a

  (** [set k v] overwrites the calling domain's local slot for [k] with [v] without affecting
      any other domain.
      @param k Domain-local storage key to update.
      @param v New domain-local value. *)
  val set : 'a key -> 'a -> unit
end
