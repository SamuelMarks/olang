(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Semaphore] — counting and binary semaphores
    for bounded resource control and inter-domain signaling. *)

(** General non-negative integer counting semaphores. *)
module rec Counting : sig
  (** Mutable counting semaphore tracking available integer permits. *)
  type t

  (** [make n] creates a counting semaphore initialized with [n] available permits.
      @param n Initial non-negative permit count.
      @return Newly initialized counting semaphore.
      @raise Invalid_argument if [n < 0]. *)
  val make : int -> t

  (** [release s] increments the permit count of [s] by [1] and wakes a blocked acquirer if any.
      @param s Counting semaphore to increment.
      @raise Sys_error if incrementing [s] would overflow [max_int]. *)
  val release : t -> unit

  (** [acquire s] blocks until the permit count of [s] is strictly positive, then decrements it.
      @param s Counting semaphore to acquire. *)
  val acquire : t -> unit

  (** [try_acquire s] decrements [s] and returns [true] immediately if a permit is available, or
      returns [false] without blocking when the permit count is [0].
      @param s Counting semaphore to probe.
      @return [true] if a permit was consumed, [false] otherwise. *)
  val try_acquire : t -> bool

  (** [get_value s] returns an instantaneous snapshot of the available permit count in [s].
      @param s Counting semaphore to inspect.
      @return Non-negative permit count snapshot. *)
  val get_value : t -> int
end

(** Two-state (`false` / `true`) binary semaphores (latches / gates). *)
module rec Binary : sig
  (** Mutable binary semaphore holding at most one available permit. *)
  type t

  (** [make b] creates a binary semaphore initialized to available ([b = true]) or empty ([b = false]).
      @param b Initial availability state.
      @return Newly initialized binary semaphore. *)
  val make : bool -> t

  (** [release s] sets [s] to available ([true]) and wakes a blocked acquirer if any.
      @param s Binary semaphore to set. *)
  val release : t -> unit

  (** [acquire s] blocks until [s] becomes available, then atomically resets it to [false].
      @param s Binary semaphore to acquire. *)
  val acquire : t -> unit

  (** [try_acquire s] atomically resets [s] from [true] to [false] without blocking if available.
      @param s Binary semaphore to probe.
      @return [true] if [s] was available and consumed, [false] otherwise. *)
  val try_acquire : t -> bool
end
