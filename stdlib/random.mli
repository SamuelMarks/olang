(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Random] — splittable
    LXM (LCG64 + Xoshiro256 + Lea64 mixer) pseudo-random number generator
    with domain-local state automatically split across [Domain.spawn] via DLS. *)

(** Explicit mutable splittable PRNG state operations. *)
module rec State : sig
  (** Mutable LXM pseudo-random generator state. *)
  type t = [ `Random_state of int64 array ]

  (** Initializes a deterministic generator state seeded from integer array [seed].
      @param seed Arbitrary-length seed array.
      @return Fresh initialized {!t}. *)
  val make : int array -> t

  (** Initializes a fresh generator state from OS/runtime entropy.
      @return Fresh non-deterministically seeded {!t}. *)
  val make_self_init : unit -> t

  (** Returns an independent copy of generator state [s].
      @param s Source state.
      @return Cloned generator state. *)
  val copy : t -> t

  (** Draws 30 uniform pseudo-random bits as an integer in [0 .. (1 lsl 30) - 1].
      @param s Generator state.
      @return 30-bit non-negative integer. *)
  val bits : t -> int

  (** Draws a uniform integer in [0 .. bound - 1] ([bound <= (1 lsl 30)]).
      @param s Generator state.
      @param bound Exclusive positive upper bound.
      @return Uniform integer in [0 .. bound - 1].
      @raise Invalid_argument if [bound <= 0 || bound > (1 lsl 30)]. *)
  val int : t -> int -> int

  (** Draws a uniform integer in [0 .. bound - 1] for any positive [bound <= max_int].
      @param s Generator state.
      @param bound Exclusive positive upper bound.
      @return Uniform integer in [0 .. bound - 1].
      @raise Invalid_argument if [bound <= 0]. *)
  val full_int : t -> int -> int

  (** Draws a uniform integer in closed interval [[min, max]] (OCaml 5.2+).
      @param s Generator state.
      @param min Inclusive lower bound.
      @param max Inclusive upper bound.
      @return Uniform integer in [[min, max]].
      @raise Invalid_argument if [min > max]. *)
  val int_in_range : t -> min:int -> max:int -> int

  (** Draws a uniform 32-bit integer in [0l .. bound - 1l].
      @param s Generator state.
      @param bound Exclusive positive upper bound.
      @return Uniform [int32] in [0l .. bound - 1l].
      @raise Invalid_argument if [bound <= 0l]. *)
  val int32 : t -> int32 -> int32

  (** Draws a uniform 32-bit integer in closed interval [[min, max]] (OCaml 5.2+).
      @param s Generator state.
      @param min Inclusive lower bound.
      @param max Inclusive upper bound.
      @return Uniform [int32] in [[min, max]].
      @raise Invalid_argument if [min > max]. *)
  val int32_in_range : t -> min:int32 -> max:int32 -> int32

  (** Draws a uniform [nativeint] in [0n .. bound - 1n].
      @param s Generator state.
      @param bound Exclusive positive upper bound.
      @return Uniform [nativeint] in [0n .. bound - 1n].
      @raise Invalid_argument if [bound <= 0n]. *)
  val nativeint : t -> nativeint -> nativeint

  (** Draws a uniform [nativeint] in closed interval [[min, max]] (OCaml 5.2+).
      @param s Generator state.
      @param min Inclusive lower bound.
      @param max Inclusive upper bound.
      @return Uniform [nativeint] in [[min, max]].
      @raise Invalid_argument if [min > max]. *)
  val nativeint_in_range : t -> min:nativeint -> max:nativeint -> nativeint

  (** Draws a uniform 64-bit integer in [0L .. bound - 1L].
      @param s Generator state.
      @param bound Exclusive positive upper bound.
      @return Uniform [int64] in [0L .. bound - 1L].
      @raise Invalid_argument if [bound <= 0L]. *)
  val int64 : t -> int64 -> int64

  (** Draws a uniform 64-bit integer in closed interval [[min, max]] (OCaml 5.2+).
      @param s Generator state.
      @param min Inclusive lower bound.
      @param max Inclusive upper bound.
      @return Uniform [int64] in [[min, max]].
      @raise Invalid_argument if [min > max]. *)
  val int64_in_range : t -> min:int64 -> max:int64 -> int64

  (** Draws 32 uniform pseudo-random bits as an [int32].
      @param s Generator state.
      @return Uniform 32-bit pattern. *)
  val bits32 : t -> int32

  (** Draws 64 uniform pseudo-random bits as an [int64].
      @param s Generator state.
      @return Uniform 64-bit pattern. *)
  val bits64 : t -> int64

  (** Draws 64 uniform pseudo-random bits as a [nativeint].
      @param s Generator state.
      @return Uniform word-width bit pattern. *)
  val nativebits : t -> nativeint

  (** Draws a uniform floating-point value in [[0.0, bound]].
      @param s Generator state.
      @param bound Non-negative upper bound.
      @return Uniform float in [[0.0, bound]].
      @raise Invalid_argument if [bound < 0.0]. *)
  val float : t -> float -> float

  (** Draws a uniform boolean with probability [0.5].
      @param s Generator state.
      @return Uniform [bool]. *)
  val bool : t -> bool

  (** Splits [s] in place, advancing [s] and returning a statistically independent
      stream {!t} suitable for a child fiber or domain (OCaml 5.0+).
      @param s Parent generator state.
      @return Independent child generator state. *)
  val split : t -> t
end

(** Reseeds the calling domain's DLS generator from single integer [seed].
    @param seed Integer seed. *)
val init : int -> unit

(** Reseeds the calling domain's DLS generator from integer array [seed].
    @param seed Seed array. *)
val full_init : int array -> unit

(** Reseeds the calling domain's DLS generator from runtime entropy. *)
val self_init : unit -> unit

(** Draws 30 uniform bits from the calling domain's DLS generator.
    @return Non-negative 30-bit integer. *)
val bits : unit -> int

(** Draws a uniform integer in [0 .. bound - 1] ([bound <= 1 lsl 30]) from DLS state.
    @param bound Exclusive positive upper bound.
    @return Uniform integer. *)
val int : int -> int

(** Draws a uniform integer in [0 .. bound - 1] for any positive [bound] from DLS state.
    @param bound Exclusive positive upper bound.
    @return Uniform integer. *)
val full_int : int -> int

(** Draws a uniform integer in closed interval [[min, max]] from DLS state (OCaml 5.2+).
    @param min Inclusive lower bound.
    @param max Inclusive upper bound.
    @return Uniform integer. *)
val int_in_range : min:int -> max:int -> int

(** Draws a uniform [int32] in [0l .. bound - 1l] from DLS state.
    @param bound Exclusive positive upper bound.
    @return Uniform [int32]. *)
val int32 : int32 -> int32

(** Draws a uniform [int32] in closed interval [[min, max]] from DLS state (OCaml 5.2+).
    @param min Inclusive lower bound.
    @param max Inclusive upper bound.
    @return Uniform [int32]. *)
val int32_in_range : min:int32 -> max:int32 -> int32

(** Draws a uniform [nativeint] in [0n .. bound - 1n] from DLS state.
    @param bound Exclusive positive upper bound.
    @return Uniform [nativeint]. *)
val nativeint : nativeint -> nativeint

(** Draws a uniform [nativeint] in closed interval [[min, max]] from DLS state (OCaml 5.2+).
    @param min Inclusive lower bound.
    @param max Inclusive upper bound.
    @return Uniform [nativeint]. *)
val nativeint_in_range : min:nativeint -> max:nativeint -> nativeint

(** Draws a uniform [int64] in [0L .. bound - 1L] from DLS state.
    @param bound Exclusive positive upper bound.
    @return Uniform [int64]. *)
val int64 : int64 -> int64

(** Draws a uniform [int64] in closed interval [[min, max]] from DLS state (OCaml 5.2+).
    @param min Inclusive lower bound.
    @param max Inclusive upper bound.
    @return Uniform [int64]. *)
val int64_in_range : min:int64 -> max:int64 -> int64

(** Draws 32 uniform bits from DLS state.
    @return Uniform [int32]. *)
val bits32 : unit -> int32

(** Draws 64 uniform bits from DLS state.
    @return Uniform [int64]. *)
val bits64 : unit -> int64

(** Draws word-width uniform bits from DLS state.
    @return Uniform [nativeint]. *)
val nativebits : unit -> nativeint

(** Draws a uniform float in [[0.0, bound]] from DLS state.
    @param bound Non-negative upper bound.
    @return Uniform float. *)
val float : float -> float

(** Draws a uniform boolean from DLS state.
    @return Uniform [bool]. *)
val bool : unit -> bool

(** Returns a copy of the calling domain's current DLS generator state.
    @return Cloned {!State.t}. *)
val get_state : unit -> State.t

(** Replaces the calling domain's DLS generator state with a copy of [s].
    @param s Replacement state. *)
val set_state : State.t -> unit

(** Splits a fresh independent {!State.t} off the calling domain's DLS generator (OCaml 5.0+).
    @return Independent child {!State.t}. *)
val split : unit -> State.t
