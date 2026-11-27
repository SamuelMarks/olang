(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Random] — L64X256M
    (LCG64 + Xoshiro256 + Lea64 mixer) splittable PRNG with automatic per-domain
    splitting across [Domain.spawn] via [Domain.DLS]. *)

(** Returns an array of OS/runtime entropy words for {!State.make_self_init}. *)
external runtime_random_seed : unit -> int array = "caml_sys_random_seed"

(** 64-bit wrapping addition. *)
external i64_add : int64 -> int64 -> int64 = "%int64_add"

(** 64-bit wrapping subtraction. *)
external i64_sub : int64 -> int64 -> int64 = "%int64_sub"

(** 64-bit wrapping multiplication. *)
external i64_mul : int64 -> int64 -> int64 = "%int64_mul"

(** 64-bit unsigned remainder via signed remainder helper. *)
external i64_and : int64 -> int64 -> int64 = "%int64_and"

(** 64-bit bitwise OR. *)
external i64_or : int64 -> int64 -> int64 = "%int64_or"

(** 64-bit bitwise XOR. *)
external i64_xor : int64 -> int64 -> int64 = "%int64_xor"

(** 64-bit left shift. *)
external i64_lsl : int64 -> int -> int64 = "%int64_lsl"

(** 64-bit logical right shift. *)
external i64_lsr : int64 -> int -> int64 = "%int64_lsr"

(** Widens [int] to [int64]. *)
external i64_of_int : int -> int64 = "%int64_of_int"

(** Truncates [int64] to [int]. *)
external i64_to_int : int64 -> int = "%int64_to_int"

(** Converts [int64] to [float]. *)
external i64_to_float : int64 -> float = "caml_int64_to_float"

(** Widens [int32] to [int64]. *)
external i64_of_int32 : int32 -> int64 = "caml_int64_of_int32"

(** Truncates [int64] to [int32]. *)
external i64_to_int32 : int64 -> int32 = "caml_int64_to_int32"

(** Widens [nativeint] to [int64]. *)
external i64_of_nativeint : nativeint -> int64 = "caml_int64_of_nativeint"

(** Truncates [int64] to [nativeint]. *)
external i64_to_nativeint : int64 -> nativeint = "caml_int64_to_nativeint"

(** Unsigned comparison of 64-bit integers ([true] iff [u64 a < u64 b]). *)
let u64_lt (a : int64) (b : int64) : bool =
  i64_xor a 0x8000000000000000L < i64_xor b 0x8000000000000000L

(** Rotates 64-bit word [x] left by [k] bits. *)
let rotl64 (x : int64) (k : int) : int64 =
  i64_or (i64_lsl x k) (i64_lsr x (64 - k))

(** Bijective Lea64 / Stafford13 64-bit avalanche mixer. *)
let mix64 (z0 : int64) : int64 =
  let z1 = i64_mul (i64_xor z0 (i64_lsr z0 32)) 0xdaba0b6eb09322e3L in
  let z2 = i64_mul (i64_xor z1 (i64_lsr z1 32)) 0xdaba0b6eb09322e3L in
  i64_xor z2 (i64_lsr z2 32)

(** Advances SplitMix64 state ref [sm] and returns a mixed 64-bit word. *)
let splitmix_next (sm : int64 ref) : int64 =
  let next = i64_add !sm 0x9e3779b97f4a7c15L in
  sm := next;
  let z1 = i64_mul (i64_xor next (i64_lsr next 30)) 0xbf58476d1ce4e5b9L in
  let z2 = i64_mul (i64_xor z1 (i64_lsr z1 27)) 0x94d049bb133111ebL in
  i64_xor z2 (i64_lsr z2 31)

(** Explicit mutable splittable LXM PRNG state module. *)
module State = struct
  (** Internal L64X256M generator state record. *)
  type state_repr = {
    mutable a : int64;
    mutable s : int64;
    mutable x0 : int64;
    mutable x1 : int64;
    mutable x2 : int64;
    mutable x3 : int64;
  }

  (** Mutable LXM generator handle matching [random.mli]. *)
  type t = [ `Random_state of int64 array ]

  (** Zero-cost projection from internal record to {!t}. *)
  external to_st : state_repr -> t = "%identity"

  (** Zero-cost projection from {!t} to internal record. *)
  external of_st : t -> state_repr = "%identity"

  (** Builds a canonical initial state prior to user seeding. *)
  let make_default () : t =
    to_st
      {
        a = 0xd1342543de82ef95L;
        s = 0x2545f4914f6cdd1dL;
        x0 = 0x6a09e667f3bcc908L;
        x1 = 0xbb67ae8584caa73bL;
        x2 = 0x3c6ef372fe94f82bL;
        x3 = 0xa54ff53a5f1d36f1L;
      }

  (** Clones [st] into an independent mutable record. *)
  let copy (st_h : t) : t =
    let st = of_st st_h in
    to_st { a = st.a; s = st.s; x0 = st.x0; x1 = st.x1; x2 = st.x2; x3 = st.x3 }

  (** Core L64X256M step: combines LCG [s] and Xoshiro256 [x0], mixes via {!mix64},
      then advances both subgenerators independently. *)
  let next_u64 (st_h : t) : int64 =
    let st = of_st st_h in
    let out = mix64 (i64_add st.s st.x0) in
    st.s <- i64_add (i64_mul st.s 0xd1342543de82ef95L) st.a;
    let q0 = st.x0 in
    let q1 = st.x1 in
    let t1 = i64_lsl q1 17 in
    let q2 = i64_xor st.x2 q0 in
    let q3 = i64_xor st.x3 q1 in
    let x1' = i64_xor q1 q2 in
    let x0' = i64_xor q0 q3 in
    let x2' = i64_xor q2 t1 in
    let x3' = rotl64 q3 45 in
    st.x0 <- x0';
    st.x1 <- x1';
    st.x2 <- x2';
    st.x3 <- x3';
    out

  (** Ensures Xoshiro256 state is never all-zero. *)
  let ensure_nonzero_x (st : state_repr) : unit =
    if st.x0 = 0L && st.x1 = 0L && st.x2 = 0L && st.x3 = 0L then
      st.x0 <- 0x9e3779b97f4a7c15L

  (** Deterministically seeds an L64X256M state from [seed] via SplitMix64sponge. *)
  let make (seed : int array) : t =
    let sm = ref 0x517cc1b727220a95L in
    for i = 0 to Array.length seed - 1 do
      let word = i64_of_int (Array.unsafe_get seed i) in
      sm := mix64 (i64_xor !sm word)
    done;
    let a = i64_or (splitmix_next sm) 1L in
    let s = splitmix_next sm in
    let x0 = splitmix_next sm in
    let x1 = splitmix_next sm in
    let x2 = splitmix_next sm in
    let x3 = splitmix_next sm in
    let st = { a; s; x0; x1; x2; x3 } in
    ensure_nonzero_x st;
    to_st st

  (** Seeds a fresh generator state from OS/runtime entropy. *)
  let make_self_init () : t =
    make (runtime_random_seed ())

  (** Splits an independent child stream off [st] by drawing 6 fresh state words
      with a distinct odd LCG additive stream parameter [a lor 1L]. *)
  let split (st : t) : t =
    let a = i64_or (next_u64 st) 1L in
    let s = next_u64 st in
    let x0 = next_u64 st in
    let x1 = next_u64 st in
    let x2 = next_u64 st in
    let x3 = next_u64 st in
    let child = { a; s; x0; x1; x2; x3 } in
    ensure_nonzero_x child;
    to_st child

  (** Draws 64 uniform bits. *)
  let bits64 (st : t) : int64 =
    next_u64 st

  (** Draws 32 uniform bits. *)
  let bits32 (st : t) : int32 =
    i64_to_int32 (i64_lsr (next_u64 st) 32)

  (** Draws word-width uniform bits as [nativeint]. *)
  let nativebits (st : t) : nativeint =
    i64_to_nativeint (next_u64 st)

  (** Draws 30 uniform non-negative bits. *)
  let bits (st : t) : int =
    i64_to_int (i64_lsr (next_u64 st) 34)

  (** Draws a uniform boolean from the top bit of {!next_u64}. *)
  let bool (st : t) : bool =
    i64_lsr (next_u64 st) 63 <> 0L

  (** Unbiased power-of-two mask rejection draw in [0L .. span] (unsigned [span]). *)
  let draw_u64_inclusive (st : t) (span : int64) : int64 =
    if span = 0L then
      0L
    else if span = -1L then
      next_u64 st
    else begin
      let rec compute_mask (m : int64) : int64 =
        if not (u64_lt m span) then m else compute_mask (i64_or (i64_lsl m 1) 1L)
      in
      let mask = compute_mask 1L in
      let rec sample () : int64 =
        let cand = i64_and (next_u64 st) mask in
        if u64_lt span cand then sample () else cand
      in
      sample ()
    end

  (** Draws a uniform 64-bit integer in [0L .. bound - 1L]. *)
  let int64 (st : t) (bound : int64) : int64 =
    if bound <= 0L then
      invalid_arg "Random.int64"
    else
      draw_u64_inclusive st (i64_sub bound 1L)

  (** Draws a uniform 64-bit integer in closed interval [[min, max]]. *)
  let int64_in_range (st : t) ~(min : int64) ~(max : int64) : int64 =
    if min > max then
      invalid_arg "Random.int64_in_range"
    else
      i64_add min (draw_u64_inclusive st (i64_sub max min))

  (** Draws a uniform 32-bit integer in [0l .. bound - 1l]. *)
  let int32 (st : t) (bound : int32) : int32 =
    if bound <= 0l then
      invalid_arg "Random.int32"
    else
      i64_to_int32 (draw_u64_inclusive st (i64_sub (i64_of_int32 bound) 1L))

  (** Draws a uniform 32-bit integer in closed interval [[min, max]]. *)
  let int32_in_range (st : t) ~(min : int32) ~(max : int32) : int32 =
    if min > max then
      invalid_arg "Random.int32_in_range"
    else begin
      let lo = i64_of_int32 min in
      let hi = i64_of_int32 max in
      i64_to_int32 (i64_add lo (draw_u64_inclusive st (i64_sub hi lo)))
    end

  (** Draws a uniform [nativeint] in [0n .. bound - 1n]. *)
  let nativeint (st : t) (bound : nativeint) : nativeint =
    if bound <= 0n then
      invalid_arg "Random.nativeint"
    else
      i64_to_nativeint (draw_u64_inclusive st (i64_sub (i64_of_nativeint bound) 1L))

  (** Draws a uniform [nativeint] in closed interval [[min, max]]. *)
  let nativeint_in_range (st : t) ~(min : nativeint) ~(max : nativeint) : nativeint =
    if min > max then
      invalid_arg "Random.nativeint_in_range"
    else begin
      let lo = i64_of_nativeint min in
      let hi = i64_of_nativeint max in
      i64_to_nativeint (i64_add lo (draw_u64_inclusive st (i64_sub hi lo)))
    end

  (** Draws a uniform integer in [0 .. bound - 1] ([bound <= 1 lsl 30]). *)
  let int (st : t) (bound : int) : int =
    if bound <= 0 || bound > (1 lsl 30) then
      invalid_arg "Random.int"
    else
      i64_to_int (draw_u64_inclusive st (i64_of_int (bound - 1)))

  (** Draws a uniform integer in [0 .. bound - 1] for any positive [bound]. *)
  let full_int (st : t) (bound : int) : int =
    if bound <= 0 then
      invalid_arg "Random.full_int"
    else
      i64_to_int (draw_u64_inclusive st (i64_of_int (bound - 1)))

  (** Draws a uniform integer in closed interval [[min, max]]. *)
  let int_in_range (st : t) ~(min : int) ~(max : int) : int =
    if min > max then
      invalid_arg "Random.int_in_range"
    else begin
      let lo = i64_of_int min in
      let hi = i64_of_int max in
      i64_to_int (i64_add lo (draw_u64_inclusive st (i64_sub hi lo)))
    end

  (** Draws a 53-bit IEEE-754 uniform float scaled to [[0.0, bound]]. *)
  let float (st : t) (bound : float) : float =
    if bound < 0.0 then
      invalid_arg "Random.float"
    else begin
      let u53 = i64_lsr (next_u64 st) 11 in
      let scale = 1.0 /. 9007199254740992.0 in
      (i64_to_float u53 *. scale) *. bound
    end
end

(** Domain-local PRNG state key automatically splitting via {!State.split} on [Domain.spawn]. *)
let default_state_key : State.t Domain.DLS.key =
  Domain.DLS.new_key ~split_from_parent:(Some State.split) State.make_default

(** Fetches the calling domain's mutable DLS PRNG state. *)
let domain_state () : State.t =
  Domain.DLS.get default_state_key

(** Reseeds the calling domain's DLS generator from [seed]. *)
let full_init (seed : int array) : unit =
  Domain.DLS.set default_state_key (State.make seed)

(** Reseeds the calling domain's DLS generator from single integer [seed]. *)
let init (seed : int) : unit =
  full_init [| seed |]

(** Reseeds the calling domain's DLS generator from OS/runtime entropy. *)
let self_init () : unit =
  Domain.DLS.set default_state_key (State.make_self_init ())

(** Draws 30 uniform bits from DLS state. *)
let bits () : int =
  State.bits (domain_state ())

(** Draws a uniform integer in [0 .. bound - 1] ([bound <= 1 lsl 30]) from DLS state. *)
let int (bound : int) : int =
  State.int (domain_state ()) bound

(** Draws a uniform integer in [0 .. bound - 1] from DLS state. *)
let full_int (bound : int) : int =
  State.full_int (domain_state ()) bound

(** Draws a uniform integer in [[min, max]] from DLS state. *)
let int_in_range ~(min : int) ~(max : int) : int =
  State.int_in_range (domain_state ()) ~min ~max

(** Draws a uniform [int32] in [0l .. bound - 1l] from DLS state. *)
let int32 (bound : int32) : int32 =
  State.int32 (domain_state ()) bound

(** Draws a uniform [int32] in [[min, max]] from DLS state. *)
let int32_in_range ~(min : int32) ~(max : int32) : int32 =
  State.int32_in_range (domain_state ()) ~min ~max

(** Draws a uniform [nativeint] in [0n .. bound - 1n] from DLS state. *)
let nativeint (bound : nativeint) : nativeint =
  State.nativeint (domain_state ()) bound

(** Draws a uniform [nativeint] in [[min, max]] from DLS state. *)
let nativeint_in_range ~(min : nativeint) ~(max : nativeint) : nativeint =
  State.nativeint_in_range (domain_state ()) ~min ~max

(** Draws a uniform [int64] in [0L .. bound - 1L] from DLS state. *)
let int64 (bound : int64) : int64 =
  State.int64 (domain_state ()) bound

(** Draws a uniform [int64] in [[min, max]] from DLS state. *)
let int64_in_range ~(min : int64) ~(max : int64) : int64 =
  State.int64_in_range (domain_state ()) ~min ~max

(** Draws 32 uniform bits from DLS state. *)
let bits32 () : int32 =
  State.bits32 (domain_state ())

(** Draws 64 uniform bits from DLS state. *)
let bits64 () : int64 =
  State.bits64 (domain_state ())

(** Draws word-width uniform bits from DLS state. *)
let nativebits () : nativeint =
  State.nativebits (domain_state ())

(** Draws a uniform float in [[0.0, bound]] from DLS state. *)
let float (bound : float) : float =
  State.float (domain_state ()) bound

(** Draws a uniform boolean from DLS state. *)
let bool () : bool =
  State.bool (domain_state ())

(** Returns a copy of the calling domain's DLS generator state. *)
let get_state () : State.t =
  State.copy (domain_state ())

(** Replaces the calling domain's DLS generator state with a copy of [s]. *)
let set_state (s : State.t) : unit =
  Domain.DLS.set default_state_key (State.copy s)

(** Splits an independent child {!State.t} off the calling domain's DLS generator. *)
let split () : State.t =
  State.split (domain_state ())
