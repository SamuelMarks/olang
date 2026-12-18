(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Float] — IEEE-754 double-precision constants,
    fused multiply-add ([fma]), total ordering with [NaN] and signed zero, hexadecimal formatting,
    and flat unboxed [Float.Array] / [Float.ArrayLabels] submodules. *)

(** IEEE-754 64-bit double-precision floating-point type alias. *)
type t = float

(** Flat unboxed IEEE-754 float array type alias ([Double_array_tag = 254]). *)
type floatarray = float array

(** Positive zero `0.0`. *)
val zero : float

(** Multiplicative identity `1.0`. *)
val one : float

(** Constant `-1.0`. *)
val minus_one : float

(** Positive infinity $+\infty$. *)
val infinity : float

(** Negative infinity $-\infty$. *)
val neg_infinity : float

(** Quiet IEEE-754 Not-a-Number (`NaN`). *)
val nan : float

(** Quiet IEEE-754 `NaN` constant. *)
val quiet_nan : float

(** Signaling IEEE-754 `NaN` bit pattern. *)
val signaling_nan : float

(** Ratio of a circle's circumference to its diameter ($\pi \approx 3.14159265358979312$). *)
val pi : float

(** Largest finite positive IEEE-754 double. *)
val max_float : float

(** Smallest positive normalized IEEE-754 double. *)
val min_float : float

(** Machine epsilon $2^{-52}$. *)
val epsilon : float

(** IEEE-754 sign-bit inversion `-x`. *)
val neg : float -> float

(** IEEE-754 addition `x +. y`. *)
val add : float -> float -> float

(** IEEE-754 subtraction `x -. y`. *)
val sub : float -> float -> float

(** IEEE-754 multiplication `x *. y`. *)
val mul : float -> float -> float

(** IEEE-754 division `x /. y`. *)
val div : float -> float -> float

(** [fma x y z] computes fused `(x * y) + z` with a single IEEE-754 rounding step.
    @param x first factor.
    @param y second factor.
    @param z addend.
    @return singly rounded `(x * y) + z`. *)
val fma : float -> float -> float -> float

(** Floating-point remainder `fmod x y`. *)
val rem : float -> float -> float

(** [next_after x y] returns the next representable IEEE-754 float after [x] in the direction of [y]. *)
val next_after : float -> float -> float

(** [succ x] returns the least representable float strictly greater than [x] (`next_after x infinity`). *)
val succ : float -> float

(** [pred x] returns the greatest representable float strictly less than [x] (`next_after x neg_infinity`). *)
val pred : float -> float

(** Absolute value clearing the IEEE-754 sign bit. *)
val abs : float -> float

(** Returns [true] iff [x] is neither infinite nor `NaN`. *)
val is_finite : float -> bool

(** Returns [true] iff [x] is $+\infty$ or $-\infty$. *)
val is_infinite : float -> bool

(** Returns [true] iff [x] is `NaN`. *)
val is_nan : float -> bool

(** Returns [true] iff [x] is finite and equal to `trunc x`. *)
val is_integer : float -> bool

(** Converts a 63-bit signed integer to the nearest IEEE-754 double. *)
val of_int : int -> float

(** Truncates a float toward zero into a 63-bit signed integer. *)
val to_int : float -> int

(** Parses a decimal or hexadecimal OCaml float literal, raising [Failure] on malformed syntax. *)
val of_string : string -> float

(** Parses a float literal, returning [None] on malformed syntax. *)
val of_string_opt : string -> float option

(** Formats a float as a valid OCaml decimal/special literal string. *)
val to_string : float -> string

(** [to_hex_string x] formats [x] in exact IEEE-754 hexadecimal `[-]0x1.<mant>p[+-]<exp>` notation. *)
val to_hex_string : float -> string

(** Five-way IEEE-754 value classification matching {!Stdlib.fpclass}. *)
type fpclass = Stdlib.fpclass =
  | FP_normal
  | FP_subnormal
  | FP_zero
  | FP_infinite
  | FP_nan

(** Classifies [x] into its IEEE-754 {!fpclass} category. *)
val classify_float : float -> fpclass

(** Exponentiation $x^y$. *)
val pow : float -> float -> float

(** Square root $\sqrt{x}$. *)
val sqrt : float -> float

(** Cube root $\sqrt[3]{x}$. *)
val cbrt : float -> float

(** Exponential $e^x$. *)
val exp : float -> float

(** Base-2 exponential $2^x$. *)
val exp2 : float -> float

(** Natural logarithm $\ln(x)$. *)
val log : float -> float

(** Base-10 logarithm $\log_{10}(x)$. *)
val log10 : float -> float

(** Base-2 logarithm $\log_2(x)$. *)
val log2 : float -> float

(** Accurate $e^x - 1$. *)
val expm1 : float -> float

(** Accurate $\ln(1 + x)$. *)
val log1p : float -> float

(** Cosine in radians. *)
val cos : float -> float

(** Sine in radians. *)
val sin : float -> float

(** Tangent in radians. *)
val tan : float -> float

(** Arc-cosine in $[0, \pi]$. *)
val acos : float -> float

(** Arc-sine in $[-\pi/2, \pi/2]$. *)
val asin : float -> float

(** Arc-tangent in $[-\pi/2, \pi/2]$. *)
val atan : float -> float

(** Quadrant-preserving arc-tangent $\operatorname{atan2}(y, x)$. *)
val atan2 : float -> float -> float

(** Overflow-safe Euclidean norm $\sqrt{x^2 + y^2}$. *)
val hypot : float -> float -> float

(** Hyperbolic cosine. *)
val cosh : float -> float

(** Hyperbolic sine. *)
val sinh : float -> float

(** Hyperbolic tangent. *)
val tanh : float -> float

(** Inverse hyperbolic cosine. *)
val acosh : float -> float

(** Inverse hyperbolic sine. *)
val asinh : float -> float

(** Inverse hyperbolic tangent. *)
val atanh : float -> float

(** Gauss error function $\operatorname{erf}(x)$. *)
val erf : float -> float

(** Complementary error function $1 - \operatorname{erf}(x)$. *)
val erfc : float -> float

(** Truncates [x] toward zero to an integral float, preserving sign of `-0.0`. *)
val trunc : float -> float

(** Rounds [x] to the nearest integral float, rounding halfway cases away from zero. *)
val round : float -> float

(** Smallest integral float $\ge x$. *)
val ceil : float -> float

(** Largest integral float $\le x$. *)
val floor : float -> float

(** [copy_sign x y] returns [x] with the IEEE-754 sign bit of [y]. *)
val copy_sign : float -> float -> float

(** [sign_bit x] returns [true] iff the IEEE-754 sign bit of [x] is `1` (true for `-0.0` and `-nan`). *)
val sign_bit : float -> bool

(** Decomposes [x] into `(mantissa, exponent)`. *)
val frexp : float -> float * int

(** Scales [x] by $2^n$. *)
val ldexp : float -> int -> float

(** Splits [x] into `(fractional_part, integral_part)`. *)
val modf : float -> float * float

(** [compare x y] defines OCaml's total ordering on floats: `nan = nan`, `nan` is strictly less
    than every non-`nan` float, and `-0.0 = +0.0` (`compare (-0.0) 0.0 = 0`). *)
val compare : t -> t -> int

(** [equal x y] returns `compare x y = 0` (`equal nan nan = true`, `equal (-0.0) 0.0 = true`). *)
val equal : t -> t -> bool

(** Propagating minimum (`min nan x = nan`, `min (-0.0) (+0.0) = -0.0`). *)
val min : t -> t -> t

(** Propagating maximum (`max nan x = nan`, `max (-0.0) (+0.0) = +0.0`). *)
val max : t -> t -> t

(** Simultaneous `(min x y, max x y)`. *)
val min_max : t -> t -> t * t

(** Number-preferring minimum (`min_num nan x = x`). *)
val min_num : t -> t -> t

(** Number-preferring maximum (`max_num nan x = x`). *)
val max_num : t -> t -> t

(** Simultaneous number-preferring `(min_num x y, max_num x y)`. *)
val min_max_num : t -> t -> t * t

(** Seeded 30-bit hash normalizing `-0.0` and `nan` consistently with {!equal}. *)
val seeded_hash : int -> t -> int

(** Unseeded 30-bit hash. *)
val hash : t -> int

(** Flat unboxed [floatarray] operations without per-element heap boxing. *)
module Array : sig
  (** Flat float array type. *)
  type t = floatarray

  (** Returns the number of elements in [a]. *)
  val length : t -> int

  (** Reads element [i] of [a], raising [Invalid_argument "index out of bounds"] if out of range. *)
  val get : t -> int -> float

  (** Writes [v] into element [i] of [a], raising [Invalid_argument "index out of bounds"] if out of range. *)
  val set : t -> int -> float -> unit

  (** Unchecked unboxed float read at [i]. *)
  external unsafe_get : t -> int -> float = "%floatarray_unsafe_get"

  (** Unchecked unboxed float write at [i]. *)
  external unsafe_set : t -> int -> float -> unit = "%floatarray_unsafe_set"

  (** Allocates an unboxed float array of length [n] filled with [x]. *)
  val make : int -> float -> t

  (** Allocates an unboxed float array of length [n] initialized to `0.0`. *)
  val create : int -> t

  (** Allocates an unboxed float array of length [n] with element `i = f i`. *)
  val init : int -> (int -> float) -> t

  (** Concatenates two float arrays. *)
  val append : t -> t -> t

  (** Concatenates a list of float arrays. *)
  val concat : t list -> t

  (** Extracts slice `[pos .. pos + len)` from [a]. *)
  val sub : t -> int -> int -> t

  (** Shallow-clones [a]. *)
  val copy : t -> t

  (** Fills `[pos .. pos + len)` in [a] with [v]. *)
  val fill : t -> int -> int -> float -> unit

  (** Overlap-safe copy of [len] floats from [src] at [src_pos] into [dst] at [dst_pos]. *)
  val blit : t -> int -> t -> int -> int -> unit

  (** Converts a float array to a [float list]. *)
  val to_list : t -> float list

  (** Builds a float array from a [float list]. *)
  val of_list : float list -> t

  (** Applies [f] sequentially to each element of [a]. *)
  val iter : (float -> unit) -> t -> unit

  (** Applies [f i x] sequentially to each indexed element of [a]. *)
  val iteri : (int -> float -> unit) -> t -> unit

  (** Maps [f] over [a] into a fresh float array. *)
  val map : (float -> float) -> t -> t

  (** Maps [f] over [a] in-place. *)
  val map_inplace : (float -> float) -> t -> unit

  (** Maps [f i x] over [a] into a fresh float array. *)
  val mapi : (int -> float -> float) -> t -> t

  (** Left fold over [a]. *)
  val fold_left : ('acc -> float -> 'acc) -> 'acc -> t -> 'acc

  (** Right fold over [a]. *)
  val fold_right : (float -> 'acc -> 'acc) -> t -> 'acc -> 'acc

  (** Returns [true] iff [p] holds for every element of [a]. *)
  val for_all : (float -> bool) -> t -> bool

  (** Returns [true] iff [p] holds for at least one element of [a]. *)
  val exists : (float -> bool) -> t -> bool

  (** Sorts [a] in-place according to [cmp]. *)
  val sort : (float -> float -> int) -> t -> unit
end

(** Labeled interface to {!Float.Array}. *)
module ArrayLabels : sig
  (** Flat float array type. *)
  type t = floatarray

  (** Returns the number of elements in [a]. *)
  val length : t -> int

  (** Reads element [i] of [a]. *)
  val get : t -> int -> float

  (** Writes [v] into element [i] of [a]. *)
  val set : t -> int -> float -> unit

  (** Unchecked unboxed float read at [i]. *)
  external unsafe_get : t -> int -> float = "%floatarray_unsafe_get"

  (** Unchecked unboxed float write at [i]. *)
  external unsafe_set : t -> int -> float -> unit = "%floatarray_unsafe_set"

  (** Allocates an unboxed float array of length [n] filled with [x]. *)
  val make : int -> float -> t

  (** Allocates an unboxed float array of length [n] initialized to `0.0`. *)
  val create : int -> t

  (** Allocates an unboxed float array of length [n] with `f i`. *)
  val init : int -> f:(int -> float) -> t

  (** Extracts slice `[pos .. pos + len)` from [a]. *)
  val sub : t -> pos:int -> len:int -> t

  (** Fills `[pos .. pos + len)` in [a] with [v]. *)
  val fill : t -> pos:int -> len:int -> float -> unit

  (** Overlap-safe copy between float arrays. *)
  val blit : src:t -> src_pos:int -> dst:t -> dst_pos:int -> len:int -> unit

  (** Applies [f] to each element of [a]. *)
  val iter : f:(float -> unit) -> t -> unit

  (** Maps [f] over [a]. *)
  val map : f:(float -> float) -> t -> t

  (** Left fold over [a]. *)
  val fold_left : f:('acc -> float -> 'acc) -> init:'acc -> t -> 'acc

  (** Sorts [a] in-place according to [cmp]. *)
  val sort : cmp:(float -> float -> int) -> t -> unit
end
