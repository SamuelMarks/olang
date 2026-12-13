(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Complex] — Cartesian double-precision
    complex arithmetic (`re + i * im`), overflow-safe division/square-root, and polar transcendentals. *)

(** Cartesian representation of a complex number `re + i * im` (stored as an unboxed 2-float record). *)
type t = {
  re : float;
  im : float;
}

(** Additive identity `0 + 0i`. *)
val zero : t

(** Multiplicative identity `1 + 0i`. *)
val one : t

(** Imaginary unit `0 + 1i`. *)
val i : t

(** Unary negation `(-x.re) + i * (-x.im)`. *)
val neg : t -> t

(** Complex conjugate `x.re - i * x.im`. *)
val conj : t -> t

(** Complex addition `(x.re + y.re) + i * (x.im + y.im)`. *)
val add : t -> t -> t

(** Complex subtraction `(x.re - y.re) + i * (x.im - y.im)`. *)
val sub : t -> t -> t

(** Complex multiplication `(x.re * y.re - x.im * y.im) + i * (x.re * y.im + x.im * y.re)`. *)
val mul : t -> t -> t

(** Multiplicative inverse `1 / x` using Smith's overflow-safe scaling algorithm. *)
val inv : t -> t

(** Complex division `x / y` using Smith's overflow-safe scaling algorithm. *)
val div : t -> t -> t

(** Principal complex square root `sqrt x` with `re >= 0` (branch cut along negative real axis). *)
val sqrt : t -> t

(** Squared Euclidean modulus `x.re * x.re + x.im * x.im` (may overflow/underflow for extreme components). *)
val norm2 : t -> float

(** Overflow-safe Euclidean modulus `hypot x.re x.im`. *)
val norm : t -> float

(** Phase angle (argument) of [x] in radians in `[-\pi, \pi]` (`atan2 x.im x.re`). *)
val arg : t -> float

(** [polar n theta] constructs `n * (cos theta + i * sin theta)` from modulus [n] and angle [theta]. *)
val polar : float -> float -> t

(** Complex exponential `exp x = exp x.re * (cos x.im + i * sin x.im)`. *)
val exp : t -> t

(** Principal complex natural logarithm `log (norm x) + i * arg x`. *)
val log : t -> t

(** Complex power `pow x y = exp (y * log x)` (`0^0 = 1`, `0^y = 0` for positive real `y`). *)
val pow : t -> t -> t
