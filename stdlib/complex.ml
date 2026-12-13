(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Complex] — Cartesian double-precision
    complex arithmetic with Smith's overflow-safe division/reciprocal and principal branches. *)

(** Cartesian complex record (`Double_array_tag` flat two-float layout). *)
type t = {
  re : float;
  im : float;
}

(** Complex zero `0 + 0i`. *)
let zero : t = { re = 0.0; im = 0.0 }

(** Complex one `1 + 0i`. *)
let one : t = { re = 1.0; im = 0.0 }

(** Imaginary unit `0 + 1i`. *)
let i : t = { re = 0.0; im = 1.0 }

(** Unary negation. *)
let neg (x : t) : t = { re = -.x.re; im = -.x.im }

(** Complex conjugate. *)
let conj (x : t) : t = { re = x.re; im = -.x.im }

(** Complex addition. *)
let add (x : t) (y : t) : t = { re = x.re +. y.re; im = x.im +. y.im }

(** Complex subtraction. *)
let sub (x : t) (y : t) : t = { re = x.re -. y.re; im = x.im -. y.im }

(** Complex multiplication. *)
let mul (x : t) (y : t) : t =
  {
    re = (x.re *. y.re) -. (x.im *. y.im);
    im = (x.re *. y.im) +. (x.im *. y.re);
  }

(** Smith's overflow-safe complex division `x / y`. *)
let div (x : t) (y : t) : t =
  if Float.abs y.re >= Float.abs y.im then
    let r = y.im /. y.re in
    let d = y.re +. (r *. y.im) in
    {
      re = (x.re +. (r *. x.im)) /. d;
      im = (x.im -. (r *. x.re)) /. d;
    }
  else
    let r = y.re /. y.im in
    let d = y.im +. (r *. y.re) in
    {
      re = ((r *. x.re) +. x.im) /. d;
      im = ((r *. x.im) -. x.re) /. d;
    }

(** Smith's overflow-safe reciprocal `1 / x`. *)
let inv (x : t) : t = div one x

(** Squared modulus `re^2 + im^2`. *)
let norm2 (x : t) : float = (x.re *. x.re) +. (x.im *. x.im)

(** Overflow-safe Euclidean modulus `hypot re im`. *)
let norm (x : t) : float = Float.hypot x.re x.im

(** Principal argument `atan2 im re` in `[-\pi, \pi]`. *)
let arg (x : t) : float = Float.atan2 x.im x.re

(** Polar-to-Cartesian constructor `n * (cos theta + i * sin theta)`. *)
let polar (n : float) (theta : float) : t =
  { re = n *. Float.cos theta; im = n *. Float.sin theta }

(** Overflow-safe principal square root in the right half-plane (`re >= 0`). *)
let sqrt (x : t) : t =
  if x.re = 0.0 && x.im = 0.0 then
    zero
  else
    let ar = Float.abs x.re in
    let ai = Float.abs x.im in
    let w =
      if ar >= ai then
        let q = ai /. ar in
        Float.sqrt ar *. Float.sqrt (0.5 *. (1.0 +. Float.sqrt (1.0 +. (q *. q))))
      else
        let q = ar /. ai in
        Float.sqrt ai *. Float.sqrt (0.5 *. (q +. Float.sqrt (1.0 +. (q *. q))))
    in
    if x.re >= 0.0 then
      { re = w; im = 0.5 *. (x.im /. w) }
    else
      let im_mag = if x.im >= 0.0 then w else -.w in
      { re = 0.5 *. (ai /. w); im = im_mag }

(** Complex exponential `exp(re) * (cos(im) + i * sin(im))`. *)
let exp (x : t) : t =
  let e = Float.exp x.re in
  { re = e *. Float.cos x.im; im = e *. Float.sin x.im }

(** Principal complex natural logarithm `ln(|x|) + i * arg(x)`. *)
let log (x : t) : t =
  { re = Float.log (norm x); im = Float.atan2 x.im x.re }

(** Complex exponentiation `x ^ y`. *)
let pow (x : t) (y : t) : t =
  if y.re = 0.0 && y.im = 0.0 then
    one
  else if x.re = 0.0 && x.im = 0.0 && y.re > 0.0 && y.im = 0.0 then
    zero
  else
    exp (mul y (log x))
