(** Clean-room benchmark 09: multi-module numerical quadrature/root-finding with non-tail-resumptive fiber scheduling. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)

(** Signature for smooth scalar objective curves with analytic evaluation and finite-difference slope. *)
module type OBJECTIVE = sig
  val eval : float -> float
  val target_level : float
end

(** Multi-module Simpson adaptive quadrature and secant/bisection bracketed root solver. *)
module NumericalCore = struct
  (** Integrates [f] over `[lo, hi]` using composite Simpson quadrature with [panels] even subintervals.
      @param f integrand function.
      @param lo lower integration bound.
      @param hi upper integration bound.
      @param panels even number of panels (`>= 2`).
      @return composite Simpson integral approximation. *)
  let simpson_integrate (f : float -> float) (lo : float) (hi : float) (panels : int) : float =
    let n = if (panels land 1) = 0 then panels else panels + 1 in
    let h = (hi -. lo) /. float_of_int n in
    let sum = ref (f lo +. f hi) in
    for i = 1 to n - 1 do
      let x = lo +. (float_of_int i *. h) in
      let weight = if (i land 1) = 1 then 4.0 else 2.0 in
      sum := !sum +. (weight *. f x)
    done;
    !sum *. (h /. 3.0)

  (** Solves `f x = 0.0` on bracket `[a0, b0]` via safeguarded secant/bisection iterations.
      @param f continuous scalar function changing sign on `[a0, b0]`.
      @param a0 left bracket endpoint.
      @param b0 right bracket endpoint.
      @param max_iters maximum solver iterations.
      @return approximate root inside `[a0, b0]`. *)
  let bracket_root (f : float -> float) (a0 : float) (b0 : float) (max_iters : int) : float =
    let rec step (iter : int) (a : float) (fa : float) (b : float) (fb : float) : float =
      let span = Float.abs (b -. a) in
      if iter >= max_iters || span < 1e-9 || Float.abs fb < 1e-11 then b
      else
        let secant =
          if Float.abs (fb -. fa) > 1e-12 then b -. (fb *. (b -. a) /. (fb -. fa))
          else 0.5 *. (a +. b)
        in
        let mid = 0.5 *. (a +. b) in
        let cand =
          if secant <= a +. (0.05 *. span) || secant >= b -. (0.05 *. span) then mid
          else secant
        in
        let fc = f cand in
        if (fa *. fc) <= 0.0 then step (iter + 1) a fa cand fc
        else step (iter + 1) cand fc b fb
    in
    step 0 a0 (f a0) b0 (f b0)
end

(** Parameterized solver functor calibrating implied volatility / rate shift over an [OBJECTIVE] module. *)
module MakeCalibrator (Obj : OBJECTIVE) = struct
  (** Calibrates the root parameter `r` where `simpson_integrate` matches `Obj.target_level`.
      @param panels Simpson panel count.
      @return calibrated parameter scaled to an integer micro-basis-point checksum. *)
  let calibrate (panels : int) : int =
    let residual (rate : float) : float =
      let area =
        NumericalCore.simpson_integrate
          (fun t -> Obj.eval (t *. rate) *. exp (-.0.25 *. rate *. t))
          0.0
          2.0
          panels
      in
      area -. Obj.target_level
    in
    let root = NumericalCore.bracket_root residual 0.05 3.50 28 in
    int_of_float (Float.round (root *. 1_000_000.0))
end

type _ Effect.t += Sample_node : int -> int Effect.t

(** Evaluates a non-tail-resumptive binary fiber call tree of depth [depth] around `Sample_node` effects.
    @param depth recursion depth (`0..9`).
    @param seed node payload integer.
    @return post-resumption weighted tree reduction. *)
let rec eval_non_tail_tree (depth : int) (seed : int) : int =
  if depth <= 0 then Effect.perform (Sample_node seed)
  else
    match
      let left = eval_non_tail_tree (depth - 1) (((seed * 5) + 1) land 0xffff) in
      let right = eval_non_tail_tree (depth - 1) (((seed * 7) + 3) land 0xffff) in
      (left + right + Effect.perform (Sample_node (seed + depth))) land 0x3fffffff
    with
    | v -> v
    | effect (Sample_node s), k ->
      let child = Effect.Deep.continue k ((s * 13) land 0x7ffff) in
      ((child * 3) + s + depth) land 0x3fffffff

let () =
  let total = ref 0 in
  for k = 1 to 120 do
    let target = 0.85 +. (float_of_int (k land 15) *. 0.035) in
    let module Curve = struct
      let eval (u : float) : float = 1.0 +. (0.5 *. sin u) +. (0.15 *. u *. u)
      let target_level = target
    end in
    let module Cal = MakeCalibrator (Curve) in
    let cal_bp = Cal.calibrate 24 in
    let tree_v =
      match eval_non_tail_tree 5 ((cal_bp + k) land 0x7fff) with
      | v -> v
      | effect (Sample_node s), k ->
        let inner = Effect.Deep.continue k (s + 11) in
        (inner lxor s) land 0x3fffffff
    in
    total := (!total + ((cal_bp lxor tree_v) land 0x3fffff)) land 0x3fffffff
  done;
  print_int !total;
  print_newline ()
