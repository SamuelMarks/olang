(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Fun] — higher-order function combinators
    and exception-safe [protect ~finally] resource management. *)

(** Identity combinator. *)
let id (x : 'a) : 'a = x

(** Constant combinator ignoring its second argument. *)
let const (c : 'a) (_ignored : 'b) : 'a = c

(** Function composition `f (g x)`. *)
let compose (f : 'b -> 'c) (g : 'a -> 'b) (x : 'a) : 'c = f (g x)

(** Swaps the first two arguments of [f]. *)
let flip (f : 'a -> 'b -> 'c) (x : 'b) (y : 'a) : 'c = f y x

(** Negates boolean predicate [p]. *)
let negate (p : 'a -> bool) (x : 'a) : bool = not (p x)

(** Raised by {!protect} when the [~finally] cleanup callback raises an exception. *)
exception Finally_raised of exn

(** Runs `finally ()`, wrapping any raised exception inside {!Finally_raised}. *)
let run_finally (finally : unit -> unit) : unit =
  try finally () with fin_exn -> raise (Finally_raised fin_exn)

(** Evaluates `work ()` and unconditionally executes `finally ()` afterward. *)
let protect ~(finally : unit -> unit) (work : unit -> 'a) : 'a =
  match work () with
  | res ->
      run_finally finally;
      res
  | exception work_exn ->
      run_finally finally;
      raise work_exn
