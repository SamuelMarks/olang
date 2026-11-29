(** Clean-room conformance suite: OCaml 5.5 module-dependent functions (modular explicits). *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/04-modules-and-functors.md#module-dependent-functions-modular-explicits
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

module type ORD = sig
  type t
  val compare : t -> t -> int
end

module WitnessOrd (X : ORD) = struct
  type elem = X.t
end

module type TRANSFORM = sig
  type t
  type u
  val pure : int -> t
  val bind_step : t -> u
end

module WitnessTransform (X : TRANSFORM) = struct
  type src = X.t
  type dst = X.u
end

let choose_extreme (module M : ORD) (x : M.t) (y : M.t) : M.t =
  if M.compare x y >= 0 then x else y

let run_transform (module T : TRANSFORM) (seed : T.t) : T.u =
  T.bind_step seed

module AscInt = struct
  type t = int
  let compare (a : int) (b : int) = if a < b then -1 else if a > b then 1 else 0
end

module DescInt = struct
  type t = int
  let compare (a : int) (b : int) = if a > b then -1 else if a < b then 1 else 0
end

module ByLength = struct
  type t = string
  let compare (a : string) (b : string) =
    let la = String.length a in
    let lb = String.length b in
    if la < lb then -1 else if la > lb then 1 else 0
end

module TripleInt = struct
  type t = int
  type u = int
  let pure n = n + 2
  let bind_step x = x * 3
end

module TagString = struct
  type t = int
  type u = string
  let pure n = n
  let bind_step x = "v=" ^ string_of_int (x * 5)
end

let () =
  let hi = choose_extreme (module AscInt) 18 45 in
  let lo = choose_extreme (module DescInt) 18 45 in
  let longest = choose_extreme (module ByLength) "hi" "modular" in
  let t_num = run_transform (module TripleInt) (TripleInt.pure 8) in
  let t_str = run_transform (module TagString) (TagString.pure 7) in
  print_endline
    (string_of_int hi ^ " " ^ string_of_int lo ^ " " ^ longest ^ " "
   ^ string_of_int t_num ^ " " ^ t_str)
