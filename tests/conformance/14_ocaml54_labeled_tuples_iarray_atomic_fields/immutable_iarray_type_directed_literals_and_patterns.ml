(** Clean-room conformance suite: OCaml 5.4 covariant `'a iarray` literals, patterns, and combinators. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#immutable-arrays-iarray
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

class shape (w : int) =
  object
    method weight = w
  end

class circle (w : int) (r : int) =
  object
    inherit shape w
    method radius = r
  end

let describe_prefix (xs : int iarray) : int =
  match xs with
  | [||] -> 0
  | [| only |] -> only
  | [| a; b |] -> (a * 10) + b
  | [| a; b; c |] -> (a * 100) + (b * 10) + c
  | _ -> Iarray.get xs 0 + Iarray.get xs (Iarray.length xs - 1)

let () =
  let lit : int iarray = [| 2; 4; 6 |] in
  let pat_val = describe_prefix lit in
  let empty_val = describe_prefix ([||] : int iarray) in

  let circles : circle iarray = [| new circle 10 3; new circle 25 7 |] in
  let shapes : shape iarray = (circles :> shape iarray) in
  let cov_sum = Iarray.fold_left (fun acc s -> acc + s#weight) 0 shapes in

  let backing = [| 100; 200; 300 |] in
  let frozen = Iarray.of_array backing in
  backing.(0) <- 9999;
  let thawed = Iarray.to_array frozen in
  thawed.(1) <- 8888;
  let defensive_ok = Iarray.get frozen 0 = 100 && Iarray.get frozen 1 = 200 in

  let gen = Iarray.init 4 (fun i -> (i + 1) * 5) in
  let mapped = Iarray.map (fun x -> x + 1) gen in
  let joined = Iarray.append lit (Iarray.sub mapped 1 2) in
  let roundtrip = Iarray.of_list (Iarray.to_list joined) in
  let total = Iarray.fold_left ( + ) 0 roundtrip in

  print_endline
    (string_of_int pat_val ^ " " ^ string_of_int empty_val ^ " "
   ^ string_of_int cov_sum ^ " "
   ^ (if defensive_ok then "true" else "false")
   ^ " " ^ string_of_int total)
