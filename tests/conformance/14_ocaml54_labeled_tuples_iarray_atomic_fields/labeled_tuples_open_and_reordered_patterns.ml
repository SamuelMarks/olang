(** Clean-room conformance suite: OCaml 5.4 closed and statically typed open/reordered tuple patterns. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#labeled-tuples
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type packet = id:int * retries:int * int * tag:string * active:bool

let extract_closed (p : x:int * y:int) : int =
  let (~x, ~y) = p in
  (x * 10) + y

let extract_open_single (p : packet) : string =
  let (~tag, ..) = p in
  tag

let extract_open_reordered (p : packet) : int =
  let (~active, ~retries, ~id, ..) = p in
  if active then (id * 100) + retries else id - retries

let project_reordered_match (p : packet) : string =
  let (~tag, ~id, ..) = p in
  tag ^ "#" ^ string_of_int id

let classify_packet (p : packet) : string =
  match p with
  | (~active:true, ~tag, ~id, ..) when id >= 10 ->
      project_reordered_match p ^ ":" ^ tag
  | (~id:_, ~retries, _, ~tag, ~active:_) ->
      tag ^ "/retry=" ^ string_of_int retries

let () =
  let c = extract_closed (~x:4, ~y:7) in
  let p1 : packet = (~id:15, ~retries:2, 999, ~tag:"fast", ~active:true) in
  let p2 : packet = (~id:3, ~retries:5, 111, ~tag:"slow", ~active:false) in
  let tag1 = extract_open_single p1 in
  let score1 = extract_open_reordered p1 in
  let score2 = extract_open_reordered p2 in
  print_endline
    (string_of_int c ^ " " ^ tag1 ^ " "
   ^ string_of_int score1 ^ " " ^ string_of_int score2 ^ " "
   ^ classify_packet p1 ^ " " ^ classify_packet p2)
