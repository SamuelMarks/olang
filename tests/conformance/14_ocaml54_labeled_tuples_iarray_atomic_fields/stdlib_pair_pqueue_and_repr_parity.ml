(** Clean-room conformance suite: OCaml 5.4 `Pair`, `Pqueue.MakeMin`/`MakeMax`, and `Repr` parity. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/09-stdlib-and-system-libraries.md#ocaml-53-and-54-container-additions
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

module IntOrd = struct
  type t = int

  let compare (a : int) (b : int) : int =
    if a < b then -1 else if a > b then 1 else 0
end

module MinHeap = Pqueue.MakeMin (IntOrd)
module MaxHeap = Pqueue.MakeMax (IntOrd)

let drain_min (q : MinHeap.t) : int list =
  let rec loop acc =
    match MinHeap.pop_min q with
    | None -> List.rev acc
    | Some v -> loop (v :: acc)
  in
  loop []

let drain_max (q : MaxHeap.t) : int list =
  let rec loop acc =
    match MaxHeap.pop_max q with
    | None -> List.rev acc
    | Some v -> loop (v :: acc)
  in
  loop []

let () =
  let p0 = Pair.make 6 "ocaml54" in
  let p1 = Pair.swap p0 in
  let p2 = Pair.map String.length (fun n -> n * 5) p1 in
  let p3 = Pair.map_fst (( + ) 3) (Pair.map_snd (( - ) 50) p2) in
  let pair_folded = Pair.fold ( + ) p3 in
  let pair_eq =
    Pair.equal ( = ) ( = ) p3 (10, 20)
    && Pair.compare compare compare (1, 99) (2, 0) < 0
  in

  let min_q = MinHeap.of_list [ 40; 10; 30; 20; 10 ] in
  MinHeap.add min_q 5;
  MinHeap.remove_min min_q;
  let min_peek = match MinHeap.min_elt min_q with Some v -> v | None -> -1 in
  let min_sorted = drain_min min_q in

  let max_q = MaxHeap.create () in
  let empty_before = MaxHeap.is_empty max_q in
  List.iter (MaxHeap.add max_q) [ 12; 45; 7; 33; 45 ];
  let max_len = MaxHeap.length max_q in
  let max_peek = match MaxHeap.max_elt max_q with Some v -> v | None -> -1 in
  let max_sorted = drain_max max_q in

  let box_a = ref 123 in
  let box_b = ref 123 in
  let nan_v = 0.0 /. 0.0 in
  let repr_checks =
    Repr.phys_equal box_a box_a
    && (not (Repr.phys_equal box_a box_b))
    && Repr.equal box_a box_b
    && Repr.equal nan_v nan_v
    && Repr.compare nan_v nan_v = 0
    && Repr.compare 10 20 < 0
  in

  let fmt_list xs = String.concat "," (List.map string_of_int xs) in
  let bstr b = if b then "true" else "false" in
  print_endline
    (string_of_int pair_folded ^ " " ^ bstr pair_eq ^ " "
   ^ string_of_int min_peek ^ " [" ^ fmt_list min_sorted ^ "] "
   ^ bstr empty_before ^ " " ^ string_of_int max_len ^ " "
   ^ string_of_int max_peek ^ " [" ^ fmt_list max_sorted ^ "] "
   ^ bstr repr_checks)
