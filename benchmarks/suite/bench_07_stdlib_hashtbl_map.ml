(** Clean-room benchmark 07: cross-module Stdlib Hashtbl, Queue, & List container workload. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)

let () =
  let tbl : (int, int) Hashtbl.t = Hashtbl.create 2048 in
  let q : int Queue.t = Queue.create () in
  for i = 1 to 20_000 do
    let k = (i * 7919) mod 2048 in
    let prev = match Hashtbl.find_opt tbl k with Some v -> v | None -> 0 in
    let next_v = (prev + i) land 0x3fffffff in
    Hashtbl.replace tbl k next_v;
    Queue.add next_v q;
    if Queue.length q > 512 then ignore (Queue.take q)
  done;
  let sum_tbl = Hashtbl.fold (fun k v acc -> acc + ((k lxor v) land 0xfffff)) tbl 0 in
  let q_list = List.init (Queue.length q) (fun _ -> Queue.take q) in
  let sum_q = List.fold_left (fun acc v -> acc + (v land 0xfffff)) 0 q_list in
  print_int (sum_tbl + sum_q);
  print_newline ()
