(** Clean-room benchmark 08: 4-domain parallel allocation, Atomic fetch-and-add, and Domain.join. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)

let worker_task (worker_id : int) (shared_counter : int Atomic.t) : int =
  let local_sum = ref 0 in
  for iter = 1 to 12_000 do
    let pair = (iter + worker_id, (iter * 31) lxor worker_id) in
    let a, b = pair in
    let v = (a + b) land 0xffff in
    local_sum := !local_sum + v;
    if (iter land 7) = 0 then ignore (Atomic.fetch_and_add shared_counter 1)
  done;
  !local_sum

let () =
  let shared = Atomic.make 0 in
  let domains =
    Array.init 4 (fun idx -> Domain.spawn (fun () -> worker_task (idx + 1) shared))
  in
  let joined = Array.fold_left (fun acc d -> acc + Domain.join d) 0 domains in
  print_int (joined + Atomic.get shared);
  print_newline ()
