(** Clean-room conformance suite: 4-domain `Atomic` fetch-and-add and lock-free Treiber stack. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/07-domains-atomics-and-memory-model.md#atomics-and-memory-model
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let rec treiber_push (head : int list Atomic.t) (v : int) : unit =
  let old = Atomic.get head in
  if not (Atomic.compare_and_set head old (v :: old)) then (
    Domain.cpu_relax ();
    treiber_push head v)

let rec treiber_pop (head : int list Atomic.t) : int option =
  match Atomic.get head with
  | [] -> None
  | x :: rest as old ->
      if Atomic.compare_and_set head old rest then
        Some x
      else (
        Domain.cpu_relax ();
        treiber_pop head)

let () =
  let counter = Atomic.make 0 in
  let stack : int list Atomic.t = Atomic.make [] in
  let items_per_domain = 250 in
  let workers =
    Array.init 4 (fun dom_idx ->
        Domain.spawn (fun () ->
            for i = 1 to items_per_domain do
              let v = (dom_idx * 1000) + i in
              ignore (Atomic.fetch_and_add counter v);
              treiber_push stack v
            done))
  in
  Array.iter Domain.join workers;
  let popped_sum = ref 0 in
  let popped_count = ref 0 in
  let rec drain () =
    match treiber_pop stack with
    | None -> ()
    | Some v ->
        popped_sum := !popped_sum + v;
        incr popped_count;
        drain ()
  in
  drain ();
  let exch = Atomic.exchange counter 0 in
  assert (exch = !popped_sum);
  print_endline (Printf.sprintf "count=%d sum=%d match=%b" !popped_count !popped_sum (exch = !popped_sum))
