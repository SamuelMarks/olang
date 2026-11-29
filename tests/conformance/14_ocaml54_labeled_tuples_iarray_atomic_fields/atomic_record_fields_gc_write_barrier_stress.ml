(** Clean-room conformance suite: major-to-minor GC write barrier stress on `[@atomic]` record fields. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/07-domains-atomics-and-memory-model.md#atomic-record-fields
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

external gc_minor : unit -> unit = "caml_gc_minor"
external gc_full_major : unit -> unit = "caml_gc_full_major"

type bucket = {
  id : int;
  mutable payload : int list [@atomic];
}

let rec sum_list (acc : int) (xs : int list) : int =
  match xs with [] -> acc | h :: t -> sum_list (acc + h) t

let rec cas_prepend (b : bucket) (v : int) : unit =
  let old_list = Atomic.Loc.get [%atomic.loc b.payload] in
  let fresh_young_list = v :: old_list in
  if
    not
      (Atomic.Loc.compare_and_set
         [%atomic.loc b.payload]
         old_list
         fresh_young_list)
  then cas_prepend b v

let stress_worker (b : bucket) (rounds : int) : unit =
  for step = 1 to rounds do
    cas_prepend b step;
    if step mod 16 = 0 then gc_minor ()
  done

let () =
  let promoted = { id = 42; payload = [ 100; 200 ] } in
  (* Promote `promoted` to the major heap before storing young lists into its atomic slot. *)
  gc_full_major ();

  let w1 = Domain.spawn (fun () -> stress_worker promoted 80) in
  let w2 = Domain.spawn (fun () -> stress_worker promoted 80) in
  for k = 1 to 40 do
    cas_prepend promoted (k * 10);
    if k mod 10 = 0 then gc_minor ()
  done;
  Domain.join w1;
  Domain.join w2;

  gc_minor ();
  gc_full_major ();

  let snapshot = Atomic.Loc.exchange [%atomic.loc promoted.payload] [ 7 ] in
  gc_minor ();
  let tail_val = sum_list 0 (Atomic.Loc.get [%atomic.loc promoted.payload]) in
  let total_sum = sum_list 0 snapshot in
  let total_len = List.length snapshot in
  print_endline
    (string_of_int promoted.id ^ " "
   ^ string_of_int total_len ^ " "
   ^ string_of_int total_sum ^ " "
   ^ string_of_int tail_val)
