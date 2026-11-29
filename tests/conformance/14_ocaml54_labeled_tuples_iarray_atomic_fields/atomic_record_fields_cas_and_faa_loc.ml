(** Clean-room conformance suite: OCaml 5.4 `[@atomic]` record fields and `[%atomic.loc ...]` CAS/FAA. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/07-domains-atomics-and-memory-model.md#atomic-record-fields
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type ledger = {
  tag : int;
  mutable faa_total : int [@atomic];
  mutable cas_max : int [@atomic];
  mutable flips : int [@atomic];
}

let rec cas_bump_max (r : ledger) (candidate : int) : unit =
  let cur = Atomic.Loc.get [%atomic.loc r.cas_max] in
  if candidate > cur then
    if not (Atomic.Loc.compare_and_set [%atomic.loc r.cas_max] cur candidate)
    then cas_bump_max r candidate

let rec cas_increment (r : ledger) : unit =
  let cur = Atomic.Loc.get [%atomic.loc r.flips] in
  if not (Atomic.Loc.compare_and_set [%atomic.loc r.flips] cur (cur + 1)) then
    cas_increment r

let worker (r : ledger) (domain_idx : int) : unit =
  for step = 1 to 250 do
    let _prev = Atomic.Loc.fetch_and_add [%atomic.loc r.faa_total] step in
    cas_bump_max r ((domain_idx * 1000) + step);
    cas_increment r
  done

let () =
  let st = { tag = 7; faa_total = 0; cas_max = 0; flips = 0 } in
  Atomic.Loc.set [%atomic.loc st.faa_total] 10;
  let prev_init = Atomic.Loc.exchange [%atomic.loc st.faa_total] 0 in
  let d1 = Domain.spawn (fun () -> worker st 1) in
  let d2 = Domain.spawn (fun () -> worker st 2) in
  let d3 = Domain.spawn (fun () -> worker st 3) in
  let d4 = Domain.spawn (fun () -> worker st 4) in
  Domain.join d1;
  Domain.join d2;
  Domain.join d3;
  Domain.join d4;
  let final_faa = Atomic.Loc.get [%atomic.loc st.faa_total] in
  let final_max = Atomic.Loc.get [%atomic.loc st.cas_max] in
  let final_flips = Atomic.Loc.get [%atomic.loc st.flips] in
  print_endline
    (string_of_int (st.tag + prev_init) ^ " "
   ^ string_of_int final_faa ^ " "
   ^ string_of_int final_max ^ " "
   ^ string_of_int final_flips)
