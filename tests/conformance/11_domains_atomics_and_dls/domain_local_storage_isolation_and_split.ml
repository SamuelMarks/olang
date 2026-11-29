(** Clean-room conformance suite: `Domain.DLS` `~split_from_parent` inheritance and isolation. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/07-domains-atomics-and-memory-model.md#domains-and-lifecycle
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let () =
  let k_isolated = Domain.DLS.new_key (fun () -> 10) in
  let k_inherited =
    Domain.DLS.new_key ~split_from_parent:(fun parent_v -> parent_v + 100) (fun () -> 1)
  in
  Domain.DLS.set k_isolated 50;
  Domain.DLS.set k_inherited 7;

  let child1 =
    Domain.spawn (fun () ->
        let iso0 = Domain.DLS.get k_isolated in
        let inh0 = Domain.DLS.get k_inherited in
        Domain.DLS.set k_isolated 999;
        Domain.DLS.set k_inherited 888;
        let grandchild =
          Domain.spawn (fun () ->
              (Domain.DLS.get k_isolated, Domain.DLS.get k_inherited))
        in
        let g_iso, g_inh = Domain.join grandchild in
        (iso0, inh0, g_iso, g_inh))
  in
  let c_iso, c_inh, g_iso, g_inh = Domain.join child1 in
  (* Parent DLS values remain untouched despite child mutations. *)
  let p_iso = Domain.DLS.get k_isolated in
  let p_inh = Domain.DLS.get k_inherited in
  print_endline
    (Printf.sprintf
       "parent=%d,%d child=%d,%d grand=%d,%d"
       p_iso
       p_inh
       c_iso
       c_inh
       g_iso
       g_inh)
