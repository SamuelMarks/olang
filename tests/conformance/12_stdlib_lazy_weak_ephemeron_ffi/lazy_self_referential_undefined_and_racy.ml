(** Clean-room conformance suite: cyclic and cross-domain racy `Lazy.force` traps plus `Lazy.Mutexed`. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#lazy-weak-ephemerons-and-finalisers
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let test_cyclic_undefined () : bool =
  let slot : int Lazy.t option ref = ref None in
  let cyc =
    lazy
      (match !slot with
      | None -> 0
      | Some self_l -> Lazy.force self_l + 1)
  in
  slot := Some cyc;
  try
    ignore (Lazy.force cyc);
    false
  with Lazy.Undefined -> true

let test_cross_domain_racy_lazy () : bool =
  let entered = Atomic.make false in
  let release = Atomic.make false in
  let shared =
    lazy
      (Atomic.set entered true;
       while not (Atomic.get release) do
         Domain.cpu_relax ()
       done;
       99)
  in
  let worker = Domain.spawn (fun () -> Lazy.force shared) in
  while not (Atomic.get entered) do
    Domain.cpu_relax ()
  done;
  let caught_racy =
    Fun.protect
      ~finally:(fun () -> Atomic.set release true)
      (fun () ->
        try
          ignore (Lazy.force shared);
          false
        with CamlinternalLazy.Undefined -> true)
  in
  let worker_res = Domain.join worker in
  caught_racy && worker_res = 99

let test_mutexed_lazy () : int =
  let m = Lazy.Mutexed.from_fun (fun () -> 123) in
  let d1 = Domain.spawn (fun () -> Lazy.Mutexed.force m) in
  let d2 = Domain.spawn (fun () -> Lazy.Mutexed.force m) in
  Domain.join d1 + Domain.join d2

let () =
  let undef_ok = test_cyclic_undefined () in
  let racy_ok = test_cross_domain_racy_lazy () in
  let mux_sum = test_mutexed_lazy () in
  print_endline (Printf.sprintf "undefined=%b racy=%b mux=%d" undef_ok racy_ok mux_sum)
