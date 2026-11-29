(** Clean-room conformance suite: message-passing release-acquire litmus via `Atomic.set`/`get`. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/07-domains-atomics-and-memory-model.md#atomics-and-memory-model
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type packet = {
  mutable seq : int;
  mutable checksum : int;
  mutable tag : string;
}

let () =
  let rounds = 200 in
  let verified = ref 0 in
  for r = 1 to rounds do
    let mailbox : packet option Atomic.t = Atomic.make None in
    let consumer =
      Domain.spawn (fun () ->
          let rec spin () =
            match Atomic.get mailbox with
            | None ->
                Domain.cpu_relax ();
                spin ()
            | Some pkt -> pkt
          in
          let p = spin () in
          assert (p.seq = r);
          assert (p.checksum = (r * 31) + 7);
          assert (p.tag = "ready");
          p.checksum)
    in
    let producer =
      Domain.spawn (fun () ->
          let p = { seq = 0; checksum = 0; tag = "init" } in
          p.seq <- r;
          p.checksum <- (r * 31) + 7;
          p.tag <- "ready";
          (* Sequentially consistent `Atomic.set` publishes prior non-atomic field stores! *)
          Atomic.set mailbox (Some p))
    in
    Domain.join producer;
    let csum = Domain.join consumer in
    verified := !verified + csum
  done;
  print_endline (Printf.sprintf "rounds=%d verified_sum=%d" rounds !verified)
