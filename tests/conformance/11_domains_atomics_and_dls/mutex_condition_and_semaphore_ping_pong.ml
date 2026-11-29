(** Clean-room conformance suite: `Mutex`, `Condition`, and `Semaphore` bounded producer-consumer. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/07-domains-atomics-and-memory-model.md#synchronization-and-stop-the-world-gc
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let () =
  let capacity = 4 in
  let slots = Semaphore.Counting.make capacity in
  let items = Semaphore.Counting.make 0 in
  let start_gate = Semaphore.Binary.make false in
  let mtx = Mutex.create () in
  let non_empty = Condition.create () in
  let buf : int Queue.t = Queue.create () in
  let total_msgs = 40 in

  let consumer =
    Domain.spawn (fun () ->
        Semaphore.Binary.acquire start_gate;
        let sum = ref 0 in
        for _ = 1 to total_msgs do
          Semaphore.Counting.acquire items;
          let v =
            Mutex.protect mtx (fun () ->
                while Queue.is_empty buf do
                  Condition.wait non_empty mtx
                done;
                Queue.take buf)
          in
          Semaphore.Counting.release slots;
          sum := !sum + v
        done;
        !sum)
  in

  let producer =
    Domain.spawn (fun () ->
        Semaphore.Binary.release start_gate;
        for i = 1 to total_msgs do
          Semaphore.Counting.acquire slots;
          Mutex.protect mtx (fun () ->
              Queue.add (i * 2) buf;
              Condition.signal non_empty);
          Semaphore.Counting.release items
        done)
  in

  Domain.join producer;
  let consumed_sum = Domain.join consumer in
  print_endline (Printf.sprintf "%d" consumed_sum)
