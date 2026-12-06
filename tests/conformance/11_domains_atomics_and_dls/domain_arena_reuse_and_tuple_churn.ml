(** Clean-room conformance suite: 4x4 sequential-wave parallel domain spawns exercising arena reuse, stack-alloc tuples/options, and atomics. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/07-domains-atomics-and-memory-model.md#domains-and-lifecycle
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

(** Atomically adds [delta] to [cell] via an explicit [Atomic.compare_and_set] retry loop.
    @param cell Shared atomic integer accumulator.
    @param delta Value to add via CAS loop. *)
let rec atomic_cas_add (cell : int Atomic.t) (delta : int) : unit =
  let cur = Atomic.get cell in
  if not (Atomic.compare_and_set cell cur (cur + delta)) then
    atomic_cas_add cell delta

(** Executes a single domain worker mixing non-escaping local [(a, b, c)] tuples and [option] values
    with contended [Atomic] updates and an escaping heap-allocated [int list] result.
    @param wave Zero-based wave index (`0 .. 3`).
    @param lane Zero-based domain lane index (`0 .. 3`).
    @param faa_counter Contended [Atomic.fetch_and_add] counter shared across all domains.
    @param cas_counter Contended [Atomic.compare_and_set] counter shared across all domains.
    @return Escaping heap-allocated [int list] summarizing worker checkpoints. *)
let domain_worker
    (wave : int)
    (lane : int)
    (faa_counter : int Atomic.t)
    (cas_counter : int Atomic.t) : int list =
  let seed = ((wave * 4) + lane) + 1 in
  let local_acc = ref 0 in
  let escaped_checkpoints : int list ref = ref [] in
  for step = 1 to 1_500 do
    (* Non-escaping 3-tuple eligible for hloml-stack-alloc scalar/stack promotion. *)
    let t_local = (step + seed, (step * 3) land 0xff, (wave * 7) + lane) in
    let a, b, c = t_local in
    (* Non-escaping option constructed and pattern-matched strictly within the loop body. *)
    let opt_local =
      if ((step + lane) land 3) = 0 then None else Some ((a + b) lxor c)
    in
    let step_delta =
      match opt_local with
      | Some v -> v + c
      | None -> a + 1
    in
    local_acc := (!local_acc + step_delta) land 0x3fffff;
    if (step mod 300) = 0 then (
      ignore (Atomic.fetch_and_add faa_counter seed);
      atomic_cas_add cas_counter (seed * 2);
      escaped_checkpoints := !local_acc :: !escaped_checkpoints)
  done;
  if lane = 1 then Gc.minor ();
  List.rev (!local_acc :: !escaped_checkpoints)

(** Folds an escaping [int list] worker result into a deterministic order-preserving digest.
    @param xs Escaping [int list] returned from [Domain.join].
    @return Masked integer digest. *)
let digest_list (xs : int list) : int =
  List.fold_left (fun acc x -> ((acc * 31) + x) land 0x3fffffff) 7 xs

(** Spawns and joins 4 sequential waves of 4 parallel domains (`16` total domain spawns),
    reusing retired minor-heap arenas across waves while verifying deterministic results.
    @return Triple [(wave_digest_sum, final_faa, final_cas)]. *)
let run_four_waves_of_four_domains () : int * int * int =
  let faa_counter = Atomic.make 0 in
  let cas_counter = Atomic.make 0 in
  let wave_digest_sum = ref 0 in
  for wave = 0 to 3 do
    let handles =
      Array.init 4 (fun lane ->
        Domain.spawn (fun () -> domain_worker wave lane faa_counter cas_counter))
    in
    let joined_lists : int list array = Array.map Domain.join handles in
    for lane = 0 to 3 do
      let xs = joined_lists.(lane) in
      assert (List.length xs = 6);
      wave_digest_sum := (!wave_digest_sum + digest_list xs) land 0x3fffffff
    done
  done;
  ( !wave_digest_sum,
    Atomic.get faa_counter,
    Atomic.get cas_counter )

(** Entry point running all 16 multicore domain spawns across 4 sequential waves. *)
let () =
  let digest_sum, final_faa, final_cas = run_four_waves_of_four_domains () in
  (* Seeds 1..16 summed = 136; 5 checkpoints per worker => faa = 5 * 136 = 680, cas = 1360. *)
  assert (final_faa = 680);
  assert (final_cas = 1_360);
  Printf.printf "digest=%d faa=%d cas=%d" digest_sum final_faa final_cas;
  print_newline ()
