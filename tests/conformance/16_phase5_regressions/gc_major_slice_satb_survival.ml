(** Phase 5 conformance regression: `Gc.major_slice` SATB write-barrier survival & compaction. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/07-domains-atomics-and-memory-model.md#parallel-stw-minor-gc-concurrent-satb-major-gc-and-evacuating-compaction
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type payload = {
  id : int;
  tag : string;
  mutable checksum : int;
}

type slot_box = {
  mutable target : payload option;
}

let make_payload i =
  { id = i; tag = Printf.sprintf "satb_node_%03d" i; checksum = (i * 17) + 3 }

let () =
  let slots = Array.init 128 (fun i -> { target = Some (make_payload i) }) in
  (* Promote all 128 slot boxes and payloads into the major heap. *)
  Gc.minor ();
  let rescued = Atomic.make ([] : payload list) in
  let weak_probe = Weak.create 4 in
  (match slots.(0).target with
  | Some p0 -> Weak.set weak_probe 0 (Some p0)
  | None -> ());
  (* Interleave incremental major-GC marking slices with old-heap pointer unlinking! *)
  for i = 0 to 127 do
    ignore (Gc.major_slice 16);
    match slots.(i).target with
    | Some p ->
        (* Unlink the old-heap reference mid-mark so SATB deletion barrier must shade [p]! *)
        slots.(i).target <- None;
        p.checksum <- p.checksum + i;
        let prev = Atomic.get rescued in
        Atomic.set rescued (p :: prev);
        let transient = Array.init 16 (fun k -> (i + k, k * 3)) in
        ignore (Sys.opaque_identity transient)
    | None -> ()
  done;
  Gc.full_major ();
  Gc.compact ();
  let survivors = Atomic.get rescued in
  let total_sum =
    List.fold_left
      (fun acc p ->
        if String.length p.tag = 13 then acc + p.id + p.checksum else acc - 9999)
      0 survivors
  in
  let p0_alive = match Weak.get weak_probe 0 with Some _ -> true | None -> false in
  Printf.printf "count=%d sum=%d p0_alive=%b\n"
    (List.length survivors) total_sum p0_alive
