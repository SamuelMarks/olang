(** Clean-room conformance suite: unwinding deep non-tail stack frames across minor GC. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#tagged-immediates-and-heap-headers
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

exception UnwindPayload of int list

let rec deep_non_tail depth live_box =
  if depth = 0 then (
    Gc.minor ();
    raise (UnwindPayload [ !live_box; 99 ])
  ) else
    let frame_local = ref depth in
    let res = deep_non_tail (depth - 1) live_box in
    res + !frame_local

let () =
  Gc.set { (Gc.get ()) with stack_limit = 16_777_216 };
  let survivor = ref 1234 in
  let sum =
    try deep_non_tail 50_000 survivor
    with UnwindPayload xs -> List.fold_left ( + ) 0 xs
  in
  Gc.minor ();
  assert (!survivor = 1234);
  print_endline (Printf.sprintf "%d %d" sum !survivor)
