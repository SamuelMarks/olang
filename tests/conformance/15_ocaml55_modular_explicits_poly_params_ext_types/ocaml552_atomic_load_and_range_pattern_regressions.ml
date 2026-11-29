(** Clean-room conformance suite: OCaml 5.5.2 atomic load-acquire & 63-bit boundary regressions. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#ocaml-552-codegen-and-gc-invariants
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type handoff = {
  mutable non_atomic_data : int;
  mutable ready_flag : int [@atomic];
}

let test_acquire_load_visibility () : int =
  let cell_ready = Atomic.make 0 in
  let shared_slot = ref 0 in
  let recObj = { non_atomic_data = 0; ready_flag = 0 } in

  let producer =
    Domain.spawn (fun () ->
      shared_slot := 12345;
      Atomic.set cell_ready 1;
      recObj.non_atomic_data <- 67890;
      Atomic.Loc.set [%atomic.loc recObj.ready_flag] 1)
  in

  let rec wait_cell () =
    if Atomic.get cell_ready = 0 then wait_cell () else !shared_slot
  in
  let rec wait_field () =
    if Atomic.Loc.get [%atomic.loc recObj.ready_flag] = 0 then wait_field ()
    else recObj.non_atomic_data
  in

  let v1 = wait_cell () in
  let v2 = wait_field () in
  Domain.join producer;
  v1 + v2

let classify_int63_boundary (x : int) : int =
  match x with
  | n when n = Int.min_int -> 10
  | n when n > Int.min_int && n < 0 -> 20
  | 0 -> 30
  | n when n > 0 && n < Int.max_int -> 40
  | n when n = Int.max_int -> 50
  | _ -> 99

let classify_char_ranges (c : char) : int =
  match c with
  | '\x00' .. '\x1f' -> 1
  | '0' .. '9' -> 2
  | 'A' .. 'Z' -> 3
  | 'a' .. 'z' -> 4
  | '\x80' .. '\xff' -> 5
  | _ -> 6

let () =
  let acq_sum = test_acquire_load_visibility () in
  let b_scores =
    (classify_int63_boundary Int.min_int * 10000)
    + (classify_int63_boundary (Int.min_int + 1) * 1000)
    + (classify_int63_boundary (-1) * 100)
    + (classify_int63_boundary 0 * 10)
    + classify_int63_boundary Int.max_int
  in
  let c_scores =
    (classify_char_ranges '\x00' * 10000)
    + (classify_char_ranges '7' * 1000)
    + (classify_char_ranges 'M' * 100)
    + (classify_char_ranges 'z' * 10)
    + classify_char_ranges '\xff'
  in
  print_endline
    (string_of_int acq_sum ^ " "
   ^ string_of_int b_scores ^ " "
   ^ string_of_int c_scores)
