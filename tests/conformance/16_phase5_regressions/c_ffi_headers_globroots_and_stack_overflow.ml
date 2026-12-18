(** Phase 5 conformance regression: `<caml/*.h>` generational global roots & `Stack_overflow` FFI recovery. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#c-foreign-function-interface
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)
(* C-STUBS: Inputs/phase5_ffi_contracts.c *)

external globroot_roundtrip :
  int * string -> (int -> int) -> int * int * string
  = "olang_phase5_globroot_roundtrip"

external raise_by_kind : int -> int = "olang_phase5_raise_by_kind"

let run_protected kind =
  let finally_count = ref 0 in
  let tag =
    try
      Fun.protect
        ~finally:(fun () -> incr finally_count)
        (fun () ->
          let v = raise_by_kind kind in
          Printf.sprintf "ok:%d" v)
    with
    | Stack_overflow -> "caught:stack_overflow"
    | Invalid_argument msg -> "caught:invalid:" ^ msg
    | Not_found -> "caught:not_found"
  in
  Printf.sprintf "%s(fin=%d)" tag !finally_count

let () =
  let seed = (12, String.concat "_" [ "initial"; "heap"; "pair" ]) in
  let cb_sum, updated_n, updated_s =
    globroot_roundtrip seed (fun n ->
        let churn = Array.init 128 (fun i -> Printf.sprintf "churn_%d_%d" n i) in
        Gc.minor ();
        ignore (Gc.major_slice 32);
        Gc.full_major ();
        n + String.length churn.(0))
  in
  let outcomes =
    [
      run_protected 0;
      run_protected 1;
      run_protected 2;
      run_protected 3;
      (try raise Stack_overflow with Stack_overflow -> "ocaml_so_ok");
    ]
  in
  Printf.printf "cb=%d n=%d s=%s exns=%s\n"
    cb_sum updated_n updated_s (String.concat "|" outcomes)
