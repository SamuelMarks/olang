(** Clean-room conformance suite: `CAMLparam`/`CAMLlocal` root registration across mid-stub GC. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#c-foreign-function-interface
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)
(* C-STUBS: Inputs/ffi_alloc.c *)

external alloc_and_callback_gc :
  int * string -> (int -> int) -> (int * string) * int * string
  = "olang_alloc_and_callback_gc"

let () =
  let fresh_seed () = (21, String.concat "_" [ "root"; "survived"; "gc" ]) in
  let (boxed_n, boxed_s), cb_out, seed_s =
    alloc_and_callback_gc (fresh_seed ()) (fun x ->
        (* Force minor promotion and full major collection while C frame holds `CAMLparam`/`CAMLlocal`! *)
        let noise = Array.init 256 (fun i -> Printf.sprintf "garbage_%d" i) in
        Gc.minor ();
        Gc.full_major ();
        x * 2 + String.length noise.(0))
  in
  print_endline (Printf.sprintf "n=%d s1=%s cb=%d s2=%s" boxed_n boxed_s cb_out seed_s)
