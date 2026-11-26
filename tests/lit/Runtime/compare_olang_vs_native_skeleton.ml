(** Clean-room runtime differential comparison skeleton test (XFAIL until codegen lands). *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#tagged-immediates-and-heap-headers
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang_fc1 %s
   XFAIL: *
*)

let () = print_endline "olang runtime parity"
