(** Clean-room runtime differential comparison test verifying `olang` vs `ocamlopt.opt` 5.x parity. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#tagged-immediates-and-heap-headers
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let () = print_endline "olang runtime parity"
