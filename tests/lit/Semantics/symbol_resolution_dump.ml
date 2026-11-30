(** Clean-room symbol resolution dump check via olang-fc1 -fdebug-dump-symbols. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/04-modules-and-functors.md#structures-and-signatures
   RUN: %olang_test check-symbols --fc1-bin %olang_fc1 %s
*)

(* DEF: answer : val int *)
let answer = 42
(* REF: 10:15 -> 8:5 *)
let doubled = answer * 2
