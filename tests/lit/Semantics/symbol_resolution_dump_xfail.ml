(** Clean-room symbol resolution dump check (XFAIL until olang-fc1 -fdebug-dump-symbols lands). *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/04-modules-and-functors.md#structures-and-signatures
   RUN: %olang_test check-symbols %s
   XFAIL: *
*)

(* DEF: answer : val int *)
let answer = 42
(* REF: 11:14 -> 9:5 *)
let doubled = answer * 2
