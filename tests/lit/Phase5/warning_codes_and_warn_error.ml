(** Phase 5 warning regression: numbered warning emission (`W8`, `W11`), `-w` suppression, and `-warn-error` promotion. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#pattern-matching-compilation-and-exhaustiveness
   RUN: rm -rf %t.dir && mkdir -p %t.dir && cat %s > %t.dir/warning_codes_and_warn_error.ml
   RUN: %olang_test check-errors --mode fc1 --compiler-bin %olang_fc1 %s
   RUN: %olang -c -w -8-11 %t.dir/warning_codes_and_warn_error.ml -o %t.dir/suppressed.o
   RUN: %olang -c -S -emit-llvm -w -8-11 %t.dir/warning_codes_and_warn_error.ml -o %t.dir/suppressed.ll
   RUN: %FileCheck %s --check-prefix=SUPPRESSED --input-file=%t.dir/suppressed.ll
   RUN: not %olang -c -warn-error +8 %t.dir/warning_codes_and_warn_error.ml -o %t.dir/promoted_w8.o
   RUN: not %olang -c -warn-error +11 %t.dir/warning_codes_and_warn_error.ml -o %t.dir/promoted_w11.o
*)

(* SUPPRESSED: define
*)

(** Three-way enumeration triggering `W8` when matched non-exhaustively. *)
type level = Low | Mid | High

let keep_all_levels = [ Low; Mid; High ]

(* WARNING@+1: not exhaustive *)
let partial_level = function
  | Low -> 1
  | Mid -> 2

(** Redundant arm after exhaustive boolean patterns triggering `W11`. *)
let redundant_bool (b : bool) : int =
  match b with
  | true -> 10
  | false -> 20
  (* WARNING@+1: unused *)
  | true -> 30
