(** Phase 5 conformance regression: `OCAMLRUNPARAM=b=1` symbolized `.ml` file & line backtrace parity. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/10-artifacts-build-and-platform-tools.md#source-accurate-dwarf-debug-info-and-pie-aslr-relocation
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)
(* EXTRA-UNITS: Inputs/bt_thrower.mli Inputs/bt_thrower.ml *)
(* BACKTRACE-PARITY: enabled *)
(* EXPECT-EXIT: 2 *)

let[@inline never] outer_dispatch x =
  let y = Bt_thrower.fail_at_known_line x in
  y * 2

let () =
  let res = outer_dispatch (-5) in
  print_int res
