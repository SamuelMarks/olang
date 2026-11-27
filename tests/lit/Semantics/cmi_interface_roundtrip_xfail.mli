(** Clean-room .ocmi canonical interface roundtrip check. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/04-modules-and-functors.md#compiled-module-interfaces
   RUN: %olang_test check-cmi --fc1-bin %olang_fc1 %s
*)

(* CMI-BEGIN
type counter
val zero : counter
val step : counter -> int
CMI-END *)

type counter
val zero : counter
val step : counter -> int
