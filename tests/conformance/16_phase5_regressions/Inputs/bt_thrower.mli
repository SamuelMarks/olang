(** Companion `.mli` interface for `OCAMLRUNPARAM=b=1` multi-module backtrace parity regression. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/10-artifacts-build-and-platform-tools.md#source-accurate-dwarf-debug-info-and-pie-aslr-relocation
*)

(** Raises [Invalid_argument] at a deterministic source line when given a negative integer. *)
val fail_at_known_line : int -> int
