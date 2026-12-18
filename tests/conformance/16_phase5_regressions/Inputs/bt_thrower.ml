(** Companion `.ml` implementation raising at a deterministic source line under `OCAMLRUNPARAM=b=1`. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/10-artifacts-build-and-platform-tools.md#source-accurate-dwarf-debug-info-and-pie-aslr-relocation
*)

let[@inline never] fail_at_known_line n =
  if n < 0 then
    raise (Invalid_argument "phase5_negative_input")
  else
    n + 1
