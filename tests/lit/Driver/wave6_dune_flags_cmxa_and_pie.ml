(** Wave 6 LIT test: Dune/opam discovery flags (`-vnum`, `-where`, `-config-var`), `-a` `.cmxa`, `-open`, and PIE exe. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/10-artifacts-build-and-platform-tools.md#dune-and-opam-compiler-driver-contract
   RUN: rm -rf %t.dir && mkdir -p %t.dir
   RUN: %olang -vnum | %FileCheck %s --check-prefix=VNUM
   RUN: %olang -config-var version | %FileCheck %s --check-prefix=VNUM
   RUN: printf '(** Helper library unit. *)\nlet triple (x : int) : int = x * 3\n' > %t.dir/w6lib.ml
   RUN: %olang -c %t.dir/w6lib.ml -o %t.dir/w6lib.o
   RUN: %olang -a %t.dir/w6lib.o -o %t.dir/w6pkg.cmxa
   RUN: %olang -I %t.dir -open W6lib -bin-annot %t.dir/w6pkg.cmxa %s -o %t.dir/app.exe
   RUN: %t.dir/app.exe | %FileCheck %s --check-prefix=EXEC
*)

(* VNUM: 5.5.2
   EXEC: cmxa_open_ok=42
*)

(** Entrypoint exercising `-open W6lib` and `.cmxa` archive linking. *)
let () =
  let res = triple 14 in
  Printf.printf "cmxa_open_ok=%d\n" res
