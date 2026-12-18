(** Phase 5 LIT regression: Dune-style `-no-alias-deps` + `-open` + `-a` `.cmxa` sealing and fiber `Stack_overflow` recovery. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/10-artifacts-build-and-platform-tools.md#static-library-archives-and-dynamic-shared-plugins
   RUN: rm -rf %t.dir && mkdir -p %t.dir
   RUN: printf '(** Wrapper alias map. *)\nmodule Math = P5pkg__Math\n' > %t.dir/p5pkg.ml
   RUN: printf '(** Sealed member signature. *)\ntype acc\nval init : int -> acc\nval add : acc -> int -> int\n' > %t.dir/p5pkg__Math.mli
   RUN: printf '(** Sealed member implementation. *)\ntype acc = { base : int; hidden : int }\nlet init b = { base = b; hidden = 19 }\nlet add a x = a.base + x + (a.hidden - 19)\n' > %t.dir/p5pkg__Math.ml
   RUN: %olang -c -no-alias-deps -w -49 -I %t.dir %t.dir/p5pkg.ml -o %t.dir/p5pkg.o
   RUN: %olang -c -I %t.dir -open P5pkg %t.dir/p5pkg__Math.mli -o %t.dir/p5pkg__Math.ocmi
   RUN: %olang -c -I %t.dir -open P5pkg %t.dir/p5pkg__Math.ml -o %t.dir/p5pkg__Math.o
   RUN: %olang -a %t.dir/p5pkg.o %t.dir/p5pkg__Math.o -o %t.dir/p5pkg.cmxa
   RUN: %olang -I %t.dir %t.dir/p5pkg.cmxa %s -o %t.dir/p5_app.exe
   RUN: %t.dir/p5_app.exe | %FileCheck %s
*)

(* CHECK: archive_sum=42 fiber_so=caught_stack_overflow recovered=25
*)

type _ Effect.t += Probe : int Effect.t

(** Non-tail recursive helper exhausting a bounded `Gc.stack_limit` fiber stack cleanly. *)
let rec deep_non_tail (n : int) : int =
  if n <= 0 then 0 else 1 + deep_non_tail (n - 1) + Sys.opaque_identity 0

(** Runs [deep_non_tail] inside an algebraic effect fiber with a tight `stack_limit` and recovers. *)
let exercise_fiber_stack_overflow () : string =
  let prev = Gc.get () in
  Gc.set { prev with Gc.stack_limit = 4096 };
  let res =
    try
      match deep_non_tail 200_000 with
      | v -> "unexpected:" ^ string_of_int v
      | effect Probe, k -> Effect.Deep.continue k 0
    with Stack_overflow -> "caught_stack_overflow"
  in
  Gc.set prev;
  res

(** Entrypoint exercising `P5pkg.Math` `.cmxa` linking and fiber `Stack_overflow` recovery. *)
let () =
  let acc = P5pkg.Math.init 30 in
  let archive_sum = P5pkg.Math.add acc 12 in
  let so_tag = exercise_fiber_stack_overflow () in
  let recovered =
    match deep_non_tail 25 with
    | v -> v
    | effect Probe, k -> Effect.Deep.continue k 0
  in
  Printf.printf "archive_sum=%d fiber_so=%s recovered=%d\n"
    archive_sum so_tag recovered
