(** Phase 5 negative soundness regression: private types, GADT existential escape, value restriction, and signature sealing. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#polymorphism-and-value-restriction
   RUN: rm -rf %t.dir && mkdir -p %t.dir
   RUN: %olang_test check-errors --mode fc1 --compiler-bin %olang_fc1 %s
   RUN: printf 'type dyn = Pack : \047a -> dyn\n(* ERROR@+2: escape its scope *)\nlet leak (Pack v) =\n  v\n' > %t.dir/gadt_escape.ml
   RUN: %olang_test check-errors --mode fc1 --compiler-bin %olang_fc1 %t.dir/gadt_escape.ml
   RUN: printf 'let cell = ref None\nlet () =\n  cell := Some 7;\n  (* ERROR@+1: type int *)\n  cell := Some "forged"\n' > %t.dir/val_restrict.ml
   RUN: %olang_test check-errors --mode fc1 --compiler-bin %olang_fc1 %t.dir/val_restrict.ml
   RUN: printf 'module Sealed : sig type t val make : int -> t end = struct type t = { secret : int } let make n = { secret = n } end\nlet read_hidden (x : Sealed.t) = x.Sealed.secret\n' > %t.dir/sealed_forbid.ml
   RUN: not %olang_fc1 -fsyntax-only %t.dir/sealed_forbid.ml
*)

(** Module guarding a `private` variant constructor against external forgery. *)
module Guarded : sig
  type t = private Token of int
  val mint : int -> t
end = struct
  type t = Token of int
  let mint (n : int) : t = Token n
end

(** Attempting to construct a `private` variant outside its defining signature must be rejected. *)
let illegal_forge () : Guarded.t =
  (* ERROR@+1: private *)
  Guarded.Token 99
