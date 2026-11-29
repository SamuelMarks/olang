(** Clean-room conformance suite: `Lazy` memoization, `from_val`, and `Forward_tag` GC shortcutting. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#lazy-weak-ephemerons-and-finalisers
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type boxed_pair = { a : int; b : string }

let () =
  let eval_count = ref 0 in
  let holder =
    ref
      (lazy
        (incr eval_count;
         { a = 42; b = "computed_once" }))
  in
  let is_val_before = Lazy.is_val !holder in
  let v1 = Lazy.force !holder in
  let is_val_after = Lazy.is_val !holder in
  (* Minor + full major GC short-circuits `Forward_tag` lazy blocks directly to the target block! *)
  Gc.minor ();
  Gc.full_major ();
  let v2 = Lazy.force !holder in
  let pre_val = Lazy.from_val { a = 7; b = "immediate_val" } in
  assert (Lazy.is_val pre_val);
  assert (v1 == v2);
  print_endline
    (Printf.sprintf
       "before=%b after=%b count=%d a=%d pre=%s"
       is_val_before
       is_val_after
       !eval_count
       v2.a
       (Lazy.force pre_val).b)
