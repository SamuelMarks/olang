(** Phase 5 conformance regression: multi-module `.mli` sealing, functors, and OCaml 5.5 modular explicits. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/04-modules-and-functors.md#compiled-module-interfaces
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)
(* EXTRA-UNITS: Inputs/sealed_vault.mli Inputs/sealed_vault.ml *)

let charge_with_explicit (module P : Sealed_vault.POLICY) (f : 'a. 'a -> 'a) base =
  let packed : (module Sealed_vault.POLICY) = (module P) in
  let (module Unpacked : Sealed_vault.POLICY) = packed in
  if f true then f (base - Unpacked.fee) else 0

let () =
  let vault = Sealed_vault.create 50 in
  let b1 = Sealed_vault.deposit vault ~amount:10 () in
  let b2 = Sealed_vault.deposit vault ~amount:7 ~bonus:3 () in
  let module LowFee = struct
    let fee = 4
  end in
  let module App = Sealed_vault.ApplyPolicy (LowFee) in
  let module GenA = Sealed_vault.MakeGenerative (LowFee) () in
  let module GenB = Sealed_vault.MakeGenerative (LowFee) () in
  let g1 = GenA.tick () + GenA.tick () in
  let g2 = GenB.tick () in
  let adj = App.adjust b2 in
  let exp = charge_with_explicit (module LowFee) (fun x -> x) b1 in
  Printf.printf "b1=%d b2=%d adj=%d g1=%d g2=%d exp=%d\n" b1 b2 adj g1 g2 exp
