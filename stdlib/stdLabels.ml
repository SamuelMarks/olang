(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [StdLabels] — labeled-argument
    module aliases for {!ArrayLabels}, {!BytesLabels}, {!ListLabels}, and {!StringLabels}. *)

(** Labeled array operations. *)
module Array = ArrayLabels

(** Labeled mutable byte-sequence operations. *)
module Bytes = BytesLabels

(** Labeled list operations. *)
module List = ListLabels

(** Labeled immutable string operations. *)
module String = StringLabels
