(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [StdLabels] — labeled-argument
    views of {!Array}, {!Bytes}, {!List}, and {!String}. *)

(** Labeled array operations (alias for {!ArrayLabels}). *)
module Array = ArrayLabels

(** Labeled mutable byte-sequence operations (alias for {!BytesLabels}). *)
module Bytes = BytesLabels

(** Labeled list operations (alias for {!ListLabels}). *)
module List = ListLabels

(** Labeled immutable string operations (alias for {!StringLabels}). *)
module String = StringLabels
