(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [CamlinternalMod] — compiler-internal
    recursive module placeholder synthesis and in-place slot backpatching. *)

(** Opaque untyped runtime value handle used when backpatching recursive module slots. *)
type raw_obj

(** Structural shape descriptor guiding placeholder synthesis for [module rec] bindings. *)
type shape =
  | Function
  | Lazy
  | Class
  | Module of shape array
  | Value of raw_obj

(** Raised when a [module rec] binding is evaluated before its recursive definition completes. *)
exception Undefined_recursive_module of (string * int * int)

(** Coerces an arbitrary OCaml value into an untyped {!raw_obj} runtime word. *)
external to_raw_obj : 'a -> raw_obj = "%identity"

(** Allocates a fresh structured module block with [n] slots initialized to unit. *)
external caml_mod_alloc_slots : int -> raw_obj = "caml_mod_alloc_slots"

(** Writes [slot_val] into [index] of [block] via generational write barrier [caml_modify]. *)
external caml_mod_set_slot : raw_obj -> int -> raw_obj -> unit = "caml_mod_set_slot"

(** Reads slot [index] from [block]. *)
external caml_mod_get_slot : raw_obj -> int -> raw_obj = "caml_mod_get_slot"

(** Overwrites a placeholder closure, lazy block, or class table in-place with [replacement]. *)
external caml_mod_overwrite_block : raw_obj -> raw_obj -> unit = "caml_mod_overwrite_block"

(** [init_mod loc shape] synthesizes a safe trap-installed placeholder matching [shape].
    @param loc source location triple [(file, line, column)] raised on premature invocation.
    @param shape structural descriptor of the recursive module component.
    @return placeholder {!raw_obj} ready for recursive tie-breaking. *)
let rec init_mod (loc : string * int * int) (shape : shape) : raw_obj =
  match shape with
  | Function ->
      let trap (_arg : raw_obj) : raw_obj = raise (Undefined_recursive_module loc) in
      to_raw_obj trap
  | Lazy ->
      let deferred : raw_obj lazy_t = lazy (raise (Undefined_recursive_module loc)) in
      to_raw_obj deferred
  | Class ->
      let empty_cls : raw_obj array * raw_obj * raw_obj * raw_obj =
        ([||], to_raw_obj 0, to_raw_obj 0, to_raw_obj loc)
      in
      to_raw_obj empty_cls
  | Value v -> v
  | Module comps ->
      let len = Array.length comps in
      let blk = caml_mod_alloc_slots len in
      let rec fill (idx : int) : unit =
        if idx < len then (
          let sub = init_mod loc (Array.get comps idx) in
          caml_mod_set_slot blk idx sub;
          fill (idx + 1))
      in
      fill 0;
      blk

(** [update_mod shape target replacement] patches evaluated bindings from [replacement] into [target].
    @param shape structural descriptor matching the original {!init_mod} call.
    @param target placeholder block allocated by {!init_mod}.
    @param replacement finalized module value produced after evaluating the recursive body. *)
let rec update_mod (shape : shape) (target : raw_obj) (replacement : raw_obj) : unit =
  match shape with
  | Function -> caml_mod_overwrite_block target replacement
  | Lazy -> caml_mod_overwrite_block target replacement
  | Class -> caml_mod_overwrite_block target replacement
  | Value _ -> ()
  | Module comps ->
      let len = Array.length comps in
      let rec patch (idx : int) : unit =
        if idx < len then (
          let child_shape = Array.get comps idx in
          let child_target = caml_mod_get_slot target idx in
          let child_repl = caml_mod_get_slot replacement idx in
          (match child_shape with
          | Value _ -> caml_mod_set_slot target idx child_repl
          | Function | Lazy | Class | Module _ -> update_mod child_shape child_target child_repl);
          patch (idx + 1))
      in
      patch 0
