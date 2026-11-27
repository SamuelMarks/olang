(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [CamlinternalMod] — compiler-internal
    placeholder allocation and backpatching traps for safe [module rec] initialization. *)

(** Opaque untyped runtime value handle used when backpatching recursive module slots. *)
type raw_obj

(** Structural shape descriptor guiding placeholder synthesis for [module rec] bindings. *)
type shape =
  | Function
  | Lazy
  | Class
  | Module of shape array
  | Value of raw_obj

(** [init_mod loc shape] allocates a placeholder module structure conforming to [shape] whose
    uninitialized function, lazy, and class slots raise [Undefined_recursive_module loc] if
    invoked before [update_mod] completes.
    @param loc source location triple [(file, line, column)] reported on premature access.
    @param shape structural shape descriptor of the recursive module.
    @return freshly allocated placeholder runtime value. *)
val init_mod : string * int * int -> shape -> raw_obj

(** [update_mod shape target replacement] overwrites placeholder slots in [target] in-place with
    evaluated definitions from [replacement] according to [shape].
    @param shape structural shape descriptor of the recursive module.
    @param target placeholder block previously returned by {!init_mod}.
    @param replacement evaluated module block whose fields replace the placeholders. *)
val update_mod : shape -> raw_obj -> raw_obj -> unit
