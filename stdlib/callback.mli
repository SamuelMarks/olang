(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Callback] — named OCaml closure and
    exception constructor registration for C FFI lookup via [caml_named_value]. *)

(** [register name v] binds [name] to OCaml value or closure [v] in the runtime named-value
    table so C stubs can retrieve a GC-rooted pointer via [caml_named_value(name)].
    @param name Null-free ASCII/UTF-8 symbol key registered in [olang-rt].
    @param v OCaml value or closure rooted under [name]. *)
val register : string -> 'a -> unit

(** [register_exception name exn_val] binds [name] to the generative extension constructor slot
    of [exn_val] so C stubs can raise that exception via [caml_raise_constant] or [caml_raise_with_arg].
    @param name Null-free ASCII/UTF-8 exception key registered in [olang-rt].
    @param exn_val Sample exception instance whose constructor slot is registered. *)
val register_exception : string -> exn -> unit
