(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Callback] — C FFI named-value and
    exception-slot registration backed by [olang-rt]'s global GC-rooted symbol table. *)

(** Registers raw runtime word [v] under [name] in [olang-rt]'s named-value hash table.
    @param name Registered lookup key.
    @param v Untyped [Obj.t] value rooted in the table. *)
external register_named_value : string -> Obj.t -> unit = "caml_register_named_value"

(** [register name v] stores [Obj.repr v] in the global [caml_named_value] registry under [name].
    @param name Lookup key string.
    @param v OCaml closure or value to expose to C FFI callers. *)
let register (name : string) (v : 'a) : unit =
  register_named_value name (Obj.repr v)

(** [register_exception name exn_val] extracts the generative extension slot of [exn_val]
    (either [exn_val] itself when nullary [Obj.object_tag] or field [0] when parameterized)
    and registers that constructor slot under [name].
    @param name Lookup key string.
    @param exn_val Sample exception value. *)
let register_exception (name : string) (exn_val : exn) : unit =
  let raw = Obj.repr exn_val in
  let slot =
    if Obj.tag raw = Obj.object_tag then
      raw
    else
      Obj.field raw 0
  in
  register_named_value name slot
