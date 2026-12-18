(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 bundled companion library: [Dynlink] — dynamic loading
    and access-control sandboxing of compiled plugin modules (`.cmxs` / `.cmo` / `.cma`). *)

(** Detailed cause of a dynamic symbol/primitive linking failure. *)
type linking_error =
  | Undefined_global of string
  | Unavailable_primitive of string
  | Uninitialized_global of string

(** Structured failure diagnostics raised by {!loadfile} and {!loadfile_private}. *)
type error =
  | Not_a_bytecode_file of string
  | Inconsistent_import of string
  | Unavailable_unit of string
  | Unsafe_file
  | Linking_error of string * linking_error
  | Corrupted_interface of string
  | Cannot_open_dynamic_library of exn
  | Library's_module_initializers_failed of exn
  | Inconsistent_implementation of string
  | Module_already_loaded of string
  | Private_library_cannot_implement_interface of string

(** Exception raised on dynamic loading or access-control failure. *)
exception Error of error

(** [error_message err] formats a human-readable diagnostic string for [err].
    @param err Structured {!error} diagnostic value.
    @return Human-readable failure description. *)
val error_message : error -> string

(** [true] when running in native-code compilation mode (`.cmxs` shared plugins),
    [false] when running in bytecode mode (`.cmo` / `.cma`). *)
val is_native : bool

(** [loadfile path] dynamically loads and initializes plugin archive [path], registering
    its units in the global namespace visible to subsequent plugins.
    @param path Filesystem path to the compiled plugin archive.
    @raise Error if [path] cannot be opened, violates access policy, or fails initialization. *)
val loadfile : string -> unit

(** [loadfile_private path] dynamically loads and initializes plugin archive [path] without
    exposing its units to subsequently loaded plugins.
    @param path Filesystem path to the compiled plugin archive.
    @raise Error if [path] cannot be opened, violates access policy, or fails initialization. *)
val loadfile_private : string -> unit

(** [adapt_filename name] converts a bytecode plugin path (`.cmo` or `.cma`) to `.cmxs`
    when {!is_native} is [true], or returns [name] unchanged in bytecode mode.
    @param name Bytecode or generic plugin filename.
    @return Platform-adapted plugin filename for the active execution mode. *)
val adapt_filename : string -> string

(** [set_allowed_units units] restricts interfaces visible to subsequent {!loadfile} calls
    to the exact list [units].
    @param units List of permitted compilation unit names. *)
val set_allowed_units : string list -> unit

(** [allow_only units] restricts the currently allowed unit set by intersecting it with [units].
    @param units Candidate unit names retained in the allowed set. *)
val allow_only : string list -> unit

(** [prohibit units] removes every unit in [units] from the currently allowed unit set.
    @param units Compilation unit names to forbid. *)
val prohibit : string list -> unit

(** [default_available_units ()] resets the allowed unit set to all units linked into the main
    program plus all units loaded via public {!loadfile} calls so far. *)
val default_available_units : unit -> unit

(** [allow_unsafe_modules allow] permits (`true`) or forbids (`false`, default) loading modules
    containing unsafe external C primitives.
    @param allow [true] to permit unsafe C FFI modules, [false] to reject them with {!Unsafe_file}. *)
val allow_unsafe_modules : bool -> unit

(** [main_program_units ()] returns the list of compilation unit names statically linked into
    the main executable.
    @return Ordered list of main-program compilation unit names. *)
val main_program_units : unit -> string list

(** [public_dynamically_loaded_units ()] returns the list of unit names loaded via public
    {!loadfile} calls so far.
    @return Ordered list of publicly loaded dynamic compilation unit names. *)
val public_dynamically_loaded_units : unit -> string list

(** [all_units ()] returns all units currently available (`main_program_units () @ public_dynamically_loaded_units ()`).
    @return Deduplicated list of main-program and publicly loaded compilation unit names. *)
val all_units : unit -> string list
