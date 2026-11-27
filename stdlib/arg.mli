(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Arg] — declarative command-line flag
    parsing, aligned `--help` generation, and response-file expansion. *)

(** Callback invoked for each positional non-flag argument or string flag. *)
type anon_fun = string -> unit

(** Parameterized callback wrapper preserving parenthesized arrow syntax in `.ocmi` constructors. *)
type 'a fn_arg = 'a

(** Specification of the action associated with a command-line option flag. *)
type spec =
  | Unit of (unit -> unit) fn_arg
  | Bool of (bool -> unit) fn_arg
  | Set of bool ref
  | Clear of bool ref
  | String of (string -> unit) fn_arg
  | Set_string of string ref
  | Int of (int -> unit) fn_arg
  | Set_int of int ref
  | Float of (float -> unit) fn_arg
  | Set_float of float ref
  | Tuple of spec list
  | Symbol of string list * (string -> unit) fn_arg
  | Rest of (string -> unit) fn_arg
  | Rest_all of (string list -> unit) fn_arg
  | Expand of (string -> string array) fn_arg

(** Option switch string starting with `'-'` (e.g. `"-v"` or `"--output"`). *)
type key = string

(** Help text describing an option switch. *)
type doc = string

(** Prologue banner printed before the option table in `--help` / usage errors. *)
type usage_msg = string

(** Raised inside option callbacks or [parse_argv] when an invalid option or argument is supplied. *)
exception Bad of string

(** Raised by [parse_argv] when `-help` or `--help` is encountered on the command line. *)
exception Help of string

(** Index into the active argument vector currently being processed by [parse]/[parse_argv]. *)
val current : int ref

(** [parse speclist anon_fn usage_msg] parses [Sys.argv], printing diagnostics and exiting on
    [Bad] (`exit 2`) or [Help] (`exit 0`).
    @param speclist List of [(key, spec, doc)] option descriptors.
    @param anon_fn Positional argument handler.
    @param usage_msg Usage banner header. *)
val parse : (key * spec * doc) list -> anon_fun -> usage_msg -> unit

(** [parse_dynamic speclist_ref anon_fn usage_msg] parses [Sys.argv], consulting [!speclist_ref]
    dynamically after every option so callbacks may register new flags on the fly. *)
val parse_dynamic : (key * spec * doc) list ref -> anon_fun -> usage_msg -> unit

(** [parse_argv ?current argv speclist anon_fn usage_msg] parses explicit vector [argv], raising
    [Bad] or [Help] rather than terminating the process. *)
val parse_argv :
  ?current:int ref ->
  string array ->
  (key * spec * doc) list ->
  anon_fun ->
  usage_msg ->
  unit

(** [parse_argv_dynamic ?current argv speclist_ref anon_fn usage_msg] parses [argv] against a
    mutable specification list without supporting [Expand]. *)
val parse_argv_dynamic :
  ?current:int ref ->
  string array ->
  (key * spec * doc) list ref ->
  anon_fun ->
  usage_msg ->
  unit

(** [parse_and_expand_argv_dynamic current argv_ref speclist_ref anon_fn usage_msg] parses
    [!argv_ref] dynamically while splicing [Expand] response arguments directly into [argv_ref]. *)
val parse_and_expand_argv_dynamic :
  int ref ->
  string array ref ->
  (key * spec * doc) list ref ->
  anon_fun ->
  usage_msg ->
  unit

(** [usage speclist usage_msg] prints formatted help text for [speclist] to [stderr]. *)
val usage : (key * spec * doc) list -> usage_msg -> unit

(** [usage_string speclist usage_msg] formats help text for [speclist] as a [string]. *)
val usage_string : (key * spec * doc) list -> usage_msg -> string

(** [align ?limit speclist] pads option documentation columns so descriptions align cleanly.
    @param limit Optional maximum alignment column width.
    @param speclist Unaligned option list.
    @return Aligned option list. *)
val align : ?limit:int -> (key * spec * doc) list -> (key * spec * doc) list

(** [read_arg file] reads newline-terminated (`LF`/`CRLF`) arguments from response file [file]. *)
val read_arg : string -> string array

(** [read_arg0 file] reads NUL-terminated (`0x00`) arguments from response file [file]. *)
val read_arg0 : string -> string array

(** [write_arg file args] writes newline-terminated [args] to response file [file]. *)
val write_arg : string -> string array -> unit

(** [write_arg0 file args] writes NUL-terminated [args] to response file [file]. *)
val write_arg0 : string -> string array -> unit
