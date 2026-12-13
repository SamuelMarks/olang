(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 bundled companion library: [Dynlink] — dynamic shared-plugin
    loading (`caml_dynlink_*`), filename adaptation, and unit sandboxing policies. *)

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

(** Runtime query reporting whether native-code plugin loading is active. *)
external raw_is_native : unit -> bool = "caml_dynlink_is_native"

(** Runtime primitive opening and running native/shared plugin [path] (`is_private`),
    returning the list of unit names exported by the plugin or raising [Failure] on OS `dlopen` error. *)
external raw_load_shared : string -> bool -> string list = "caml_dynlink_load_shared"

(** Whether this program is executing as native code (`true` on native targets). *)
let is_native : bool = raw_is_native ()

(** Formats a human-readable diagnostic message for [err]. *)
let error_message (err : error) : string =
  match err with
  | Not_a_bytecode_file name -> name ^ " is not a bytecode object file"
  | Inconsistent_import name -> "interface mismatch on " ^ name
  | Unavailable_unit name -> "no implementation available for " ^ name
  | Unsafe_file -> "this object file uses unsafe features"
  | Linking_error (name, Undefined_global g) ->
      "error while linking " ^ name ^ ": Reference to undefined global `" ^ g ^ "'"
  | Linking_error (name, Unavailable_primitive p) ->
      "error while linking " ^ name ^ ": The external function `" ^ p ^ "' is not available"
  | Linking_error (name, Uninitialized_global g) ->
      "error while linking " ^ name ^ ": The module `" ^ g ^ "' is not yet initialized"
  | Corrupted_interface name -> "corrupted interface file " ^ name
  | Cannot_open_dynamic_library exn_val ->
      "error loading shared library: " ^ Printexc.to_string exn_val
  | Library's_module_initializers_failed exn_val ->
      "error initializing shared library: " ^ Printexc.to_string exn_val
  | Inconsistent_implementation name -> "implementation mismatch on " ^ name
  | Module_already_loaded name ->
      "The module `" ^ name ^ "' is already loaded (either by the main program or via Dynlink)"
  | Private_library_cannot_implement_interface name ->
      "The private library cannot implement the interface `" ^ name ^ "'"

(** Registers a custom `Printexc` formatter for {!Error}. *)
let () =
  Printexc.register_printer (function
    | Error err -> Some ("Dynlink.Error (" ^ error_message err ^ ")")
    | _ -> None)

(** Canonical list of standard compilation units linked into the main executable. *)
let builtin_main_units : string list =
  [
    "CamlinternalFormatBasics";
    "Stdlib";
    "Sys";
    "Obj";
    "Array";
    "Bytes";
    "Char";
    "String";
    "List";
    "Option";
    "Result";
    "Either";
    "Bool";
    "Int";
    "Int32";
    "Int64";
    "Nativeint";
    "Float";
    "Complex";
    "Seq";
    "Buffer";
    "Hashtbl";
    "Map";
    "Set";
    "Queue";
    "Stack";
    "Lazy";
    "Printexc";
    "Printf";
    "Format";
    "Scanf";
    "Filename";
    "Arg";
    "Gc";
    "Digest";
    "Random";
    "Atomic";
    "Type";
    "Mutex";
    "Condition";
    "Domain";
    "Effect";
    "Unix";
    "Str";
    "Thread";
    "Event";
    "Dynlink";
  ]

(** Mutex protecting the loaded-unit and allowed-unit registries across domains. *)
let state_mtx : Mutex.t = Mutex.create ()

(** Units loaded publicly via {!loadfile} in load order. *)
let public_loaded : string list ref = ref []

(** Currently permitted unit interfaces (`None` means default = `main @ !public_loaded`). *)
let allowed_override : string list option ref = ref None

(** Whether modules using unsafe C externals are permitted. *)
let unsafe_allowed : bool ref = ref false

(** Deduplicates strings while preserving first-seen order. *)
let dedup_preserve (xs : string list) : string list =
  let rec loop seen acc = function
    | [] -> List.rev acc
    | h :: t ->
        if List.mem h seen then loop seen acc t else loop (h :: seen) (h :: acc) t
  in
  loop [] [] xs

(** Returns all units statically linked into the main program. *)
let main_program_units () : string list = builtin_main_units

(** Returns all units loaded via public {!loadfile} calls so far. *)
let public_dynamically_loaded_units () : string list =
  Mutex.protect state_mtx (fun () -> !public_loaded)

(** Returns `main_program_units ()` followed by `public_dynamically_loaded_units ()`. *)
let all_units () : string list =
  Mutex.protect state_mtx (fun () -> dedup_preserve (builtin_main_units @ !public_loaded))

(** Resets the allowed unit set to `all_units ()`. *)
let default_available_units () : unit =
  Mutex.protect state_mtx (fun () -> allowed_override := None)

(** Computes the active allowed unit list (must be called under [state_mtx]). *)
let current_allowed_locked () : string list =
  match !allowed_override with
  | Some lst -> lst
  | None -> dedup_preserve (builtin_main_units @ !public_loaded)

(** Replaces the allowed unit list with [units]. *)
let set_allowed_units (units : string list) : unit =
  Mutex.protect state_mtx (fun () -> allowed_override := Some (dedup_preserve units))

(** Intersects the currently allowed unit set with [units]. *)
let allow_only (units : string list) : unit =
  Mutex.protect state_mtx (fun () ->
      let cur = current_allowed_locked () in
      allowed_override := Some (List.filter (fun u -> List.mem u units) cur))

(** Removes [units] from the currently allowed unit set. *)
let prohibit (units : string list) : unit =
  Mutex.protect state_mtx (fun () ->
      let cur = current_allowed_locked () in
      allowed_override := Some (List.filter (fun u -> not (List.mem u units)) cur))

(** Updates whether unsafe modules are allowed. *)
let allow_unsafe_modules (allow : bool) : unit =
  Mutex.protect state_mtx (fun () -> unsafe_allowed := allow)

(** Adapts a `.cmo` or `.cma` filename to `.cmxs` when {!is_native} is [true]. *)
let adapt_filename (name : string) : string =
  if not is_native then
    name
  else if Filename.check_suffix name ".cmo" then
    Filename.chop_suffix name ".cmo" ^ ".cmxs"
  else if Filename.check_suffix name ".cma" then
    Filename.chop_suffix name ".cma" ^ ".cmxs"
  else
    Filename.chop_extension name ^ ".cmxs"

(** Derives the OCaml compilation unit name (`Foo`) from plugin path `/dir/foo.cmxs`. *)
let unit_name_of_path (path : string) : string =
  let base = Filename.basename path in
  let stem = try Filename.chop_extension base with Invalid_argument _ -> base in
  String.capitalize_ascii stem

(** Shared implementation of {!loadfile} (`is_private = false`) and {!loadfile_private} (`is_private = true`). *)
let load_gen (path : string) (is_private : bool) : unit =
  let inferred_unit = unit_name_of_path path in
  Mutex.protect state_mtx (fun () ->
      if not is_private then (
        let existing = dedup_preserve (builtin_main_units @ !public_loaded) in
        if List.mem inferred_unit existing then
          raise (Error (Module_already_loaded inferred_unit))));
  let exported_units =
    match raw_load_shared path is_private with
    | units -> if units = [] then [ inferred_unit ] else units
    | exception Failure msg ->
        raise (Error (Cannot_open_dynamic_library (Sys_error msg)))
    | exception exn_init ->
        raise (Error (Library's_module_initializers_failed exn_init))
  in
  if not is_private then
    Mutex.protect state_mtx (fun () ->
        let existing = dedup_preserve (builtin_main_units @ !public_loaded) in
        List.iter
          (fun u ->
            if List.mem u existing then raise (Error (Module_already_loaded u)))
          exported_units;
        public_loaded := dedup_preserve (!public_loaded @ exported_units))

(** Publicly loads and initializes plugin [path]. *)
let loadfile (path : string) : unit = load_gen path false

(** Privately loads and initializes plugin [path]. *)
let loadfile_private (path : string) : unit = load_gen path true
