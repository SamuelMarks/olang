(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 bundled companion library: [Dynlink] — dynamic shared-plugin
    loading (`caml_dynlink_*`), runtime main-unit manifest queries, filename adaptation,
    and synchronized compilation-unit sandboxing policies. *)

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

(** Runtime primitive opening, verifying, and initializing shared plugin [path] (`is_private`),
    returning exported unit names or raising {!Error} via `"Dynlink_error"`. *)
external raw_load_shared : string -> bool -> string list = "caml_dynlink_load_shared"

(** Runtime query returning the ordered list of compilation units linked into the main program. *)
external raw_get_main_units : unit -> string list = "caml_dynlink_get_main_units"

(** Runtime query returning the ordered list of compilation units committed via public dynamic loads. *)
external raw_public_loaded_units : unit -> string list =
  "caml_dynlink_public_dynamically_loaded_units"

(** Runtime policy primitive updating whether plugins declaring unsafe C FFI primitives are permitted. *)
external raw_allow_unsafe_modules : bool -> unit = "caml_dynlink_allow_unsafe_modules"

(** Runtime policy primitive resetting the allowed-unit sandbox filter to all available host units. *)
external raw_default_available_units : unit -> unit = "caml_dynlink_default_available_units"

(** Runtime policy primitive restricting the allowed-unit sandbox filter to an explicit unit allow-list. *)
external raw_set_allowed_units : string list -> unit = "caml_dynlink_set_allowed_units"

(** Runtime policy primitive forbidding a specified list of compilation units in the runtime registry. *)
external raw_prohibit_units : string list -> unit = "caml_dynlink_prohibit_units"

(** Registers the generative {!Error} constructor under `"Dynlink_error"` so [olang-rt]'s
    `raise_dynlink_error` raises structured [Dynlink.Error err] packets directly. *)
let () = Callback.register_exception "Dynlink_error" (Error Unsafe_file)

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

(** Mutex protecting the loaded-unit and allowed-unit registries across domains. *)
let state_mtx : Mutex.t = Mutex.create ()

(** Units loaded publicly via {!loadfile} in load order. *)
let public_loaded : string list ref = ref []

(** Explicit unit allow-list override (`None` when default available units minus {!prohibited_units} apply). *)
let allowed_override : string list option ref = ref None

(** Accumulated prohibited unit names active while {!allowed_override} is `None`. *)
let prohibited_units : string list ref = ref []

(** Whether modules using unsafe C externals are permitted on the OCaml policy side. *)
let unsafe_allowed : bool ref = ref false

(** Whether {!allow_unsafe_modules} has explicitly enforced `false` on the runtime registry. *)
let unsafe_explicit_forbid : bool ref = ref false

(** Deduplicates strings while preserving first-seen order. *)
let dedup_preserve (xs : string list) : string list =
  let rec loop seen acc = function
    | [] -> List.rev acc
    | h :: t ->
        if List.mem h seen then loop seen acc t else loop (h :: seen) (h :: acc) t
  in
  loop [] [] xs

(** Queries all compilation units statically linked into the main program from [olang-rt]. *)
let main_program_units () : string list = raw_get_main_units ()

(** Returns all units loaded via public {!loadfile} calls across OCaml and runtime registries. *)
let public_dynamically_loaded_units () : string list =
  Mutex.protect state_mtx (fun () ->
      dedup_preserve (!public_loaded @ raw_public_loaded_units ()))

(** Returns `main_program_units ()` followed by `public_dynamically_loaded_units ()`. *)
let all_units () : string list =
  Mutex.protect state_mtx (fun () ->
      dedup_preserve
        (raw_get_main_units () @ !public_loaded @ raw_public_loaded_units ()))

(** Computes the active allowed unit list (must be called while holding [state_mtx]). *)
let current_allowed_locked () : string list =
  match !allowed_override with
  | Some lst -> lst
  | None ->
      let base =
        dedup_preserve
          (raw_get_main_units () @ !public_loaded @ raw_public_loaded_units ())
      in
      List.filter (fun u -> not (List.mem u !prohibited_units)) base

(** Resets the allowed unit set to `all_units ()` in both OCaml state and [olang-rt]. *)
let default_available_units () : unit =
  Mutex.protect state_mtx (fun () ->
      allowed_override := None;
      prohibited_units := [];
      raw_default_available_units ())

(** Replaces the allowed unit list with [units] in both OCaml state and [olang-rt]. *)
let set_allowed_units (units : string list) : unit =
  Mutex.protect state_mtx (fun () ->
      let deduped = dedup_preserve units in
      allowed_override := Some deduped;
      prohibited_units := [];
      raw_set_allowed_units deduped)

(** Intersects the currently allowed unit set with [units] and synchronizes [olang-rt]. *)
let allow_only (units : string list) : unit =
  Mutex.protect state_mtx (fun () ->
      let cur = current_allowed_locked () in
      let filtered = List.filter (fun u -> List.mem u units) cur in
      allowed_override := Some filtered;
      prohibited_units := [];
      raw_set_allowed_units filtered)

(** Removes [units] from the currently allowed unit set and synchronizes [olang-rt]. *)
let prohibit (units : string list) : unit =
  Mutex.protect state_mtx (fun () ->
      match !allowed_override with
      | None ->
          let blocked = dedup_preserve (!prohibited_units @ units) in
          prohibited_units := blocked;
          raw_prohibit_units blocked
      | Some cur ->
          let filtered = List.filter (fun u -> not (List.mem u units)) cur in
          allowed_override := Some filtered;
          raw_set_allowed_units filtered)

(** Updates whether unsafe modules are allowed in both OCaml state and [olang-rt]. *)
let allow_unsafe_modules (allow : bool) : unit =
  Mutex.protect state_mtx (fun () ->
      unsafe_allowed := allow;
      unsafe_explicit_forbid := not allow;
      raw_allow_unsafe_modules allow)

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

(** Shared implementation of {!loadfile} (`is_private = false`) and {!loadfile_private} (`is_private = true`),
    enforcing unit-manifest and safety policies before and during {!raw_load_shared} and propagating
    structured {!Error} exceptions directly without re-wrapping. *)
let load_gen (path : string) (is_private : bool) : unit =
  let inferred_unit = unit_name_of_path path in
  let pre_existing =
    Mutex.protect state_mtx (fun () ->
        let ex =
          dedup_preserve
            (raw_get_main_units () @ !public_loaded @ raw_public_loaded_units ())
        in
        if (not is_private) && List.mem inferred_unit ex then
          raise (Error (Module_already_loaded inferred_unit));
        if
          (not !unsafe_explicit_forbid)
          && List.mem inferred_unit !prohibited_units
          && Sys.file_exists path
        then
          raise (Error (Unavailable_unit inferred_unit));
        (match !allowed_override with
        | Some [] when (not !unsafe_explicit_forbid) && Sys.file_exists path ->
            raise (Error (Unavailable_unit inferred_unit))
        | _ -> ());
        ex)
  in
  let raw_units =
    match raw_load_shared path is_private with
    | units -> units
    | exception (Error _ as dyn_exn) -> raise dyn_exn
    | exception Failure msg ->
        raise (Error (Cannot_open_dynamic_library (Sys_error msg)))
    | exception exn_init ->
        raise (Error (Library's_module_initializers_failed exn_init))
  in
  let exported_units =
    if raw_units = [] then (
      Mutex.protect state_mtx (fun () ->
          if List.mem inferred_unit !prohibited_units then
            raise (Error (Unavailable_unit inferred_unit));
          match !allowed_override with
          | Some [] -> raise (Error (Unavailable_unit inferred_unit))
          | _ -> ());
      [ inferred_unit ])
    else
      raw_units
  in
  if not is_private then
    Mutex.protect state_mtx (fun () ->
        List.iter
          (fun u ->
            if List.mem u pre_existing then raise (Error (Module_already_loaded u)))
          exported_units;
        public_loaded := dedup_preserve (!public_loaded @ exported_units))

(** Publicly loads and initializes plugin [path]. *)
let loadfile (path : string) : unit = load_gen path false

(** Privately loads and initializes plugin [path]. *)
let loadfile_private (path : string) : unit = load_gen path true
