(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Arg] — declarative CLI flag parser,
    aligned usage formatter, and newline/NUL response-file helpers. *)

(** Positional argument callback. *)
type anon_fun = string -> unit

(** Parameterized callback wrapper matching [arg.mli]. *)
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

(** Option switch string. *)
type key = string

(** Help text describing an option switch. *)
type doc = string

(** Prologue banner printed before the option table. *)
type usage_msg = string

(** Raised on invalid flag or flag argument. *)
exception Bad of string

(** Raised when `-help` or `--help` is requested. *)
exception Help of string

(** ASCII NUL (`0x00`). *)
let ch_nul : char = Char.chr 0

(** ASCII line-feed (`0x0A`). *)
let ch_lf : char = Char.chr 10

(** ASCII carriage-return (`0x0D`). *)
let ch_cr : char = Char.chr 13

(** Single-character newline string. *)
let nl : string = String.make 1 ch_lf

(** Terminates the process with exit code [code]. *)
external sys_exit : int -> 'a = "caml_sys_exit"

(** Active index into the argument array during parsing. *)
let current : int ref = ref 0

(** Renders `{ a | b | c }` choice list for [Symbol] specifications. *)
let format_choices (syms : string list) : string =
  "{" ^ String.concat "|" syms ^ "}"

(** Formats a single `(key, spec, doc)` line for [usage_string]. *)
let format_spec_line ((k, sp, d) : key * spec * doc) : string =
  if String.length d = 0 then
    ""
  else
    let sym_hint =
      match sp with
      | Symbol (syms, _) when not (String.length d > 0 && d.[0] = '{') ->
          " " ^ format_choices syms
      | _ -> ""
    in
    "  " ^ k ^ sym_hint ^ " " ^ d ^ nl

(** [usage_string speclist usage_msg] builds the full `--help` output string. *)
let usage_string (speclist : (key * spec * doc) list) (usage_msg : usage_msg) : string =
  let b = Buffer.create 256 in
  Buffer.add_string b usage_msg;
  Buffer.add_string b nl;
  let has_help = ref false in
  let has_help2 = ref false in
  List.iter
    (fun (k, sp, d) ->
      if k = "-help" then has_help := true;
      if k = "--help" then has_help2 := true;
      Buffer.add_string b (format_spec_line (k, sp, d)))
    speclist;
  if not !has_help then
    Buffer.add_string b ("  -help  Display this list of options" ^ nl);
  if not !has_help2 then
    Buffer.add_string b ("  --help  Display this list of options" ^ nl);
  Buffer.contents b

(** [usage speclist usage_msg] writes [usage_string] to [Out_channel.stderr]. *)
let usage (speclist : (key * spec * doc) list) (usage_msg : usage_msg) : unit =
  Out_channel.output_string Out_channel.stderr (usage_string speclist usage_msg);
  Out_channel.flush Out_channel.stderr

(** Splits [doc] at its first space into `(arg_placeholder, description)` for [align]. *)
let split_doc_arg (sp : spec) (d : doc) : string * string =
  let dlen = String.length d in
  if dlen = 0 then
    ("", "")
  else
    let rec find_sp i = if i >= dlen || d.[i] = ' ' then i else find_sp (i + 1) in
    match sp with
    | Symbol (syms, _) ->
        let choices = format_choices syms in
        if d.[0] = ' ' then (choices, d) else (choices, " " ^ d)
    | Unit _ | Set _ | Clear _ ->
        if d.[0] = ' ' then ("", d) else ("", " " ^ d)
    | _ ->
        let sp_idx = find_sp 0 in
        if sp_idx >= dlen then
          ("", " " ^ d)
        else
          (String.sub d 0 sp_idx, String.sub d sp_idx (dlen - sp_idx))

(** [align ?limit speclist] aligns option descriptions to a uniform column bounded by [limit]. *)
let align ?(limit : int = -1 lsr 1) (speclist : (key * spec * doc) list) :
    (key * spec * doc) list =
  let decomposed =
    List.map
      (fun (k, sp, d) ->
        let arg_s, rest_d = split_doc_arg sp d in
        let lhs_len =
          String.length k + (if String.length arg_s > 0 then 1 + String.length arg_s else 0)
        in
        (k, sp, d, arg_s, rest_d, lhs_len))
      speclist
  in
  let target_col =
    List.fold_left
      (fun acc (_, _, d, _, _, l) ->
        if String.length d > 0 && l <= limit && l > acc then l else acc)
      0
      decomposed
  in
  List.map
    (fun (k, sp, d, arg_s, rest_d, lhs_len) ->
      if String.length d = 0 then
        (k, sp, d)
      else
        let pad_n = if target_col > lhs_len then target_col - lhs_len else 0 in
        let pad = String.make pad_n ' ' in
        let joined =
          if String.length arg_s > 0 then arg_s ^ pad ^ rest_d else pad ^ rest_d
        in
        (k, sp, joined))
    decomposed

(** Looks up exact switch [k] in [speclist]. *)
let rec find_spec (k : key) : (key * spec * doc) list -> spec option = function
  | [] -> None
  | (ek, sp, _) :: rest -> if ek = k then Some sp else find_spec k rest

(** Splits `"-foo=bar"` into `Some ("-foo", "bar")` if `'='` is present, else `None`. *)
let split_eq_opt (s : string) : (string * string) option =
  let len = String.length s in
  let rec loop i =
    if i >= len then None
    else if s.[i] = '=' then Some (String.sub s 0 i, String.sub s (i + 1) (len - i - 1))
    else loop (i + 1)
  in
  loop 1

(** Core dynamic parser supporting optional [Expand] splicing. *)
let parse_core
    (allow_expand : bool)
    (cur : int ref)
    (argv_ref : string array ref)
    (speclist_ref : (key * spec * doc) list ref)
    (anon_fn : anon_fun)
    (usage_msg : usage_msg) : unit =
  let prog = if Array.length !argv_ref > 0 then (!argv_ref).(0) else "" in
  let fail_bad msg =
    raise (Bad (prog ^ ": " ^ msg ^ nl ^ usage_string !speclist_ref usage_msg))
  in
  let next_arg opt_name inline_opt =
    match inline_opt with
    | Some v -> v
    | None ->
        if !cur + 1 >= Array.length !argv_ref then
          fail_bad ("option '" ^ opt_name ^ "' needs an argument.");
        incr cur;
        (!argv_ref).(!cur)
  in
  let rec exec_spec opt_name inline_opt = function
    | Unit fn ->
        if Option.is_some inline_opt then
          fail_bad ("option '" ^ opt_name ^ "' takes no argument.");
        fn ()
    | Set r ->
        if Option.is_some inline_opt then
          fail_bad ("option '" ^ opt_name ^ "' takes no argument.");
        r := true
    | Clear r ->
        if Option.is_some inline_opt then
          fail_bad ("option '" ^ opt_name ^ "' takes no argument.");
        r := false
    | Bool fn -> (
        let raw = next_arg opt_name inline_opt in
        match raw with
        | "true" -> fn true
        | "false" -> fn false
        | _ -> fail_bad ("wrong argument '" ^ raw ^ "'; option '" ^ opt_name ^ "' expects a boolean."))
    | String fn -> fn (next_arg opt_name inline_opt)
    | Set_string r -> r := next_arg opt_name inline_opt
    | Int fn -> (
        let raw = next_arg opt_name inline_opt in
        match Stdlib.int_of_string_opt raw with
        | Some n -> fn n
        | None -> fail_bad ("wrong argument '" ^ raw ^ "'; option '" ^ opt_name ^ "' expects an integer."))
    | Set_int r -> (
        let raw = next_arg opt_name inline_opt in
        match Stdlib.int_of_string_opt raw with
        | Some n -> r := n
        | None -> fail_bad ("wrong argument '" ^ raw ^ "'; option '" ^ opt_name ^ "' expects an integer."))
    | Float fn -> (
        let raw = next_arg opt_name inline_opt in
        match Stdlib.float_of_string_opt raw with
        | Some f -> fn f
        | None -> fail_bad ("wrong argument '" ^ raw ^ "'; option '" ^ opt_name ^ "' expects a float."))
    | Set_float r -> (
        let raw = next_arg opt_name inline_opt in
        match Stdlib.float_of_string_opt raw with
        | Some f -> r := f
        | None -> fail_bad ("wrong argument '" ^ raw ^ "'; option '" ^ opt_name ^ "' expects a float."))
    | Tuple specs -> List.iter (exec_spec opt_name None) specs
    | Symbol (syms, fn) ->
        let raw = next_arg opt_name inline_opt in
        if List.mem raw syms then
          fn raw
        else
          fail_bad
            ("wrong argument '" ^ raw ^ "'; option '" ^ opt_name ^ "' expects one of: "
            ^ format_choices syms ^ ".")
    | Rest fn ->
        while !cur + 1 < Array.length !argv_ref do
          incr cur;
          fn (!argv_ref).(!cur)
        done
    | Rest_all fn ->
        let acc = ref [] in
        while !cur + 1 < Array.length !argv_ref do
          incr cur;
          acc := (!argv_ref).(!cur) :: !acc
        done;
        fn (List.rev !acc)
    | Expand fn ->
        if not allow_expand then
          invalid_arg "Arg.Expand is only allowed with Arg.parse_and_expand_argv_dynamic";
        let raw = next_arg opt_name inline_opt in
        let extra = fn raw in
        let old = !argv_ref in
        let before_len = !cur + 1 in
        let extra_len = Array.length extra in
        let after_len = Array.length old - before_len in
        let spliced = Array.make (before_len + extra_len + after_len) "" in
        Array.blit old 0 spliced 0 before_len;
        Array.blit extra 0 spliced before_len extra_len;
        Array.blit old before_len spliced (before_len + extra_len) after_len;
        argv_ref := spliced
  in
  incr cur;
  while !cur < Array.length !argv_ref do
    let s = (!argv_ref).(!cur) in
    if String.length s >= 1 && s.[0] = '-' && s <> "-" then (
      match find_spec s !speclist_ref with
      | Some sp ->
          (try exec_spec s None sp with Bad msg -> fail_bad msg);
          incr cur
      | None -> (
          match split_eq_opt s with
          | Some kv -> (
              let k, v = kv in
              match find_spec k !speclist_ref with
              | Some sp ->
                  (try exec_spec k (Some v) sp with Bad msg -> fail_bad msg);
                  incr cur
              | None ->
                  if s = "-help" || s = "--help" then
                    raise (Help (usage_string !speclist_ref usage_msg))
                  else
                    fail_bad ("unknown option '" ^ s ^ "'."))
          | None ->
              if s = "-help" || s = "--help" then
                raise (Help (usage_string !speclist_ref usage_msg))
              else
                fail_bad ("unknown option '" ^ s ^ "'.")))
    else (
      (try anon_fn s with Bad msg -> fail_bad msg);
      incr cur)
  done

(** [parse_and_expand_argv_dynamic cur argv_ref speclist_ref anon_fn usage_msg] runs [parse_core] with [Expand]. *)
let parse_and_expand_argv_dynamic
    (cur : int ref)
    (argv_ref : string array ref)
    (speclist_ref : (key * spec * doc) list ref)
    (anon_fn : anon_fun)
    (usage_msg : usage_msg) : unit =
  parse_core true cur argv_ref speclist_ref anon_fn usage_msg

(** [parse_argv_dynamic ?current argv speclist_ref anon_fn usage_msg] parses [argv] without [Expand]. *)
let parse_argv_dynamic
    ?(current : int ref = current)
    (argv : string array)
    (speclist_ref : (key * spec * doc) list ref)
    (anon_fn : anon_fun)
    (usage_msg : usage_msg) : unit =
  parse_core false current (ref argv) speclist_ref anon_fn usage_msg

(** [parse_argv ?current argv speclist anon_fn usage_msg] parses [argv] against static [speclist]. *)
let parse_argv
    ?(current : int ref = current)
    (argv : string array)
    (speclist : (key * spec * doc) list)
    (anon_fn : anon_fun)
    (usage_msg : usage_msg) : unit =
  parse_argv_dynamic ~current argv (ref speclist) anon_fn usage_msg

(** [parse_dynamic speclist_ref anon_fn usage_msg] parses [Sys.argv] and exits on [Bad]/[Help]. *)
let parse_dynamic
    (speclist_ref : (key * spec * doc) list ref)
    (anon_fn : anon_fun)
    (usage_msg : usage_msg) : unit =
  try parse_argv_dynamic Sys.argv speclist_ref anon_fn usage_msg with
  | Bad msg ->
      Out_channel.output_string Out_channel.stderr msg;
      Out_channel.flush Out_channel.stderr;
      sys_exit 2
  | Help msg ->
      Out_channel.output_string Out_channel.stdout msg;
      Out_channel.flush Out_channel.stdout;
      sys_exit 0

(** [parse speclist anon_fn usage_msg] parses [Sys.argv] with [Expand] support and exits on [Bad]/[Help]. *)
let parse
    (speclist : (key * spec * doc) list)
    (anon_fn : anon_fun)
    (usage_msg : usage_msg) : unit =
  try
    let argv_ref = ref Sys.argv in
    parse_and_expand_argv_dynamic current argv_ref (ref speclist) anon_fn usage_msg
  with
  | Bad msg ->
      Out_channel.output_string Out_channel.stderr msg;
      Out_channel.flush Out_channel.stderr;
      sys_exit 2
  | Help msg ->
      Out_channel.output_string Out_channel.stdout msg;
      Out_channel.flush Out_channel.stdout;
      sys_exit 0

(** Splits string [s] on delimiter character [delim] (stripping optional `CR` before `LF`). *)
let split_response (trim_cr : bool) (delim : char) (s : string) : string array =
  let len = String.length s in
  let acc = ref [] in
  let b = Buffer.create 32 in
  for i = 0 to len - 1 do
    let c = s.[i] in
    if c = delim then (
      let item = Buffer.contents b in
      Buffer.clear b;
      let ilen = String.length item in
      let cleaned =
        if trim_cr && ilen > 0 && item.[ilen - 1] = ch_cr then
          String.sub item 0 (ilen - 1)
        else
          item
      in
      acc := cleaned :: !acc)
    else
      Buffer.add_char b c
  done;
  if Buffer.length b > 0 then acc := Buffer.contents b :: !acc;
  Array.of_list (List.rev !acc)

(** [read_arg file] reads newline-delimited arguments from [file]. *)
let read_arg (file : string) : string array =
  let contents = In_channel.with_open_bin file In_channel.input_all in
  split_response true ch_lf contents

(** [read_arg0 file] reads NUL-delimited arguments from [file]. *)
let read_arg0 (file : string) : string array =
  let contents = In_channel.with_open_bin file In_channel.input_all in
  split_response false ch_nul contents

(** [write_arg file args] writes newline-terminated [args] to [file]. *)
let write_arg (file : string) (args : string array) : unit =
  Out_channel.with_open_bin file (fun oc ->
      Array.iter
        (fun a ->
          Out_channel.output_string oc a;
          Out_channel.output_char oc ch_lf)
        args)

(** [write_arg0 file args] writes NUL-terminated [args] to [file]. *)
let write_arg0 (file : string) (args : string array) : unit =
  Out_channel.with_open_bin file (fun oc ->
      Array.iter
        (fun a ->
          Out_channel.output_string oc a;
          Out_channel.output_char oc ch_nul)
        args)
