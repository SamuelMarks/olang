(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Printexc] — structural exception formatting,
    printer chain dispatch, and [olang-rt] backtrace capture/symbolization. *)

(** Alias for the extensible exception type [exn]. *)
type t = exn

(** Single raw program-counter word inside a [raw_backtrace]. *)
type raw_backtrace_entry = int

(** Raw backtrace captured by [olang-rt] as an array of return-address words. *)
type raw_backtrace = raw_backtrace_entry array

(** Raw backtrace slot carrying its PC word and inline chain depth. *)
type raw_backtrace_slot = {
  pc_word : int;
  inline_depth : int;
}

(** Source span metadata associated with a symbolized [backtrace_slot]. *)
type location = [ `Printexc_location of int ] = {
  filename : string;
  line_number : int;
  start_char : int;
  end_char : int;
  end_line : int;
  end_col : int;
}

(** Resolved symbolic backtrace frame slot. *)
type backtrace_slot = [ `Backtrace_slot of int ] = {
  slot_is_raise : bool;
  slot_is_inline : bool;
  slot_loc : location option;
  slot_name : string option;
}

(** ASCII horizontal tab character (`0x09`). *)
let ch_tab : char = Char.chr 9

(** ASCII line-feed character (`0x0A`). *)
let ch_lf : char = Char.chr 10

(** ASCII carriage-return character (`0x0D`). *)
let ch_cr : char = Char.chr 13

(** ASCII double-quote character (`0x22`). *)
let ch_dquote : char = Char.chr 34

(** ASCII backslash character (`0x5C`). *)
let ch_bslash : char = Char.chr 92

(** Single-character newline string (`"
"`). *)
let nl_str : string = String.make 1 ch_lf

(** Enables or disables backtrace recording on the calling domain in [olang-rt].
    @param enable Desired recording flag. *)
external record_backtrace : bool -> unit = "caml_record_backtrace"

(** Queries whether backtrace recording is enabled on the calling domain.
    @param () Unit argument.
    @return [true] if enabled, [false] otherwise. *)
external backtrace_status : unit -> bool = "caml_backtrace_status"

(** Retrieves the raw PC trace of the most recently raised exception on the calling domain.
    @param () Unit argument.
    @return Array of raw return-address entries. *)
external get_raw_backtrace : unit -> raw_backtrace = "caml_get_exception_raw_backtrace"

(** Raises [exn_val] while attaching [bt] as the active raw backtrace in [olang-rt].
    @param exn_val Exception value to raise.
    @param bt Raw backtrace array to attach.
    @return Never returns. *)
external raise_with_backtrace : exn -> raw_backtrace -> 'a = "%raise_with_backtrace"

(** Captures up to [max_frames] PC entries from the active fiber/domain callstack.
    @param max_frames Maximum frame count.
    @return Captured [raw_backtrace]. *)
external get_callstack : int -> raw_backtrace = "caml_get_current_callstack"

(** Resolves a raw PC word and inline depth via [olang-rt]'s debug-info table if available.
    @param pc_word Raw program counter word.
    @param inline_depth Inlined frame index (`0` for leaf).
    @return Optional [(is_raise, is_inline, filename, line, start_char, end_char, defname)] tuple. *)
external resolve_raw_pc :
  int -> int -> (bool * bool * string * int * int * int * string) option
  = "caml_resolve_raw_backtrace_slot"

(** Writes string [s] slice to an [out_channel].
    @param oc Output channel.
    @param s String to write.
    @param pos Byte start offset.
    @param len Byte count. *)
external raw_output_substring :
  Stdlib.out_channel -> string -> int -> int -> unit = "caml_ml_output"

(** Flushes buffered [out_channel] [oc].
    @param oc Output channel. *)
external raw_flush : Stdlib.out_channel -> unit = "caml_ml_flush"

(** Standard error channel descriptor (`fd = 2`) for [print], [catch], and uncaught handlers.
    @param fd File descriptor (`2` for stderr).
    @return Output channel wrapping [fd]. *)
external raw_open_descriptor_out : int -> Stdlib.out_channel = "caml_ml_open_descriptor_out"

(** Terminates the process immediately with exit status [code].
    @param code Process exit status.
    @return Never returns. *)
external sys_exit : int -> 'a = "caml_sys_exit"

(** Formats an integer in base 10 without external [Printf] cycles.
    @param fmt C-style integer format (`"%d"`).
    @param n Signed 63-bit integer.
    @return Decimal string representation of [n]. *)
external format_int_prim : string -> int -> string = "caml_format_int"

(** Formats a float using [olang-rt]'s C float formatter without [Printf] cycles.
    @param fmt Format specification string (`"%.12g"`).
    @param f Float value.
    @return Decimal string representation of [f]. *)
external format_float_prim : string -> float -> string = "caml_format_float"

(** Registered custom exception printers in LIFO order. *)
let printers : (exn -> string option) list ref = ref []

(** [register_printer fn] prepends [fn] to [printers].
    @param fn Custom exception printer returning [Some msg] or [None]. *)
let register_printer (fn : exn -> string option) : unit =
  printers := fn :: !printers

(** [use_printers exn_val] evaluates registered printers until one returns [Some s] (ignoring
    exceptions raised inside buggy custom printers).
    @param exn_val Exception value to format.
    @return [Some s] if handled, [None] otherwise. *)
let use_printers (exn_val : exn) : string option =
  let rec loop = function
    | [] -> None
    | p :: rest -> (
        match p exn_val with
        | Some _ as ok -> ok
        | None -> loop rest
        | exception _ -> loop rest)
  in
  loop !printers

(** Escapes control characters, backslashes, and double-quotes inside an OCaml string payload.
    @param s Raw string payload.
    @return Quoted OCaml literal representation. *)
let quote_ocaml_string (s : string) : string =
  let n = String.length s in
  let buf = Buffer.create (n + 4) in
  Buffer.add_char buf ch_dquote;
  for i = 0 to n - 1 do
    let c = s.[i] in
    if c = ch_dquote then (
      Buffer.add_char buf ch_bslash;
      Buffer.add_char buf ch_dquote)
    else if c = ch_bslash then (
      Buffer.add_char buf ch_bslash;
      Buffer.add_char buf ch_bslash)
    else if c = ch_lf then (
      Buffer.add_char buf ch_bslash;
      Buffer.add_char buf 'n')
    else if c = ch_cr then (
      Buffer.add_char buf ch_bslash;
      Buffer.add_char buf 'r')
    else if c = ch_tab then (
      Buffer.add_char buf ch_bslash;
      Buffer.add_char buf 't')
    else
      Buffer.add_char buf c
  done;
  Buffer.add_char buf ch_dquote;
  Buffer.contents buf

(** Formats an arbitrary exception argument word [r] cleanly up to bounded depth.
    @param depth Remaining recursion depth (`>= 0`).
    @param r Untyped [Obj.t] argument field.
    @return Human-readable representation of [r]. *)
let rec format_exn_arg (depth : int) (r : Obj.t) : string =
  if depth <= 0 then
    "_"
  else if Obj.is_int r then
    format_int_prim "%d" (Obj.obj r : int)
  else
    let tg = Obj.tag r in
    if tg = Obj.string_tag then
      quote_ocaml_string (Obj.obj r : string)
    else if tg = Obj.double_tag then
      format_float_prim "%.12g" (Obj.obj r : float)
    else if tg = 0 && Obj.size r > 0 then (
      let buf = Buffer.create 32 in
      Buffer.add_char buf '(';
      for i = 0 to Obj.size r - 1 do
        if i > 0 then Buffer.add_string buf ", ";
        Buffer.add_string buf (format_exn_arg (depth - 1) (Obj.field r i))
      done;
      Buffer.add_char buf ')';
      Buffer.contents buf)
    else
      "_"

(** [exn_slot exn_val] returns the [Obj.object_tag] extension slot of [exn_val].
    @param exn_val Exception value.
    @return Extension constructor descriptor word. *)
let exn_slot (exn_val : exn) : Obj.t =
  let r = Obj.repr exn_val in
  if Obj.tag r = Obj.object_tag then r else Obj.field r 0

(** [exn_slot_name exn_val] reads the constructor name string from [exn_slot exn_val].
    @param exn_val Exception value.
    @return Constructor name string. *)
let exn_slot_name (exn_val : exn) : string =
  (Obj.obj (Obj.field (exn_slot exn_val) 0) : string)

(** [exn_slot_id exn_val] reads the generative integer stamp from [exn_slot exn_val].
    @param exn_val Exception value.
    @return Generative integer ID. *)
let exn_slot_id (exn_val : exn) : int =
  (Obj.obj (Obj.field (exn_slot exn_val) 1) : int)

(** [to_string_default exn_val] formats predefined and user-defined exceptions structurally.
    @param exn_val Exception value.
    @return Structural representation string. *)
let to_string_default (exn_val : exn) : string =
  match exn_val with
  | Stdlib.Out_of_memory -> "Out of memory"
  | Stdlib.Stack_overflow -> "Stack overflow"
  | Stdlib.Match_failure (file, line, col) ->
      "File "
      ^ quote_ocaml_string file
      ^ ", line "
      ^ format_int_prim "%d" line
      ^ ", characters "
      ^ format_int_prim "%d" col
      ^ "-"
      ^ format_int_prim "%d" (col + 5)
      ^ ": Pattern matching failed"
  | Stdlib.Assert_failure (file, line, col) ->
      "File "
      ^ quote_ocaml_string file
      ^ ", line "
      ^ format_int_prim "%d" line
      ^ ", characters "
      ^ format_int_prim "%d" col
      ^ "-"
      ^ format_int_prim "%d" (col + 6)
      ^ ": Assertion failed"
  | Stdlib.Undefined_recursive_module (file, line, col) ->
      "File "
      ^ quote_ocaml_string file
      ^ ", line "
      ^ format_int_prim "%d" line
      ^ ", characters "
      ^ format_int_prim "%d" col
      ^ "-"
      ^ format_int_prim "%d" (col + 6)
      ^ ": Undefined recursive module"
  | _ ->
      let r = Obj.repr exn_val in
      let cname = exn_slot_name exn_val in
      if Obj.tag r = Obj.object_tag || Obj.size r <= 1 then
        cname
      else if Obj.size r = 2 then
        let arg_s = format_exn_arg 4 (Obj.field r 1) in
        if String.length arg_s > 0 && arg_s.[0] = '(' then
          cname ^ arg_s
        else
          cname ^ "(" ^ arg_s ^ ")"
      else (
        let buf = Buffer.create 48 in
        Buffer.add_string buf cname;
        Buffer.add_char buf '(';
        for i = 1 to Obj.size r - 1 do
          if i > 1 then Buffer.add_string buf ", ";
          Buffer.add_string buf (format_exn_arg 4 (Obj.field r i))
        done;
        Buffer.add_char buf ')';
        Buffer.contents buf)

(** [to_string exn_val] runs [use_printers exn_val] and falls back to [to_string_default].
    @param exn_val Exception value.
    @return Formatted exception text. *)
let to_string (exn_val : exn) : string =
  match use_printers exn_val with
  | Some s -> s
  | None -> to_string_default exn_val

(** Writes [s] to [oc] without depending on [Out_channel].
    @param oc Output channel.
    @param s String to emit. *)
let write_str (oc : Stdlib.out_channel) (s : string) : unit =
  raw_output_substring oc s 0 (String.length s)

(** Accessors and formatters for resolved [backtrace_slot] entries. *)
module Slot = struct
  (** Alias for [backtrace_slot]. *)
  type t = backtrace_slot

  (** [is_raise s] returns whether [s] is a raise site.
      @param s Backtrace slot.
      @return [true] for raise sites. *)
  let is_raise (s : t) : bool = s.slot_is_raise

  (** [is_inline s] returns whether [s] was inlined.
      @param s Backtrace slot.
      @return [true] if inlined. *)
  let is_inline (s : t) : bool = s.slot_is_inline

  (** [location s] returns the optional source location of [s].
      @param s Backtrace slot.
      @return [Some loc] or [None]. *)
  let location (s : t) : location option = s.slot_loc

  (** [name s] returns the optional function/module name of [s].
      @param s Backtrace slot.
      @return [Some name] or [None]. *)
  let name (s : t) : string option = s.slot_name

  (** [format pos s] renders [s] into OCaml's standard backtrace line format.
      @param pos Zero-based frame index.
      @param s Backtrace slot.
      @return Formatted line or [None] when both location and name are absent. *)
  let format (pos : int) (s : t) : string option =
    let action =
      if s.slot_is_raise then
        if pos = 0 then "Raised at" else "Re-raised at"
      else if pos = 0 then
        "Raised by primitive operation at"
      else
        "Called from"
    in
    let inline_suffix = if s.slot_is_inline then " (inlined)" else "" in
    match (s.slot_name, s.slot_loc) with
    | None, None -> None
    | Some fn_name, None -> Some (action ^ " " ^ fn_name ^ inline_suffix)
    | opt_name, Some loc ->
        let prefix =
          match opt_name with
          | Some fn_name -> action ^ " " ^ fn_name ^ " in file "
          | None -> action ^ " file "
        in
        Some
          (prefix
          ^ quote_ocaml_string loc.filename
          ^ ", line "
          ^ format_int_prim "%d" loc.line_number
          ^ ", characters "
          ^ format_int_prim "%d" loc.start_char
          ^ "-"
          ^ format_int_prim "%d" loc.end_char
          ^ inline_suffix)
end

(** [raw_backtrace_length bt] returns the number of entries in [bt].
    @param bt Raw backtrace array.
    @return Entry count. *)
let raw_backtrace_length (bt : raw_backtrace) : int = Array.length bt

(** [get_raw_backtrace_slot bt idx] extracts entry [idx] from [bt] with bounds validation.
    @param bt Raw backtrace array.
    @param idx Zero-based entry index.
    @return Raw slot at [idx]. *)
let get_raw_backtrace_slot (bt : raw_backtrace) (idx : int) : raw_backtrace_slot =
  if idx < 0 || idx >= Array.length bt then
    invalid_arg "Printexc.get_raw_backtrace_slot: index out of bounds";
  { pc_word = bt.(idx); inline_depth = 0 }

(** [convert_raw_backtrace_slot rslot] resolves [rslot] via [resolve_raw_pc].
    @param rslot Raw backtrace slot.
    @return Symbolized [backtrace_slot]. *)
let convert_raw_backtrace_slot (rslot : raw_backtrace_slot) : backtrace_slot =
  match resolve_raw_pc rslot.pc_word rslot.inline_depth with
  | None ->
      {
        slot_is_raise = false;
        slot_is_inline = false;
        slot_loc = None;
        slot_name = None;
      }
  | Some tup ->
      let is_r, is_inl, fname, lnum, schar, echar, dname = tup in
      let loc =
        if String.length fname = 0 then
          None
        else
          Some
            {
              filename = fname;
              line_number = lnum;
              start_char = schar;
              end_char = echar;
              end_line = lnum;
              end_col = echar;
            }
      in
      let nm = if String.length dname = 0 then None else Some dname in
      {
        slot_is_raise = is_r;
        slot_is_inline = is_inl;
        slot_loc = loc;
        slot_name = nm;
      }

(** [get_raw_backtrace_next_slot rslot] queries the next outer inlined frame at [rslot.pc_word].
    @param rslot Raw backtrace slot.
    @return [Some next] if present, [None] otherwise. *)
let get_raw_backtrace_next_slot (rslot : raw_backtrace_slot) : raw_backtrace_slot option =
  let next_depth = rslot.inline_depth + 1 in
  match resolve_raw_pc rslot.pc_word next_depth with
  | None -> None
  | Some _ -> Some { pc_word = rslot.pc_word; inline_depth = next_depth }

(** [backtrace_slots bt] converts all raw entries (including inlined chains) into resolved slots.
    @param bt Raw backtrace array.
    @return [Some slots] when non-empty and debug info exists, or [None]. *)
let backtrace_slots (bt : raw_backtrace) : backtrace_slot array option =
  let n = Array.length bt in
  if n = 0 then
    None
  else (
    let acc : backtrace_slot list ref = ref [] in
    let any_known = ref false in
    let rec collect_chain rslot =
      let resolved = convert_raw_backtrace_slot rslot in
      (match (resolved.slot_loc, resolved.slot_name) with
      | None, None -> ()
      | _ -> any_known := true);
      acc := resolved :: !acc;
      match get_raw_backtrace_next_slot rslot with
      | None -> ()
      | Some nxt -> collect_chain nxt
    in
    for i = 0 to n - 1 do
      collect_chain { pc_word = bt.(i); inline_depth = 0 }
    done;
    if not !any_known then
      None
    else (
      let rev_list = !acc in
      let count = List.length rev_list in
      let dummy =
        {
          slot_is_raise = false;
          slot_is_inline = false;
          slot_loc = None;
          slot_name = None;
        }
      in
      let out = Array.make count dummy in
      let rec fill idx = function
        | [] -> ()
        | x :: xs ->
            out.(idx) <- x;
            fill (idx - 1) xs
      in
      fill (count - 1) rev_list;
      Some out))

(** [raw_backtrace_to_string bt] formats [bt] into newline-terminated frame lines.
    @param bt Raw backtrace array.
    @return Multi-line string representation. *)
let raw_backtrace_to_string (bt : raw_backtrace) : string =
  match backtrace_slots bt with
  | None -> ""
  | Some slots ->
      let buf = Buffer.create 128 in
      for i = 0 to Array.length slots - 1 do
        match Slot.format i slots.(i) with
        | None -> ()
        | Some line ->
            Buffer.add_string buf line;
            Buffer.add_char buf ch_lf
      done;
      Buffer.contents buf

(** [print_raw_backtrace oc bt] writes [raw_backtrace_to_string bt] to [oc] and flushes [oc].
    @param oc Destination output channel.
    @param bt Raw backtrace array. *)
let print_raw_backtrace (oc : Stdlib.out_channel) (bt : raw_backtrace) : unit =
  write_str oc (raw_backtrace_to_string bt);
  raw_flush oc

(** [get_backtrace ()] formats the active exception's raw backtrace into a string.
    @return Formatted backtrace text. *)
let get_backtrace () : string =
  raw_backtrace_to_string (get_raw_backtrace ())

(** [print_backtrace oc] prints the active exception's backtrace to [oc].
    @param oc Destination output channel. *)
let print_backtrace (oc : Stdlib.out_channel) : unit =
  print_raw_backtrace oc (get_raw_backtrace ())

(** Shared stderr channel lazily opened on file descriptor [2]. *)
let stderr_chan : Stdlib.out_channel = raw_open_descriptor_out 2

(** [print fn x] runs [fn x], reporting any uncaught exception on [stderr] before re-raising.
    @param fn Function to invoke.
    @param x Input argument.
    @return Result of [fn x]. *)
let print (fn : 'a -> 'b) (x : 'a) : 'b =
  try fn x
  with exn_val ->
    let bt = get_raw_backtrace () in
    write_str stderr_chan ("Uncaught exception: " ^ to_string exn_val ^ nl_str);
    raw_flush stderr_chan;
    raise_with_backtrace exn_val bt

(** [catch fn x] runs [fn x], reporting any uncaught exception on [stderr] and exiting with [2].
    @param fn Function to invoke.
    @param x Input argument.
    @return Result of [fn x]. *)
let catch (fn : 'a -> 'b) (x : 'a) : 'b =
  try fn x
  with exn_val ->
    write_str stderr_chan ("Uncaught exception: " ^ to_string exn_val ^ nl_str);
    raw_flush stderr_chan;
    sys_exit 2

(** [default_uncaught_exception_handler exn_val bt] prints fatal exception diagnostics to [stderr].
    @param exn_val Uncaught exception.
    @param bt Raw backtrace snapshot. *)
let default_uncaught_exception_handler (exn_val : exn) (bt : raw_backtrace) : unit =
  write_str stderr_chan ("Fatal error: exception " ^ to_string exn_val ^ nl_str);
  if backtrace_status () then print_raw_backtrace stderr_chan bt;
  raw_flush stderr_chan

(** Active uncaught-exception handler hook consulted by [olang-rt] upon top-level unwind. *)
let uncaught_handler : (exn -> raw_backtrace -> unit) ref =
  ref default_uncaught_exception_handler

(** [set_uncaught_exception_handler fn] replaces the active top-level exception handler.
    @param fn Replacement handler callback. *)
let set_uncaught_exception_handler (fn : exn -> raw_backtrace -> unit) : unit =
  uncaught_handler := fn
