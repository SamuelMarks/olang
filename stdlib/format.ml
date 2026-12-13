(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Format] — Oppen two-pointer streaming
    pretty-printer with box layout stack, semantic tags, and [Domain.DLS]-safe formatters. *)

(** Re-exported disjoint sum type matching {!Either.t}. *)
type ('a, 'b) either = ('a, 'b) Either.t =
  | Left of 'a
  | Right of 'b

(** Four-parameter format-string alias over [CamlinternalFormatBasics.format6]. *)
type ('a, 'b, 'c, 'd) format4 =
  ('a, 'b, 'c, 'c, 'c, 'd) CamlinternalFormatBasics.format6

(** Three-parameter format-string alias over [format4]. *)
type ('a, 'b, 'c) format = ('a, 'b, 'c, 'c) format4

(** Extensible semantic tag type. *)
type stag = ..

(** Standard string-valued semantic tag constructor. *)
type stag += String_tag of string

(** Output driver callbacks consumed by a [formatter]. *)
type formatter_out_functions = {
  out_string : string -> int -> int -> unit;
  out_flush : unit -> unit;
  out_newline : unit -> unit;
  out_spaces : int -> unit;
  out_indent : int -> unit;
}

(** Semantic tag callbacks consumed by a [formatter]. *)
type formatter_stag_functions = {
  mark_open_stag : stag -> string;
  mark_close_stag : stag -> string;
  print_open_stag : stag -> unit;
  print_close_stag : stag -> unit;
}

(** Re-exported domain-local storage module matching [format.mli]. *)
module DLS = Domain.DLS

(** Geometry record pairing [max_indent] and [margin]. *)
type geometry = {
  max_indent : int;
  margin : int;
}

(** Constructs a {!geometry} record prior to [formatter] field shadowing. *)
let make_geometry (max_indent : int) (margin : int) : geometry = { max_indent; margin }

(** ASCII backspace (`0x08`). *)
let ch_bs : char = Char.chr 8

(** ASCII line-feed (`0x0A`). *)
let ch_lf : char = Char.chr 10

(** ASCII carriage-return (`0x0D`). *)
let ch_cr : char = Char.chr 13

(** ASCII horizontal tab (`0x09`). *)
let ch_tab : char = Char.chr 9

(** ASCII double-quote (`0x22`). *)
let ch_dquote : char = Char.chr 34

(** ASCII single-quote (`0x27`). *)
let ch_squote : char = Char.chr 39

(** ASCII backslash (`0x5C`). *)
let ch_bslash : char = Char.chr 92

(** Single-character newline string. *)
let nl_str : string = String.make 1 ch_lf

(** Writes substring to an [out_channel]. *)
external raw_output : Stdlib.out_channel -> string -> int -> int -> unit = "caml_ml_output"

(** Flushes an [out_channel]. *)
external raw_flush : Stdlib.out_channel -> unit = "caml_ml_flush"

(** Opens descriptor `1` or `2` as an [out_channel]. *)
external open_fd_out : int -> Stdlib.out_channel = "caml_ml_open_descriptor_out"

(** Formats signed/unsigned integers. *)
external prim_fmt_int : string -> int -> string = "caml_format_int"

(** Formats 32-bit integers. *)
external prim_fmt_int32 : string -> int32 -> string = "caml_int32_format"

(** Formats 64-bit integers. *)
external prim_fmt_int64 : string -> int64 -> string = "caml_int64_format"

(** Formats word-sized native integers. *)
external prim_fmt_nativeint : string -> nativeint -> string = "caml_nativeint_format"

(** Formats IEEE-754 floats. *)
external prim_fmt_float : string -> float -> string = "caml_format_float"

(** Oppen sentinel width exceeding all realistic line margins (`1_000_000_010`). *)
let size_infinity : int = 1_000_000_010

(** Oppen structural box layout modes. *)
type box_kind =
  | Box_hbox
  | Box_vbox
  | Box_hvbox
  | Box_hovbox
  | Box_box
  | Box_fits

(** Oppen token payload stored inside the lookahead queue. *)
type pp_token =
  | Tok_text of string
  | Tok_break of {
      fits : string * int * string;
      breaks : string * int * string;
    }
  | Tok_tbreak of int * int
  | Tok_set_tab
  | Tok_tbegin
  | Tok_tend
  | Tok_begin of int * box_kind
  | Tok_end
  | Tok_newline
  | Tok_if_newline
  | Tok_open_stag of stag
  | Tok_close_stag

(** Queue node whose [elem_size] begins negative (`-left_total`) until resolved by Oppen's scan pass. *)
type queue_elem = {
  mutable elem_size : int;
  token : pp_token;
  length : int;
}

(** Active open-box frame on the formatter's print stack. *)
type print_frame = {
  frame_box : box_kind;
  frame_indent : int;
}

(** Entry on Oppen's scan stack pointing to an unresolved [ Tok_begin ] or [ Tok_break ]. *)
type scan_entry = {
  left_tot : int;
  q_elem : queue_elem;
}

(** Mutable Oppen pretty-printing engine state. *)
type formatter = {
  mutable queue : queue_elem Queue.t;
  mutable scan_stack : scan_entry list;
  mutable print_stack : print_frame list;
  mutable stag_stack : stag list;
  mutable tbox_stops : int list;
  mutable tbox_stack : int list list;
  mutable left_total : int;
  mutable right_total : int;
  mutable space_left : int;
  mutable curr_indent : int;
  mutable is_new_line : bool;
  mutable skip_next : bool;
  mutable margin : int;
  mutable max_indent : int;
  mutable max_boxes : int;
  mutable cur_boxes : int;
  mutable ellipsis : string;
  mutable print_tags : bool;
  mutable mark_tags : bool;
  mutable out_fns : formatter_out_functions;
  mutable stag_fns : formatter_stag_functions;
}

(** Shared space buffer of 80 spaces for fast indentation emission. *)
let blank_line : string = String.make 80 ' '

(** Emits [n] spaces through [out_string]. *)
let default_spaces (out_s : string -> int -> int -> unit) (n : int) : unit =
  let rem = ref n in
  while !rem > 0 do
    let chunk = if !rem > 80 then 80 else !rem in
    out_s blank_line 0 chunk;
    rem := !rem - chunk
  done

(** Default semantic tag functions framing [String_tag s] as `"<" ^ s ^ ">"` and `"</" ^ s ^ ">"`. *)
let default_stag_functions : formatter_stag_functions =
  {
    mark_open_stag =
      (function
      | String_tag s -> "<" ^ s ^ ">"
      | _ -> "");
    mark_close_stag =
      (function
      | String_tag s -> "</" ^ s ^ ">"
      | _ -> "");
    print_open_stag = (fun _ -> ());
    print_close_stag = (fun _ -> ());
  }

(** [formatter_of_out_functions out_fns] initializes a fresh Oppen [formatter] at margin `78`.
    @param out_fns Output driver callbacks.
    @return Freshly initialized [formatter]. *)
let formatter_of_out_functions (out_fns : formatter_out_functions) : formatter =
  {
    queue = Queue.create ();
    scan_stack = [];
    print_stack = [];
    stag_stack = [];
    tbox_stops = [];
    tbox_stack = [];
    left_total = 1;
    right_total = 1;
    space_left = 78;
    curr_indent = 0;
    is_new_line = true;
    skip_next = false;
    margin = 78;
    max_indent = 68;
    max_boxes = -1 lsr 1;
    cur_boxes = 0;
    ellipsis = ".";
    print_tags = false;
    mark_tags = false;
    out_fns;
    stag_fns = default_stag_functions;
  }

(** [make_formatter out_fn flush_fn] builds [formatter_out_functions] around [out_fn] and [flush_fn].
    @param out_fn Substring writer.
    @param flush_fn Flush callback.
    @return Fresh [formatter]. *)
let make_formatter
    (out_fn : string -> int -> int -> unit)
    (flush_fn : unit -> unit) : formatter =
  let sp = default_spaces out_fn in
  formatter_of_out_functions
    {
      out_string = out_fn;
      out_flush = flush_fn;
      out_newline = (fun () -> out_fn nl_str 0 1);
      out_spaces = sp;
      out_indent = sp;
    }

(** [formatter_of_out_channel oc] creates a formatter targeting [oc].
    @param oc Destination output channel.
    @return Channel-backed [formatter]. *)
let formatter_of_out_channel (oc : Stdlib.out_channel) : formatter =
  make_formatter (fun s pos len -> raw_output oc s pos len) (fun () -> raw_flush oc)

(** [formatter_of_buffer buf] creates a formatter appending into [buf].
    @param buf Destination [Buffer.t].
    @return Buffer-backed [formatter]. *)
let formatter_of_buffer (buf : Buffer.t) : formatter =
  make_formatter (fun s pos len -> Buffer.add_substring buf s pos len) (fun () -> ())

(** Emits raw string [s] with logical width [len] to [ppf.out_fns]. *)
let output_raw (ppf : formatter) (s : string) (len : int) : unit =
  let slen = String.length s in
  if slen > 0 then ppf.out_fns.out_string s 0 slen;
  ppf.space_left <- ppf.space_left - len;
  ppf.is_new_line <- false

(** Emits a line break followed by [indent] indentation columns on [ppf]. *)
let break_new_line (ppf : formatter) (offset : int) (width : int) : unit =
  ppf.out_fns.out_newline ();
  ppf.is_new_line <- true;
  let raw_indent = ppf.margin - width + offset in
  let clamped =
    if raw_indent < 0 then 0
    else if raw_indent > ppf.max_indent then ppf.max_indent
    else raw_indent
  in
  ppf.curr_indent <- clamped;
  ppf.space_left <- ppf.margin - ppf.curr_indent;
  ppf.out_fns.out_indent ppf.curr_indent

(** Inserts column [col] into sorted ascending tab-stop list [stops] without duplicates. *)
let rec insert_tab_stop (col : int) (stops : int list) : int list =
  match stops with
  | [] -> [ col ]
  | hd :: tl ->
      if col < hd then col :: stops
      else if col = hd then stops
      else hd :: insert_tab_stop col tl

(** Finds the smallest tab stop strictly greater than [col] in [stops]. *)
let rec find_next_tab_stop (col : int) (stops : int list) : int option =
  match stops with
  | [] -> None
  | hd :: tl -> if hd > col then Some hd else find_next_tab_stop col tl

(** Emits [n] spaces on the active line of [ppf] when `n > 0`. *)
let emit_inline_spaces (ppf : formatter) (n : int) : unit =
  if n > 0 then (
    ppf.out_fns.out_spaces n;
    ppf.space_left <- ppf.space_left - n;
    ppf.is_new_line <- false)

(** Executes one resolved token [elem] from the front of [ppf.queue]. *)
let format_pp_token (ppf : formatter) (size : int) (tok : pp_token) : unit =
  match tok with
  | Tok_text s ->
      if ppf.skip_next then
        ppf.skip_next <- false
      else
        output_raw ppf s size
  | Tok_tbegin ->
      ppf.tbox_stack <- ppf.tbox_stops :: ppf.tbox_stack;
      ppf.tbox_stops <- []
  | Tok_tend -> (
      match ppf.tbox_stack with
      | [] -> ppf.tbox_stops <- []
      | prev :: rest ->
          ppf.tbox_stops <- prev;
          ppf.tbox_stack <- rest)
  | Tok_set_tab ->
      let col = ppf.margin - ppf.space_left in
      ppf.tbox_stops <- insert_tab_stop col ppf.tbox_stops
  | Tok_tbreak (width, offset) -> (
      if ppf.skip_next then
        ppf.skip_next <- false
      else
        let current_col = ppf.margin - ppf.space_left in
        match ppf.tbox_stops with
        | [] ->
            let sp = if width < 0 then 0 else width in
            if size + sp <= ppf.space_left then
              emit_inline_spaces ppf sp
            else
              break_new_line ppf offset ppf.margin
        | first_tab :: _ -> (
            match find_next_tab_stop current_col ppf.tbox_stops with
            | Some target_col -> emit_inline_spaces ppf (target_col - current_col)
            | None -> break_new_line ppf (first_tab + offset) ppf.margin))
  | Tok_begin (off, kind) ->
      let insertion_point = ppf.margin - ppf.space_left in
      let box_indent =
        if insertion_point > ppf.max_indent then
          ppf.curr_indent
        else
          insertion_point + off
      in
      let clamped =
        if box_indent > ppf.max_indent then ppf.max_indent
        else if box_indent < 0 then 0
        else box_indent
      in
      let effective_kind =
        match kind with
        | Box_vbox -> Box_vbox
        | Box_hbox | Box_fits -> kind
        | Box_hvbox -> if size > ppf.space_left then Box_vbox else Box_hbox
        | Box_hovbox | Box_box -> if size > ppf.space_left then kind else Box_fits
      in
      ppf.print_stack <- { frame_box = effective_kind; frame_indent = clamped } :: ppf.print_stack
  | Tok_end -> (
      match ppf.print_stack with
      | [] -> ()
      | _ :: rest -> ppf.print_stack <- rest)
  | Tok_newline -> (
      match ppf.print_stack with
      | f :: _ -> break_new_line ppf 0 (ppf.margin - f.frame_indent)
      | [] -> ppf.out_fns.out_newline ())
  | Tok_if_newline ->
      if not ppf.is_new_line then ppf.skip_next <- true
  | Tok_break { fits = f_pre, f_sp, f_post; breaks = b_pre, b_off, b_post } -> (
      if ppf.skip_next then
        ppf.skip_next <- false
      else
        let frame =
          match ppf.print_stack with
          | f :: _ -> f
          | [] -> { frame_box = Box_hovbox; frame_indent = 0 }
        in
        let wrap =
          match frame.frame_box with
          | Box_hbox | Box_fits -> false
          | Box_vbox -> true
          | Box_hvbox -> true
          | Box_hovbox -> size > ppf.space_left
          | Box_box ->
              size > ppf.space_left
              || (not ppf.is_new_line && ppf.margin - ppf.space_left > frame.frame_indent + b_off)
        in
        if wrap then (
          output_raw ppf b_pre (String.length b_pre);
          break_new_line ppf b_off (ppf.margin - frame.frame_indent);
          output_raw ppf b_post (String.length b_post))
        else (
          output_raw ppf f_pre (String.length f_pre);
          if f_sp > 0 then (
            ppf.out_fns.out_spaces f_sp;
            ppf.space_left <- ppf.space_left - f_sp;
            ppf.is_new_line <- false);
          output_raw ppf f_post (String.length f_post)))
  | Tok_open_stag tag ->
      if ppf.mark_tags then (
        let m = ppf.stag_fns.mark_open_stag tag in
        output_raw ppf m 0);
      if ppf.print_tags then ppf.stag_fns.print_open_stag tag;
      ppf.stag_stack <- tag :: ppf.stag_stack
  | Tok_close_stag -> (
      match ppf.stag_stack with
      | [] -> ()
      | tag :: rest ->
          ppf.stag_stack <- rest;
          if ppf.print_tags then ppf.stag_fns.print_close_stag tag;
          if ppf.mark_tags then (
            let m = ppf.stag_fns.mark_close_stag tag in
            output_raw ppf m 0))

(** Drains resolved tokens from the head of [ppf.queue] while [elem_size >= 0] or lookahead overflows. *)
let rec advance_left (ppf : formatter) : unit =
  if not (Queue.is_empty ppf.queue) then
    let head = Queue.peek ppf.queue in
    let pending_len = ppf.right_total - ppf.left_total in
    if head.elem_size >= 0 || pending_len >= ppf.space_left then (
      let popped = Queue.take ppf.queue in
      let sz = if popped.elem_size < 0 then size_infinity else popped.elem_size in
      format_pp_token ppf sz popped.token;
      ppf.left_total <- popped.length + ppf.left_total;
      advance_left ppf)

(** Enqueues [elem] into [ppf.queue] and advances [ppf.right_total]. *)
let enqueue_advance (ppf : formatter) (elem : queue_elem) : unit =
  ppf.right_total <- ppf.right_total + elem.length;
  Queue.add elem ppf.queue;
  advance_left ppf

(** Resolves scan-stack entries with `left_tot >= limit` (for breaks/ends). *)
let rec set_size (ppf : formatter) (break_only : bool) : unit =
  match ppf.scan_stack with
  | [] -> ()
  | top :: rest ->
      if top.left_tot < ppf.left_total then
        ppf.scan_stack <- []
      else (
        match top.q_elem.token with
        | Tok_break _ | Tok_tbreak _ ->
            top.q_elem.elem_size <- ppf.right_total + top.q_elem.elem_size;
            ppf.scan_stack <- rest;
            if not break_only then set_size ppf break_only
        | Tok_begin _ | Tok_tbegin ->
            if not break_only then (
              top.q_elem.elem_size <- ppf.right_total + top.q_elem.elem_size;
              ppf.scan_stack <- rest)
        | _ -> ppf.scan_stack <- rest)

(** Pushes a structural box/break token onto [ppf.scan_stack] and [ppf.queue]. *)
let scan_push (ppf : formatter) (is_break : bool) (elem : queue_elem) : unit =
  Queue.add elem ppf.queue;
  if is_break then set_size ppf true;
  ppf.scan_stack <- { left_tot = ppf.right_total; q_elem = elem } :: ppf.scan_stack

(** Internal helper opening an Oppen box of [kind] with [indent]. *)
let open_box_gen (ppf : formatter) (indent : int) (kind : box_kind) : unit =
  ppf.cur_boxes <- ppf.cur_boxes + 1;
  if ppf.cur_boxes < ppf.max_boxes then (
    let elem =
      {
        elem_size = -ppf.right_total;
        token = Tok_begin (indent, kind);
        length = 0;
      }
    in
    scan_push ppf false elem)
  else if ppf.cur_boxes = ppf.max_boxes then
    let ell = ppf.ellipsis in
    let len = String.length ell in
    enqueue_advance ppf { elem_size = len; token = Tok_text ell; length = len }

(** [pp_open_box ppf indent] opens a general structural box (`@[`). *)
let pp_open_box (ppf : formatter) (indent : int) : unit = open_box_gen ppf indent Box_box

(** [pp_open_hbox ppf ()] opens a horizontal box (`@[<h>`). *)
let pp_open_hbox (ppf : formatter) () : unit = open_box_gen ppf 0 Box_hbox

(** [pp_open_vbox ppf indent] opens a vertical box (`@[<v>`). *)
let pp_open_vbox (ppf : formatter) (indent : int) : unit = open_box_gen ppf indent Box_vbox

(** [pp_open_hvbox ppf indent] opens an hvbox (`@[<hv>`). *)
let pp_open_hvbox (ppf : formatter) (indent : int) : unit = open_box_gen ppf indent Box_hvbox

(** [pp_open_hovbox ppf indent] opens an hovbox (`@[<hov>`). *)
let pp_open_hovbox (ppf : formatter) (indent : int) : unit = open_box_gen ppf indent Box_hovbox

(** [pp_close_box ppf ()] closes the innermost open box on [ppf] (`@]`). *)
let pp_close_box (ppf : formatter) () : unit =
  if ppf.cur_boxes > 1 || List.length ppf.scan_stack > 0 || List.length ppf.print_stack > 0 then (
    if ppf.cur_boxes < ppf.max_boxes then (
      Queue.add { elem_size = 0; token = Tok_end; length = 0 } ppf.queue;
      set_size ppf true;
      set_size ppf false);
    if ppf.cur_boxes > 0 then ppf.cur_boxes <- ppf.cur_boxes - 1)

(** [pp_open_tbox ppf ()] opens a tabulation box scoping its own tab-stop list. *)
let pp_open_tbox (ppf : formatter) () : unit =
  ppf.cur_boxes <- ppf.cur_boxes + 1;
  if ppf.cur_boxes < ppf.max_boxes then
    let elem =
      {
        elem_size = -ppf.right_total;
        token = Tok_tbegin;
        length = 0;
      }
    in
    scan_push ppf false elem

(** [pp_close_tbox ppf ()] closes the innermost tabulation box on [ppf]. *)
let pp_close_tbox (ppf : formatter) () : unit =
  if ppf.cur_boxes > 0 then (
    if ppf.cur_boxes < ppf.max_boxes then (
      Queue.add { elem_size = 0; token = Tok_tend; length = 0 } ppf.queue;
      set_size ppf true;
      set_size ppf false);
    ppf.cur_boxes <- ppf.cur_boxes - 1)

(** [pp_set_tab ppf ()] enqueues a tab-stop marker at the current insertion point. *)
let pp_set_tab (ppf : formatter) () : unit =
  if ppf.cur_boxes < ppf.max_boxes then
    enqueue_advance ppf { elem_size = 0; token = Tok_set_tab; length = 0 }

(** [pp_print_tbreak ppf width offset] advances to the next tab stop in [ppf.tbox_stops]
    or wraps to the first tab stop plus [offset]. *)
let pp_print_tbreak (ppf : formatter) (width : int) (offset : int) : unit =
  if ppf.cur_boxes < ppf.max_boxes then (
    let sp = if width < 0 then 0 else width in
    let elem =
      {
        elem_size = -ppf.right_total;
        token = Tok_tbreak (width, offset);
        length = sp;
      }
    in
    scan_push ppf true elem;
    ppf.right_total <- ppf.right_total + sp;
    advance_left ppf)

(** [pp_print_tab ppf ()] advances to the next tab stop (`pp_print_tbreak ppf 0 0`). *)
let pp_print_tab (ppf : formatter) () : unit = pp_print_tbreak ppf 0 0

(** [pp_print_as ppf len s] enqueues text [s] with logical display width [len]. *)
let pp_print_as (ppf : formatter) (len : int) (s : string) : unit =
  if ppf.cur_boxes < ppf.max_boxes then
    enqueue_advance ppf { elem_size = len; token = Tok_text s; length = len }

(** [pp_print_string ppf s] enqueues [s] with width [String.length s]. *)
let pp_print_string (ppf : formatter) (s : string) : unit =
  pp_print_as ppf (String.length s) s

(** [pp_print_bytes ppf b] enqueues [Bytes.to_string b]. *)
let pp_print_bytes (ppf : formatter) (b : bytes) : unit =
  pp_print_string ppf (Bytes.to_string b)

(** [pp_print_int ppf n] prints signed integer [n]. *)
let pp_print_int (ppf : formatter) (n : int) : unit =
  pp_print_string ppf (prim_fmt_int "%d" n)

(** [pp_print_float ppf f] prints float [f] with OCaml trailing-dot semantics. *)
let pp_print_float (ppf : formatter) (f : float) : unit =
  let raw = prim_fmt_float "%.12g" f in
  let len = String.length raw in
  let rec has_dot i =
    if i >= len then false
    else
      match raw.[i] with
      | '.' | 'e' | 'E' | 'n' | 'N' | 'i' | 'I' -> true
      | _ -> has_dot (i + 1)
  in
  pp_print_string ppf (if has_dot 0 then raw else raw ^ ".")

(** [pp_print_char ppf c] prints single character [c]. *)
let pp_print_char (ppf : formatter) (c : char) : unit =
  pp_print_as ppf 1 (String.make 1 c)

(** [pp_print_bool ppf b] prints `"true"` or `"false"`. *)
let pp_print_bool (ppf : formatter) (b : bool) : unit =
  pp_print_string ppf (if b then "true" else "false")

(** [pp_print_nothing _ppf ()] is a no-op printer. *)
let pp_print_nothing (_ppf : formatter) () : unit = ()

(** [pp_print_custom_break ppf ~fits ~breaks] enqueues a custom break hint on [ppf]. *)
let pp_print_custom_break
    (ppf : formatter)
    ~(fits : string * int * string)
    ~(breaks : string * int * string) : unit =
  if ppf.cur_boxes < ppf.max_boxes then (
    let f_pre, f_sp, f_post = fits in
    let span_len = String.length f_pre + f_sp + String.length f_post in
    let elem =
      {
        elem_size = -ppf.right_total;
        token = Tok_break { fits; breaks };
        length = span_len;
      }
    in
    scan_push ppf true elem;
    ppf.right_total <- ppf.right_total + span_len;
    advance_left ppf)

(** [pp_print_break ppf nspaces offset] enqueues a break hint of [nspaces] and [offset]. *)
let pp_print_break (ppf : formatter) (nspaces : int) (offset : int) : unit =
  pp_print_custom_break ppf ~fits:("", nspaces, "") ~breaks:("", offset, "")

(** [pp_print_space ppf ()] emits `@ ` (`pp_print_break ppf 1 0`). *)
let pp_print_space (ppf : formatter) () : unit = pp_print_break ppf 1 0

(** [pp_print_cut ppf ()] emits `@,` (`pp_print_break ppf 0 0`). *)
let pp_print_cut (ppf : formatter) () : unit = pp_print_break ppf 0 0

(** [pp_force_newline ppf ()] forces an unconditional newline (`@
`). *)
let pp_force_newline (ppf : formatter) () : unit =
  if ppf.cur_boxes < ppf.max_boxes then
    enqueue_advance ppf { elem_size = 0; token = Tok_newline; length = size_infinity }

(** [pp_print_if_newline ppf ()] enqueues conditional skip token [Tok_if_newline]. *)
let pp_print_if_newline (ppf : formatter) () : unit =
  if ppf.cur_boxes < ppf.max_boxes then
    enqueue_advance ppf { elem_size = 0; token = Tok_if_newline; length = 0 }

(** Closes all open boxes/tags and drains every remaining queued token in [ppf]. *)
let drain_formatter (ppf : formatter) (with_newline : bool) : unit =
  while ppf.cur_boxes > 0 do
    pp_close_box ppf ()
  done;
  ppf.right_total <- size_infinity;
  advance_left ppf;
  while not (Queue.is_empty ppf.queue) do
    let e = Queue.take ppf.queue in
    let sz = if e.elem_size < 0 then size_infinity else e.elem_size in
    format_pp_token ppf sz e.token
  done;
  if with_newline then ppf.out_fns.out_newline ();
  ppf.scan_stack <- [];
  ppf.print_stack <- [];
  ppf.tbox_stops <- [];
  ppf.tbox_stack <- [];
  ppf.left_total <- 1;
  ppf.right_total <- 1;
  ppf.curr_indent <- 0;
  ppf.space_left <- ppf.margin;
  ppf.is_new_line <- true;
  ppf.skip_next <- false;
  ppf.cur_boxes <- 0;
  ppf.out_fns.out_flush ()

(** [pp_print_flush ppf ()] closes open boxes and flushes [ppf] without adding a newline (`@?`). *)
let pp_print_flush (ppf : formatter) () : unit = drain_formatter ppf false

(** [pp_print_newline ppf ()] closes open boxes, emits a newline, and flushes [ppf] (`@.`). *)
let pp_print_newline (ppf : formatter) () : unit = drain_formatter ppf true

(** [check_geometry g] checks `1 < g.max_indent && g.max_indent < g.margin`. *)
let check_geometry (g : geometry) : bool = 1 < g.max_indent && g.max_indent < g.margin

(** [pp_safe_set_geometry ppf ~max_indent ~margin] updates geometry if valid. *)
let pp_safe_set_geometry (ppf : formatter) ~(max_indent : int) ~(margin : int) : unit =
  if check_geometry (make_geometry max_indent margin) then (
    ppf.margin <- margin;
    ppf.max_indent <- max_indent;
    ppf.space_left <- ppf.margin - ppf.curr_indent)

(** [pp_set_geometry ppf ~max_indent ~margin] validates and sets geometry on [ppf]. *)
let pp_set_geometry (ppf : formatter) ~(max_indent : int) ~(margin : int) : unit =
  if max_indent < 2 then invalid_arg "Format.pp_set_geometry: max_indent < 2";
  if margin <= max_indent then invalid_arg "Format.pp_set_geometry: margin <= max_indent";
  pp_safe_set_geometry ppf ~max_indent ~margin

(** [pp_get_geometry ppf ()] returns `{ max_indent; margin }` of [ppf]. *)
let pp_get_geometry (ppf : formatter) () : geometry =
  make_geometry ppf.max_indent ppf.margin

(** [pp_set_margin ppf m] sets the target right margin of [ppf]. *)
let pp_set_margin (ppf : formatter) (m : int) : unit =
  if m >= 1 then (
    let clamped = if m < 3 then 3 else m in
    ppf.margin <- clamped;
    if ppf.max_indent >= ppf.margin then ppf.max_indent <- ppf.margin - 1;
    ppf.space_left <- ppf.margin - ppf.curr_indent)

(** [pp_get_margin ppf ()] returns [ppf.margin]. *)
let pp_get_margin (ppf : formatter) () : int = ppf.margin

(** [pp_set_max_indent ppf d] sets [ppf.max_indent] clamped below [ppf.margin]. *)
let pp_set_max_indent (ppf : formatter) (d : int) : unit =
  if d > 1 && d < ppf.margin then ppf.max_indent <- d

(** [pp_get_max_indent ppf ()] returns [ppf.max_indent]. *)
let pp_get_max_indent (ppf : formatter) () : int = ppf.max_indent

(** [pp_set_max_boxes ppf n] sets the maximum box nesting depth (`n > 1`). *)
let pp_set_max_boxes (ppf : formatter) (n : int) : unit =
  if n > 1 then ppf.max_boxes <- n

(** [pp_get_max_boxes ppf ()] returns [ppf.max_boxes]. *)
let pp_get_max_boxes (ppf : formatter) () : int = ppf.max_boxes

(** [pp_over_max_boxes ppf ()] tests `ppf.cur_boxes = ppf.max_boxes`. *)
let pp_over_max_boxes (ppf : formatter) () : bool = ppf.cur_boxes >= ppf.max_boxes

(** [pp_set_ellipsis_text ppf s] sets the deep-box ellipsis placeholder. *)
let pp_set_ellipsis_text (ppf : formatter) (s : string) : unit = ppf.ellipsis <- s

(** [pp_get_ellipsis_text ppf ()] returns the deep-box ellipsis placeholder. *)
let pp_get_ellipsis_text (ppf : formatter) () : string = ppf.ellipsis

(** [pp_open_stag ppf tag] enqueues [Tok_open_stag tag]. *)
let pp_open_stag (ppf : formatter) (tag : stag) : unit =
  if ppf.cur_boxes < ppf.max_boxes then
    enqueue_advance ppf { elem_size = 0; token = Tok_open_stag tag; length = 0 }

(** [pp_close_stag ppf ()] enqueues [Tok_close_stag]. *)
let pp_close_stag (ppf : formatter) () : unit =
  if ppf.cur_boxes < ppf.max_boxes then
    enqueue_advance ppf { elem_size = 0; token = Tok_close_stag; length = 0 }

(** [pp_set_tags ppf b] sets both [print_tags] and [mark_tags] to [b]. *)
let pp_set_tags (ppf : formatter) (b : bool) : unit =
  ppf.print_tags <- b;
  ppf.mark_tags <- b

(** [pp_set_print_tags ppf b] sets [ppf.print_tags]. *)
let pp_set_print_tags (ppf : formatter) (b : bool) : unit = ppf.print_tags <- b

(** [pp_set_mark_tags ppf b] sets [ppf.mark_tags]. *)
let pp_set_mark_tags (ppf : formatter) (b : bool) : unit = ppf.mark_tags <- b

(** [pp_get_print_tags ppf ()] returns [ppf.print_tags]. *)
let pp_get_print_tags (ppf : formatter) () : bool = ppf.print_tags

(** [pp_get_mark_tags ppf ()] returns [ppf.mark_tags]. *)
let pp_get_mark_tags (ppf : formatter) () : bool = ppf.mark_tags

(** [pp_set_formatter_out_functions ppf fns] replaces [ppf.out_fns]. *)
let pp_set_formatter_out_functions (ppf : formatter) (fns : formatter_out_functions) : unit =
  ppf.out_fns <- fns

(** [pp_get_formatter_out_functions ppf ()] returns [ppf.out_fns]. *)
let pp_get_formatter_out_functions (ppf : formatter) () : formatter_out_functions = ppf.out_fns

(** [pp_set_formatter_stag_functions ppf fns] replaces [ppf.stag_fns]. *)
let pp_set_formatter_stag_functions (ppf : formatter) (fns : formatter_stag_functions) : unit =
  ppf.stag_fns <- fns

(** [pp_get_formatter_stag_functions ppf ()] returns [ppf.stag_fns]. *)
let pp_get_formatter_stag_functions (ppf : formatter) () : formatter_stag_functions =
  ppf.stag_fns

(** [make_synchronized_formatter out_fn flush_fn] builds a per-domain buffered formatter key
    synchronizing flushes through a shared [Mutex.t]. *)
let make_synchronized_formatter
    (out_fn : string -> int -> int -> unit)
    (flush_fn : unit -> unit) : formatter Domain.DLS.key =
  let shared_mtx = Mutex.create () in
  Domain.DLS.new_key (fun () ->
      let dom_buf = Buffer.create 256 in
      make_formatter
        (fun s pos len -> Buffer.add_substring dom_buf s pos len)
        (fun () ->
          let text = Buffer.contents dom_buf in
          Buffer.clear dom_buf;
          Mutex.protect shared_mtx (fun () ->
              if String.length text > 0 then out_fn text 0 (String.length text);
              flush_fn ())))

(** Standard output descriptor (`fd = 1`). *)
let stdout_oc : Stdlib.out_channel = open_fd_out 1

(** Standard error descriptor (`fd = 2`). *)
let stderr_oc : Stdlib.out_channel = open_fd_out 2

(** Root-domain stdout formatter. *)
let std_formatter : formatter = formatter_of_out_channel stdout_oc

(** Root-domain stderr formatter. *)
let err_formatter : formatter = formatter_of_out_channel stderr_oc

(** Per-domain synchronized stdout formatter DLS key. *)
let std_dls : formatter Domain.DLS.key =
  make_synchronized_formatter
    (fun s pos len -> raw_output stdout_oc s pos len)
    (fun () -> raw_flush stdout_oc)

(** Per-domain synchronized stderr formatter DLS key. *)
let err_dls : formatter Domain.DLS.key =
  make_synchronized_formatter
    (fun s pos len -> raw_output stderr_oc s pos len)
    (fun () -> raw_flush stderr_oc)

(** Per-domain string-formatter `(Buffer.t * formatter)` DLS key. *)
let str_dls : (Buffer.t * formatter) Domain.DLS.key =
  Domain.DLS.new_key (fun () ->
      let b = Buffer.create 128 in
      (b, formatter_of_buffer b))

(** Root-domain [str_formatter] bound to root domain's [str_dls] buffer. *)
let str_formatter : formatter = snd (Domain.DLS.get str_dls)

(** [get_std_formatter ()] returns [std_formatter] on main domain or [Domain.DLS.get std_dls] on child domains. *)
let get_std_formatter () : formatter =
  if Domain.is_main_domain () then std_formatter else Domain.DLS.get std_dls

(** [get_err_formatter ()] returns [err_formatter] on main domain or [Domain.DLS.get err_dls] on child domains. *)
let get_err_formatter () : formatter =
  if Domain.is_main_domain () then err_formatter else Domain.DLS.get err_dls

(** [get_str_formatter ()] returns the calling domain's isolated string formatter. *)
let get_str_formatter () : formatter = snd (Domain.DLS.get str_dls)

(** [flush_str_formatter ()] flushes the calling domain's string formatter and clears its buffer. *)
let flush_str_formatter () : string =
  let b, ppf = Domain.DLS.get str_dls in
  pp_print_flush ppf ();
  let res = Buffer.contents b in
  Buffer.reset b;
  res

(** Stdout convenience wrappers delegating to [get_std_formatter ()]. *)
let open_box (indent : int) : unit = pp_open_box (get_std_formatter ()) indent
let close_box () : unit = pp_close_box (get_std_formatter ()) ()
let open_hbox () : unit = pp_open_hbox (get_std_formatter ()) ()
let open_vbox (indent : int) : unit = pp_open_vbox (get_std_formatter ()) indent
let open_hvbox (indent : int) : unit = pp_open_hvbox (get_std_formatter ()) indent
let open_hovbox (indent : int) : unit = pp_open_hovbox (get_std_formatter ()) indent
let open_tbox () : unit = pp_open_tbox (get_std_formatter ()) ()
let close_tbox () : unit = pp_close_tbox (get_std_formatter ()) ()
let set_tab () : unit = pp_set_tab (get_std_formatter ()) ()
let print_tab () : unit = pp_print_tab (get_std_formatter ()) ()
let print_tbreak (w : int) (off : int) : unit = pp_print_tbreak (get_std_formatter ()) w off
let print_string (s : string) : unit = pp_print_string (get_std_formatter ()) s
let print_int (n : int) : unit = pp_print_int (get_std_formatter ()) n
let print_float (f : float) : unit = pp_print_float (get_std_formatter ()) f
let print_char (c : char) : unit = pp_print_char (get_std_formatter ()) c
let print_bool (b : bool) : unit = pp_print_bool (get_std_formatter ()) b
let print_space () : unit = pp_print_space (get_std_formatter ()) ()
let print_cut () : unit = pp_print_cut (get_std_formatter ()) ()
let print_break (sp : int) (off : int) : unit = pp_print_break (get_std_formatter ()) sp off
let force_newline () : unit = pp_force_newline (get_std_formatter ()) ()
let print_if_newline () : unit = pp_print_if_newline (get_std_formatter ()) ()
let print_flush () : unit = pp_print_flush (get_std_formatter ()) ()
let print_newline () : unit = pp_print_newline (get_std_formatter ()) ()

(** [pp_print_list ?pp_sep pp_v ppf lst] prints [lst] with [pp_sep] between items. *)
let rec pp_print_list
    ?(pp_sep : formatter -> unit -> unit = pp_print_cut)
    (pp_v : formatter -> 'a -> unit)
    (ppf : formatter) : 'a list -> unit = function
  | [] -> ()
  | [ x ] -> pp_v ppf x
  | x :: xs ->
      pp_v ppf x;
      pp_sep ppf ();
      pp_print_list ?pp_sep:(Some pp_sep) pp_v ppf xs

(** [pp_print_seq ?pp_sep pp_v ppf seq] prints [seq] with [pp_sep] between items. *)
let pp_print_seq
    ?(pp_sep : formatter -> unit -> unit = pp_print_cut)
    (pp_v : formatter -> 'a -> unit)
    (ppf : formatter)
    (seq : 'a Seq.t) : unit =
  let first = ref true in
  Seq.iter
    (fun x ->
      if not !first then pp_sep ppf ();
      first := false;
      pp_v ppf x)
    seq

(** [pp_print_array ?pp_sep pp_v ppf arr] prints [arr] with [pp_sep] between elements. *)
let pp_print_array
    ?(pp_sep : formatter -> unit -> unit = pp_print_cut)
    (pp_v : formatter -> 'a -> unit)
    (ppf : formatter)
    (arr : 'a array) : unit =
  let n = Array.length arr in
  for i = 0 to n - 1 do
    if i > 0 then pp_sep ppf ();
    pp_v ppf arr.(i)
  done

(** [pp_print_option ?none pp_v ppf opt] prints [Some v] or calls [none]. *)
let pp_print_option
    ?(none : formatter -> unit -> unit = pp_print_nothing)
    (pp_v : formatter -> 'a -> unit)
    (ppf : formatter) : 'a option -> unit = function
  | None -> none ppf ()
  | Some v -> pp_v ppf v

(** [pp_print_result ~ok ~error ppf res] prints [Ok] or [Error]. *)
let pp_print_result
    ~(ok : formatter -> 'a -> unit)
    ~(error : formatter -> 'e -> unit)
    (ppf : formatter) : ('a, 'e) result -> unit = function
  | Ok v -> ok ppf v
  | Error e -> error ppf e

(** [pp_print_either ~left ~right ppf e] prints [Either.Left] or [Either.Right]. *)
let pp_print_either
    ~(left : formatter -> 'a -> unit)
    ~(right : formatter -> 'b -> unit)
    (ppf : formatter) : ('a, 'b) either -> unit = function
  | Left a -> left ppf a
  | Right b -> right ppf b

(** [pp_print_iter ?pp_sep iter pp_v ppf coll] prints elements produced by [iter]. *)
let pp_print_iter
    ?(pp_sep : formatter -> unit -> unit = pp_print_cut)
    (iter_fn : ('a -> unit) -> 'b -> unit)
    (pp_v : formatter -> 'a -> unit)
    (ppf : formatter)
    (coll : 'b) : unit =
  let first = ref true in
  iter_fn
    (fun v ->
      if !first then first := false else pp_sep ppf ();
      pp_v ppf v)
    coll

(** [pp_print_text ppf s] converts spaces to `@ ` and newlines to `@
`. *)
let pp_print_text (ppf : formatter) (s : string) : unit =
  let len = String.length s in
  let word_start = ref 0 in
  let flush_word idx =
    if idx > !word_start then
      pp_print_string ppf (String.sub s !word_start (idx - !word_start));
    word_start := idx + 1
  in
  for i = 0 to len - 1 do
    let c = s.[i] in
    if c = ' ' then (
      flush_word i;
      pp_print_space ppf ())
    else if c = ch_lf then (
      flush_word i;
      pp_force_newline ppf ())
  done;
  if len > !word_start then
    pp_print_string ppf (String.sub s !word_start (len - !word_start))

(** Extracts the underlying format specification string from [format6]. *)
let extract_fmt_string (fmt : ('a, 'b, 'c, 'd, 'e, 'f) CamlinternalFormatBasics.format6) :
    string =
  let r = Obj.repr fmt in
  if Obj.is_block r && Obj.tag r = Obj.string_tag then
    (Obj.obj r : string)
  else if Obj.is_block r && Obj.size r >= 2 && Obj.is_block (Obj.field r 1)
          && Obj.tag (Obj.field r 1) = Obj.string_tag
  then
    (Obj.obj (Obj.field r 1) : string)
  else
    ""

(** Appends OCaml-escaped representation of [c] into [b], escaping [quote_ch], backslash,
    `\n`, `\r`, `\t`, `\b`, and non-printable bytes (`< 32` or `> 126`) as `\DDD`. *)
let append_escaped_char (b : Buffer.t) (quote_ch : char) (c : char) : unit =
  if c = quote_ch then (
    Buffer.add_char b ch_bslash;
    Buffer.add_char b quote_ch)
  else if c = ch_bslash then (
    Buffer.add_char b ch_bslash;
    Buffer.add_char b ch_bslash)
  else if c = ch_lf then (
    Buffer.add_char b ch_bslash;
    Buffer.add_char b 'n')
  else if c = ch_cr then (
    Buffer.add_char b ch_bslash;
    Buffer.add_char b 'r')
  else if c = ch_tab then (
    Buffer.add_char b ch_bslash;
    Buffer.add_char b 't')
  else if c = ch_bs then (
    Buffer.add_char b ch_bslash;
    Buffer.add_char b 'b')
  else
    let code = Char.code c in
    if code < 32 || code > 126 then (
      Buffer.add_char b ch_bslash;
      Buffer.add_char b (Char.chr (48 + (code / 100)));
      Buffer.add_char b (Char.chr (48 + ((code / 10) mod 10)));
      Buffer.add_char b (Char.chr (48 + (code mod 10))))
    else
      Buffer.add_char b c

(** Escapes OCaml string [s] for `%S` pretty-printing. *)
let escape_ocaml_string (s : string) : string =
  let n = String.length s in
  let b = Buffer.create (n + 4) in
  Buffer.add_char b ch_dquote;
  for i = 0 to n - 1 do
    append_escaped_char b ch_dquote s.[i]
  done;
  Buffer.add_char b ch_dquote;
  Buffer.contents b

(** Escapes OCaml char [c] for `%C` pretty-printing. *)
let escape_ocaml_char (c : char) : string =
  let b = Buffer.create 6 in
  Buffer.add_char b ch_squote;
  append_escaped_char b ch_squote c;
  Buffer.add_char b ch_squote;
  Buffer.contents b

(** Pads formatted text [txt] to [w_opt] columns (`left` when `minus` or `w < 0`). *)
let apply_padding (minus : bool) (zero_pad : bool) (w_opt : int option) (txt : string) : string =
  match w_opt with
  | None -> txt
  | Some raw_w ->
      let left = minus || raw_w < 0 in
      let w = if raw_w < 0 then -raw_w else raw_w in
      let len = String.length txt in
      if len >= w then
        txt
      else
        let pad_ch = if zero_pad && not left then '0' else ' ' in
        let pad = String.make (w - len) pad_ch in
        if left then txt ^ pad else pad ^ txt

(** Tests whether [flags] contains `-`. *)
let has_flag_char (flags : string) (target : char) : bool =
  let n = String.length flags in
  let rec loop i =
    if i >= n then false else if flags.[i] = target then true else loop (i + 1)
  in
  loop 0

(** Tests whether [flags] contains `#`, `+`, ` `, or `0` turning `%b` into binary integer formatting. *)
let has_int_binary_flag (flags : string) : bool =
  has_flag_char flags '#'
  || has_flag_char flags '+'
  || has_flag_char flags ' '
  || has_flag_char flags '0'

(** Formats [f] with OCaml `%F` trailing-dot semantics. *)
let format_ocaml_float_literal (f : float) : string =
  let raw = prim_fmt_float "%.12g" f in
  let len = String.length raw in
  let rec has_dot i =
    if i >= len then false
    else
      match raw.[i] with
      | '.' | 'e' | 'E' | 'n' | 'N' | 'i' | 'I' -> true
      | _ -> has_dot (i + 1)
  in
  if has_dot 0 then raw else raw ^ "."

(** Parses `@[...]` box specification inside format string [fstr] starting after `@[`,
    returning `(box_action, next_index)`. *)
let parse_at_box_op (fstr : string) (start : int) : (formatter -> unit) * int =
  let len = String.length fstr in
  if start < len && fstr.[start] = '<' then (
    let rec find_gt j = if j >= len || fstr.[j] = '>' then j else find_gt (j + 1) in
    let gt = find_gt (start + 1) in
    let spec = String.sub fstr (start + 1) (gt - start - 1) in
    let slen = String.length spec in
    let i = ref 0 in
    while !i < slen && spec.[!i] >= 'a' && spec.[!i] <= 'z' do
      incr i
    done;
    let kind_str = String.sub spec 0 !i in
    while !i < slen && spec.[!i] = ' ' do
      incr i
    done;
    let neg =
      if !i < slen && spec.[!i] = '-' then (
        incr i;
        true)
      else
        false
    in
    let indent = ref 0 in
    while !i < slen && spec.[!i] >= '0' && spec.[!i] <= '9' do
      indent := !indent * 10 + (Char.code spec.[!i] - 48);
      incr i
    done;
    let ind = if neg then - !indent else !indent in
    let op =
      match kind_str with
      | "h" -> fun ppf -> pp_open_hbox ppf ()
      | "v" -> fun ppf -> pp_open_vbox ppf ind
      | "hv" -> fun ppf -> pp_open_hvbox ppf ind
      | "hov" -> fun ppf -> pp_open_hovbox ppf ind
      | "t" -> fun ppf -> pp_open_tbox ppf ()
      | "b" | "" -> fun ppf -> pp_open_box ppf ind
      | _ -> fun ppf -> pp_open_box ppf ind
    in
    (op, if gt < len then gt + 1 else len))
  else
    ((fun ppf -> pp_open_box ppf 0), start)

(** Parses `@;<nspaces offset>` break specification inside [fstr] starting after `@;`,
    returning `(break_action, next_index)`. *)
let parse_at_break_op (fstr : string) (start : int) : (formatter -> unit) * int =
  let len = String.length fstr in
  if start < len && fstr.[start] = '<' then (
    let rec find_gt j = if j >= len || fstr.[j] = '>' then j else find_gt (j + 1) in
    let gt = find_gt (start + 1) in
    let spec = String.sub fstr (start + 1) (gt - start - 1) in
    let slen = String.length spec in
    let idx = ref 0 in
    let skip_ws () =
      while !idx < slen && spec.[!idx] = ' ' do
        incr idx
      done
    in
    let read_int () =
      skip_ws ();
      let neg =
        if !idx < slen && spec.[!idx] = '-' then (
          incr idx;
          true)
        else
          false
      in
      let n = ref 0 in
      while !idx < slen && spec.[!idx] >= '0' && spec.[!idx] <= '9' do
        n := !n * 10 + (Char.code spec.[!idx] - 48);
        incr idx
      done;
      if neg then - !n else !n
    in
    let sp = read_int () in
    let off = if !idx < slen then read_int () else 0 in
    ((fun ppf -> pp_print_break ppf sp off), if gt < len then gt + 1 else len))
  else
    ((fun ppf -> pp_print_space ppf ()), start)

(** Execution driver mode for [run_pp_format]: direct formatter execution, symbolic deferred recording,
    silent argument consumption, or legacy `unit -> string` [ksprintf] mode. *)
type ('b, 'c) pp_exec_mode = {
  active : bool;
  emit_op : (formatter -> unit) -> unit;
  custom_a : ('b -> Obj.t -> 'c) -> Obj.t -> unit;
  custom_t : ('b -> 'c) -> unit;
}

(** Core continuation-passing interpreter for [Format] handling both `@` Oppen directives and `%` conversions. *)
let run_pp_format
    (mode : ('b, 'c) pp_exec_mode)
    (fstr : string)
    (finish : unit -> 'd) : 'a =
  let slen = String.length fstr in
  let with_ppf (fn : formatter -> unit) : unit =
    if mode.active then mode.emit_op fn
  in
  let open_tbox_depth = ref 0 in
  let rec scan (pos : int) : Obj.t =
    let rec find_special i =
      if i >= slen || fstr.[i] = '%' || fstr.[i] = '@' then i else find_special (i + 1)
    in
    let sp = find_special pos in
    if sp > pos then (
      let chunk = String.sub fstr pos (sp - pos) in
      with_ppf (fun ppf -> pp_print_string ppf chunk));
    if sp >= slen then
      Obj.repr (finish ())
    else if fstr.[sp] = '@' then
      handle_at (sp + 1)
    else
      parse_pct_flags (sp + 1) (Buffer.create 4)
  and handle_at (i : int) : Obj.t =
    if i >= slen then (
      with_ppf (fun ppf -> pp_print_char ppf '@');
      Obj.repr (finish ()))
    else
      let c = fstr.[i] in
      if c = '[' then (
        let is_tbox =
          i + 2 < slen && fstr.[i + 1] = '<' && fstr.[i + 2] = 't'
        in
        let op, next_i = parse_at_box_op fstr (i + 1) in
        if is_tbox then incr open_tbox_depth;
        with_ppf op;
        scan next_i)
      else if c = ']' then (
        if !open_tbox_depth > 0 then (
          decr open_tbox_depth;
          with_ppf (fun ppf -> pp_close_tbox ppf ()))
        else
          with_ppf (fun ppf -> pp_close_box ppf ());
        scan (i + 1))
      else if c = ' ' then (
        with_ppf (fun ppf -> pp_print_space ppf ());
        scan (i + 1))
      else if c = ',' then (
        with_ppf (fun ppf -> pp_print_cut ppf ());
        scan (i + 1))
      else if c = ';' then (
        let op, next_i = parse_at_break_op fstr (i + 1) in
        with_ppf op;
        scan next_i)
      else if c = '>' then (
        with_ppf (fun ppf -> pp_set_tab ppf ());
        scan (i + 1))
      else if c = ch_tab then (
        with_ppf (fun ppf -> pp_print_tab ppf ());
        scan (i + 1))
      else if c = '.' then (
        with_ppf (fun ppf -> pp_print_newline ppf ());
        scan (i + 1))
      else if c = '?' then (
        with_ppf (fun ppf -> pp_print_flush ppf ());
        scan (i + 1))
      else if c = ch_lf then (
        with_ppf (fun ppf -> pp_force_newline ppf ());
        scan (i + 1))
      else if c = '@' || c = '%' then (
        with_ppf (fun ppf -> pp_print_char ppf c);
        scan (i + 1))
      else if c = '{' then (
        if i + 1 < slen && fstr.[i + 1] = '<' then (
          let rec find_gt j = if j >= slen || fstr.[j] = '>' then j else find_gt (j + 1) in
          let gt = find_gt (i + 2) in
          let tname = String.sub fstr (i + 2) (gt - i - 2) in
          with_ppf (fun ppf -> pp_open_stag ppf (String_tag tname));
          scan (if gt < slen then gt + 1 else slen))
        else (
          with_ppf (fun ppf -> pp_open_stag ppf (String_tag ""));
          scan (i + 1)))
      else if c = '}' then (
        with_ppf (fun ppf -> pp_close_stag ppf ());
        scan (i + 1))
      else (
        with_ppf (fun ppf -> pp_print_char ppf c);
        scan (i + 1))
  and parse_pct_flags (i : int) (fbuf : Buffer.t) : Obj.t =
    if i >= slen then
      Obj.repr (finish ())
    else
      match fstr.[i] with
      | '-' | '0' | '+' | ' ' | '#' ->
          Buffer.add_char fbuf fstr.[i];
          parse_pct_flags (i + 1) fbuf
      | _ -> parse_pct_width i (Buffer.contents fbuf)
  and parse_pct_width (i : int) (flags : string) : Obj.t =
    if i < slen && fstr.[i] = '*' then
      Obj.repr (fun (w : int) -> parse_pct_prec (i + 1) flags (Some w))
    else
      let rec rd j acc =
        if j < slen && fstr.[j] >= '0' && fstr.[j] <= '9' then
          rd (j + 1) (acc * 10 + (Char.code fstr.[j] - 48))
        else
          (j, acc)
      in
      if i < slen && fstr.[i] >= '0' && fstr.[i] <= '9' then
        let nj, w = rd i 0 in
        parse_pct_prec nj flags (Some w)
      else
        parse_pct_prec i flags None
  and parse_pct_prec (i : int) (flags : string) (width_opt : int option) : Obj.t =
    if i < slen && fstr.[i] = '.' then
      let j = i + 1 in
      if j < slen && fstr.[j] = '*' then
        Obj.repr (fun (p : int) -> parse_pct_conv (j + 1) flags width_opt (Some p) None)
      else
        let rec rd k acc =
          if k < slen && fstr.[k] >= '0' && fstr.[k] <= '9' then
            rd (k + 1) (acc * 10 + (Char.code fstr.[k] - 48))
          else
            (k, acc)
        in
        let nk, p = rd j 0 in
        parse_pct_conv nk flags width_opt (Some p) None
    else
      parse_pct_conv i flags width_opt None None
  and make_spec (flags : string) (w_opt : int option) (p_opt : int option) (c : char) : string =
    let b = Buffer.create 12 in
    Buffer.add_char b '%';
    Buffer.add_string b flags;
    (match w_opt with None -> () | Some w -> Buffer.add_string b (prim_fmt_int "%d" w));
    (match p_opt with
    | None -> ()
    | Some p ->
        Buffer.add_char b '.';
        Buffer.add_string b (prim_fmt_int "%d" (if p < 0 then 0 else p)));
    Buffer.add_char b c;
    Buffer.contents b
  and parse_pct_conv
      (i : int)
      (flags : string)
      (w_opt : int option)
      (p_opt : int option)
      (imod : char option) : Obj.t =
    if i >= slen then
      Obj.repr (finish ())
    else
      let c = fstr.[i] in
      let minus = has_flag_char flags '-' in
      let zero_pad = has_flag_char flags '0' in
      match c with
      | ('l' | 'n' | 'L') when Option.is_none imod ->
          parse_pct_conv (i + 1) flags w_opt p_opt (Some c)
      | '%' | '@' | ',' ->
          with_ppf (fun ppf -> pp_print_char ppf c);
          scan (i + 1)
      | '!' ->
          with_ppf (fun ppf -> pp_print_flush ppf ());
          scan (i + 1)
      | 'd' | 'i' | 'u' | 'x' | 'X' | 'o' -> (
          let spec = make_spec flags w_opt p_opt c in
          match imod with
          | None ->
              Obj.repr (fun (n : int) ->
                  let txt = prim_fmt_int spec n in
                  with_ppf (fun ppf -> pp_print_string ppf txt);
                  scan (i + 1))
          | Some 'l' ->
              Obj.repr (fun (n : int32) ->
                  let txt = prim_fmt_int32 spec n in
                  with_ppf (fun ppf -> pp_print_string ppf txt);
                  scan (i + 1))
          | Some 'L' ->
              Obj.repr (fun (n : int64) ->
                  let txt = prim_fmt_int64 spec n in
                  with_ppf (fun ppf -> pp_print_string ppf txt);
                  scan (i + 1))
          | _ ->
              Obj.repr (fun (n : nativeint) ->
                  let txt = prim_fmt_nativeint spec n in
                  with_ppf (fun ppf -> pp_print_string ppf txt);
                  scan (i + 1)))
      | 'b' when Option.is_some imod || has_int_binary_flag flags -> (
          let spec = make_spec flags w_opt p_opt 'b' in
          match imod with
          | None ->
              Obj.repr (fun (n : int) ->
                  let txt = prim_fmt_int spec n in
                  with_ppf (fun ppf -> pp_print_string ppf txt);
                  scan (i + 1))
          | Some 'l' ->
              Obj.repr (fun (n : int32) ->
                  let txt = prim_fmt_int32 spec n in
                  with_ppf (fun ppf -> pp_print_string ppf txt);
                  scan (i + 1))
          | Some 'L' ->
              Obj.repr (fun (n : int64) ->
                  let txt = prim_fmt_int64 spec n in
                  with_ppf (fun ppf -> pp_print_string ppf txt);
                  scan (i + 1))
          | _ ->
              Obj.repr (fun (n : nativeint) ->
                  let txt = prim_fmt_nativeint spec n in
                  with_ppf (fun ppf -> pp_print_string ppf txt);
                  scan (i + 1)))
      | 'f' | 'e' | 'E' | 'g' | 'G' | 'h' | 'H' ->
          let spec = make_spec flags w_opt p_opt c in
          Obj.repr (fun (x : float) ->
              let txt = prim_fmt_float spec x in
              with_ppf (fun ppf -> pp_print_string ppf txt);
              scan (i + 1))
      | 'F' ->
          Obj.repr (fun (x : float) ->
              let txt = apply_padding minus zero_pad w_opt (format_ocaml_float_literal x) in
              with_ppf (fun ppf -> pp_print_string ppf txt);
              scan (i + 1))
      | 's' ->
          Obj.repr (fun (s : string) ->
              let clipped =
                match p_opt with
                | Some p when p >= 0 && p < String.length s -> String.sub s 0 p
                | _ -> s
              in
              let txt = apply_padding minus false w_opt clipped in
              with_ppf (fun ppf -> pp_print_string ppf txt);
              scan (i + 1))
      | 'S' ->
          Obj.repr (fun (s : string) ->
              let txt = apply_padding minus false w_opt (escape_ocaml_string s) in
              with_ppf (fun ppf -> pp_print_string ppf txt);
              scan (i + 1))
      | 'c' ->
          Obj.repr (fun (ch : char) ->
              let txt = apply_padding minus false w_opt (String.make 1 ch) in
              with_ppf (fun ppf -> pp_print_string ppf txt);
              scan (i + 1))
      | 'C' ->
          Obj.repr (fun (ch : char) ->
              let txt = apply_padding minus false w_opt (escape_ocaml_char ch) in
              with_ppf (fun ppf -> pp_print_string ppf txt);
              scan (i + 1))
      | 'B' | 'b' ->
          Obj.repr (fun (bv : bool) ->
              let txt = apply_padding minus false w_opt (if bv then "true" else "false") in
              with_ppf (fun ppf -> pp_print_string ppf txt);
              scan (i + 1))
      | 'a' ->
          Obj.repr (fun (printer : 'b -> Obj.t -> 'c) (arg : Obj.t) ->
              if mode.active then mode.custom_a printer arg;
              scan (i + 1))
      | 't' ->
          Obj.repr (fun (thunk : 'b -> 'c) ->
              if mode.active then mode.custom_t thunk;
              scan (i + 1))
      | _ -> scan (i + 1)
  in
  (Obj.magic (scan 0) : 'a)

(** [kfprintf k ppf fmt] pretty-prints to [ppf] and concludes by invoking [k ppf]. *)
let kfprintf
    (k : formatter -> 'd)
    (ppf : formatter)
    (fmt : ('a, formatter, unit, 'd) format4) : 'a =
  let mode =
    {
      active = true;
      emit_op = (fun op -> op ppf);
      custom_a = (fun printer arg -> printer ppf arg);
      custom_t = (fun thunk -> thunk ppf);
    }
  in
  run_pp_format mode (extract_fmt_string fmt) (fun () -> k ppf)

(** [ikfprintf k x fmt] silently consumes arguments and invokes [k x]. *)
let ikfprintf (k : 'b -> 'd) (x : 'b) (fmt : ('a, 'b, 'c, 'd) format4) : 'a =
  let mode =
    {
      active = false;
      emit_op = (fun _ -> ());
      custom_a = (fun _ _ -> ());
      custom_t = (fun _ -> ());
    }
  in
  run_pp_format mode (extract_fmt_string fmt) (fun () -> k x)

(** [fprintf ppf fmt] pretty-prints to [ppf]. *)
let fprintf (ppf : formatter) (fmt : ('a, formatter, unit) format) : 'a =
  kfprintf (fun _ -> ()) ppf fmt

(** [printf fmt] pretty-prints to [get_std_formatter ()]. *)
let printf (fmt : ('a, formatter, unit) format) : 'a =
  fprintf (get_std_formatter ()) fmt

(** [eprintf fmt] pretty-prints to [get_err_formatter ()]. *)
let eprintf (fmt : ('a, formatter, unit) format) : 'a =
  fprintf (get_err_formatter ()) fmt

(** [ifprintf ppf fmt] silently consumes arguments without touching [ppf]. *)
let ifprintf (ppf : formatter) (fmt : ('a, formatter, unit) format) : 'a =
  ikfprintf (fun _ -> ()) ppf fmt

(** [kasprintf k fmt] pretty-prints into a fresh buffer and passes its contents to [k]. *)
let kasprintf (k : string -> 'd) (fmt : ('a, formatter, unit, 'd) format4) : 'a =
  let buf = Buffer.create 64 in
  let ppf = formatter_of_buffer buf in
  kfprintf
    (fun p ->
      pp_print_flush p ();
      k (Buffer.contents buf))
    ppf
    fmt

(** [asprintf fmt] pretty-prints into a fresh [string]. *)
let asprintf (fmt : ('a, formatter, unit, string) format4) : 'a =
  kasprintf (fun s -> s) fmt

(** [kdprintf k fmt] captures symbolic formatting operations as a deferred closure
    `fun target -> ...` so rendering uses [target]'s live margin, boxes, and tags. *)
let kdprintf
    (k : (formatter -> unit) -> 'd)
    (fmt : ('a, formatter, unit, 'd) format4) : 'a =
  let rev_ops : (formatter -> unit) list ref = ref [] in
  let record (op : formatter -> unit) : unit = rev_ops := op :: !rev_ops in
  let mode =
    {
      active = true;
      emit_op = record;
      custom_a = (fun printer arg -> record (fun target -> printer target arg));
      custom_t = (fun thunk -> record (fun target -> thunk target));
    }
  in
  run_pp_format mode (extract_fmt_string fmt) (fun () ->
      let ops = List.rev !rev_ops in
      k (fun (target : formatter) -> List.iter (fun op -> op target) ops))

(** [dprintf fmt] returns a deferred `formatter -> unit` closure. *)
let dprintf (fmt : ('a, formatter, unit, formatter -> unit) format4) : 'a =
  kdprintf (fun f -> f) fmt

(** [ksprintf k fmt] formats into an unshared buffer formatter and passes the string to [k]. *)
let ksprintf (k : string -> 'd) (fmt : ('a, unit, string, 'd) format4) : 'a =
  let buf = Buffer.create 64 in
  let ppf = formatter_of_buffer buf in
  let mode =
    {
      active = true;
      emit_op = (fun op -> op ppf);
      custom_a = (fun printer arg -> pp_print_string ppf (printer () arg));
      custom_t = (fun thunk -> pp_print_string ppf (thunk ()));
    }
  in
  run_pp_format mode (extract_fmt_string fmt) (fun () ->
      pp_print_flush ppf ();
      k (Buffer.contents buf))

(** [sprintf fmt] formats into a [string]. *)
let sprintf (fmt : ('a, unit, string) format) : 'a = ksprintf (fun s -> s) fmt
