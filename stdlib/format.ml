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

(** ASCII line-feed (`0x0A`). *)
let ch_lf : char = Char.chr 10

(** Single-character newline string. *)
let nl_str : string = String.make 1 ch_lf

(** Writes substring to an [out_channel]. *)
external raw_output : Stdlib.out_channel -> string -> int -> int -> unit = "caml_ml_output"

(** Flushes an [out_channel]. *)
external raw_flush : Stdlib.out_channel -> unit = "caml_ml_flush"

(** Formats signed/unsigned integers. *)
external prim_fmt_int : string -> int -> string = "caml_format_int"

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

(** Shared standard output channel ({!Stdlib.stdout}). *)
let stdout_oc : Stdlib.out_channel = Stdlib.stdout

(** Shared standard error channel ({!Stdlib.stderr}). *)
let stderr_oc : Stdlib.out_channel = Stdlib.stderr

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

(** Extracts tag text from an `@{<tag>` header string (`"<bold>"` -> `"bold"`). *)
let strip_tag_angle_brackets (raw : string) : string =
  let n = String.length raw in
  let lo = if n > 0 && raw.[0] = '<' then 1 else 0 in
  let hi = if n > lo && raw.[n - 1] = '>' then n - 1 else n in
  if hi <= lo then "" else String.sub raw lo (hi - lo)

(** Emits text [s] to [ppf], honoring any pending `@<n>` {!CamlinternalFormatBasics.Magic_size} override. *)
let emit_pp_text (ppf : formatter) (magic_sz : int option ref) (s : string) : unit =
  match !magic_sz with
  | Some n ->
      magic_sz := None;
      pp_print_as ppf n s
  | None -> pp_print_string ppf s

(** Emits character [c] to [ppf], honoring any pending `@<n>` {!CamlinternalFormatBasics.Magic_size} override. *)
let emit_pp_char (ppf : formatter) (magic_sz : int option ref) (c : char) : unit =
  match !magic_sz with
  | Some n ->
      magic_sz := None;
      pp_print_as ppf n (String.make 1 c)
  | None -> pp_print_char ppf c

(** Opens the Oppen box or tabulation box described by [hdr] on [ppf] and pushes its `is_tbox` flag. *)
let open_pp_box_from_header
    (ppf : formatter)
    (tbox_stack : bool list ref)
    (hdr : string) : unit =
  let indent, is_tbox, bty = CamlinternalFormat.open_box_of_string hdr in
  tbox_stack := is_tbox :: !tbox_stack;
  if is_tbox then pp_open_tbox ppf ()
  else
    match bty with
    | CamlinternalFormatBasics.Pp_hbox -> pp_open_hbox ppf ()
    | CamlinternalFormatBasics.Pp_vbox -> pp_open_vbox ppf indent
    | CamlinternalFormatBasics.Pp_hvbox -> pp_open_hvbox ppf indent
    | CamlinternalFormatBasics.Pp_hovbox -> pp_open_hovbox ppf indent
    | CamlinternalFormatBasics.Pp_box | CamlinternalFormatBasics.Pp_fits ->
        pp_open_box ppf indent

(** Emits a single {!CamlinternalFormatBasics.formatting_lit} directive onto [ppf]. *)
let emit_pp_formatting_lit
    (ppf : formatter)
    (tbox_stack : bool list ref)
    (magic_sz : int option ref)
    (flit : CamlinternalFormatBasics.formatting_lit) : unit =
  match flit with
  | CamlinternalFormatBasics.Close_box -> (
      match !tbox_stack with
      | true :: rest ->
          tbox_stack := rest;
          pp_close_tbox ppf ()
      | false :: rest ->
          tbox_stack := rest;
          pp_close_box ppf ()
      | [] -> pp_close_box ppf ())
  | CamlinternalFormatBasics.Close_tag -> pp_close_stag ppf ()
  | CamlinternalFormatBasics.Break (_, width, offset) -> pp_print_break ppf width offset
  | CamlinternalFormatBasics.FFlush -> pp_print_flush ppf ()
  | CamlinternalFormatBasics.Force_newline -> pp_force_newline ppf ()
  | CamlinternalFormatBasics.Flush_newline -> pp_print_newline ppf ()
  | CamlinternalFormatBasics.Magic_size (_, n) -> magic_sz := Some n
  | CamlinternalFormatBasics.Escaped_at -> emit_pp_char ppf magic_sz '@'
  | CamlinternalFormatBasics.Escaped_percent -> emit_pp_char ppf magic_sz '%'
  | CamlinternalFormatBasics.Scan_indic '>' -> pp_set_tab ppf ()
  | CamlinternalFormatBasics.Scan_indic c ->
      if Char.code c = 9 then pp_print_tab ppf () else emit_pp_char ppf magic_sz c

(** Replays typed formatter accumulator [acc] in forward order onto [ppf]. *)
let rec output_pp_acc
    (ppf : formatter)
    (tbox_stack : bool list ref)
    (magic_sz : int option ref)
    (acc : (formatter, unit) CamlinternalFormat.acc) : unit =
  match acc with
  | CamlinternalFormat.End_of_acc -> ()
  | CamlinternalFormat.Acc_string_lit (p, s) | CamlinternalFormat.Acc_data_string (p, s) ->
      output_pp_acc ppf tbox_stack magic_sz p;
      emit_pp_text ppf magic_sz s
  | CamlinternalFormat.Acc_char_lit (p, c) | CamlinternalFormat.Acc_data_char (p, c) ->
      output_pp_acc ppf tbox_stack magic_sz p;
      emit_pp_char ppf magic_sz c
  | CamlinternalFormat.Acc_formatting_lit (p, flit) ->
      output_pp_acc ppf tbox_stack magic_sz p;
      emit_pp_formatting_lit ppf tbox_stack magic_sz flit
  | CamlinternalFormat.Acc_formatting_gen (p, CamlinternalFormat.Acc_open_box h) ->
      output_pp_acc ppf tbox_stack magic_sz p;
      open_pp_box_from_header ppf tbox_stack (CamlinternalFormat.acc_to_string_flat h)
  | CamlinternalFormat.Acc_formatting_gen (p, CamlinternalFormat.Acc_open_tag h) ->
      output_pp_acc ppf tbox_stack magic_sz p;
      let tname = strip_tag_angle_brackets (CamlinternalFormat.acc_to_string_flat h) in
      pp_open_stag ppf (String_tag tname)
  | CamlinternalFormat.Acc_delay (p, fn) ->
      output_pp_acc ppf tbox_stack magic_sz p;
      fn ppf
  | CamlinternalFormat.Acc_flush p ->
      output_pp_acc ppf tbox_stack magic_sz p;
      pp_print_flush ppf ()
  | CamlinternalFormat.Acc_invalid_arg (p, msg) ->
      output_pp_acc ppf tbox_stack magic_sz p;
      invalid_arg msg

(** Replays legacy `(unit, string)` accumulator [acc] (`Format.ksprintf` / `Format.sprintf`) onto [ppf]. *)
let rec output_str_pp_acc
    (ppf : formatter)
    (tbox_stack : bool list ref)
    (magic_sz : int option ref)
    (acc : (unit, string) CamlinternalFormat.acc) : unit =
  match acc with
  | CamlinternalFormat.End_of_acc -> ()
  | CamlinternalFormat.Acc_string_lit (p, s) | CamlinternalFormat.Acc_data_string (p, s) ->
      output_str_pp_acc ppf tbox_stack magic_sz p;
      emit_pp_text ppf magic_sz s
  | CamlinternalFormat.Acc_char_lit (p, c) | CamlinternalFormat.Acc_data_char (p, c) ->
      output_str_pp_acc ppf tbox_stack magic_sz p;
      emit_pp_char ppf magic_sz c
  | CamlinternalFormat.Acc_formatting_lit (p, flit) ->
      output_str_pp_acc ppf tbox_stack magic_sz p;
      emit_pp_formatting_lit ppf tbox_stack magic_sz flit
  | CamlinternalFormat.Acc_formatting_gen (p, CamlinternalFormat.Acc_open_box h) ->
      output_str_pp_acc ppf tbox_stack magic_sz p;
      open_pp_box_from_header ppf tbox_stack (CamlinternalFormat.acc_to_string_flat h)
  | CamlinternalFormat.Acc_formatting_gen (p, CamlinternalFormat.Acc_open_tag h) ->
      output_str_pp_acc ppf tbox_stack magic_sz p;
      let tname = strip_tag_angle_brackets (CamlinternalFormat.acc_to_string_flat h) in
      pp_open_stag ppf (String_tag tname)
  | CamlinternalFormat.Acc_delay (p, fn) ->
      output_str_pp_acc ppf tbox_stack magic_sz p;
      emit_pp_text ppf magic_sz (fn ())
  | CamlinternalFormat.Acc_flush p ->
      output_str_pp_acc ppf tbox_stack magic_sz p;
      pp_print_flush ppf ()
  | CamlinternalFormat.Acc_invalid_arg (p, msg) ->
      output_str_pp_acc ppf tbox_stack magic_sz p;
      invalid_arg msg

(** [kfprintf k ppf fmt] pretty-prints to [ppf] via {!CamlinternalFormat.make_printf} and calls [k ppf]. *)
let kfprintf
    (k : formatter -> 'd)
    (ppf : formatter)
    (CamlinternalFormatBasics.Format (fmt, _) : ('a, formatter, unit, 'd) format4) : 'a =
  CamlinternalFormat.make_printf
    (fun acc ->
      output_pp_acc ppf (ref []) (ref None) acc;
      k ppf)
    CamlinternalFormat.End_of_acc
    fmt

(** [ikfprintf k x fmt] silently consumes arguments via {!CamlinternalFormat.make_iprintf} and invokes [k x]. *)
let ikfprintf
    (k : 'b -> 'd)
    (x : 'b)
    (CamlinternalFormatBasics.Format (fmt, _) : ('a, 'b, 'c, 'd) format4) : 'a =
  CamlinternalFormat.make_iprintf k x fmt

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

(** [kdprintf k fmt] captures the symbolic formatting accumulator as a deferred closure
    `fun target -> ...` so rendering uses [target]'s live margin, boxes, and semantic tags. *)
let kdprintf
    (k : (formatter -> unit) -> 'd)
    (CamlinternalFormatBasics.Format (fmt, _) : ('a, formatter, unit, 'd) format4) : 'a =
  CamlinternalFormat.make_printf
    (fun acc -> k (fun (target : formatter) -> output_pp_acc target (ref []) (ref None) acc))
    CamlinternalFormat.End_of_acc
    fmt

(** [dprintf fmt] returns a deferred `formatter -> unit` closure. *)
let dprintf (fmt : ('a, formatter, unit, formatter -> unit) format4) : 'a =
  kdprintf (fun f -> f) fmt

(** [ksprintf k fmt] formats into an unshared buffer formatter and passes the string to [k]. *)
let ksprintf
    (k : string -> 'd)
    (CamlinternalFormatBasics.Format (fmt, _) : ('a, unit, string, 'd) format4) : 'a =
  CamlinternalFormat.make_printf
    (fun acc ->
      let buf = Buffer.create 64 in
      let ppf = formatter_of_buffer buf in
      output_str_pp_acc ppf (ref []) (ref None) acc;
      pp_print_flush ppf ();
      k (Buffer.contents buf))
    CamlinternalFormat.End_of_acc
    fmt

(** [sprintf fmt] formats into a [string]. *)
let sprintf (fmt : ('a, unit, string) format) : 'a = ksprintf (fun s -> s) fmt

(** OCaml 5.5 heterogeneous argument list GADT enabling list-style `l*printf` pretty-printing (`[x; y]`). *)
module Args = struct
  (** Heterogeneous argument list consuming curried function type ['a] to yield ['b]. *)
  type ('a, 'b) t =
    | [] : ('a, 'a) t
    | ( :: ) : 'a * ('b, 'c) t -> ('a -> 'b, 'c) t
end

(** Applies curried pretty-printing function [fn] sequentially to heterogeneous [args]. *)
let rec apply_pp_args : type a r. a -> (a, r) Args.t -> r =
 fun fn args ->
  match args with
  | [] -> fn
  | x :: rest -> apply_pp_args (fn x) rest

(** [lkfprintf k ppf fmt args] pretty-prints heterogeneous [args] to [ppf] and calls [k ppf]. *)
let lkfprintf
    (k : formatter -> 'd)
    (ppf : formatter)
    (fmt : ('a, formatter, unit, 'd) format4)
    (args : ('a, 'd) Args.t) : 'd =
  apply_pp_args (kfprintf k ppf fmt) args

(** [lfprintf ppf fmt args] pretty-prints heterogeneous [args] to [ppf]. *)
let lfprintf
    (ppf : formatter)
    (fmt : ('a, formatter, unit) format)
    (args : ('a, unit) Args.t) : unit =
  apply_pp_args (fprintf ppf fmt) args

(** [lprintf fmt args] pretty-prints heterogeneous [args] to the active stdout formatter. *)
let lprintf (fmt : ('a, formatter, unit) format) (args : ('a, unit) Args.t) : unit =
  apply_pp_args (printf fmt) args

(** [leprintf fmt args] pretty-prints heterogeneous [args] to the active stderr formatter. *)
let leprintf (fmt : ('a, formatter, unit) format) (args : ('a, unit) Args.t) : unit =
  apply_pp_args (eprintf fmt) args

(** [lkasprintf k fmt args] pretty-prints heterogeneous [args] into a [string] passed to [k]. *)
let lkasprintf
    (k : string -> 'd)
    (fmt : ('a, formatter, unit, 'd) format4)
    (args : ('a, 'd) Args.t) : 'd =
  apply_pp_args (kasprintf k fmt) args

(** [lasprintf fmt args] pretty-prints heterogeneous [args] into a fresh [string]. *)
let lasprintf
    (fmt : ('a, formatter, unit, string) format4)
    (args : ('a, string) Args.t) : string =
  apply_pp_args (asprintf fmt) args
