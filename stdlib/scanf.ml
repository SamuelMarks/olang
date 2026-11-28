(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Scanf] — buffered lookahead [Scanning]
    channels, escape decoding, and format-directed value extraction. *)

(** ASCII backspace (`0x08`). *)
let ch_bs : char = Char.chr 8

(** ASCII horizontal tab (`0x09`). *)
let ch_tab : char = Char.chr 9

(** ASCII line-feed (`0x0A`). *)
let ch_lf : char = Char.chr 10

(** ASCII form-feed (`0x0C`). *)
let ch_ff : char = Char.chr 12

(** ASCII carriage-return (`0x0D`). *)
let ch_cr : char = Char.chr 13

(** ASCII double-quote (`0x22`). *)
let ch_dquote : char = Char.chr 34

(** ASCII single-quote (`0x27`). *)
let ch_squote : char = Char.chr 39

(** ASCII backslash (`0x5C`). *)
let ch_bslash : char = Char.chr 92

(** Opens standard input descriptor (`fd = 0`). *)
external open_fd_in : int -> Stdlib.in_channel = "caml_ml_open_descriptor_in"

(** Reads one byte (`0..255`) from an [in_channel] or raises [End_of_file]. *)
external raw_input_char : Stdlib.in_channel -> char = "caml_ml_input_char"

(** Closes an [in_channel]. *)
external raw_close_in : Stdlib.in_channel -> unit = "caml_ml_close_channel"

(** Opens an OS file descriptor (`flags`, `perm`, `path`). *)
external sys_open : string -> Stdlib.open_flag list -> int -> int = "caml_sys_open"

(** Raised when input fails to match a [Scanf] format directive. *)
exception Scan_failure of string

(** Buffered character lookahead streams. *)
module Scanning = struct
  (** Underlying source feeding characters to a scanning buffer. *)
  type source =
    | Src_string of string * int ref
    | Src_fn of (unit -> char)
    | Src_chan of Stdlib.in_channel * bool

  (** Internal lookahead state record of a scanning buffer. *)
  type in_channel_repr = {
    src : source;
    src_name : string;
    mutable curr_char : char option;
    mutable has_peeked : bool;
    mutable at_eof : bool;
    mutable char_count : int;
    mutable closed : bool;
  }

  (** Lookahead state handle matching [scanf.mli]. *)
  type in_channel = [ `Scanf_in_channel of bytes ]

  (** Deprecated alias for [in_channel]. *)
  type scanbuf = in_channel

  (** File path alias. *)
  type file_name = string

  (** Zero-cost projection from internal record to {!in_channel}. *)
  external to_ib : in_channel_repr -> in_channel = "%identity"

  (** Zero-cost projection from {!in_channel} to internal record. *)
  external of_ib : in_channel -> in_channel_repr = "%identity"

  (** Pulls one raw character from [ib.src] or marks [ib.at_eof <- true]. *)
  let refill (ib : in_channel_repr) : unit =
    if ib.closed || ib.at_eof then (
      ib.curr_char <- None;
      ib.has_peeked <- true;
      ib.at_eof <- true)
    else
      match ib.src with
      | Src_string (s, idx) ->
          if !idx >= String.length s then (
            ib.curr_char <- None;
            ib.at_eof <- true;
            ib.has_peeked <- true)
          else (
            let c = s.[!idx] in
            incr idx;
            ib.curr_char <- Some c;
            ib.has_peeked <- true)
      | Src_fn fn -> (
          match fn () with
          | c ->
              ib.curr_char <- Some c;
              ib.has_peeked <- true
          | exception End_of_file ->
              ib.curr_char <- None;
              ib.at_eof <- true;
              ib.has_peeked <- true)
      | Src_chan (ic, _) -> (
          match raw_input_char ic with
          | c ->
              ib.curr_char <- Some c;
              ib.has_peeked <- true
          | exception End_of_file ->
              ib.curr_char <- None;
              ib.at_eof <- true;
              ib.has_peeked <- true)

  (** Peeks the next available character in [ib] without advancing [char_count]. *)
  let peek_char (ib_h : in_channel) : char option =
    let ib = of_ib ib_h in
    if not ib.has_peeked then refill ib;
    ib.curr_char

  (** Advances past the currently peeked character in [ib]. *)
  let junk_char (ib_h : in_channel) : unit =
    let ib = of_ib ib_h in
    if not ib.has_peeked then refill ib;
    if Option.is_some ib.curr_char then (
      ib.char_count <- ib.char_count + 1;
      ib.curr_char <- None;
      ib.has_peeked <- false)

  (** Reads and consumes one character from [ib] or raises [End_of_file]. *)
  let next_char (ib : in_channel) : char =
    match peek_char ib with
    | None -> raise End_of_file
    | Some c ->
        junk_char ib;
        c

  (** Returns current consumed character count of [ib]. *)
  let count_chars (ib : in_channel) : int = (of_ib ib).char_count

  (** [from_string s] builds an in-memory scanning buffer over [s]. *)
  let from_string (s : string) : in_channel =
    to_ib
      {
        src = Src_string (s, ref 0);
        src_name = "unnamed character string";
        curr_char = None;
        has_peeked = false;
        at_eof = false;
        char_count = 0;
        closed = false;
      }

  (** [from_function fn] builds a scanning buffer backed by [fn]. *)
  let from_function (fn : unit -> char) : in_channel =
    to_ib
      {
        src = Src_fn fn;
        src_name = "unnamed function";
        curr_char = None;
        has_peeked = false;
        at_eof = false;
        char_count = 0;
        closed = false;
      }

  (** [from_channel ic] wraps [Stdlib.in_channel] [ic]. *)
  let from_channel (ic : Stdlib.in_channel) : in_channel =
    to_ib
      {
        src = Src_chan (ic, false);
        src_name = "unnamed pervasives input channel";
        curr_char = None;
        has_peeked = false;
        at_eof = false;
        char_count = 0;
        closed = false;
      }

  (** Helper opening [fname] with [flags]. *)
  let open_file_gen (fname : file_name) (flags : Stdlib.open_flag list) : in_channel =
    let fd = sys_open fname flags 0 in
    let ic = open_fd_in fd in
    to_ib
      {
        src = Src_chan (ic, true);
        src_name = fname;
        curr_char = None;
        has_peeked = false;
        at_eof = false;
        char_count = 0;
        closed = false;
      }

  (** [open_in fname] opens [fname] in text mode. *)
  let open_in (fname : file_name) : in_channel =
    open_file_gen fname [ Stdlib.Open_rdonly; Stdlib.Open_text ]

  (** [open_in_bin fname] opens [fname] in binary mode. *)
  let open_in_bin (fname : file_name) : in_channel =
    open_file_gen fname [ Stdlib.Open_rdonly; Stdlib.Open_binary ]

  (** [from_file fname] alias for [open_in]. *)
  let from_file (fname : file_name) : in_channel = open_in fname

  (** [from_file_bin fname] alias for [open_in_bin]. *)
  let from_file_bin (fname : file_name) : in_channel = open_in_bin fname

  (** [close_in ib] marks [ib] closed and closes any underlying channel. *)
  let close_in (ib_h : in_channel) : unit =
    let ib = of_ib ib_h in
    if not ib.closed then (
      ib.closed <- true;
      match ib.src with
      | Src_chan (ic, _) -> raw_close_in ic
      | Src_string _ | Src_fn _ -> ())

  (** Shared [stdin] scanning buffer. *)
  let stdin : in_channel =
    to_ib
      {
        src = Src_chan (open_fd_in 0, false);
        src_name = "-";
        curr_char = None;
        has_peeked = false;
        at_eof = false;
        char_count = 0;
        closed = false;
      }

  (** [end_of_input ib] peeks ahead and returns [true] iff no characters remain. *)
  let end_of_input (ib : in_channel) : bool = Option.is_none (peek_char ib)

  (** [beginning_of_input ib] returns `ib.char_count = 0`. *)
  let beginning_of_input (ib : in_channel) : bool = (of_ib ib).char_count = 0

  (** [name_of_input ib] returns [ib.src_name]. *)
  let name_of_input (ib : in_channel) : string = (of_ib ib).src_name
end

(** Type of format-directed scanners. *)
type ('a, 'b, 'c, 'd) scanner =
  ('a, Scanning.in_channel, 'b, 'c, 'a -> 'd, 'd) CamlinternalFormatBasics.format6 -> 'c

(** Type of optional non-raising scanners. *)
type ('a, 'b, 'c, 'd) scanner_opt =
  ('a, Scanning.in_channel, 'b, 'c, 'a -> 'd option, 'd) CamlinternalFormatBasics.format6 -> 'c

(** Tests whether [c] is ASCII whitespace (space, tab, LF, CR, or FF). *)
let is_ws (c : char) : bool =
  c = ' ' || c = ch_tab || c = ch_lf || c = ch_cr || c = ch_ff

(** Consumes zero or more whitespace characters from [ib]. *)
let rec skip_ws (ib : Scanning.in_channel) : unit =
  match Scanning.peek_char ib with
  | Some c when is_ws c ->
      Scanning.junk_char ib;
      skip_ws ib
  | _ -> ()

(** Decodes a hexadecimal digit character (`0..15`) or returns `-1`. *)
let hex_val (c : char) : int =
  if c >= '0' && c <= '9' then Char.code c - 48
  else if c >= 'a' && c <= 'f' then Char.code c - 87
  else if c >= 'A' && c <= 'F' then Char.code c - 55
  else -1

(** [unescaped s] decodes OCaml escape sequences inside [s] or raises [Scan_failure]. *)
let unescaped (s : string) : string =
  let len = String.length s in
  let b = Buffer.create len in
  let i = ref 0 in
  while !i < len do
    let c = s.[!i] in
    if c <> ch_bslash then (
      Buffer.add_char b c;
      incr i)
    else (
      incr i;
      if !i >= len then raise (Scan_failure "Scanf.unescaped: trailing backslash");
      let esc = s.[!i] in
      incr i;
      if esc = ch_bslash || esc = ch_dquote || esc = ch_squote || esc = ' ' then
        Buffer.add_char b esc
      else if esc = 'n' then Buffer.add_char b ch_lf
      else if esc = 'r' then Buffer.add_char b ch_cr
      else if esc = 't' then Buffer.add_char b ch_tab
      else if esc = 'b' then Buffer.add_char b ch_bs
      else if esc >= '0' && esc <= '9' then (
        if !i + 1 >= len then raise (Scan_failure "Scanf.unescaped: truncated decimal escape");
        let d1 = Char.code esc - 48 in
        let d2 = Char.code s.[!i] - 48 in
        let d3 = Char.code s.[!i + 1] - 48 in
        i := !i + 2;
        let v = (d1 * 100) + (d2 * 10) + d3 in
        if d2 < 0 || d2 > 9 || d3 < 0 || d3 > 9 || v > 255 then
          raise (Scan_failure "Scanf.unescaped: invalid decimal escape");
        Buffer.add_char b (Char.chr v))
      else if esc = 'x' then (
        if !i + 1 >= len then raise (Scan_failure "Scanf.unescaped: truncated hex escape");
        let h1 = hex_val s.[!i] in
        let h2 = hex_val s.[!i + 1] in
        i := !i + 2;
        if h1 < 0 || h2 < 0 then raise (Scan_failure "Scanf.unescaped: invalid hex escape");
        Buffer.add_char b (Char.chr ((h1 * 16) + h2)))
      else if esc = 'o' then (
        if !i + 2 >= len then raise (Scan_failure "Scanf.unescaped: truncated octal escape");
        let o1 = Char.code s.[!i] - 48 in
        let o2 = Char.code s.[!i + 1] - 48 in
        let o3 = Char.code s.[!i + 2] - 48 in
        i := !i + 3;
        let v = (o1 * 64) + (o2 * 8) + o3 in
        if o1 < 0 || o1 > 3 || o2 < 0 || o2 > 7 || o3 < 0 || o3 > 7 then
          raise (Scan_failure "Scanf.unescaped: invalid octal escape");
        Buffer.add_char b (Char.chr v))
      else
        raise (Scan_failure "Scanf.unescaped: unknown escape character"))
  done;
  Buffer.contents b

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

(** Reads an integer token up to [max_w] chars in [base] (`0` for auto `0x`/`0o`/`0b`/`10`). *)
let scan_int_token (ib : Scanning.in_channel) (max_w : int) (conv : char) : string =
  skip_ws ib;
  if Scanning.end_of_input ib then raise End_of_file;
  let b = Buffer.create 16 in
  let rem = ref max_w in
  let take_one () =
    let c = Scanning.next_char ib in
    Buffer.add_char b c;
    decr rem
  in
  (match Scanning.peek_char ib with
  | Some ('+' | '-') when !rem > 0 && conv <> 'u' -> take_one ()
  | _ -> ());
  let prefix =
    match conv with
    | 'x' | 'X' -> "0x"
    | 'o' -> "0o"
    | 'b' -> "0b"
    | _ -> ""
  in
  let valid_digit c =
    match conv with
    | 'x' | 'X' -> hex_val c >= 0 || c = '_'
    | 'o' -> (c >= '0' && c <= '7') || c = '_'
    | 'b' -> c = '0' || c = '1' || c = '_'
    | 'i' -> hex_val c >= 0 || c = 'x' || c = 'X' || c = 'o' || c = 'O' || c = 'b' || c = 'B' || c = '_'
    | _ -> (c >= '0' && c <= '9') || c = '_'
  in
  let digits = ref 0 in
  let rec loop () =
    if !rem > 0 then
      match Scanning.peek_char ib with
      | Some c when valid_digit c ->
          if c <> '_' then incr digits;
          take_one ();
          loop ()
      | _ -> ()
  in
  loop ();
  if !digits = 0 then raise (Scan_failure "Scanf: invalid integer token");
  let raw = Buffer.contents b in
  if String.length prefix = 0 then
    raw
  else if String.length raw > 0 && (raw.[0] = '+' || raw.[0] = '-') then
    String.sub raw 0 1 ^ prefix ^ String.sub raw 1 (String.length raw - 1)
  else
    prefix ^ raw

(** Reads a floating-point token up to [max_w] characters from [ib]. *)
let scan_float_token (ib : Scanning.in_channel) (max_w : int) : float =
  skip_ws ib;
  if Scanning.end_of_input ib then raise End_of_file;
  let b = Buffer.create 24 in
  let rem = ref max_w in
  let rec loop () =
    if !rem > 0 then
      match Scanning.peek_char ib with
      | Some c
        when (c >= '0' && c <= '9')
             || c = '.' || c = '+' || c = '-' || c = 'e' || c = 'E'
             || c = 'p' || c = 'P' || c = 'x' || c = 'X' || c = '_'
             || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ->
          Buffer.add_char b (Scanning.next_char ib);
          decr rem;
          loop ()
      | _ -> ()
  in
  loop ();
  match Stdlib.float_of_string_opt (Buffer.contents b) with
  | Some v -> v
  | None -> raise (Scan_failure "Scanf: invalid float token")

(** Reads a delimited quoted string (`"..."`) for `%S`. *)
let scan_quoted_string (ib : Scanning.in_channel) (max_w : int) : string =
  skip_ws ib;
  let first = Scanning.next_char ib in
  if first <> ch_dquote then raise (Scan_failure "Scanf: expected opening double quote");
  let b = Buffer.create 32 in
  let rem = ref max_w in
  let rec loop () =
    let c = Scanning.next_char ib in
    if c = ch_dquote then
      unescaped (Buffer.contents b)
    else if !rem <= 0 then
      raise (Scan_failure "Scanf: unterminated quoted string")
    else (
      Buffer.add_char b c;
      decr rem;
      if c = ch_bslash && !rem > 0 then (
        Buffer.add_char b (Scanning.next_char ib);
        decr rem);
      loop ())
  in
  loop ()

(** Reads a quoted character literal (`'...'`) for `%C`. *)
let scan_quoted_char (ib : Scanning.in_channel) : char =
  skip_ws ib;
  let open_q = Scanning.next_char ib in
  if open_q <> ch_squote then raise (Scan_failure "Scanf: expected opening single quote");
  let b = Buffer.create 4 in
  let c1 = Scanning.next_char ib in
  Buffer.add_char b c1;
  if c1 = ch_bslash then (
    let rec take_until_quote () =
      match Scanning.peek_char ib with
      | Some c when c = ch_squote -> ()
      | None -> raise End_of_file
      | Some _ ->
          Buffer.add_char b (Scanning.next_char ib);
          take_until_quote ()
    in
    take_until_quote ());
  let close_q = Scanning.next_char ib in
  if close_q <> ch_squote then raise (Scan_failure "Scanf: expected closing single quote");
  let dec = unescaped (Buffer.contents b) in
  if String.length dec <> 1 then raise (Scan_failure "Scanf: invalid character literal");
  dec.[0]

(** Parses `%[...]` character class starting right after `[` and scans matching characters from [ib]. *)
let scan_charset (ib : Scanning.in_channel) (fstr : string) (start : int) (max_w : int) :
    int * string =
  let slen = String.length fstr in
  let i = ref start in
  let negated =
    if !i < slen && fstr.[!i] = '^' then (
      incr i;
      true)
    else
      false
  in
  let table = Array.make 256 false in
  if !i < slen && (fstr.[!i] = ']' || fstr.[!i] = '-') then (
    table.(Char.code fstr.[!i]) <- true;
    incr i);
  while !i < slen && fstr.[!i] <> ']' do
    let lo = fstr.[!i] in
    if !i + 2 < slen && fstr.[!i + 1] = '-' && fstr.[!i + 2] <> ']' then (
      let hi = fstr.[!i + 2] in
      for code = Char.code lo to Char.code hi do
        table.(code) <- true
      done;
      i := !i + 3)
    else (
      table.(Char.code lo) <- true;
      incr i)
  done;
  let next_fmt = if !i < slen then !i + 1 else slen in
  let accepts c =
    let m = table.(Char.code c) in
    if negated then not m else m
  in
  let b = Buffer.create 32 in
  let rem = ref max_w in
  let rec take () =
    if !rem > 0 then
      match Scanning.peek_char ib with
      | Some c when accepts c ->
          Buffer.add_char b (Scanning.next_char ib);
          decr rem;
          take ()
      | _ -> ()
  in
  take ();
  (next_fmt, Buffer.contents b)

(** Applies curried [receiver] inside [fn_ref] to scanned value [v] unless [ignored] is set. *)
let apply_arg (fn_ref : Obj.t ref) (ignored : bool) (v : 'x) : unit =
  if not ignored then fn_ref := (Obj.magic !fn_ref : 'x -> Obj.t) v

(** Core scanner stepping through [fstr], feeding extracted values to curried [receiver]. *)
let execute_scan
    (ib : Scanning.in_channel)
    (fstr : string)
    (receiver : Obj.t) : Obj.t =
  let slen = String.length fstr in
  let cur_fn = ref receiver in
  let idx = ref 0 in
  while !idx < slen do
    let fc = fstr.[!idx] in
    if is_ws fc then (
      skip_ws ib;
      incr idx)
    else if fc = '@' then (
      incr idx;
      if !idx < slen then (
        let ac = fstr.[!idx] in
        incr idx;
        if ac = ' ' then skip_ws ib
        else if ac = '@' || ac = '%' then (
          let got = Scanning.next_char ib in
          if got <> ac then raise (Scan_failure "Scanf: literal mismatch"))))
    else if fc <> '%' then (
      let got = Scanning.next_char ib in
      if got <> fc then raise (Scan_failure "Scanf: literal character mismatch");
      incr idx)
    else (
      incr idx;
      let ignored =
        if !idx < slen && fstr.[!idx] = '_' then (
          incr idx;
          true)
        else
          false
      in
      let width = ref (-1 lsr 1) in
      if !idx < slen && fstr.[!idx] >= '0' && fstr.[!idx] <= '9' then (
        let w = ref 0 in
        while !idx < slen && fstr.[!idx] >= '0' && fstr.[!idx] <= '9' do
          w := !w * 10 + (Char.code fstr.[!idx] - 48);
          incr idx
        done;
        width := !w);
      let imod =
        if !idx < slen && (fstr.[!idx] = 'l' || fstr.[!idx] = 'n' || fstr.[!idx] = 'L') then (
          let m = fstr.[!idx] in
          incr idx;
          Some m)
        else
          None
      in
      if !idx < slen then (
        let conv = fstr.[!idx] in
        incr idx;
        match conv with
        | '%' | '@' ->
            let got = Scanning.next_char ib in
            if got <> conv then raise (Scan_failure "Scanf: escaped percent/at mismatch")
        | '!' ->
            skip_ws ib;
            if not (Scanning.end_of_input ib) then
              raise (Scan_failure "Scanf: expected end of input")
        | 'd' | 'i' | 'u' | 'x' | 'X' | 'o' | 'b'
          when Option.is_some imod || conv <> 'b' || true -> (
            (* Note: %B is boolean; %b in OCaml Scanf is binary integer (or boolean in legacy). *)
            let tok = scan_int_token ib !width conv in
            match imod with
            | None -> (
                match Stdlib.int_of_string_opt tok with
                | Some n -> apply_arg cur_fn ignored n
                | None -> raise (Scan_failure "Scanf: integer overflow or syntax error"))
            | Some 'l' -> (
                match Int32.of_string_opt tok with
                | Some n -> apply_arg cur_fn ignored n
                | None -> raise (Scan_failure "Scanf: int32 syntax error"))
            | Some 'L' -> (
                match Int64.of_string_opt tok with
                | Some n -> apply_arg cur_fn ignored n
                | None -> raise (Scan_failure "Scanf: int64 syntax error"))
            | _ -> (
                match Nativeint.of_string_opt tok with
                | Some n -> apply_arg cur_fn ignored n
                | None -> raise (Scan_failure "Scanf: nativeint syntax error")))
        | 'f' | 'F' | 'e' | 'E' | 'g' | 'G' | 'h' | 'H' ->
            let fv = scan_float_token ib !width in
            apply_arg cur_fn ignored fv
        | 'B' -> (
            skip_ws ib;
            let b = Buffer.create 8 in
            let rem = ref (if !width < 5 then !width else 5) in
            let rec rd () =
              if !rem > 0 then
                match Scanning.peek_char ib with
                | Some c when (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ->
                    Buffer.add_char b (Scanning.next_char ib);
                    decr rem;
                    rd ()
                | _ -> ()
            in
            rd ();
            match Buffer.contents b with
            | "true" -> apply_arg cur_fn ignored true
            | "false" -> apply_arg cur_fn ignored false
            | _ -> raise (Scan_failure "Scanf: expected boolean 'true' or 'false'"))
        | 's' ->
            skip_ws ib;
            let b = Buffer.create 32 in
            let rem = ref !width in
            let rec rd () =
              if !rem > 0 then
                match Scanning.peek_char ib with
                | Some c when not (is_ws c) ->
                    Buffer.add_char b (Scanning.next_char ib);
                    decr rem;
                    rd ()
                | _ -> ()
            in
            rd ();
            apply_arg cur_fn ignored (Buffer.contents b)
        | 'S' ->
            let s = scan_quoted_string ib !width in
            apply_arg cur_fn ignored s
        | 'c' ->
            let ch =
              if !width = 0 then
                match Scanning.peek_char ib with
                | Some c -> c
                | None -> raise End_of_file
              else
                Scanning.next_char ib
            in
            apply_arg cur_fn ignored ch
        | 'C' ->
            let ch = scan_quoted_char ib in
            apply_arg cur_fn ignored ch
        | '[' ->
            let next_i, s = scan_charset ib fstr !idx !width in
            idx := next_i;
            apply_arg cur_fn ignored s
        | 'N' | 'n' | 'l' ->
            apply_arg cur_fn ignored (Scanning.count_chars ib)
        | 'r' ->
            let reader : Scanning.in_channel -> Obj.t = Obj.obj !cur_fn in
            let v = reader ib in
            let next_fn : Obj.t -> Obj.t = Obj.obj !cur_fn in
            cur_fn := next_fn v
        | _ -> ()))
  done;
  !cur_fn

(** Counts whether [fstr] contains zero value-producing conversions (`receiver` is not a function, or unit?).
    In OCaml's [scanner] type `('a, ..., 'a -> 'd, 'd) format6 -> 'c`:
    - When format has >= 1 conversion, `'c` is `'a -> 'd`, so the scanner takes `receiver : 'a` and returns `'d`!
    - When format has 0 conversions (`""` or `"hello"`), `'a = 'd`, so `'c` is ALSO `'d -> 'd` (still takes `receiver`!). *)
let kscanf
    (ib : Scanning.in_channel)
    (ef : Scanning.in_channel -> exn -> 'd)
    (fmt : ('a, Scanning.in_channel, 'b, 'c, 'a -> 'd, 'd) CamlinternalFormatBasics.format6) : 'c =
  let fstr = extract_fmt_string fmt in
  (Obj.magic (fun (receiver : 'a) : 'd ->
       try (Obj.obj (execute_scan ib fstr (Obj.repr receiver)) : 'd) with
       | (Scan_failure _ | Failure _ | End_of_file | Invalid_argument _) as exn_val ->
           ef ib exn_val)
    : 'c)

(** [bscanf ib fmt] scans from [ib], re-raising any scan error directly. *)
let bscanf
    (ib : Scanning.in_channel)
    (fmt : ('a, Scanning.in_channel, 'b, 'c, 'a -> 'd, 'd) CamlinternalFormatBasics.format6) : 'c =
  kscanf ib (fun _ exn_val -> raise exn_val) fmt

(** [ksscanf s ef fmt] scans string [s] with error handler [ef]. *)
let ksscanf
    (s : string)
    (ef : Scanning.in_channel -> exn -> 'd)
    (fmt : ('a, Scanning.in_channel, 'b, 'c, 'a -> 'd, 'd) CamlinternalFormatBasics.format6) : 'c =
  kscanf (Scanning.from_string s) ef fmt

(** [sscanf s fmt] scans string [s]. *)
let sscanf
    (s : string)
    (fmt : ('a, Scanning.in_channel, 'b, 'c, 'a -> 'd, 'd) CamlinternalFormatBasics.format6) : 'c =
  bscanf (Scanning.from_string s) fmt

(** [scanf fmt] scans [Scanning.stdin]. *)
let scanf
    (fmt : ('a, Scanning.in_channel, 'b, 'c, 'a -> 'd, 'd) CamlinternalFormatBasics.format6) : 'c =
  bscanf Scanning.stdin fmt

(** [bscanf_opt ib fmt] wraps receiver result in [Some] or returns [None] on scan failure. *)
let bscanf_opt
    (ib : Scanning.in_channel)
    (fmt :
      ('a, Scanning.in_channel, 'b, 'c, 'a -> 'd option, 'd) CamlinternalFormatBasics.format6) :
    'c =
  let fstr = extract_fmt_string fmt in
  (Obj.magic (fun (receiver : 'a) : 'd option ->
       try Some (Obj.obj (execute_scan ib fstr (Obj.repr receiver)) : 'd) with
       | Scan_failure _ | Failure _ | End_of_file | Invalid_argument _ -> None)
    : 'c)

(** [sscanf_opt s fmt] scans string [s] into [Some _] or [None]. *)
let sscanf_opt
    (s : string)
    (fmt :
      ('a, Scanning.in_channel, 'b, 'c, 'a -> 'd option, 'd) CamlinternalFormatBasics.format6) :
    'c =
  bscanf_opt (Scanning.from_string s) fmt

(** [scanf_opt fmt] scans [Scanning.stdin] into [Some _] or [None]. *)
let scanf_opt
    (fmt :
      ('a, Scanning.in_channel, 'b, 'c, 'a -> 'd option, 'd) CamlinternalFormatBasics.format6) :
    'c =
  bscanf_opt Scanning.stdin fmt
