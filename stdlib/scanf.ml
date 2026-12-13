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
    mutable line_count : int;
    mutable token_count : int;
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

  (** Advances past the currently peeked character in [ib], updating [char_count] and [line_count]. *)
  let junk_char (ib_h : in_channel) : unit =
    let ib = of_ib ib_h in
    if not ib.has_peeked then refill ib;
    match ib.curr_char with
    | None -> ()
    | Some c ->
        ib.char_count <- ib.char_count + 1;
        if c = ch_lf then ib.line_count <- ib.line_count + 1;
        ib.curr_char <- None;
        ib.has_peeked <- false

  (** Reads and consumes one character from [ib] or raises [End_of_file]. *)
  let next_char (ib : in_channel) : char =
    match peek_char ib with
    | None -> raise End_of_file
    | Some c ->
        junk_char ib;
        c

  (** Returns current consumed character count of [ib] (`%n`). *)
  let count_chars (ib : in_channel) : int = (of_ib ib).char_count

  (** Returns current newline count of [ib] (`%l`). *)
  let count_lines (ib : in_channel) : int = (of_ib ib).line_count

  (** Returns current scanned token count of [ib] (`%N` / `%L`). *)
  let count_tokens (ib : in_channel) : int = (of_ib ib).token_count

  (** Increments the scanned token counter on [ib]. *)
  let incr_tokens (ib : in_channel) : unit =
    let r = of_ib ib in
    r.token_count <- r.token_count + 1

  (** Allocates a fresh [in_channel_repr] around [src] and [src_name]. *)
  let make_ib (src : source) (src_name : string) : in_channel =
    to_ib
      {
        src;
        src_name;
        curr_char = None;
        has_peeked = false;
        at_eof = false;
        char_count = 0;
        line_count = 0;
        token_count = 0;
        closed = false;
      }

  (** [from_string s] builds an in-memory scanning buffer over [s]. *)
  let from_string (s : string) : in_channel =
    make_ib (Src_string (s, ref 0)) "unnamed character string"

  (** [from_function fn] builds a scanning buffer backed by [fn]. *)
  let from_function (fn : unit -> char) : in_channel =
    make_ib (Src_fn fn) "unnamed function"

  (** [from_channel ic] wraps [Stdlib.in_channel] [ic]. *)
  let from_channel (ic : Stdlib.in_channel) : in_channel =
    make_ib (Src_chan (ic, false)) "unnamed pervasives input channel"

  (** Helper opening [fname] with [flags]. *)
  let open_file_gen (fname : file_name) (flags : Stdlib.open_flag list) : in_channel =
    let fd = sys_open fname flags 0 in
    let ic = open_fd_in fd in
    make_ib (Src_chan (ic, true)) fname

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
  let stdin : in_channel = make_ib (Src_chan (open_fd_in 0, false)) "-"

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

(** Reads a non-greedy integer token up to [max_w] chars according to [conv]. *)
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
  let digits = ref 0 in
  let consume_digits (pred : char -> bool) : unit =
    let rec loop () =
      if !rem > 0 then
        match Scanning.peek_char ib with
        | Some c when pred c ->
            if c <> '_' then incr digits;
            take_one ();
            loop ()
        | _ -> ()
    in
    loop ()
  in
  if conv = 'i' then (
    match Scanning.peek_char ib with
    | Some '0' when !rem > 0 -> (
        take_one ();
        incr digits;
        if !rem > 0 then
          match Scanning.peek_char ib with
          | Some ('x' | 'X') ->
              take_one ();
              digits := 0;
              consume_digits (fun c -> hex_val c >= 0 || c = '_')
          | Some ('o' | 'O') ->
              take_one ();
              digits := 0;
              consume_digits (fun c -> (c >= '0' && c <= '7') || c = '_')
          | Some ('b' | 'B') ->
              take_one ();
              digits := 0;
              consume_digits (fun c -> c = '0' || c = '1' || c = '_')
          | _ -> consume_digits (fun c -> (c >= '0' && c <= '9') || c = '_'))
    | _ -> consume_digits (fun c -> (c >= '0' && c <= '9') || c = '_'))
  else (
    let pred =
      match conv with
      | 'x' | 'X' -> fun c -> hex_val c >= 0 || c = '_'
      | 'o' -> fun c -> (c >= '0' && c <= '7') || c = '_'
      | 'b' -> fun c -> c = '0' || c = '1' || c = '_'
      | _ -> fun c -> (c >= '0' && c <= '9') || c = '_'
    in
    (* Allow optional 0x / 0o / 0b prefix on %x / %o / %b when present. *)
    (match (conv, Scanning.peek_char ib) with
    | (('x' | 'X' | 'o' | 'b'), Some '0') when !rem > 0 -> (
        take_one ();
        incr digits;
        match (conv, Scanning.peek_char ib) with
        | (('x' | 'X'), Some ('x' | 'X'))
        | ('o', Some ('o' | 'O'))
        | ('b', Some ('b' | 'B'))
          when !rem > 0 ->
            take_one ();
            digits := 0
        | _ -> ())
    | _ -> ());
    consume_digits pred);
  if !digits = 0 then raise (Scan_failure "Scanf: invalid integer token");
  let raw = Buffer.contents b in
  let prefix =
    match conv with
    | 'x' | 'X' -> "0x"
    | 'o' -> "0o"
    | 'b' -> "0b"
    | _ -> ""
  in
  if String.length prefix = 0 then
    raw
  else
    let sign_ofs =
      if String.length raw > 0 && (raw.[0] = '+' || raw.[0] = '-') then 1 else 0
    in
    let has_base_pfx =
      String.length raw >= sign_ofs + 2
      && raw.[sign_ofs] = '0'
      &&
      match raw.[sign_ofs + 1] with
      | 'x' | 'X' | 'o' | 'O' | 'b' | 'B' -> true
      | _ -> false
    in
    if has_base_pfx then
      raw
    else if sign_ofs = 1 then
      String.sub raw 0 1 ^ prefix ^ String.sub raw 1 (String.length raw - 1)
    else
      prefix ^ raw

(** Converts ASCII uppercase letter [c] to lowercase. *)
let ascii_lower (c : char) : char =
  if c >= 'A' && c <= 'Z' then Char.chr (Char.code c + 32) else c

(** Reads a non-greedy floating-point token up to [max_w] characters from [ib]
    (stopping cleanly before trailing unit letters such as `"km"` in `"3.14km"`). *)
let scan_float_token (ib : Scanning.in_channel) (max_w : int) : float =
  skip_ws ib;
  if Scanning.end_of_input ib then raise End_of_file;
  let b = Buffer.create 24 in
  let rem = ref max_w in
  let take_one () =
    let c = Scanning.next_char ib in
    Buffer.add_char b c;
    decr rem
  in
  let take_matching_word (word : string) : unit =
    let wlen = String.length word in
    let i = ref 0 in
    while
      !i < wlen
      && !rem > 0
      &&
      match Scanning.peek_char ib with
      | Some c -> ascii_lower c = word.[!i]
      | None -> false
    do
      take_one ();
      incr i
    done
  in
  let consume_while (pred : char -> bool) : int =
    let count = ref 0 in
    let rec loop () =
      if !rem > 0 then
        match Scanning.peek_char ib with
        | Some c when pred c ->
            if c <> '_' then incr count;
            take_one ();
            loop ()
        | _ -> ()
    in
    loop ();
    !count
  in
  let is_dec_or_us c = (c >= '0' && c <= '9') || c = '_' in
  let is_hex_or_us c = hex_val c >= 0 || c = '_' in
  (match Scanning.peek_char ib with
  | Some ('+' | '-') when !rem > 0 -> take_one ()
  | _ -> ());
  (match Scanning.peek_char ib with
  | Some ('n' | 'N') when !rem > 0 -> take_matching_word "nan"
  | Some ('i' | 'I') when !rem > 0 ->
      take_matching_word "inf";
      (match Scanning.peek_char ib with
      | Some ('i' | 'I') when !rem > 0 -> take_matching_word "inity"
      | _ -> ())
  | Some '0' when !rem > 0 -> (
      take_one ();
      match Scanning.peek_char ib with
      | Some ('x' | 'X') when !rem > 0 -> (
          take_one ();
          let d1 = consume_while is_hex_or_us in
          let d2 =
            match Scanning.peek_char ib with
            | Some '.' when !rem > 0 ->
                take_one ();
                consume_while is_hex_or_us
            | _ -> 0
          in
          if d1 + d2 > 0 then
            match Scanning.peek_char ib with
            | Some ('p' | 'P') when !rem > 0 ->
                take_one ();
                (match Scanning.peek_char ib with
                | Some ('+' | '-') when !rem > 0 -> take_one ()
                | _ -> ());
                ignore (consume_while is_dec_or_us)
            | _ -> ())
      | _ -> (
          let _ = consume_while is_dec_or_us in
          (match Scanning.peek_char ib with
          | Some '.' when !rem > 0 ->
              take_one ();
              ignore (consume_while is_dec_or_us)
          | _ -> ());
          match Scanning.peek_char ib with
          | Some ('e' | 'E') when !rem > 0 ->
              take_one ();
              (match Scanning.peek_char ib with
              | Some ('+' | '-') when !rem > 0 -> take_one ()
              | _ -> ());
              ignore (consume_while is_dec_or_us)
          | _ -> ()))
  | _ -> (
      let d1 = consume_while is_dec_or_us in
      let d2 =
        match Scanning.peek_char ib with
        | Some '.' when !rem > 0 ->
            take_one ();
            consume_while is_dec_or_us
        | _ -> 0
      in
      if d1 + d2 > 0 then
        match Scanning.peek_char ib with
        | Some ('e' | 'E') when !rem > 0 ->
            take_one ();
            (match Scanning.peek_char ib with
            | Some ('+' | '-') when !rem > 0 -> take_one ()
            | _ -> ());
            ignore (consume_while is_dec_or_us)
        | _ -> ()));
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

(** Tests whether [c] is an integer conversion character following `l`, `n`, or `L` modifiers. *)
let is_boxed_int_subconv (c : char) : bool =
  c = 'd' || c = 'i' || c = 'u' || c = 'x' || c = 'X' || c = 'o' || c = 'b'

(** Scans a boolean literal (`"true"` or `"false"`) up to [max_w] characters from [ib]. *)
let scan_bool_token (ib : Scanning.in_channel) (max_w : int) : bool =
  skip_ws ib;
  if Scanning.end_of_input ib then raise End_of_file;
  match Scanning.peek_char ib with
  | Some 't' ->
      let word = "true" in
      let limit = if max_w < 4 then max_w else 4 in
      if limit < 4 then raise (Scan_failure "Scanf: truncated boolean 'true'");
      for i = 0 to 3 do
        let c = Scanning.next_char ib in
        if c <> word.[i] then raise (Scan_failure "Scanf: expected boolean 'true'")
      done;
      true
  | Some 'f' ->
      let word = "false" in
      let limit = if max_w < 5 then max_w else 5 in
      if limit < 5 then raise (Scan_failure "Scanf: truncated boolean 'false'");
      for i = 0 to 4 do
        let c = Scanning.next_char ib in
        if c <> word.[i] then raise (Scan_failure "Scanf: expected boolean 'false'")
      done;
      false
  | _ -> raise (Scan_failure "Scanf: expected boolean 'true' or 'false'")

(** Counts the number of `%r` custom-reader arguments required by [fstr] prior to [receiver]. *)
let count_custom_readers (fstr : string) : int =
  let slen = String.length fstr in
  let count = ref 0 in
  let idx = ref 0 in
  while !idx < slen do
    let fc = fstr.[!idx] in
    if fc = '@' then
      idx := (if !idx + 1 < slen then !idx + 2 else slen)
    else if fc <> '%' then
      incr idx
    else (
      incr idx;
      if !idx < slen && fstr.[!idx] = '_' then incr idx;
      while
        !idx < slen
        &&
        match fstr.[!idx] with
        | '#' | '+' | '-' | ' ' | '0' -> true
        | _ -> false
      do
        incr idx
      done;
      while !idx < slen && fstr.[!idx] >= '0' && fstr.[!idx] <= '9' do
        incr idx
      done;
      if !idx < slen && fstr.[!idx] = '.' then (
        incr idx;
        while !idx < slen && fstr.[!idx] >= '0' && fstr.[!idx] <= '9' do
          incr idx
        done);
      if
        !idx + 1 < slen
        && (fstr.[!idx] = 'l' || fstr.[!idx] = 'n' || fstr.[!idx] = 'L')
        && is_boxed_int_subconv fstr.[!idx + 1]
      then
        idx := !idx + 2
      else if !idx < slen then (
        let conv = fstr.[!idx] in
        incr idx;
        if conv = 'r' then
          incr count
        else if conv = '[' then (
          if !idx < slen && fstr.[!idx] = '^' then incr idx;
          if !idx < slen && (fstr.[!idx] = ']' || fstr.[!idx] = '-') then incr idx;
          while !idx < slen && fstr.[!idx] <> ']' do
            incr idx
          done;
          if !idx < slen then incr idx)))
  done;
  !count

(** Applies curried [receiver] inside [fn_ref] to scanned value [v] unless [ignored] is set. *)
let apply_arg (fn_ref : Obj.t ref) (ignored : bool) (v : 'x) : unit =
  if not ignored then fn_ref := (Obj.magic !fn_ref : 'x -> Obj.t) v

(** Core scanner stepping through [fstr], feeding extracted values to curried [receiver]. *)
let execute_scan
    (ib : Scanning.in_channel)
    (fstr : string)
    (readers : (Scanning.in_channel -> Obj.t) array)
    (receiver : Obj.t) : Obj.t =
  let slen = String.length fstr in
  let cur_fn = ref receiver in
  let reader_idx = ref 0 in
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
      let int_bin_flag = ref false in
      while
        !idx < slen
        &&
        match fstr.[!idx] with
        | '#' | '+' | ' ' | '0' ->
            int_bin_flag := true;
            true
        | '-' -> true
        | _ -> false
      do
        incr idx
      done;
      let width = ref (-1 lsr 1) in
      if !idx < slen && fstr.[!idx] >= '0' && fstr.[!idx] <= '9' then (
        let w = ref 0 in
        while !idx < slen && fstr.[!idx] >= '0' && fstr.[!idx] <= '9' do
          w := !w * 10 + (Char.code fstr.[!idx] - 48);
          incr idx
        done;
        width := !w);
      if !idx < slen && fstr.[!idx] = '.' then (
        incr idx;
        while !idx < slen && fstr.[!idx] >= '0' && fstr.[!idx] <= '9' do
          incr idx
        done);
      let imod =
        if
          !idx + 1 < slen
          && (fstr.[!idx] = 'l' || fstr.[!idx] = 'n' || fstr.[!idx] = 'L')
          && is_boxed_int_subconv fstr.[!idx + 1]
        then (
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
        | 'B' ->
            let bv = scan_bool_token ib !width in
            Scanning.incr_tokens ib;
            apply_arg cur_fn ignored bv
        | 'b' when Option.is_none imod && not !int_bin_flag ->
            let bv = scan_bool_token ib !width in
            Scanning.incr_tokens ib;
            apply_arg cur_fn ignored bv
        | 'd' | 'i' | 'u' | 'x' | 'X' | 'o' | 'b' -> (
            let tok = scan_int_token ib !width conv in
            Scanning.incr_tokens ib;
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
            Scanning.incr_tokens ib;
            apply_arg cur_fn ignored fv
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
            Scanning.incr_tokens ib;
            apply_arg cur_fn ignored (Buffer.contents b)
        | 'S' ->
            let s = scan_quoted_string ib !width in
            Scanning.incr_tokens ib;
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
            Scanning.incr_tokens ib;
            apply_arg cur_fn ignored ch
        | 'C' ->
            let ch = scan_quoted_char ib in
            Scanning.incr_tokens ib;
            apply_arg cur_fn ignored ch
        | '[' ->
            let next_i, s = scan_charset ib fstr !idx !width in
            idx := next_i;
            Scanning.incr_tokens ib;
            apply_arg cur_fn ignored s
        | 'l' -> apply_arg cur_fn ignored (Scanning.count_lines ib)
        | 'n' -> apply_arg cur_fn ignored (Scanning.count_chars ib)
        | 'N' | 'L' -> apply_arg cur_fn ignored (Scanning.count_tokens ib)
        | 'r' ->
            if !reader_idx >= Array.length readers then
              raise (Scan_failure "Scanf: missing custom reader argument");
            let reader = readers.(!reader_idx) in
            incr reader_idx;
            let v = reader ib in
            Scanning.incr_tokens ib;
            apply_arg cur_fn ignored v
        | _ -> ()))
  done;
  !cur_fn

(** Curries [rem] `%r` custom-reader arguments before accepting [receiver] and invoking [run_fn]. *)
let rec curry_readers_then_receiver
    (rem : int)
    (rev_readers : (Scanning.in_channel -> Obj.t) list)
    (run_fn : (Scanning.in_channel -> Obj.t) array -> Obj.t -> Obj.t) : Obj.t =
  if rem <= 0 then
    let readers_arr = Array.of_list (List.rev rev_readers) in
    Obj.repr (fun (receiver : Obj.t) -> run_fn readers_arr receiver)
  else
    Obj.repr (fun (rdr : Scanning.in_channel -> Obj.t) ->
        curry_readers_then_receiver (rem - 1) (rdr :: rev_readers) run_fn)

(** [kscanf ib ef fmt] scans from [ib] after currying any `%r` readers and [receiver]. *)
let kscanf
    (ib : Scanning.in_channel)
    (ef : Scanning.in_channel -> exn -> 'd)
    (fmt : ('a, Scanning.in_channel, 'b, 'c, 'a -> 'd, 'd) CamlinternalFormatBasics.format6) : 'c =
  let fstr = extract_fmt_string fmt in
  let n_readers = count_custom_readers fstr in
  (Obj.magic
     (curry_readers_then_receiver n_readers [] (fun readers_arr receiver ->
          try execute_scan ib fstr readers_arr receiver with
          | (Scan_failure _ | Failure _ | End_of_file | Invalid_argument _) as exn_val ->
              Obj.repr (ef ib exn_val)))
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
  let n_readers = count_custom_readers fstr in
  (Obj.magic
     (curry_readers_then_receiver n_readers [] (fun readers_arr receiver ->
          match execute_scan ib fstr readers_arr receiver with
          | v -> Obj.repr (Some (Obj.obj v : 'd))
          | exception (Scan_failure _ | Failure _ | End_of_file | Invalid_argument _) ->
              Obj.repr (None : 'd option)))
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
