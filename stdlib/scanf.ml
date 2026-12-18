(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Scanf] — buffered lookahead [Scanning]
    channels, escape decoding, {!format_from_string}, and pure typed GADT format-directed
    value extraction supporting `%r`, `%n`/`%l`/`%N`/`%L`, `%[...]`, `%{...%}`, and `%(...%)`. *)

open CamlinternalFormatBasics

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

(** Opens an OS file descriptor as a buffered [Stdlib.in_channel]. *)
external open_fd_in : int -> Stdlib.in_channel = "caml_ml_open_descriptor_in"

(** Reads one byte (`0..255`) from an [in_channel] or raises [End_of_file]. *)
external raw_input_char : Stdlib.in_channel -> char = "caml_ml_input_char"

(** Closes an [in_channel]. *)
external raw_close_in : Stdlib.in_channel -> unit = "caml_ml_close_channel"

(** Opens an OS file descriptor (`path`, `flags`, `perm`). *)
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
  type in_channel = {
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

  (** Deprecated alias for [in_channel]. *)
  type scanbuf = in_channel

  (** File path alias. *)
  type file_name = string

  (** Pulls one raw character from [ib.src] or marks [ib.at_eof <- true]. *)
  let refill (ib : in_channel) : unit =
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
  let peek_char (ib : in_channel) : char option =
    if not ib.has_peeked then refill ib;
    ib.curr_char

  (** Advances past the currently peeked character in [ib], updating [char_count] and [line_count]. *)
  let junk_char (ib : in_channel) : unit =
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
  let count_chars (ib : in_channel) : int = ib.char_count

  (** Returns current newline count of [ib] (`%l`). *)
  let count_lines (ib : in_channel) : int = ib.line_count

  (** Returns current scanned token count of [ib] (`%N` / `%L`). *)
  let count_tokens (ib : in_channel) : int = ib.token_count

  (** Increments the scanned token counter on [ib]. *)
  let incr_tokens (ib : in_channel) : unit = ib.token_count <- ib.token_count + 1

  (** Allocates a fresh [in_channel] around [src] and [src_name]. *)
  let make_ib (src : source) (src_name : string) : in_channel =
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
  let close_in (ib : in_channel) : unit =
    if not ib.closed then (
      ib.closed <- true;
      match ib.src with
      | Src_chan (ic, _) -> raw_close_in ic
      | Src_string _ | Src_fn _ -> ())

  (** Shared [stdin] scanning buffer backed by {!Stdlib.stdin}. *)
  let stdin : in_channel = make_ib (Src_chan (Stdlib.stdin, false)) "-"

  (** [end_of_input ib] peeks ahead and returns [true] iff no characters remain. *)
  let end_of_input (ib : in_channel) : bool = Option.is_none (peek_char ib)

  (** [beginning_of_input ib] returns `ib.char_count = 0`. *)
  let beginning_of_input (ib : in_channel) : bool = ib.char_count = 0

  (** [name_of_input ib] returns [ib.src_name]. *)
  let name_of_input (ib : in_channel) : string = ib.src_name
end

(** Type of format-directed scanners. *)
type ('a, 'b, 'c, 'd) scanner =
  ('a, Scanning.in_channel, 'b, 'c, 'a -> 'd, 'd) format6 -> 'c

(** Type of optional non-raising scanners. *)
type ('a, 'b, 'c, 'd) scanner_opt =
  ('a, Scanning.in_channel, 'b, 'c, 'a -> 'd option, 'd) format6 -> 'c

(** Default unbounded token width (`max_int`). *)
let max_scan_width : int = -1 lsr 1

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

(** [unescaped s] decodes OCaml escape sequences inside [s] or raises {!Scan_failure}. *)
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
      else raise (Scan_failure "Scanf.unescaped: unknown escape character"))
  done;
  Buffer.contents b

(** [format_from_string str witness] parses runtime format string [str] against [witness],
    raising {!Scan_failure} on syntax or type mismatch. *)
let format_from_string
    (str : string)
    (witness : ('a, 'b, 'c, 'd, 'e, 'f) format6) : ('a, 'b, 'c, 'd, 'e, 'f) format6 =
  try CamlinternalFormat.format_of_string_format str witness
  with Failure msg -> raise (Scan_failure msg)

(** Maps {!int_conv} to canonical scan character (`'d'`, `'i'`, `'u'`, `'x'`, `'o'`, `'b'`). *)
let conv_char_of_int_conv (ic : int_conv) : char =
  match ic with
  | Int_d | Int_pd | Int_sd -> 'd'
  | Int_i | Int_pi | Int_si -> 'i'
  | Int_u -> 'u'
  | Int_x | Int_Cx | Int_X | Int_CX -> 'x'
  | Int_o | Int_Co -> 'o'
  | Int_b | Int_Cb -> 'b'

(** Extracts static scan width from `pad_option` (`None` -> {!max_scan_width}). *)
let width_of_pad_opt (p : pad_option) : int =
  match p with None -> max_scan_width | Some w -> w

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
    match conv with 'x' | 'X' -> "0x" | 'o' -> "0o" | 'b' -> "0b" | _ -> ""
  in
  if String.length prefix = 0 then raw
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
    if has_base_pfx then raw
    else if sign_ofs = 1 then
      String.sub raw 0 1 ^ prefix ^ String.sub raw 1 (String.length raw - 1)
    else prefix ^ raw

(** Converts ASCII uppercase letter [c] to lowercase. *)
let ascii_lower (c : char) : char =
  if c >= 'A' && c <= 'Z' then Char.chr (Char.code c + 32) else c

(** Reads a non-greedy floating-point token up to [max_w] characters from [ib]. *)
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

(** Reads a delimited quoted string (`"..."`) for `%S`, `%{...%}`, and `%(...%)`. *)
let scan_quoted_string (ib : Scanning.in_channel) (max_w : int) : string =
  skip_ws ib;
  let first = Scanning.next_char ib in
  if first <> ch_dquote then raise (Scan_failure "Scanf: expected opening double quote");
  let b = Buffer.create 32 in
  let rem = ref max_w in
  let rec loop () =
    let c = Scanning.next_char ib in
    if c = ch_dquote then unescaped (Buffer.contents b)
    else if !rem <= 0 then raise (Scan_failure "Scanf: unterminated quoted string")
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

(** Scans characters matching 32-byte `char_set` bitmap [bitmap] up to [max_w] chars from [ib]. *)
let scan_bitmap_charset (ib : Scanning.in_channel) (max_w : int) (bitmap : string) : string =
  let bm_len = String.length bitmap in
  let accepts (c : char) : bool =
    let code = Char.code c in
    let byte_i = code lsr 3 in
    if byte_i >= bm_len then false
    else ((Char.code bitmap.[byte_i] lsr (code land 7)) land 1) <> 0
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
  Buffer.contents b

(** Scans a boolean literal (`"true"` or `"false"`) up to [max_w] characters from [ib]. *)
let scan_bool_token (ib : Scanning.in_channel) (max_w : int) : bool =
  skip_ws ib;
  if Scanning.end_of_input ib then raise End_of_file;
  match Scanning.peek_char ib with
  | Some 't' ->
      if max_w < 4 then raise (Scan_failure "Scanf: truncated boolean 'true'");
      let word = "true" in
      for i = 0 to 3 do
        if Scanning.next_char ib <> word.[i] then
          raise (Scan_failure "Scanf: expected boolean 'true'")
      done;
      true
  | Some 'f' ->
      if max_w < 5 then raise (Scan_failure "Scanf: truncated boolean 'false'");
      let word = "false" in
      for i = 0 to 4 do
        if Scanning.next_char ib <> word.[i] then
          raise (Scan_failure "Scanf: expected boolean 'false'")
      done;
      false
  | _ -> raise (Scan_failure "Scanf: expected boolean 'true' or 'false'")

(** Scans an unquoted `%s` token up to [max_w] chars, stopping at [stop_opt] or whitespace. *)
let scan_plain_string (ib : Scanning.in_channel) (max_w : int) (stop_opt : char option) : string =
  (match stop_opt with None -> skip_ws ib | Some _ -> ());
  let b = Buffer.create 32 in
  let rem = ref max_w in
  let stop_pred (c : char) : bool =
    match stop_opt with Some sc -> c = sc | None -> is_ws c
  in
  let rec rd () =
    if !rem > 0 then
      match Scanning.peek_char ib with
      | Some c when not (stop_pred c) ->
          Buffer.add_char b (Scanning.next_char ib);
          decr rem;
          rd ()
      | _ -> ()
  in
  rd ();
  Buffer.contents b

(** Matches literal character [ch] against [ib] (whitespace skips zero or more whitespace chars). *)
let match_literal_char (ib : Scanning.in_channel) (ch : char) : unit =
  if is_ws ch then skip_ws ib
  else
    let got = Scanning.next_char ib in
    if got <> ch then raise (Scan_failure "Scanf: literal character mismatch")

(** Matches literal string [lit] character-by-character against [ib]. *)
let match_literal_string (ib : Scanning.in_channel) (lit : string) : unit =
  let n = String.length lit in
  for i = 0 to n - 1 do
    match_literal_char ib lit.[i]
  done

(** Reads current counter value selected by [cnt] from [ib]. *)
let read_counter (ib : Scanning.in_channel) (cnt : counter) : int =
  match cnt with
  | Line_counter -> Scanning.count_lines ib
  | Char_counter -> Scanning.count_chars ib
  | Token_counter -> Scanning.count_tokens ib

(** Heterogeneous GADT list of pre-supplied `%r` custom reader callbacks. *)
type ('d, 'e) readers =
  | Nil_readers : ('e, 'e) readers
  | Cons_reader :
      (Scanning.in_channel -> 'x) * ('d1, 'e) readers ->
      ((Scanning.in_channel -> 'x) -> 'd1, 'e) readers

(** Appends two heterogeneous {!readers} GADT lists. *)
let rec concat_readers :
    type d m e. (d, m) readers -> (m, e) readers -> (d, e) readers =
 fun r1 r2 ->
  match r1 with
  | Nil_readers -> r2
  | Cons_reader (fn, tl) -> Cons_reader (fn, concat_readers tl r2)

(** Curries all `%r` custom reader arguments required by relational witness [rel]. *)
let rec take_fmtty_rel_readers :
    type g1 b1 c1 j1 d1 a1 g2 c2 j2 d2 a2.
    ((j2, d2) readers -> d2) ->
    (g1, b1, c1, j1, d1, a1, g2, Scanning.in_channel, c2, j2, d2, a2) fmtty_rel ->
    j2 =
 fun k rel ->
  match rel with
  | End_of_fmtty -> k Nil_readers
  | Reader_ty rest ->
      fun rdr -> take_fmtty_rel_readers (fun tl -> k (Cons_reader (rdr, tl))) rest
  | Ignored_reader_ty rest ->
      fun rdr -> take_fmtty_rel_readers (fun tl -> k (Cons_reader (rdr, tl))) rest
  | Format_subst_ty (_ty1, ty2, rest) ->
      take_fmtty_rel_readers
        (fun r1 -> take_fmtty_rel_readers (fun r2 -> k (concat_readers r1 r2)) rest)
        ty2
  | Char_ty rest -> take_fmtty_rel_readers k rest
  | String_ty rest -> take_fmtty_rel_readers k rest
  | Int_ty rest -> take_fmtty_rel_readers k rest
  | Int32_ty rest -> take_fmtty_rel_readers k rest
  | Nativeint_ty rest -> take_fmtty_rel_readers k rest
  | Int64_ty rest -> take_fmtty_rel_readers k rest
  | Float_ty rest -> take_fmtty_rel_readers k rest
  | Bool_ty rest -> take_fmtty_rel_readers k rest
  | Format_arg_ty (_, rest) -> take_fmtty_rel_readers k rest
  | Alpha_ty rest -> take_fmtty_rel_readers k rest
  | Theta_ty rest -> take_fmtty_rel_readers k rest
  | Any_ty rest -> take_fmtty_rel_readers k rest

(** Curries all `%r` custom reader arguments required by [fmt] before invoking [k]. *)
let rec take_format_readers :
    type a c d e f.
    ((d, e) readers -> e) -> (a, Scanning.in_channel, c, d, e, f) fmt -> d =
 fun k fmt ->
  match fmt with
  | End_of_format -> k Nil_readers
  | Reader rest ->
      fun rdr -> take_format_readers (fun tl -> k (Cons_reader (rdr, tl))) rest
  | Format_subst (_pad, fmtty_rel, rest) ->
      take_fmtty_rel_readers
        (fun r1 -> take_format_readers (fun r2 -> k (concat_readers r1 r2)) rest)
        fmtty_rel
  | Formatting_gen (Open_tag (Format (hf, _)), rest) ->
      take_format_readers
        (fun r1 -> take_format_readers (fun r2 -> k (concat_readers r1 r2)) rest)
        hf
  | Formatting_gen (Open_box (Format (hf, _)), rest) ->
      take_format_readers
        (fun r1 -> take_format_readers (fun r2 -> k (concat_readers r1 r2)) rest)
        hf
  | Ignored_param (ign, rest) -> take_ignored_readers k ign rest
  | Char rest -> take_format_readers k rest
  | Caml_char rest -> take_format_readers k rest
  | String (_, rest) -> take_format_readers k rest
  | Caml_string (_, rest) -> take_format_readers k rest
  | Int (_, _, _, rest) -> take_format_readers k rest
  | Int32 (_, _, _, rest) -> take_format_readers k rest
  | Nativeint (_, _, _, rest) -> take_format_readers k rest
  | Int64 (_, _, _, rest) -> take_format_readers k rest
  | Float (_, _, _, rest) -> take_format_readers k rest
  | Bool (_, rest) -> take_format_readers k rest
  | Flush rest -> take_format_readers k rest
  | String_literal (_, rest) -> take_format_readers k rest
  | Char_literal (_, rest) -> take_format_readers k rest
  | Format_arg (_, _, rest) -> take_format_readers k rest
  | Alpha rest -> take_format_readers k rest
  | Theta rest -> take_format_readers k rest
  | Formatting_lit (_, rest) -> take_format_readers k rest
  | Scan_char_set (_, _, rest) -> take_format_readers k rest
  | Scan_get_counter (_, rest) -> take_format_readers k rest
  | Scan_next_char rest -> take_format_readers k rest
  | Custom (_, _, rest) -> take_format_readers k rest

(** Helper currying `%_r` or `%_(...%)` readers inside {!take_format_readers}. *)
and take_ignored_readers :
    type a c d y x e f.
    ((d, e) readers -> e) ->
    (a, Scanning.in_channel, c, d, y, x) ignored ->
    (x, Scanning.in_channel, c, y, e, f) fmt ->
    d =
 fun k ign rest ->
  match ign with
  | Ignored_reader ->
      fun rdr -> take_format_readers (fun tl -> k (Cons_reader (rdr, tl))) rest
  | Ignored_format_subst (_pad, sub_ty) ->
      take_fmtty_rel_readers
        (fun r1 -> take_format_readers (fun r2 -> k (concat_readers r1 r2)) rest)
        sub_ty
  | Ignored_char -> take_format_readers k rest
  | Ignored_caml_char -> take_format_readers k rest
  | Ignored_string _ -> take_format_readers k rest
  | Ignored_caml_string _ -> take_format_readers k rest
  | Ignored_int _ -> take_format_readers k rest
  | Ignored_int32 _ -> take_format_readers k rest
  | Ignored_nativeint _ -> take_format_readers k rest
  | Ignored_int64 _ -> take_format_readers k rest
  | Ignored_float _ -> take_format_readers k rest
  | Ignored_bool _ -> take_format_readers k rest
  | Ignored_format_arg _ -> take_format_readers k rest
  | Ignored_scan_char_set _ -> take_format_readers k rest
  | Ignored_scan_get_counter _ -> take_format_readers k rest
  | Ignored_scan_next_char -> take_format_readers k rest

(** Extracts static field width from [pad], rejecting `%*` [Arg_padding] in [Scanf]. *)
let extract_scan_padding : type x y. (x, y) padding -> x -> int * y =
 fun pad fn ->
  match pad with
  | No_padding -> (max_scan_width, fn)
  | Lit_padding (_, w) -> (w, fn)
  | Arg_padding _ -> invalid_arg "Scanf: bad conversion %* (dynamic width unsupported)"

(** Validates that [prec] is not `%.*` [Arg_precision] in [Scanf]. *)
let reject_arg_precision : type x y. (x, y) precision -> x -> y =
 fun prec fn ->
  match prec with
  | No_precision -> fn
  | Lit_precision _ -> fn
  | Arg_precision -> invalid_arg "Scanf: bad conversion %.* (dynamic precision unsupported)"

(** Parses a scanned integer token string into native [int] or raises {!Scan_failure}. *)
let parse_int_tok (tok : string) : int =
  match Stdlib.int_of_string_opt tok with
  | Some n -> n
  | None -> raise (Scan_failure "Scanf: integer overflow or syntax error")

(** Parses a scanned integer token string into [int32] or raises {!Scan_failure}. *)
let parse_int32_tok (tok : string) : int32 =
  match Int32.of_string_opt tok with
  | Some n -> n
  | None -> raise (Scan_failure "Scanf: int32 syntax error")

(** Parses a scanned integer token string into [nativeint] or raises {!Scan_failure}. *)
let parse_nativeint_tok (tok : string) : nativeint =
  match Nativeint.of_string_opt tok with
  | Some n -> n
  | None -> raise (Scan_failure "Scanf: nativeint syntax error")

(** Parses a scanned integer token string into [int64] or raises {!Scan_failure}. *)
let parse_int64_tok (tok : string) : int64 =
  match Int64.of_string_opt tok with
  | Some n -> n
  | None -> raise (Scan_failure "Scanf: int64 syntax error")

(** Typed GADT format-directed scanner stepping through [fmt] and applying [receiver] to tokens. *)
let rec make_scanner :
    type a c d e f.
    Scanning.in_channel ->
    a ->
    (d, e) readers ->
    (a, Scanning.in_channel, c, d, e, f) fmt ->
    f =
 fun ib receiver readers fmt ->
  match fmt with
  | End_of_format -> receiver
  | Char rest ->
      let c = Scanning.next_char ib in
      Scanning.incr_tokens ib;
      make_scanner ib (receiver c) readers rest
  | Scan_next_char rest ->
      let c =
        match Scanning.peek_char ib with Some ch -> ch | None -> raise End_of_file
      in
      Scanning.incr_tokens ib;
      make_scanner ib (receiver c) readers rest
  | Caml_char rest ->
      let c = scan_quoted_char ib in
      Scanning.incr_tokens ib;
      make_scanner ib (receiver c) readers rest
  | String (pad, Formatting_lit (Scan_indic stop_ch, rest2)) ->
      let max_w, recv1 = extract_scan_padding pad receiver in
      let s = scan_plain_string ib max_w (Some stop_ch) in
      Scanning.incr_tokens ib;
      if stop_ch = ' ' then skip_ws ib
      else (
        let got = Scanning.next_char ib in
        if got <> stop_ch then raise (Scan_failure "Scanf: stop indicator mismatch"));
      make_scanner ib (recv1 s) readers rest2
  | String (pad, rest) ->
      let max_w, recv1 = extract_scan_padding pad receiver in
      let s = scan_plain_string ib max_w None in
      Scanning.incr_tokens ib;
      make_scanner ib (recv1 s) readers rest
  | Caml_string (pad, rest) ->
      let max_w, recv1 = extract_scan_padding pad receiver in
      let s = scan_quoted_string ib max_w in
      Scanning.incr_tokens ib;
      make_scanner ib (recv1 s) readers rest
  | Bool (pad, rest) ->
      let max_w, recv1 = extract_scan_padding pad receiver in
      let bv = scan_bool_token ib max_w in
      Scanning.incr_tokens ib;
      make_scanner ib (recv1 bv) readers rest
  | Int (ic, pad, prec, rest) ->
      let max_w, r1 = extract_scan_padding pad receiver in
      let r2 = reject_arg_precision prec r1 in
      let v = parse_int_tok (scan_int_token ib max_w (conv_char_of_int_conv ic)) in
      Scanning.incr_tokens ib;
      make_scanner ib (r2 v) readers rest
  | Int32 (ic, pad, prec, rest) ->
      let max_w, r1 = extract_scan_padding pad receiver in
      let r2 = reject_arg_precision prec r1 in
      let v = parse_int32_tok (scan_int_token ib max_w (conv_char_of_int_conv ic)) in
      Scanning.incr_tokens ib;
      make_scanner ib (r2 v) readers rest
  | Nativeint (ic, pad, prec, rest) ->
      let max_w, r1 = extract_scan_padding pad receiver in
      let r2 = reject_arg_precision prec r1 in
      let v = parse_nativeint_tok (scan_int_token ib max_w (conv_char_of_int_conv ic)) in
      Scanning.incr_tokens ib;
      make_scanner ib (r2 v) readers rest
  | Int64 (ic, pad, prec, rest) ->
      let max_w, r1 = extract_scan_padding pad receiver in
      let r2 = reject_arg_precision prec r1 in
      let v = parse_int64_tok (scan_int_token ib max_w (conv_char_of_int_conv ic)) in
      Scanning.incr_tokens ib;
      make_scanner ib (r2 v) readers rest
  | Float (_fc, pad, prec, rest) ->
      let max_w, r1 = extract_scan_padding pad receiver in
      let r2 = reject_arg_precision prec r1 in
      let v = scan_float_token ib max_w in
      Scanning.incr_tokens ib;
      make_scanner ib (r2 v) readers rest
  | Flush rest ->
      skip_ws ib;
      if not (Scanning.end_of_input ib) then
        raise (Scan_failure "Scanf: expected end of input");
      make_scanner ib receiver readers rest
  | String_literal (lit, rest) ->
      match_literal_string ib lit;
      make_scanner ib receiver readers rest
  | Char_literal (ch, rest) ->
      match_literal_char ib ch;
      make_scanner ib receiver readers rest
  | Formatting_lit (flit, rest) ->
      (match flit with
      | Break _ | Force_newline | Flush_newline -> skip_ws ib
      | Escaped_at -> match_literal_char ib '@'
      | Escaped_percent -> match_literal_char ib '%'
      | Scan_indic ' ' -> skip_ws ib
      | Scan_indic ch -> match_literal_char ib ch
      | Close_box | Close_tag | FFlush | Magic_size _ -> ());
      make_scanner ib receiver readers rest
  | Formatting_gen (Open_tag (Format (hf, _)), rest) ->
      make_scanner ib receiver readers (concat_fmt hf rest)
  | Formatting_gen (Open_box (Format (hf, _)), rest) ->
      make_scanner ib receiver readers (concat_fmt hf rest)
  | Scan_char_set (w_opt, bitmap, rest) ->
      let s = scan_bitmap_charset ib (width_of_pad_opt w_opt) bitmap in
      Scanning.incr_tokens ib;
      make_scanner ib (receiver s) readers rest
  | Scan_get_counter (cnt, rest) ->
      let v = read_counter ib cnt in
      make_scanner ib (receiver v) readers rest
  | Reader rest -> (
      match readers with
      | Cons_reader (rdr, rest_readers) ->
          let v = rdr ib in
          Scanning.incr_tokens ib;
          make_scanner ib (receiver v) rest_readers rest)
  | Format_arg (pad_opt, sub_fmtty, rest) ->
      let sub_str = scan_quoted_string ib (width_of_pad_opt pad_opt) in
      let sub_f6 =
        try CamlinternalFormat.format_of_string_fmtty sub_str sub_fmtty
        with Failure msg -> raise (Scan_failure msg)
      in
      Scanning.incr_tokens ib;
      make_scanner ib (receiver sub_f6) readers rest
  | Format_subst (pad_opt, fmtty_rel, rest) ->
      let sub_str = scan_quoted_string ib (width_of_pad_opt pad_opt) in
      let sub_f6_left =
        try CamlinternalFormat.format_of_string_fmtty sub_str (erase_rel fmtty_rel)
        with Failure msg -> raise (Scan_failure msg)
      in
      let (Format (sub_fmt_right, _)) =
        try
          CamlinternalFormat.format_of_string_fmtty
            sub_str
            (erase_rel (CamlinternalFormat.symm fmtty_rel))
        with Failure msg -> raise (Scan_failure msg)
      in
      Scanning.incr_tokens ib;
      make_scanner ib (receiver sub_f6_left) readers (concat_fmt sub_fmt_right rest)
  | Ignored_param (ign, rest) -> scan_ignored_param ib receiver readers ign rest
  | Alpha _ | Theta _ | Custom _ ->
      invalid_arg "Scanf: unsupported %a/%t/custom formatting conversion"

(** Scans and discards an `%_` [Ignored_param] token before continuing with [rest]. *)
and scan_ignored_param :
    type a c d y x e f.
    Scanning.in_channel ->
    a ->
    (d, e) readers ->
    (a, Scanning.in_channel, c, d, y, x) ignored ->
    (x, Scanning.in_channel, c, y, e, f) fmt ->
    f =
 fun ib receiver readers ign rest ->
  match ign with
  | Ignored_char ->
      ignore (Scanning.next_char ib);
      Scanning.incr_tokens ib;
      make_scanner ib receiver readers rest
  | Ignored_scan_next_char ->
      (match Scanning.peek_char ib with Some _ -> () | None -> raise End_of_file);
      Scanning.incr_tokens ib;
      make_scanner ib receiver readers rest
  | Ignored_caml_char ->
      ignore (scan_quoted_char ib);
      Scanning.incr_tokens ib;
      make_scanner ib receiver readers rest
  | Ignored_string p ->
      (match rest with
      | Formatting_lit (Scan_indic stop_ch, rest2) ->
          ignore (scan_plain_string ib (width_of_pad_opt p) (Some stop_ch));
          Scanning.incr_tokens ib;
          if stop_ch = ' ' then skip_ws ib else match_literal_char ib stop_ch;
          make_scanner ib receiver readers rest2
      | _ ->
          ignore (scan_plain_string ib (width_of_pad_opt p) None);
          Scanning.incr_tokens ib;
          make_scanner ib receiver readers rest)
  | Ignored_caml_string p ->
      ignore (scan_quoted_string ib (width_of_pad_opt p));
      Scanning.incr_tokens ib;
      make_scanner ib receiver readers rest
  | Ignored_int (ic, p) ->
      ignore (parse_int_tok (scan_int_token ib (width_of_pad_opt p) (conv_char_of_int_conv ic)));
      Scanning.incr_tokens ib;
      make_scanner ib receiver readers rest
  | Ignored_int32 (ic, p) ->
      ignore
        (parse_int32_tok (scan_int_token ib (width_of_pad_opt p) (conv_char_of_int_conv ic)));
      Scanning.incr_tokens ib;
      make_scanner ib receiver readers rest
  | Ignored_nativeint (ic, p) ->
      ignore
        (parse_nativeint_tok
           (scan_int_token ib (width_of_pad_opt p) (conv_char_of_int_conv ic)));
      Scanning.incr_tokens ib;
      make_scanner ib receiver readers rest
  | Ignored_int64 (ic, p) ->
      ignore
        (parse_int64_tok (scan_int_token ib (width_of_pad_opt p) (conv_char_of_int_conv ic)));
      Scanning.incr_tokens ib;
      make_scanner ib receiver readers rest
  | Ignored_float (p, _) ->
      ignore (scan_float_token ib (width_of_pad_opt p));
      Scanning.incr_tokens ib;
      make_scanner ib receiver readers rest
  | Ignored_bool p ->
      ignore (scan_bool_token ib (width_of_pad_opt p));
      Scanning.incr_tokens ib;
      make_scanner ib receiver readers rest
  | Ignored_format_arg (p, sub_ty) ->
      let sub_str = scan_quoted_string ib (width_of_pad_opt p) in
      ignore
        (try CamlinternalFormat.format_of_string_fmtty sub_str sub_ty
         with Failure msg -> raise (Scan_failure msg));
      Scanning.incr_tokens ib;
      make_scanner ib receiver readers rest
  | Ignored_format_subst (p, sub_ty) ->
      let sub_str = scan_quoted_string ib (width_of_pad_opt p) in
      let (Format (sub_fmt, _)) =
        try CamlinternalFormat.format_of_string_fmtty sub_str sub_ty
        with Failure msg -> raise (Scan_failure msg)
      in
      Scanning.incr_tokens ib;
      make_scanner ib receiver readers (concat_fmt sub_fmt rest)
  | Ignored_reader -> (
      match readers with
      | Cons_reader (rdr, rest_readers) ->
          ignore (rdr ib);
          Scanning.incr_tokens ib;
          make_scanner ib receiver rest_readers rest)
  | Ignored_scan_char_set (p, bitmap) ->
      ignore (scan_bitmap_charset ib (width_of_pad_opt p) bitmap);
      Scanning.incr_tokens ib;
      make_scanner ib receiver readers rest
  | Ignored_scan_get_counter cnt ->
      ignore (read_counter ib cnt);
      make_scanner ib receiver readers rest

(** [kscanf ib ef fmt] scans from [ib] after currying any `%r` readers and [receiver]. *)
let kscanf
    (ib : Scanning.in_channel)
    (ef : Scanning.in_channel -> exn -> 'd)
    (Format (fmt, _) : ('a, Scanning.in_channel, 'b, 'c, 'a -> 'd, 'd) format6) : 'c =
  take_format_readers
    (fun readers receiver ->
      try make_scanner ib receiver readers fmt with
      | (Scan_failure _ | Failure _ | End_of_file | Invalid_argument _) as exn_val ->
          ef ib exn_val)
    fmt

(** [bscanf ib fmt] scans from [ib], re-raising any scan error directly. *)
let bscanf
    (ib : Scanning.in_channel)
    (fmt : ('a, Scanning.in_channel, 'b, 'c, 'a -> 'd, 'd) format6) : 'c =
  kscanf ib (fun _ exn_val -> raise exn_val) fmt

(** [ksscanf s ef fmt] scans string [s] with error handler [ef]. *)
let ksscanf
    (s : string)
    (ef : Scanning.in_channel -> exn -> 'd)
    (fmt : ('a, Scanning.in_channel, 'b, 'c, 'a -> 'd, 'd) format6) : 'c =
  kscanf (Scanning.from_string s) ef fmt

(** [sscanf s fmt] scans string [s]. *)
let sscanf
    (s : string)
    (fmt : ('a, Scanning.in_channel, 'b, 'c, 'a -> 'd, 'd) format6) : 'c =
  bscanf (Scanning.from_string s) fmt

(** [scanf fmt] scans {!Scanning.stdin}. *)
let scanf (fmt : ('a, Scanning.in_channel, 'b, 'c, 'a -> 'd, 'd) format6) : 'c =
  bscanf Scanning.stdin fmt

(** [bscanf_opt ib fmt] wraps receiver result in [Some] or returns [None] on scan failure. *)
let bscanf_opt
    (ib : Scanning.in_channel)
    (Format (fmt, _) :
      ('a, Scanning.in_channel, 'b, 'c, 'a -> 'd option, 'd) format6) : 'c =
  take_format_readers
    (fun readers receiver ->
      try Some (make_scanner ib receiver readers fmt)
      with Scan_failure _ | Failure _ | End_of_file | Invalid_argument _ -> None)
    fmt

(** [sscanf_opt s fmt] scans string [s] into [Some _] or [None]. *)
let sscanf_opt
    (s : string)
    (fmt : ('a, Scanning.in_channel, 'b, 'c, 'a -> 'd option, 'd) format6) : 'c =
  bscanf_opt (Scanning.from_string s) fmt

(** [scanf_opt fmt] scans {!Scanning.stdin} into [Some _] or [None]. *)
let scanf_opt
    (fmt : ('a, Scanning.in_channel, 'b, 'c, 'a -> 'd option, 'd) format6) : 'c =
  bscanf_opt Scanning.stdin fmt
