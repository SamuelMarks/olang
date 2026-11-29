(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Printf] — runtime format-specification
    parser and curried argument formatting engine for channels, buffers, and strings. *)

(** Four-parameter format-string alias over [CamlinternalFormatBasics.format6]. *)
type ('a, 'b, 'c, 'd) format4 =
  ('a, 'b, 'c, 'c, 'c, 'd) CamlinternalFormatBasics.format6

(** Three-parameter format-string alias over [format4]. *)
type ('a, 'b, 'c) format = ('a, 'b, 'c, 'c) format4

(** ASCII horizontal tab (`0x09`). *)
let ch_tab : char = Char.chr 9

(** ASCII line-feed (`0x0A`). *)
let ch_lf : char = Char.chr 10

(** ASCII carriage-return (`0x0D`). *)
let ch_cr : char = Char.chr 13

(** ASCII double-quote (`0x22`). *)
let ch_dquote : char = Char.chr 34

(** ASCII single-quote (`0x27`). *)
let ch_squote : char = Char.chr 39

(** ASCII backslash (`0x5C`). *)
let ch_bslash : char = Char.chr 92

(** Writes string slice `s[pos .. pos + len - 1]` to [oc].
    @param oc Output channel.
    @param s Source string.
    @param pos Byte offset.
    @param len Byte length. *)
external raw_output : Stdlib.out_channel -> string -> int -> int -> unit = "caml_ml_output"

(** Flushes buffered output channel [oc].
    @param oc Output channel. *)
external raw_flush : Stdlib.out_channel -> unit = "caml_ml_flush"

(** Opens standard descriptor (`1` for stdout, `2` for stderr) as an [out_channel].
    @param fd File descriptor.
    @return Channel handle. *)
external open_fd_out : int -> Stdlib.out_channel = "caml_ml_open_descriptor_out"

(** Formats a signed/unsigned 63-bit integer using C-compatible spec [spec].
    @param spec Format descriptor (`"%d"`, `"%x"`, etc.).
    @param n Integer value.
    @return Formatted string. *)
external prim_fmt_int : string -> int -> string = "caml_format_int"

(** Formats a 32-bit integer using C-compatible spec [spec].
    @param spec Format descriptor.
    @param n [int32] value.
    @return Formatted string. *)
external prim_fmt_int32 : string -> int32 -> string = "caml_int32_format"

(** Formats a 64-bit integer using C-compatible spec [spec].
    @param spec Format descriptor.
    @param n [int64] value.
    @return Formatted string. *)
external prim_fmt_int64 : string -> int64 -> string = "caml_int64_format"

(** Formats a word-sized [nativeint] using C-compatible spec [spec].
    @param spec Format descriptor.
    @param n [nativeint] value.
    @return Formatted string. *)
external prim_fmt_nativeint : string -> nativeint -> string = "caml_nativeint_format"

(** Formats an IEEE-754 [float] using C-compatible spec [spec].
    @param spec Format descriptor (`"%.6f"`, `"%g"`, etc.).
    @param x Float value.
    @return Formatted string. *)
external prim_fmt_float : string -> float -> string = "caml_format_float"

(** Standard output channel handle (`fd = 1`). *)
let stdout_oc : Stdlib.out_channel = open_fd_out 1

(** Standard error channel handle (`fd = 2`). *)
let stderr_oc : Stdlib.out_channel = open_fd_out 2

(** Extracts the underlying format specification string from a [format6] value
    (supporting both string-backed representations and `{ fmt; str }` two-field records).
    @param fmt Typed [format6] witness.
    @return Raw format string. *)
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

(** Escapes OCaml string [s] for `%S` output (`"..."`).
    @param s Raw string.
    @return Escaped and double-quoted string. *)
let escape_ocaml_string (s : string) : string =
  let n = String.length s in
  let b = Buffer.create (n + 4) in
  Buffer.add_char b ch_dquote;
  for i = 0 to n - 1 do
    let c = s.[i] in
    if c = ch_dquote then (
      Buffer.add_char b ch_bslash;
      Buffer.add_char b ch_dquote)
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
    else if Char.code c < 32 || Char.code c > 126 then (
      let code = Char.code c in
      Buffer.add_char b ch_bslash;
      Buffer.add_char b (Char.chr (48 + (code / 100)));
      Buffer.add_char b (Char.chr (48 + ((code / 10) mod 10)));
      Buffer.add_char b (Char.chr (48 + (code mod 10))))
    else
      Buffer.add_char b c
  done;
  Buffer.add_char b ch_dquote;
  Buffer.contents b

(** Escapes OCaml char [c] for `%C` output (`'...'`).
    @param c Raw character.
    @return Escaped and single-quoted character literal. *)
let escape_ocaml_char (c : char) : string =
  let s = String.make 1 ch_squote in
  let body =
    if c = ch_squote then String.make 1 ch_bslash ^ s
    else if c = ch_bslash then String.make 2 ch_bslash
    else if c = ch_lf then String.make 1 ch_bslash ^ "n"
    else if c = ch_cr then String.make 1 ch_bslash ^ "r"
    else if c = ch_tab then String.make 1 ch_bslash ^ "t"
    else String.make 1 c
  in
  s ^ body ^ s

(** Pads formatted text [txt] to [width] characters (`left_align` when `width < 0` or `minus = true`).
    @param minus Left-justify flag.
    @param zero_pad Zero-pad flag for numeric conversions.
    @param width_opt Optional field width.
    @param txt Unpadded text.
    @return Padded string. *)
let apply_padding (minus : bool) (zero_pad : bool) (width_opt : int option) (txt : string) :
    string =
  match width_opt with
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

(** Ensures OCaml `%F` float output contains a decimal point or exponent (`42.` / `nan` / `inf`).
    @param s Formatted float string.
    @return Valid OCaml float literal text. *)
let ensure_ocaml_float_dot (s : string) : string =
  let n = String.length s in
  let rec has_dot_or_alpha i =
    if i >= n then
      false
    else
      match s.[i] with
      | '.' | 'e' | 'E' | 'n' | 'N' | 'i' | 'I' -> true
      | _ -> has_dot_or_alpha (i + 1)
  in
  if has_dot_or_alpha 0 then s else s ^ "."

(** Builds a C-compatible numeric format string (`"%+08.3f"` / `"%d"`).
    @param flags Collected flag characters.
    @param width_opt Optional resolved width.
    @param prec_opt Optional resolved precision.
    @param conv Final conversion character.
    @return Compact C format specifier string. *)
let build_numeric_spec
    (flags : string)
    (width_opt : int option)
    (prec_opt : int option)
    (conv : char) : string =
  let b = Buffer.create 12 in
  Buffer.add_char b '%';
  Buffer.add_string b flags;
  (match width_opt with
  | None -> ()
  | Some w -> Buffer.add_string b (prim_fmt_int "%d" w));
  (match prec_opt with
  | None -> ()
  | Some p ->
      Buffer.add_char b '.';
      Buffer.add_string b (prim_fmt_int "%d" (if p < 0 then 0 else p)));
  Buffer.add_char b conv;
  Buffer.contents b

(** Core continuation-passing interpreter scanning [fstr] from byte [pos], writing into [emit_str]
    and invoking [flush_fn ()] on `%!`, before calling [finish ()] at end-of-format.
    @param emit_str Output sink for formatted chunks (`""` no-op for `ifprintf`).
    @param flush_fn Flush callback for `%!`.
    @param out_witness Receiver value passed to `%a` and `%t` callbacks.
    @param active Whether to actually format/invoke `%a`/`%t` (`false` for `ikfprintf`).
    @param fstr Format specification string.
    @param finish Final continuation returning ['res].
    @return Dynamically curried function matching the static [format6] type `'a`. *)
let run_format
    (emit_str : string -> unit)
    (flush_fn : unit -> unit)
    (out_witness : 'b)
    (active : bool)
    (fstr : string)
    (finish : unit -> 'd) : 'a =
  let slen = String.length fstr in
  let rec scan (pos : int) : Obj.t =
    let lit_start = pos in
    let rec find_pct i =
      if i >= slen || fstr.[i] = '%' then i else find_pct (i + 1)
    in
    let pct = find_pct pos in
    if pct > lit_start && active then
      emit_str (String.sub fstr lit_start (pct - lit_start));
    if pct >= slen then
      Obj.repr (finish ())
    else
      parse_flags (pct + 1) false false (Buffer.create 4)
  and parse_flags (i : int) (minus : bool) (zero_pad : bool) (fbuf : Buffer.t) : Obj.t =
    if i >= slen then
      Obj.repr (finish ())
    else
      match fstr.[i] with
      | '-' ->
          Buffer.add_char fbuf '-';
          parse_flags (i + 1) true zero_pad fbuf
      | '0' ->
          Buffer.add_char fbuf '0';
          parse_flags (i + 1) minus true fbuf
      | '+' | ' ' | '#' ->
          Buffer.add_char fbuf fstr.[i];
          parse_flags (i + 1) minus zero_pad fbuf
      | _ -> parse_width i minus zero_pad (Buffer.contents fbuf)
  and parse_width (i : int) (minus : bool) (zero_pad : bool) (flags : string) : Obj.t =
    if i < slen && fstr.[i] = '*' then
      Obj.repr (fun (w : int) ->
          parse_prec (i + 1) (minus || w < 0) zero_pad flags (Some w))
    else
      let rec read_digits j acc =
        if j < slen && fstr.[j] >= '0' && fstr.[j] <= '9' then
          read_digits (j + 1) (acc * 10 + (Char.code fstr.[j] - 48))
        else
          (j, acc)
      in
      if i < slen && fstr.[i] >= '0' && fstr.[i] <= '9' then
        let next_i, w = read_digits i 0 in
        parse_prec next_i minus zero_pad flags (Some w)
      else
        parse_prec i minus zero_pad flags None
  and parse_prec
      (i : int)
      (minus : bool)
      (zero_pad : bool)
      (flags : string)
      (width_opt : int option) : Obj.t =
    if i < slen && fstr.[i] = '.' then
      let j = i + 1 in
      if j < slen && fstr.[j] = '*' then
        Obj.repr (fun (p : int) ->
            parse_conv (j + 1) minus zero_pad flags width_opt (Some p) None)
      else
        let rec read_digits k acc =
          if k < slen && fstr.[k] >= '0' && fstr.[k] <= '9' then
            read_digits (k + 1) (acc * 10 + (Char.code fstr.[k] - 48))
          else
            (k, acc)
        in
        let next_j, p = read_digits j 0 in
        parse_conv next_j minus zero_pad flags width_opt (Some p) None
    else
      parse_conv i minus zero_pad flags width_opt None None
  and parse_conv
      (i : int)
      (minus : bool)
      (zero_pad : bool)
      (flags : string)
      (width_opt : int option)
      (prec_opt : int option)
      (int_mod : char option) : Obj.t =
    if i >= slen then
      Obj.repr (finish ())
    else
      let c = fstr.[i] in
      match c with
      | ('l' | 'n' | 'L') when Option.is_none int_mod ->
          parse_conv (i + 1) minus zero_pad flags width_opt prec_opt (Some c)
      | '%' | '@' | ',' ->
          if active then emit_str (String.make 1 c);
          scan (i + 1)
      | '!' ->
          if active then flush_fn ();
          scan (i + 1)
      | 'd' | 'i' | 'u' | 'x' | 'X' | 'o' -> (
          let spec = build_numeric_spec flags width_opt prec_opt c in
          match int_mod with
          | None ->
              Obj.repr (fun (n : int) ->
                  if active then emit_str (prim_fmt_int spec n);
                  scan (i + 1))
          | Some 'l' ->
              Obj.repr (fun (n : int32) ->
                  if active then emit_str (prim_fmt_int32 spec n);
                  scan (i + 1))
          | Some 'L' ->
              Obj.repr (fun (n : int64) ->
                  if active then emit_str (prim_fmt_int64 spec n);
                  scan (i + 1))
          | _ ->
              Obj.repr (fun (n : nativeint) ->
                  if active then emit_str (prim_fmt_nativeint spec n);
                  scan (i + 1)))
      | 'f' ->
          let prec = match prec_opt with Some p -> if p < 0 then 0 else p | None -> 6 in
          Obj.repr (fun (x : float) ->
              if active then (
                let raw =
                  if Float.is_nan x then
                    "nan"
                  else if Float.is_infinite x then
                    if x < 0.0 then "-inf" else "inf"
                  else
                    let neg = Float.sign_bit x in
                    let prefix =
                      if neg then
                        "-"
                      else if String.contains flags '+' then
                        "+"
                      else if String.contains flags ' ' then
                        " "
                      else
                        ""
                    in
                    let ax = Float.abs x in
                    let rec pow10 k acc = if k <= 0 then acc else pow10 (k - 1) (acc *. 10.0) in
                    let scale = pow10 prec 1.0 in
                    let scaled = Float.round (ax *. scale) in
                    let int_part = Float.trunc (scaled /. scale) in
                    let frac_part = scaled -. (int_part *. scale) in
                    let int_s = prim_fmt_int "%d" (int_of_float int_part) in
                    if prec = 0 then
                      if String.contains flags '#' then prefix ^ int_s ^ "." else prefix ^ int_s
                    else
                      let frac_i = int_of_float (Float.round frac_part) in
                      let frac_raw = prim_fmt_int "%d" frac_i in
                      let pad_zeros =
                        if String.length frac_raw < prec then
                          String.make (prec - String.length frac_raw) '0' ^ frac_raw
                        else
                          frac_raw
                      in
                      prefix ^ int_s ^ "." ^ pad_zeros
                in
                emit_str (apply_padding minus zero_pad width_opt raw));
              scan (i + 1))
      | 'e' | 'E' | 'g' | 'G' | 'h' | 'H' ->
          let spec = build_numeric_spec flags width_opt prec_opt c in
          Obj.repr (fun (x : float) ->
              if active then emit_str (prim_fmt_float spec x);
              scan (i + 1))
      | 'F' ->
          let spec = build_numeric_spec flags None (Some 12) 'g' in
          Obj.repr (fun (x : float) ->
              if active then (
                let raw = ensure_ocaml_float_dot (prim_fmt_float spec x) in
                emit_str (apply_padding minus zero_pad width_opt raw));
              scan (i + 1))
      | 's' ->
          Obj.repr (fun (s : string) ->
              if active then (
                let clipped =
                  match prec_opt with
                  | Some p when p >= 0 && p < String.length s -> String.sub s 0 p
                  | _ -> s
                in
                emit_str (apply_padding minus false width_opt clipped));
              scan (i + 1))
      | 'S' ->
          Obj.repr (fun (s : string) ->
              if active then
                emit_str (apply_padding minus false width_opt (escape_ocaml_string s));
              scan (i + 1))
      | 'c' ->
          Obj.repr (fun (ch : char) ->
              if active then
                emit_str (apply_padding minus false width_opt (String.make 1 ch));
              scan (i + 1))
      | 'C' ->
          Obj.repr (fun (ch : char) ->
              if active then
                emit_str (apply_padding minus false width_opt (escape_ocaml_char ch));
              scan (i + 1))
      | 'B' | 'b' ->
          Obj.repr (fun (bv : bool) ->
              if active then (
                let s = if bv then "true" else "false" in
                emit_str (apply_padding minus false width_opt s));
              scan (i + 1))
      | 'a' ->
          Obj.repr (fun (printer : 'b -> Obj.t -> unit) (arg : Obj.t) ->
              if active then printer out_witness arg;
              scan (i + 1))
      | 't' ->
          Obj.repr (fun (thunk : 'b -> unit) ->
              if active then thunk out_witness;
              scan (i + 1))
      | _ -> scan (i + 1)
  in
  (Obj.magic (scan 0) : 'a)

(** [kfprintf k oc fmt] formats into [oc] and concludes with [k oc].
    @param k Continuation receiving [oc].
    @param oc Output channel.
    @param fmt Format specification.
    @return Curried argument consumer. *)
let kfprintf
    (k : Stdlib.out_channel -> 'd)
    (oc : Stdlib.out_channel)
    (fmt : ('a, Stdlib.out_channel, unit, 'd) format4) : 'a =
  run_format
    (fun s -> raw_output oc s 0 (String.length s))
    (fun () -> raw_flush oc)
    oc
    true
    (extract_fmt_string fmt)
    (fun () -> k oc)

(** [ikfprintf k oc fmt] consumes arguments without output and invokes [k oc].
    @param k Continuation receiving [oc].
    @param oc Ignored receiver.
    @param fmt Format specification.
    @return Curried no-op consumer. *)
let ikfprintf (k : 'b -> 'd) (oc : 'b) (fmt : ('a, 'b, 'c, 'd) format4) : 'a =
  run_format (fun _ -> ()) (fun () -> ()) oc false (extract_fmt_string fmt) (fun () -> k oc)

(** [fprintf oc fmt] formats into [oc] and returns [()].
    @param oc Output channel.
    @param fmt Format specification.
    @return Curried consumer. *)
let fprintf (oc : Stdlib.out_channel) (fmt : ('a, Stdlib.out_channel, unit) format) : 'a =
  kfprintf (fun _ -> ()) oc fmt

(** [printf fmt] formats to [stdout].
    @param fmt Format specification.
    @return Curried consumer. *)
let printf (fmt : ('a, Stdlib.out_channel, unit) format) : 'a = fprintf stdout_oc fmt

(** [eprintf fmt] formats to [stderr].
    @param fmt Format specification.
    @return Curried consumer. *)
let eprintf (fmt : ('a, Stdlib.out_channel, unit) format) : 'a = fprintf stderr_oc fmt

(** [ifprintf oc fmt] consumes arguments without output and returns [()].
    @param oc Ignored receiver.
    @param fmt Format specification.
    @return Curried no-op consumer. *)
let ifprintf (oc : 'b) (fmt : ('a, 'b, 'c, unit) format4) : 'a =
  ikfprintf (fun _ -> ()) oc fmt

(** [kbprintf k buf fmt] appends formatted output into [buf] and invokes [k buf].
    @param k Continuation receiving [buf].
    @param buf Destination [Buffer.t].
    @param fmt Format specification.
    @return Curried consumer. *)
let kbprintf
    (k : Buffer.t -> 'd)
    (buf : Buffer.t)
    (fmt : ('a, Buffer.t, unit, 'd) format4) : 'a =
  run_format
    (fun s -> Buffer.add_string buf s)
    (fun () -> ())
    buf
    true
    (extract_fmt_string fmt)
    (fun () -> k buf)

(** [ikbprintf k buf fmt] consumes arguments without modifying [buf] and invokes [k buf].
    @param k Continuation receiving [buf].
    @param buf Ignored [Buffer.t].
    @param fmt Format specification.
    @return Curried no-op consumer. *)
let ikbprintf
    (k : Buffer.t -> 'd)
    (buf : Buffer.t)
    (fmt : ('a, Buffer.t, unit, 'd) format4) : 'a =
  ikfprintf k buf fmt

(** [bprintf buf fmt] appends formatted output into [buf].
    @param buf Destination [Buffer.t].
    @param fmt Format specification.
    @return Curried consumer. *)
let bprintf (buf : Buffer.t) (fmt : ('a, Buffer.t, unit) format) : 'a =
  kbprintf (fun _ -> ()) buf fmt

(** [ibprintf buf fmt] consumes arguments without modifying [buf].
    @param buf Ignored [Buffer.t].
    @param fmt Format specification.
    @return Curried no-op consumer. *)
let ibprintf (buf : Buffer.t) (fmt : ('a, Buffer.t, unit) format) : 'a =
  ikbprintf (fun _ -> ()) buf fmt

(** [ksprintf k fmt] formats into a fresh [Buffer.t] and passes [Buffer.contents] to [k].
    @param k Continuation receiving the formatted string.
    @param fmt Format specification.
    @return Curried consumer. *)
let ksprintf (k : string -> 'd) (fmt : ('a, unit, string, 'd) format4) : 'a =
  let buf = Buffer.create 64 in
  run_format
    (fun s -> Buffer.add_string buf s)
    (fun () -> ())
    ()
    true
    (extract_fmt_string fmt)
    (fun () -> k (Buffer.contents buf))

(** [sprintf fmt] formats arguments into a freshly allocated [string].
    @param fmt Format specification.
    @return Curried consumer returning the formatted [string]. *)
let sprintf (fmt : ('a, unit, string) format) : 'a = ksprintf (fun s -> s) fmt
