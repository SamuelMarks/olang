(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [CamlinternalFormat] — compiler-internal
    typed GADT format interpreter, growable formatting buffers, linear-time nominal accumulators,
    integer/float formatting codecs, and runtime format-string validation against [fmtty]. *)

open CamlinternalFormatBasics

(** Self-contained amortized-doubling byte buffer used by string formatting drivers. *)
type mutable_char_buffer = {
  mutable buf_bytes : bytes;
  mutable buf_pos : int;
}

(** Padding alignment mode (`Left` `-`, `Right` space-padded, `Zeros` `0`-padded). *)
type pad_mode =
  | Pad_none
  | Pad_left of int
  | Pad_right of int
  | Pad_zeros of int

(** Integer base and sign/alternate-prefix formatting descriptor. *)
type int_radix_spec =
  | Spec_dec_signed
  | Spec_dec_plus
  | Spec_dec_space
  | Spec_dec_unsigned
  | Spec_hex_lower of bool
  | Spec_hex_upper of bool
  | Spec_octal of bool
  | Spec_binary_lower of bool
  | Spec_binary_upper of bool

(** Floating-point sign flag and presentation kind descriptor. *)
type float_spec = {
  flt_plus : bool;
  flt_space : bool;
  flt_kind : char;
}

(** Reverse-linked nominal formatting accumulator avoiding quadratic string concatenation. *)
type ('b, 'c) acc =
  | Acc_formatting_lit of ('b, 'c) acc * formatting_lit
  | Acc_formatting_gen of ('b, 'c) acc * ('b, 'c) acc_formatting_gen
  | Acc_string_lit of ('b, 'c) acc * string
  | Acc_char_lit of ('b, 'c) acc * char
  | Acc_data_string of ('b, 'c) acc * string
  | Acc_data_char of ('b, 'c) acc * char
  | Acc_delay of ('b, 'c) acc * ('b -> 'c)
  | Acc_flush of ('b, 'c) acc
  | Acc_invalid_arg of ('b, 'c) acc * string
  | End_of_acc

(** Nested box or semantic-tag header accumulator attached to {!Acc_formatting_gen}. *)
and ('b, 'c) acc_formatting_gen =
  | Acc_open_tag of ('b, 'c) acc
  | Acc_open_box of ('b, 'c) acc

(** Parsed format-string segment produced by {!tokenize_format_string}. *)
type format_segment =
  | Seg_literal of string
  | Seg_char of pad_mode
  | Seg_string of pad_mode
  | Seg_bool of pad_mode
  | Seg_int of int_radix_spec * pad_mode * int option * char
  | Seg_float of float_spec * pad_mode * int option
  | Seg_flush

(** Allocates an uninitialized mutable byte sequence of [n] bytes. *)
external caml_create_bytes : int -> bytes = "caml_create_bytes"

(** Fills `b[ofs .. ofs + len - 1]` with [ch]. *)
external caml_fill_bytes : bytes -> int -> int -> char -> unit = "caml_fill_bytes"

(** Returns the byte length of [b]. *)
external caml_ml_bytes_length : bytes -> int = "caml_ml_bytes_length"

(** Reads byte at [idx] in [b] without bounds check. *)
external caml_bytes_unsafe_get : bytes -> int -> char = "caml_bytes_unsafe_get"

(** Writes [ch] at [idx] in [b] without bounds check. *)
external caml_bytes_unsafe_set : bytes -> int -> char -> unit = "caml_bytes_unsafe_set"

(** Copies [len] bytes from [src] at [src_pos] into [dst] at [dst_pos]. *)
external caml_blit_bytes : bytes -> int -> bytes -> int -> int -> unit = "caml_blit_bytes"

(** Copies [len] bytes from string [src] at [src_pos] into bytes [dst] at [dst_pos]. *)
external caml_blit_string : string -> int -> bytes -> int -> int -> unit = "caml_blit_string"

(** Converts a freshly allocated [bytes] buffer into an immutable [string]. *)
external caml_string_of_bytes : bytes -> string = "caml_string_of_bytes"

(** Returns the byte length of string [s]. *)
external str_len : string -> int = "caml_ml_string_length"

(** Reads character at [idx] in string [s] without bounds check. *)
external str_unsafe_get : string -> int -> char = "caml_string_unsafe_get"

(** Converts a character to its [0..255] integer code. *)
external char_to_code : char -> int = "%identity"

(** Converts an integer in [0..255] to a character without bounds check. *)
external code_to_char : int -> char = "%identity"

(** Widens a tagged [int] to [int64]. *)
external int64_of_int : int -> int64 = "%int64_of_int"

(** Narrows [int64] to [int]. *)
external int64_to_int : int64 -> int = "%int64_to_int"

(** Widens [int32] to signed [int64]. *)
external int64_of_int32 : int32 -> int64 = "caml_int64_of_int32"

(** Widens [nativeint] to signed [int64]. *)
external int64_of_nativeint : nativeint -> int64 = "caml_int64_of_nativeint"

(** 64-bit signed addition. *)
external i64_add : int64 -> int64 -> int64 = "%int64_add"

(** 64-bit signed negation. *)
external i64_neg : int64 -> int64 = "%int64_neg"

(** 64-bit signed division. *)
external i64_div : int64 -> int64 -> int64 = "%int64_div"

(** 64-bit signed remainder. *)
external i64_rem : int64 -> int64 -> int64 = "%int64_mod"

(** 64-bit bitwise AND. *)
external i64_and : int64 -> int64 -> int64 = "%int64_and"

(** 64-bit logical shift right. *)
external i64_lsr : int64 -> int -> int64 = "%int64_lsr"

(** Runtime C primitive formatting an IEEE-754 double with a validated C-compatible descriptor. *)
external caml_format_float : string -> float -> string = "caml_format_float"

(** Reinterprets an IEEE-754 double as its raw 64-bit IEEE bit pattern. *)
external caml_int64_bits_of_float : float -> int64 = "caml_int64_bits_of_float"

(** Writes string slice `s[ofs .. ofs + len - 1]` to [oc]. *)
external caml_ml_output : Stdlib.out_channel -> string -> int -> int -> unit = "caml_ml_output"

(** Writes single character [ch] to [oc]. *)
external caml_ml_output_char : Stdlib.out_channel -> char -> unit = "caml_ml_output_char"

(** Flushes buffered output channel [oc]. *)
external caml_ml_flush : Stdlib.out_channel -> unit = "caml_ml_flush"

(** [create_char_buffer cap] allocates a growable formatting buffer with capacity `max 16 cap`.
    @param cap requested initial byte capacity.
    @return empty {!mutable_char_buffer}. *)
let create_char_buffer (cap : int) : mutable_char_buffer =
  let actual = if cap < 16 then 16 else cap in
  { buf_bytes = caml_create_bytes actual; buf_pos = 0 }

(** [buffer_clear buf] resets [buf.buf_pos] to zero.
    @param buf formatting buffer to clear. *)
let buffer_clear (buf : mutable_char_buffer) : unit = buf.buf_pos <- 0

(** [buffer_length buf] returns [buf.buf_pos].
    @param buf formatting buffer to inspect.
    @return number of written bytes. *)
let buffer_length (buf : mutable_char_buffer) : int = buf.buf_pos

(** Ensures [buf] has space for at least [extra] additional bytes. *)
let buffer_reserve (buf : mutable_char_buffer) (extra : int) : unit =
  let needed = buf.buf_pos + extra in
  let cur_cap = caml_ml_bytes_length buf.buf_bytes in
  if needed > cur_cap then (
    let rec grow (c : int) : int = if c >= needed then c else grow (c * 2) in
    let next_cap = grow (if cur_cap < 16 then 16 else cur_cap) in
    let fresh = caml_create_bytes next_cap in
    if buf.buf_pos > 0 then caml_blit_bytes buf.buf_bytes 0 fresh 0 buf.buf_pos;
    buf.buf_bytes <- fresh)

(** [buffer_contents buf] snapshots `[0 .. buf.buf_pos)` into an immutable [string].
    @param buf formatting buffer to extract.
    @return newly allocated [string]. *)
let buffer_contents (buf : mutable_char_buffer) : string =
  let len = buf.buf_pos in
  if len = 0 then ""
  else (
    let copy = caml_create_bytes len in
    caml_blit_bytes buf.buf_bytes 0 copy 0 len;
    caml_string_of_bytes copy)

(** [buffer_add_char buf ch] appends [ch] to [buf].
    @param buf target formatting buffer.
    @param ch character to append. *)
let buffer_add_char (buf : mutable_char_buffer) (ch : char) : unit =
  buffer_reserve buf 1;
  caml_bytes_unsafe_set buf.buf_bytes buf.buf_pos ch;
  buf.buf_pos <- buf.buf_pos + 1

(** [buffer_add_substring buf s ofs len] appends [len] bytes from [s] starting at [ofs].
    @param buf target formatting buffer.
    @param s source string.
    @param ofs start offset in [s].
    @param len byte count to copy. *)
let buffer_add_substring (buf : mutable_char_buffer) (s : string) (ofs : int) (len : int) : unit =
  let slen = str_len s in
  if ofs < 0 || len < 0 || ofs > slen - len then
    invalid_arg "CamlinternalFormat.buffer_add_substring"
  else if len > 0 then (
    buffer_reserve buf len;
    caml_blit_string s ofs buf.buf_bytes buf.buf_pos len;
    buf.buf_pos <- buf.buf_pos + len)

(** [buffer_add_string buf s] appends all of [s] into [buf].
    @param buf target formatting buffer.
    @param s string to append. *)
let buffer_add_string (buf : mutable_char_buffer) (s : string) : unit =
  buffer_add_substring buf s 0 (str_len s)

(** Appends [count] copies of [ch] into [buf]. *)
let rec buffer_add_repeat (buf : mutable_char_buffer) (ch : char) (count : int) : unit =
  if count > 0 then (
    buffer_add_char buf ch;
    buffer_add_repeat buf ch (count - 1))

(** Appends OCaml-escaped representation of [c] into [b], escaping [quote_ch], backslash,
    control characters, and non-printable bytes as `\DDD`. *)
let append_escaped_char (b : mutable_char_buffer) (quote_ch : char) (c : char) : unit =
  let code = char_to_code c in
  if c = quote_ch then (
    buffer_add_char b '\\';
    buffer_add_char b quote_ch)
  else if code = 92 then (
    buffer_add_char b '\\';
    buffer_add_char b '\\')
  else if code = 10 then (
    buffer_add_char b '\\';
    buffer_add_char b 'n')
  else if code = 13 then (
    buffer_add_char b '\\';
    buffer_add_char b 'r')
  else if code = 9 then (
    buffer_add_char b '\\';
    buffer_add_char b 't')
  else if code = 8 then (
    buffer_add_char b '\\';
    buffer_add_char b 'b')
  else if code < 32 || code > 126 then (
    buffer_add_char b '\\';
    buffer_add_char b (code_to_char (48 + (code / 100)));
    buffer_add_char b (code_to_char (48 + ((code / 10) mod 10)));
    buffer_add_char b (code_to_char (48 + (code mod 10))))
  else buffer_add_char b c

(** [escape_ocaml_string s] formats [s] as a double-quoted OCaml string literal for `%S`.
    @param s raw input string.
    @return escaped and double-quoted string literal. *)
let escape_ocaml_string (s : string) : string =
  let n = str_len s in
  let b = create_char_buffer (n + 4) in
  buffer_add_char b '"';
  for i = 0 to n - 1 do
    append_escaped_char b '"' (str_unsafe_get s i)
  done;
  buffer_add_char b '"';
  buffer_contents b

(** [escape_ocaml_char c] formats [c] as a single-quoted OCaml character literal for `%C`.
    @param c raw input character.
    @return escaped and single-quoted character literal. *)
let escape_ocaml_char (c : char) : string =
  let b = create_char_buffer 8 in
  buffer_add_char b '\'';
  append_escaped_char b '\'' c;
  buffer_add_char b '\'';
  buffer_contents b

(** [pad_text mode raw] pads [raw] according to [mode].
    @param mode padding alignment and minimum width.
    @param raw unpadded string.
    @return aligned string. *)
let pad_text (mode : pad_mode) (raw : string) : string =
  let rlen = str_len raw in
  match mode with
  | Pad_none -> raw
  | Pad_left width ->
      if width <= rlen then raw
      else (
        let b = create_char_buffer width in
        buffer_add_string b raw;
        buffer_add_repeat b ' ' (width - rlen);
        buffer_contents b)
  | Pad_right width ->
      if width <= rlen then raw
      else (
        let b = create_char_buffer width in
        buffer_add_repeat b ' ' (width - rlen);
        buffer_add_string b raw;
        buffer_contents b)
  | Pad_zeros width ->
      if width <= rlen then raw
      else (
        let b = create_char_buffer width in
        if
          rlen > 0
          && (str_unsafe_get raw 0 = '-'
             || str_unsafe_get raw 0 = '+'
             || str_unsafe_get raw 0 = ' ')
        then (
          buffer_add_char b (str_unsafe_get raw 0);
          buffer_add_repeat b '0' (width - rlen);
          buffer_add_substring b raw 1 (rlen - 1))
        else (
          buffer_add_repeat b '0' (width - rlen);
          buffer_add_string b raw);
        buffer_contents b)

(** Formats an unsigned 64-bit value in power-of-two radix (`1`, `3`, or `4` bits per digit). *)
let format_unsigned_pow2 (shift : int) (mask : int64) (upper : bool) (v : int64) : string =
  if v = 0L then "0"
  else (
    let rec collect (cur : int64) (acc : char list) : char list =
      if cur = 0L then acc
      else (
        let d = int64_to_int (i64_and cur mask) in
        let ch =
          if d < 10 then code_to_char (48 + d)
          else code_to_char ((if upper then 55 else 87) + d)
        in
        collect (i64_lsr cur shift) (ch :: acc))
    in
    let digits = collect v [] in
    let b = create_char_buffer 24 in
    let rec emit (cs : char list) : unit =
      match cs with
      | [] -> ()
      | c :: rest ->
          buffer_add_char b c;
          emit rest
    in
    emit digits;
    buffer_contents b)

(** Formats an unsigned 64-bit value in base 10 without sign characters. *)
let format_unsigned_dec64 (v : int64) : string =
  if v = 0L then "0"
  else (
    let div_u10 (n : int64) : int64 * int =
      if n >= 0L then (i64_div n 10L, int64_to_int (i64_rem n 10L))
      else (
        let hi = i64_lsr n 1 in
        let lo = int64_to_int (i64_and n 1L) in
        let q = i64_div hi 5L in
        let r = (int64_to_int (i64_rem hi 5L) * 2) + lo in
        if r >= 10 then (i64_add q 1L, r - 10) else (q, r))
    in
    let rec collect (cur : int64) (acc : char list) : char list =
      if cur = 0L then acc
      else (
        let q, r = div_u10 cur in
        collect q (code_to_char (48 + r) :: acc))
    in
    let digits = collect v [] in
    let b = create_char_buffer 24 in
    let rec emit (cs : char list) : unit =
      match cs with
      | [] -> ()
      | c :: rest ->
          buffer_add_char b c;
          emit rest
    in
    emit digits;
    buffer_contents b)

(** Assembles sign/prefix, minimum-digit precision, and field-width padding for an integer string. *)
let assemble_int_parts
    (prefix : string)
    (digits_raw : string)
    (is_zero : bool)
    (pad : pad_mode)
    (prec : int option) : string =
  let digits =
    match prec with
    | Some 0 when is_zero -> ""
    | Some p when p > str_len digits_raw ->
        let b = create_char_buffer p in
        buffer_add_repeat b '0' (p - str_len digits_raw);
        buffer_add_string b digits_raw;
        buffer_contents b
    | Some _ | None -> digits_raw
  in
  let effective_pad =
    match (pad, prec) with
    | Pad_zeros w, Some _ -> Pad_right w
    | other, _ -> other
  in
  match effective_pad with
  | Pad_zeros width ->
      let total = str_len prefix + str_len digits in
      if width <= total then prefix ^ digits
      else (
        let b = create_char_buffer width in
        buffer_add_string b prefix;
        buffer_add_repeat b '0' (width - total);
        buffer_add_string b digits;
        buffer_contents b)
  | Pad_none | Pad_left _ | Pad_right _ -> pad_text effective_pad (prefix ^ digits)

(** [format_int64_spec spec pad prec v] formats 64-bit integer [v] with radix, precision, and padding.
    @param spec integer radix, sign, and alternate-prefix descriptor.
    @param pad field-width alignment mode.
    @param prec optional minimum digit count.
    @param v 64-bit value to format.
    @return formatted [string]. *)
let format_int64_spec
    (spec : int_radix_spec)
    (pad : pad_mode)
    (prec : int option)
    (v : int64) : string =
  let is_zero = v = 0L in
  match spec with
  | Spec_dec_signed | Spec_dec_plus | Spec_dec_space ->
      let neg = v < 0L in
      let mag = if neg then i64_neg v else v in
      let prefix =
        if neg then "-"
        else
          match spec with
          | Spec_dec_plus -> "+"
          | Spec_dec_space -> " "
          | Spec_dec_signed
          | Spec_dec_unsigned
          | Spec_hex_lower _
          | Spec_hex_upper _
          | Spec_octal _
          | Spec_binary_lower _
          | Spec_binary_upper _ ->
              ""
      in
      assemble_int_parts prefix (format_unsigned_dec64 mag) is_zero pad prec
  | Spec_dec_unsigned -> assemble_int_parts "" (format_unsigned_dec64 v) is_zero pad prec
  | Spec_hex_lower alt ->
      let pfx = if alt && not is_zero then "0x" else "" in
      assemble_int_parts pfx (format_unsigned_pow2 4 15L false v) is_zero pad prec
  | Spec_hex_upper alt ->
      let pfx = if alt && not is_zero then "0X" else "" in
      assemble_int_parts pfx (format_unsigned_pow2 4 15L true v) is_zero pad prec
  | Spec_octal alt ->
      let pfx = if alt && not is_zero then "0o" else "" in
      assemble_int_parts pfx (format_unsigned_pow2 3 7L false v) is_zero pad prec
  | Spec_binary_lower alt ->
      let pfx = if alt && not is_zero then "0b" else "" in
      assemble_int_parts pfx (format_unsigned_pow2 1 1L false v) is_zero pad prec
  | Spec_binary_upper alt ->
      let pfx = if alt && not is_zero then "0B" else "" in
      assemble_int_parts pfx (format_unsigned_pow2 1 1L true v) is_zero pad prec

(** Masks an [int64] to unsigned 63-bit OCaml [int] width for unsigned conversions. *)
let mask_uint63 (v : int64) : int64 = i64_and v 0x7fffffffffffffffL

(** Masks an [int64] to unsigned 32-bit width for unsigned [int32] conversions. *)
let mask_uint32 (v : int64) : int64 = i64_and v 0xffffffffL

(** Returns [true] if [spec] treats the bit pattern as unsigned. *)
let is_unsigned_spec (spec : int_radix_spec) : bool =
  match spec with
  | Spec_dec_signed | Spec_dec_plus | Spec_dec_space -> false
  | Spec_dec_unsigned
  | Spec_hex_lower _
  | Spec_hex_upper _
  | Spec_octal _
  | Spec_binary_lower _
  | Spec_binary_upper _ ->
      true

(** [format_int_spec spec pad prec v] formats OCaml 63-bit [int] [v].
    @param spec integer radix and sign descriptor.
    @param pad field-width alignment mode.
    @param prec optional minimum digit count.
    @param v integer value.
    @return formatted [string]. *)
let format_int_spec (spec : int_radix_spec) (pad : pad_mode) (prec : int option) (v : int) : string =
  let raw = int64_of_int v in
  let adj = if is_unsigned_spec spec then mask_uint63 raw else raw in
  format_int64_spec spec pad prec adj

(** [format_int32_spec spec pad prec v] formats 32-bit [int32] [v].
    @param spec integer radix and sign descriptor.
    @param pad field-width alignment mode.
    @param prec optional minimum digit count.
    @param v 32-bit integer value.
    @return formatted [string]. *)
let format_int32_spec (spec : int_radix_spec) (pad : pad_mode) (prec : int option) (v : int32) :
    string =
  let raw = int64_of_int32 v in
  let adj = if is_unsigned_spec spec then mask_uint32 raw else raw in
  format_int64_spec spec pad prec adj

(** [format_nativeint_spec spec pad prec v] formats native-word [nativeint] [v].
    @param spec integer radix and sign descriptor.
    @param pad field-width alignment mode.
    @param prec optional minimum digit count.
    @param v nativeint value.
    @return formatted [string]. *)
let format_nativeint_spec
    (spec : int_radix_spec)
    (pad : pad_mode)
    (prec : int option)
    (v : nativeint) : string =
  format_int64_spec spec pad prec (int64_of_nativeint v)

(** Formats a finite IEEE-754 double in hexadecimal `%h`/`%H` notation (`[-]0x1.<mant>p[+-]<exp>`). *)
let format_hex_float (upper : bool) (sign_pfx : string) (bits : int64) : string =
  let exp_raw = int64_to_int (i64_and (i64_lsr bits 52) 0x7ffL) in
  let mant = i64_and bits 0x000fffffffffffffL in
  let ox = if upper then "0X" else "0x" in
  let pch = if upper then "P" else "p" in
  if exp_raw = 0 && mant = 0L then sign_pfx ^ ox ^ "0" ^ pch ^ "+0"
  else (
    let lead, unbiased = if exp_raw = 0 then ("0", -1022) else ("1", exp_raw - 1023) in
    let hex_mant_full =
      let raw13 = format_unsigned_pow2 4 15L upper mant in
      let rlen = str_len raw13 in
      let b = create_char_buffer 13 in
      buffer_add_repeat b '0' (13 - rlen);
      buffer_add_string b raw13;
      buffer_contents b
    in
    let rec trim_zeros (idx : int) : int =
      if idx <= 0 then 0
      else if str_unsafe_get hex_mant_full (idx - 1) = '0' then trim_zeros (idx - 1)
      else idx
    in
    let keep = trim_zeros 13 in
    let frac =
      if keep = 0 then ""
      else (
        let b = create_char_buffer (keep + 1) in
        buffer_add_char b '.';
        buffer_add_substring b hex_mant_full 0 keep;
        buffer_contents b)
    in
    let exp_str =
      if unbiased >= 0 then "+" ^ string_of_int unbiased else string_of_int unbiased
    in
    sign_pfx ^ ox ^ lead ^ frac ^ pch ^ exp_str)

(** [format_float_spec spec pad prec x] formats IEEE-754 double [x] with sign, precision, and padding.
    @param spec sign-flag and presentation kind descriptor.
    @param pad field-width alignment mode.
    @param prec optional precision (`None` defaults to `12` for `%F` and `6` otherwise).
    @param x floating-point value.
    @return formatted [string]. *)
let format_float_spec (spec : float_spec) (pad : pad_mode) (prec : int option) (x : float) : string =
  let bits = caml_int64_bits_of_float x in
  let sign_bit = i64_lsr bits 63 <> 0L in
  let exp_raw = int64_to_int (i64_and (i64_lsr bits 52) 0x7ffL) in
  let mant = i64_and bits 0x000fffffffffffffL in
  let pos_pfx = if spec.flt_plus then "+" else if spec.flt_space then " " else "" in
  let sign_pfx = if sign_bit then "-" else pos_pfx in
  let body =
    if exp_raw = 0x7ff then
      if mant <> 0L then "nan"
      else if spec.flt_kind = 'F' then
        if sign_bit then "-neg_infinity" |> fun _ -> "-infinity" else pos_pfx ^ "infinity"
      else sign_pfx ^ "inf"
    else if spec.flt_kind = 'h' || spec.flt_kind = 'H' then
      format_hex_float (spec.flt_kind = 'H') sign_pfx bits
    else (
      let p =
        match prec with
        | Some n when n >= 0 -> n
        | Some _ -> 0
        | None -> if spec.flt_kind = 'F' then 12 else 6
      in
      let kind_ch = if spec.flt_kind = 'F' then 'g' else spec.flt_kind in
      let desc =
        let flag = if spec.flt_plus then "+" else if spec.flt_space then " " else "" in
        let b = create_char_buffer 12 in
        buffer_add_char b '%';
        buffer_add_string b flag;
        buffer_add_char b '.';
        buffer_add_string b (string_of_int p);
        buffer_add_char b kind_ch;
        buffer_contents b
      in
      let rendered = caml_format_float desc x in
      if spec.flt_kind = 'F' then (
        let rlen = str_len rendered in
        let rec has_dot_or_exp (i : int) : bool =
          if i >= rlen then false
          else (
            let c = str_unsafe_get rendered i in
            if c = '.' || c = 'e' || c = 'E' then true else has_dot_or_exp (i + 1))
        in
        if has_dot_or_exp 0 then rendered else rendered ^ ".")
      else rendered)
  in
  let effective_pad =
    if exp_raw = 0x7ff then
      match pad with
      | Pad_zeros w -> Pad_right w
      | other -> other
    else pad
  in
  pad_text effective_pad body

(** Converts {!CamlinternalFormatBasics.int_conv} into {!int_radix_spec}. *)
let radix_spec_of_int_conv (conv : int_conv) : int_radix_spec =
  match conv with
  | Int_d | Int_i -> Spec_dec_signed
  | Int_pd | Int_pi -> Spec_dec_plus
  | Int_sd | Int_si -> Spec_dec_space
  | Int_u -> Spec_dec_unsigned
  | Int_x -> Spec_hex_lower false
  | Int_Cx -> Spec_hex_lower true
  | Int_X -> Spec_hex_upper false
  | Int_CX -> Spec_hex_upper true
  | Int_o -> Spec_octal false
  | Int_Co -> Spec_octal true
  | Int_b -> Spec_binary_lower false
  | Int_Cb -> Spec_binary_upper true

(** Converts {!CamlinternalFormatBasics.float_conv} into {!float_spec}. *)
let float_spec_of_conv (conv : float_conv) : float_spec =
  let flt_plus, flt_space =
    match conv.fconv_flag with
    | Float_flag_plain -> (false, false)
    | Float_flag_plus -> (true, false)
    | Float_flag_space -> (false, true)
  in
  let flt_kind =
    match conv.fconv_kind with
    | Float_f -> 'f'
    | Float_e -> 'e'
    | Float_E -> 'E'
    | Float_g -> 'g'
    | Float_G -> 'G'
    | Float_F -> 'F'
    | Float_h -> 'h'
    | Float_H -> 'H'
  in
  { flt_plus; flt_space; flt_kind }

(** Builds static {!pad_mode} from `(padty, width)` (`Zeros` ignored on strings/bools when [allow_zeros = false]). *)
let pad_mode_of_lit (allow_zeros : bool) (pty : padty) (w : int) : pad_mode =
  if w <= 0 then Pad_none
  else
    match pty with
    | Left -> Pad_left w
    | Right -> Pad_right w
    | Zeros -> if allow_zeros then Pad_zeros w else Pad_right w

(** Builds dynamic `%*` {!pad_mode} from `(padty, w)` (negative [w] switches to left alignment). *)
let pad_mode_of_arg (allow_zeros : bool) (pty : padty) (w : int) : pad_mode =
  if w < 0 then Pad_left (-w)
  else if w = 0 then Pad_none
  else pad_mode_of_lit allow_zeros pty w

(** [open_box_of_string box_hdr] parses an Oppen `@[<kind indent>` header into `(indent, is_tbox, block_type)`.
    @param box_hdr raw box header string (`""`, `"<hov 2>"`, `"<v>"`, `"<t>"`).
    @return triple `(indent, is_tbox, block_type)`. *)
let open_box_of_string (box_hdr : string) : int * bool * block_type =
  let n = str_len box_hdr in
  let lo = if n > 0 && str_unsafe_get box_hdr 0 = '<' then 1 else 0 in
  let hi = if n > lo && str_unsafe_get box_hdr (n - 1) = '>' then n - 1 else n in
  let is_ws_ch (c : char) : bool = c = ' ' || c = '\t' in
  let rec skip_sp (i : int) : int =
    if i < hi && is_ws_ch (str_unsafe_get box_hdr i) then skip_sp (i + 1) else i
  in
  let i0 = skip_sp lo in
  let rec scan_letters (i : int) : int =
    if i < hi then
      let c = str_unsafe_get box_hdr i in
      if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') then scan_letters (i + 1) else i
    else i
  in
  let i1 = scan_letters i0 in
  let kind_buf = create_char_buffer (i1 - i0 + 1) in
  if i1 > i0 then buffer_add_substring kind_buf box_hdr i0 (i1 - i0);
  let kind_str = buffer_contents kind_buf in
  let i2 = skip_sp i1 in
  let neg, i3 =
    if i2 < hi && str_unsafe_get box_hdr i2 = '-' then (true, i2 + 1)
    else if i2 < hi && str_unsafe_get box_hdr i2 = '+' then (false, i2 + 1)
    else (false, i2)
  in
  let rec read_int (i : int) (acc : int) : int =
    if i < hi then
      let code = char_to_code (str_unsafe_get box_hdr i) in
      if code >= 48 && code <= 57 then read_int (i + 1) ((acc * 10) + (code - 48)) else acc
    else acc
  in
  let mag = read_int (skip_sp i3) 0 in
  let ind = if neg then -mag else mag in
  match kind_str with
  | "h" -> (0, false, Pp_hbox)
  | "v" -> (ind, false, Pp_vbox)
  | "hv" -> (ind, false, Pp_hvbox)
  | "hov" -> (ind, false, Pp_hovbox)
  | "fits" -> (ind, false, Pp_fits)
  | "t" -> (ind, true, Pp_box)
  | _ -> (ind, false, Pp_box)

(** [acc_to_string_flat acc] flattens literal/data text inside a header accumulator [acc].
    @param acc header formatting accumulator.
    @return flattened header text. *)
let acc_to_string_flat (acc : ('b, 'c) acc) : string =
  let buf = create_char_buffer 16 in
  let rec walk (a : ('b, 'c) acc) : unit =
    match a with
    | End_of_acc -> ()
    | Acc_string_lit (p, s) | Acc_data_string (p, s) ->
        walk p;
        buffer_add_string buf s
    | Acc_char_lit (p, c) | Acc_data_char (p, c) ->
        walk p;
        buffer_add_char buf c
    | Acc_formatting_lit (p, flit) -> (
        walk p;
        match flit with
        | Escaped_at -> buffer_add_char buf '@'
        | Escaped_percent -> buffer_add_char buf '%'
        | Scan_indic c ->
            buffer_add_char buf '@';
            buffer_add_char buf c
        | Break (s, _, _) | Magic_size (s, _) -> buffer_add_string buf s
        | Close_box | Close_tag | FFlush | Force_newline | Flush_newline -> ())
    | Acc_formatting_gen (p, (Acc_open_tag h | Acc_open_box h)) ->
        walk p;
        walk h
    | Acc_delay (p, _) | Acc_flush p -> walk p
    | Acc_invalid_arg (p, msg) ->
        walk p;
        invalid_arg msg
  in
  walk acc;
  buffer_contents buf

(** [output_acc_gen out put_str put_chr flush_fn acc] emits [acc] in forward order to [out].
    @param out destination handle.
    @param put_str string writer callback.
    @param put_chr character writer callback.
    @param flush_fn stream flush callback.
    @param acc reverse-linked formatting accumulator. *)
let rec output_acc_gen
    (out : 'b)
    (put_str : 'b -> string -> unit)
    (put_chr : 'b -> char -> unit)
    (flush_fn : 'b -> unit)
    (acc : ('b, unit) acc) : unit =
  match acc with
  | End_of_acc -> ()
  | Acc_string_lit (p, s) | Acc_data_string (p, s) ->
      output_acc_gen out put_str put_chr flush_fn p;
      put_str out s
  | Acc_char_lit (p, c) | Acc_data_char (p, c) ->
      output_acc_gen out put_str put_chr flush_fn p;
      put_chr out c
  | Acc_formatting_lit (p, flit) -> (
      output_acc_gen out put_str put_chr flush_fn p;
      match flit with
      | Escaped_at -> put_chr out '@'
      | Escaped_percent -> put_chr out '%'
      | Scan_indic c ->
          put_chr out '@';
          put_chr out c
      | Break (s, _, _) | Magic_size (s, _) -> put_str out s
      | Force_newline -> put_chr out '\n'
      | Flush_newline ->
          put_chr out '\n';
          flush_fn out
      | FFlush -> flush_fn out
      | Close_box | Close_tag -> ())
  | Acc_formatting_gen (p, (Acc_open_tag h | Acc_open_box h)) ->
      output_acc_gen out put_str put_chr flush_fn p;
      output_acc_gen out put_str put_chr flush_fn h
  | Acc_delay (p, fn) ->
      output_acc_gen out put_str put_chr flush_fn p;
      fn out
  | Acc_flush p ->
      output_acc_gen out put_str put_chr flush_fn p;
      flush_fn out
  | Acc_invalid_arg (p, msg) ->
      output_acc_gen out put_str put_chr flush_fn p;
      invalid_arg msg

(** [output_acc oc acc] emits channel accumulator [acc] to [oc].
    @param oc destination [Stdlib.out_channel].
    @param acc reverse-linked formatting accumulator. *)
let output_acc (oc : Stdlib.out_channel) (acc : (Stdlib.out_channel, unit) acc) : unit =
  output_acc_gen
    oc
    (fun ch s -> caml_ml_output ch s 0 (str_len s))
    caml_ml_output_char
    caml_ml_flush
    acc

(** [bufput_acc buf acc] materializes accumulator [acc] into [buf].
    @param buf destination formatting byte buffer.
    @param acc reverse-linked formatting accumulator. *)
let bufput_acc (buf : mutable_char_buffer) (acc : (mutable_char_buffer, unit) acc) : unit =
  output_acc_gen buf buffer_add_string buffer_add_char (fun (_b : mutable_char_buffer) -> ()) acc

(** [strput_acc buf acc] materializes string-producing accumulator [acc] into [buf].
    @param buf destination formatting byte buffer.
    @param acc reverse-linked string accumulator. *)
let rec strput_acc (buf : mutable_char_buffer) (acc : (unit, string) acc) : unit =
  match acc with
  | End_of_acc -> ()
  | Acc_string_lit (p, s) | Acc_data_string (p, s) ->
      strput_acc buf p;
      buffer_add_string buf s
  | Acc_char_lit (p, c) | Acc_data_char (p, c) ->
      strput_acc buf p;
      buffer_add_char buf c
  | Acc_formatting_lit (p, flit) -> (
      strput_acc buf p;
      match flit with
      | Escaped_at -> buffer_add_char buf '@'
      | Escaped_percent -> buffer_add_char buf '%'
      | Scan_indic c ->
          buffer_add_char buf '@';
          buffer_add_char buf c
      | Break (s, _, _) | Magic_size (s, _) -> buffer_add_string buf s
      | Force_newline | Flush_newline -> buffer_add_char buf '\n'
      | FFlush | Close_box | Close_tag -> ())
  | Acc_formatting_gen (p, (Acc_open_tag h | Acc_open_box h)) ->
      strput_acc buf p;
      strput_acc buf h
  | Acc_delay (p, fn) ->
      strput_acc buf p;
      buffer_add_string buf (fn ())
  | Acc_flush p -> strput_acc buf p
  | Acc_invalid_arg (p, msg) ->
      strput_acc buf p;
      invalid_arg msg

(** [symm rel] swaps the left and right 6-tuples of relational witness [rel].
    @param rel relational format-type GADT witness.
    @return symmetric inverse relational witness. *)
let rec symm :
    type a1 b1 c1 d1 e1 f1 a2 b2 c2 d2 e2 f2.
    (a1, b1, c1, d1, e1, f1, a2, b2, c2, d2, e2, f2) fmtty_rel ->
    (a2, b2, c2, d2, e2, f2, a1, b1, c1, d1, e1, f1) fmtty_rel = function
  | End_of_fmtty -> End_of_fmtty
  | Char_ty rest -> Char_ty (symm rest)
  | String_ty rest -> String_ty (symm rest)
  | Int_ty rest -> Int_ty (symm rest)
  | Int32_ty rest -> Int32_ty (symm rest)
  | Nativeint_ty rest -> Nativeint_ty (symm rest)
  | Int64_ty rest -> Int64_ty (symm rest)
  | Float_ty rest -> Float_ty (symm rest)
  | Bool_ty rest -> Bool_ty (symm rest)
  | Format_arg_ty (ty, rest) -> Format_arg_ty (ty, symm rest)
  | Format_subst_ty (ty1, ty2, rest) -> Format_subst_ty (ty2, ty1, symm rest)
  | Alpha_ty rest -> Alpha_ty (symm rest)
  | Theta_ty rest -> Theta_ty (symm rest)
  | Any_ty rest -> Any_ty (symm rest)
  | Reader_ty rest -> Reader_ty (symm rest)
  | Ignored_reader_ty rest -> Ignored_reader_ty (symm rest)

(** Prepends [Int_ty] when [pad] is [Arg_padding]. *)
let prepend_pad_fmtty :
    type x y b c d e f.
    (x, y) padding -> (y, b, c, d, e, f) fmtty -> (x, b, c, d, e, f) fmtty =
 fun pad rest_ty ->
  match pad with
  | No_padding -> rest_ty
  | Lit_padding _ -> rest_ty
  | Arg_padding _ -> Int_ty rest_ty

(** Prepends [Int_ty] when [prec] is [Arg_precision]. *)
let prepend_prec_fmtty :
    type x y b c d e f.
    (x, y) precision -> (y, b, c, d, e, f) fmtty -> (x, b, c, d, e, f) fmtty =
 fun prec rest_ty ->
  match prec with
  | No_precision -> rest_ty
  | Lit_precision _ -> rest_ty
  | Arg_precision -> Int_ty rest_ty

(** Prepends [Any_ty] witnesses matching [arity]. *)
let rec prepend_custom_fmtty :
    type a x y b c d e f.
    (a, x, y) custom_arity -> (a, b, c, d, e, f) fmtty -> (y, b, c, d, e, f) fmtty =
 fun arity rest_ty ->
  match arity with
  | Custom_zero -> rest_ty
  | Custom_succ sub -> Any_ty (prepend_custom_fmtty sub rest_ty)

(** Prepends ignored-parameter type witnesses onto [rest_ty]. *)
let prepend_ignored_fmtty :
    type a b c d y x e f.
    (a, b, c, d, y, x) ignored -> (x, b, c, y, e, f) fmtty -> (a, b, c, d, e, f) fmtty =
 fun ign rest_ty ->
  match ign with
  | Ignored_char -> rest_ty
  | Ignored_caml_char -> rest_ty
  | Ignored_string _ -> rest_ty
  | Ignored_caml_string _ -> rest_ty
  | Ignored_int _ -> rest_ty
  | Ignored_int32 _ -> rest_ty
  | Ignored_nativeint _ -> rest_ty
  | Ignored_int64 _ -> rest_ty
  | Ignored_float _ -> rest_ty
  | Ignored_bool _ -> rest_ty
  | Ignored_format_arg _ -> rest_ty
  | Ignored_format_subst (_, sub_ty) -> concat_fmtty sub_ty rest_ty
  | Ignored_reader -> Ignored_reader_ty rest_ty
  | Ignored_scan_char_set _ -> rest_ty
  | Ignored_scan_get_counter _ -> rest_ty
  | Ignored_scan_next_char -> rest_ty

(** [fmtty_of_fmt fmt] extracts the symmetric 6-parameter {!fmtty} witness of [fmt].
    @param fmt typed {!fmt} GADT tree.
    @return corresponding {!fmtty} witness. *)
let rec fmtty_of_fmt :
    type a b c d e f. (a, b, c, d, e, f) fmt -> (a, b, c, d, e, f) fmtty = function
  | End_of_format -> End_of_fmtty
  | Char rest -> Char_ty (fmtty_of_fmt rest)
  | Caml_char rest -> Char_ty (fmtty_of_fmt rest)
  | Scan_next_char rest -> Char_ty (fmtty_of_fmt rest)
  | String (pad, rest) -> prepend_pad_fmtty pad (String_ty (fmtty_of_fmt rest))
  | Caml_string (pad, rest) -> prepend_pad_fmtty pad (String_ty (fmtty_of_fmt rest))
  | Bool (pad, rest) -> prepend_pad_fmtty pad (Bool_ty (fmtty_of_fmt rest))
  | Int (_, pad, prec, rest) ->
      prepend_pad_fmtty pad (prepend_prec_fmtty prec (Int_ty (fmtty_of_fmt rest)))
  | Int32 (_, pad, prec, rest) ->
      prepend_pad_fmtty pad (prepend_prec_fmtty prec (Int32_ty (fmtty_of_fmt rest)))
  | Nativeint (_, pad, prec, rest) ->
      prepend_pad_fmtty pad (prepend_prec_fmtty prec (Nativeint_ty (fmtty_of_fmt rest)))
  | Int64 (_, pad, prec, rest) ->
      prepend_pad_fmtty pad (prepend_prec_fmtty prec (Int64_ty (fmtty_of_fmt rest)))
  | Float (_, pad, prec, rest) ->
      prepend_pad_fmtty pad (prepend_prec_fmtty prec (Float_ty (fmtty_of_fmt rest)))
  | Flush rest -> fmtty_of_fmt rest
  | String_literal (_, rest) -> fmtty_of_fmt rest
  | Char_literal (_, rest) -> fmtty_of_fmt rest
  | Formatting_lit (_, rest) -> fmtty_of_fmt rest
  | Formatting_gen (Open_tag (Format (hf, _)), rest) ->
      concat_fmtty (fmtty_of_fmt hf) (fmtty_of_fmt rest)
  | Formatting_gen (Open_box (Format (hf, _)), rest) ->
      concat_fmtty (fmtty_of_fmt hf) (fmtty_of_fmt rest)
  | Format_arg (_, ty, rest) -> Format_arg_ty (ty, fmtty_of_fmt rest)
  | Format_subst (_, rel, rest) -> Format_subst_ty (rel, rel, fmtty_of_fmt rest)
  | Alpha rest -> Alpha_ty (fmtty_of_fmt rest)
  | Theta rest -> Theta_ty (fmtty_of_fmt rest)
  | Reader rest -> Reader_ty (fmtty_of_fmt rest)
  | Scan_char_set (_, _, rest) -> String_ty (fmtty_of_fmt rest)
  | Scan_get_counter (_, rest) -> Int_ty (fmtty_of_fmt rest)
  | Ignored_param (ign, rest) -> prepend_ignored_fmtty ign (fmtty_of_fmt rest)
  | Custom (arity, _, rest) -> prepend_custom_fmtty arity (fmtty_of_fmt rest)

(** Re-indexes a parameterless header [fmt] (`End_of_format` / `String_literal` / `Char_literal`)
    across distinct `(b, c, e)` parameters. *)
let rec recast_literal_header :
    type a b1 c1 d1 b2 c2 e2.
    (a, b1, c1, d1, d1, a) fmt -> (e2, b2, c2, e2, e2, e2) fmt = function
  | End_of_format -> End_of_format
  | String_literal (s, rest) -> String_literal (s, recast_literal_header rest)
  | Char_literal (c, rest) -> Char_literal (c, recast_literal_header rest)
  | Flush rest -> Flush (recast_literal_header rest)
  | Formatting_lit (fl, rest) -> Formatting_lit (fl, recast_literal_header rest)
  | _ -> End_of_format

(** Propositional type-equality GADT witness for relational format index unification. *)
type (_, _) type_eq = Type_refl : ('a, 'a) type_eq

(** Proves that two {!fmtty_rel} witnesses sharing their first 10 indices agree on `(d2, a2)`.
    @param r1 first relational format-type witness.
    @param r2 second relational format-type witness.
    @return pair of GADT equality witnesses `(d2 = d2', a2 = a2')`. *)
let rec unify_fmtty_rel_tails :
    type g h i j k l g2 b2 c2 j2 d2 a2 d2' a2'.
    (g, h, i, j, k, l, g2, b2, c2, j2, d2, a2) fmtty_rel ->
    (g, h, i, j, k, l, g2, b2, c2, j2, d2', a2') fmtty_rel ->
    (d2, d2') type_eq * (a2, a2') type_eq =
 fun r1 r2 ->
  match (r1, r2) with
  | End_of_fmtty, End_of_fmtty -> (Type_refl, Type_refl)
  | Char_ty t1, Char_ty t2 -> unify_fmtty_rel_tails t1 t2
  | String_ty t1, String_ty t2 -> unify_fmtty_rel_tails t1 t2
  | Int_ty t1, Int_ty t2 -> unify_fmtty_rel_tails t1 t2
  | Int32_ty t1, Int32_ty t2 -> unify_fmtty_rel_tails t1 t2
  | Nativeint_ty t1, Nativeint_ty t2 -> unify_fmtty_rel_tails t1 t2
  | Int64_ty t1, Int64_ty t2 -> unify_fmtty_rel_tails t1 t2
  | Float_ty t1, Float_ty t2 -> unify_fmtty_rel_tails t1 t2
  | Bool_ty t1, Bool_ty t2 -> unify_fmtty_rel_tails t1 t2
  | Format_arg_ty (_, t1), Format_arg_ty (_, t2) -> unify_fmtty_rel_tails t1 t2
  | Format_subst_ty (s1, s2, t1), Format_subst_ty (s1', s2', t2) -> (
      match unify_fmtty_rel_tails s1 s1' with
      | Type_refl, Type_refl -> (
          match unify_fmtty_rel_tails s2 s2' with
          | Type_refl, Type_refl -> unify_fmtty_rel_tails t1 t2))
  | Alpha_ty t1, Alpha_ty t2 -> unify_fmtty_rel_tails t1 t2
  | Theta_ty t1, Theta_ty t2 -> unify_fmtty_rel_tails t1 t2
  | Any_ty t1, Any_ty t2 -> unify_fmtty_rel_tails t1 t2
  | Reader_ty t1, Reader_ty t2 -> unify_fmtty_rel_tails t1 t2
  | Ignored_reader_ty t1, Ignored_reader_ty t2 -> unify_fmtty_rel_tails t1 t2
  | _ -> failwith "CamlinternalFormat.unify_fmtty_rel_tails: incompatible witnesses"

(** Re-indexes [fmt] along relational witness [rel] for `%(...%)` [Format_subst]. *)
let rec recast :
    type a1 b1 c1 d1 e1 f1 a2 b2 c2 d2 e2 f2.
    (a1, b1, c1, d1, e1, f1) fmt ->
    (a1, b1, c1, d1, e1, f1, a2, b2, c2, d2, e2, f2) fmtty_rel ->
    (a2, b2, c2, d2, e2, f2) fmt =
 fun fmt rel ->
  match (fmt, rel) with
  | End_of_format, End_of_fmtty -> End_of_format
  | Flush rest, _ -> Flush (recast rest rel)
  | String_literal (s, rest), _ -> String_literal (s, recast rest rel)
  | Char_literal (c, rest), _ -> Char_literal (c, recast rest rel)
  | Formatting_lit (fl, rest), _ -> Formatting_lit (fl, recast rest rel)
  | Formatting_gen (Open_box (Format (End_of_format, hs)), rest), _ ->
      Formatting_gen (Open_box (Format (End_of_format, hs)), recast rest rel)
  | Formatting_gen (Open_box (Format (String_literal (s, End_of_format), hs)), rest), _ ->
      Formatting_gen
        (Open_box (Format (String_literal (s, End_of_format), hs)), recast rest rel)
  | Formatting_gen (Open_tag (Format (End_of_format, hs)), rest), _ ->
      Formatting_gen (Open_tag (Format (End_of_format, hs)), recast rest rel)
  | Formatting_gen (Open_tag (Format (String_literal (s, End_of_format), hs)), rest), _ ->
      Formatting_gen
        (Open_tag (Format (String_literal (s, End_of_format), hs)), recast rest rel)
  | Char rest, Char_ty r -> Char (recast rest r)
  | Caml_char rest, Char_ty r -> Caml_char (recast rest r)
  | Scan_next_char rest, Char_ty r -> Scan_next_char (recast rest r)
  | String (No_padding, rest), String_ty r -> String (No_padding, recast rest r)
  | String (Lit_padding (p, w), rest), String_ty r -> String (Lit_padding (p, w), recast rest r)
  | String (Arg_padding p, rest), Int_ty (String_ty r) -> String (Arg_padding p, recast rest r)
  | Caml_string (No_padding, rest), String_ty r -> Caml_string (No_padding, recast rest r)
  | Caml_string (Lit_padding (p, w), rest), String_ty r ->
      Caml_string (Lit_padding (p, w), recast rest r)
  | Caml_string (Arg_padding p, rest), Int_ty (String_ty r) ->
      Caml_string (Arg_padding p, recast rest r)
  | Bool (No_padding, rest), Bool_ty r -> Bool (No_padding, recast rest r)
  | Bool (Lit_padding (p, w), rest), Bool_ty r -> Bool (Lit_padding (p, w), recast rest r)
  | Bool (Arg_padding p, rest), Int_ty (Bool_ty r) -> Bool (Arg_padding p, recast rest r)
  | Scan_char_set (w, cs, rest), String_ty r -> Scan_char_set (w, cs, recast rest r)
  | Scan_get_counter (cnt, rest), Int_ty r -> Scan_get_counter (cnt, recast rest r)
  | Alpha rest, Alpha_ty r -> Alpha (recast rest r)
  | Theta rest, Theta_ty r -> Theta (recast rest r)
  | Reader rest, Reader_ty r -> Reader (recast rest r)
  | Format_arg (p, ty, rest), Format_arg_ty (_, r) -> Format_arg (p, ty, recast rest r)
  | Format_subst (p, sub_r1, rest), Format_subst_ty (sub_r1', sub_r2, r) -> (
      match unify_fmtty_rel_tails sub_r1 sub_r1' with
      | Type_refl, Type_refl -> Format_subst (p, sub_r2, recast rest r))
  | Int (c, No_padding, No_precision, rest), Int_ty r ->
      Int (c, No_padding, No_precision, recast rest r)
  | Int (c, Lit_padding (p, w), No_precision, rest), Int_ty r ->
      Int (c, Lit_padding (p, w), No_precision, recast rest r)
  | Int (c, No_padding, Lit_precision pr, rest), Int_ty r ->
      Int (c, No_padding, Lit_precision pr, recast rest r)
  | Int (c, Lit_padding (p, w), Lit_precision pr, rest), Int_ty r ->
      Int (c, Lit_padding (p, w), Lit_precision pr, recast rest r)
  | Int (c, Arg_padding p, No_precision, rest), Int_ty (Int_ty r) ->
      Int (c, Arg_padding p, No_precision, recast rest r)
  | Int (c, Arg_padding p, Lit_precision pr, rest), Int_ty (Int_ty r) ->
      Int (c, Arg_padding p, Lit_precision pr, recast rest r)
  | Int (c, No_padding, Arg_precision, rest), Int_ty (Int_ty r) ->
      Int (c, No_padding, Arg_precision, recast rest r)
  | Int (c, Lit_padding (p, w), Arg_precision, rest), Int_ty (Int_ty r) ->
      Int (c, Lit_padding (p, w), Arg_precision, recast rest r)
  | Int (c, Arg_padding p, Arg_precision, rest), Int_ty (Int_ty (Int_ty r)) ->
      Int (c, Arg_padding p, Arg_precision, recast rest r)
  | Int32 (c, No_padding, No_precision, rest), Int32_ty r ->
      Int32 (c, No_padding, No_precision, recast rest r)
  | Int32 (c, Lit_padding (p, w), No_precision, rest), Int32_ty r ->
      Int32 (c, Lit_padding (p, w), No_precision, recast rest r)
  | Int32 (c, No_padding, Lit_precision pr, rest), Int32_ty r ->
      Int32 (c, No_padding, Lit_precision pr, recast rest r)
  | Int32 (c, Lit_padding (p, w), Lit_precision pr, rest), Int32_ty r ->
      Int32 (c, Lit_padding (p, w), Lit_precision pr, recast rest r)
  | Int32 (c, Arg_padding p, No_precision, rest), Int_ty (Int32_ty r) ->
      Int32 (c, Arg_padding p, No_precision, recast rest r)
  | Int32 (c, No_padding, Arg_precision, rest), Int_ty (Int32_ty r) ->
      Int32 (c, No_padding, Arg_precision, recast rest r)
  | Nativeint (c, No_padding, No_precision, rest), Nativeint_ty r ->
      Nativeint (c, No_padding, No_precision, recast rest r)
  | Nativeint (c, Lit_padding (p, w), No_precision, rest), Nativeint_ty r ->
      Nativeint (c, Lit_padding (p, w), No_precision, recast rest r)
  | Nativeint (c, No_padding, Lit_precision pr, rest), Nativeint_ty r ->
      Nativeint (c, No_padding, Lit_precision pr, recast rest r)
  | Nativeint (c, Lit_padding (p, w), Lit_precision pr, rest), Nativeint_ty r ->
      Nativeint (c, Lit_padding (p, w), Lit_precision pr, recast rest r)
  | Nativeint (c, Arg_padding p, No_precision, rest), Int_ty (Nativeint_ty r) ->
      Nativeint (c, Arg_padding p, No_precision, recast rest r)
  | Nativeint (c, No_padding, Arg_precision, rest), Int_ty (Nativeint_ty r) ->
      Nativeint (c, No_padding, Arg_precision, recast rest r)
  | Int64 (c, No_padding, No_precision, rest), Int64_ty r ->
      Int64 (c, No_padding, No_precision, recast rest r)
  | Int64 (c, Lit_padding (p, w), No_precision, rest), Int64_ty r ->
      Int64 (c, Lit_padding (p, w), No_precision, recast rest r)
  | Int64 (c, No_padding, Lit_precision pr, rest), Int64_ty r ->
      Int64 (c, No_padding, Lit_precision pr, recast rest r)
  | Int64 (c, Lit_padding (p, w), Lit_precision pr, rest), Int64_ty r ->
      Int64 (c, Lit_padding (p, w), Lit_precision pr, recast rest r)
  | Int64 (c, Arg_padding p, No_precision, rest), Int_ty (Int64_ty r) ->
      Int64 (c, Arg_padding p, No_precision, recast rest r)
  | Int64 (c, No_padding, Arg_precision, rest), Int_ty (Int64_ty r) ->
      Int64 (c, No_padding, Arg_precision, recast rest r)
  | Float (c, No_padding, No_precision, rest), Float_ty r ->
      Float (c, No_padding, No_precision, recast rest r)
  | Float (c, Lit_padding (p, w), No_precision, rest), Float_ty r ->
      Float (c, Lit_padding (p, w), No_precision, recast rest r)
  | Float (c, No_padding, Lit_precision pr, rest), Float_ty r ->
      Float (c, No_padding, Lit_precision pr, recast rest r)
  | Float (c, Lit_padding (p, w), Lit_precision pr, rest), Float_ty r ->
      Float (c, Lit_padding (p, w), Lit_precision pr, recast rest r)
  | Float (c, Arg_padding p, No_precision, rest), Int_ty (Float_ty r) ->
      Float (c, Arg_padding p, No_precision, recast rest r)
  | Float (c, Arg_padding p, Lit_precision pr, rest), Int_ty (Float_ty r) ->
      Float (c, Arg_padding p, Lit_precision pr, recast rest r)
  | Float (c, No_padding, Arg_precision, rest), Int_ty (Float_ty r) ->
      Float (c, No_padding, Arg_precision, recast rest r)
  | Float (c, Lit_padding (p, w), Arg_precision, rest), Int_ty (Float_ty r) ->
      Float (c, Lit_padding (p, w), Arg_precision, recast rest r)
  | Float (c, Arg_padding p, Arg_precision, rest), Int_ty (Int_ty (Float_ty r)) ->
      Float (c, Arg_padding p, Arg_precision, recast rest r)
  | Ignored_param (Ignored_char, rest), _ -> Ignored_param (Ignored_char, recast rest rel)
  | Ignored_param (Ignored_caml_char, rest), _ ->
      Ignored_param (Ignored_caml_char, recast rest rel)
  | Ignored_param (Ignored_string p, rest), _ -> Ignored_param (Ignored_string p, recast rest rel)
  | Ignored_param (Ignored_caml_string p, rest), _ ->
      Ignored_param (Ignored_caml_string p, recast rest rel)
  | Ignored_param (Ignored_int (c, p), rest), _ ->
      Ignored_param (Ignored_int (c, p), recast rest rel)
  | Ignored_param (Ignored_int32 (c, p), rest), _ ->
      Ignored_param (Ignored_int32 (c, p), recast rest rel)
  | Ignored_param (Ignored_nativeint (c, p), rest), _ ->
      Ignored_param (Ignored_nativeint (c, p), recast rest rel)
  | Ignored_param (Ignored_int64 (c, p), rest), _ ->
      Ignored_param (Ignored_int64 (c, p), recast rest rel)
  | Ignored_param (Ignored_float (p, q), rest), _ ->
      Ignored_param (Ignored_float (p, q), recast rest rel)
  | Ignored_param (Ignored_bool p, rest), _ -> Ignored_param (Ignored_bool p, recast rest rel)
  | Ignored_param (Ignored_format_arg (p, ty), rest), _ ->
      Ignored_param (Ignored_format_arg (p, ty), recast rest rel)
  | Ignored_param (Ignored_reader, rest), Ignored_reader_ty r ->
      Ignored_param (Ignored_reader, recast rest r)
  | Ignored_param (Ignored_scan_char_set (p, cs), rest), _ ->
      Ignored_param (Ignored_scan_char_set (p, cs), recast rest rel)
  | Ignored_param (Ignored_scan_get_counter cnt, rest), _ ->
      Ignored_param (Ignored_scan_get_counter cnt, recast rest rel)
  | Ignored_param (Ignored_scan_next_char, rest), _ ->
      Ignored_param (Ignored_scan_next_char, recast rest rel)
  | _ -> failwith "CamlinternalFormat.recast: incompatible format substitution"

(** Consumes curried arguments specified by [fmtty] without side effects and invokes [thunk ()]. *)
let rec delay_by_fmtty :
    type a b c d e f. (a, b, c, d, e, f) fmtty -> (unit -> f) -> a =
 fun fmtty thunk ->
  match fmtty with
  | End_of_fmtty -> thunk ()
  | Char_ty r -> fun _ -> delay_by_fmtty r thunk
  | String_ty r -> fun _ -> delay_by_fmtty r thunk
  | Int_ty r -> fun _ -> delay_by_fmtty r thunk
  | Int32_ty r -> fun _ -> delay_by_fmtty r thunk
  | Nativeint_ty r -> fun _ -> delay_by_fmtty r thunk
  | Int64_ty r -> fun _ -> delay_by_fmtty r thunk
  | Float_ty r -> fun _ -> delay_by_fmtty r thunk
  | Bool_ty r -> fun _ -> delay_by_fmtty r thunk
  | Format_arg_ty (_, r) -> fun _ -> delay_by_fmtty r thunk
  | Format_subst_ty (ty1, ty2, r) -> (
      match unify_fmtty_rel_tails ty1 ty2 with
      | Type_refl, Type_refl ->
          fun _ -> delay_by_fmtty (concat_fmtty (erase_rel (symm ty1)) r) thunk)
  | Alpha_ty r -> fun _ _ -> delay_by_fmtty r thunk
  | Theta_ty r -> fun _ -> delay_by_fmtty r thunk
  | Any_ty r -> fun _ -> delay_by_fmtty r thunk
  | Reader_ty r -> fun _ -> delay_by_fmtty r thunk
  | Ignored_reader_ty r -> delay_by_fmtty r thunk

(** Applies curried [Custom] arguments according to [arity]. *)
let rec apply_custom :
    type a x y. (a, x, y) custom_arity -> x -> (string -> a) -> y =
 fun arity fn cont ->
  match arity with
  | Custom_zero -> cont fn
  | Custom_succ sub -> fun arg -> apply_custom sub (fn arg) cont

(** [make_printf k acc fmt] interprets typed GADT [fmt] into a curried argument consumer.
    @param k continuation consuming the completed {!acc}.
    @param acc initial formatting accumulator.
    @param fmt typed {!fmt} GADT tree.
    @return curried formatting function of static type ['a]. *)
let rec make_printf :
    type a b c d e f.
    ((b, c) acc -> f) -> (b, c) acc -> (a, b, c, d, e, f) fmt -> a =
 fun k acc fmt ->
  match fmt with
  | End_of_format -> k acc
  | Char rest -> fun ch -> make_printf k (Acc_data_char (acc, ch)) rest
  | Caml_char rest -> fun ch -> make_printf k (Acc_data_string (acc, escape_ocaml_char ch)) rest
  | String (pad, rest) -> make_string_pad k acc rest pad (fun s -> s)
  | Caml_string (pad, rest) -> make_string_pad k acc rest pad escape_ocaml_string
  | Int (iconv, pad, prec, rest) ->
      let rspec = radix_spec_of_int_conv iconv in
      make_pad_prec k acc rest pad prec (format_int_spec rspec)
  | Int32 (iconv, pad, prec, rest) ->
      let rspec = radix_spec_of_int_conv iconv in
      make_pad_prec k acc rest pad prec (format_int32_spec rspec)
  | Nativeint (iconv, pad, prec, rest) ->
      let rspec = radix_spec_of_int_conv iconv in
      make_pad_prec k acc rest pad prec (format_nativeint_spec rspec)
  | Int64 (iconv, pad, prec, rest) ->
      let rspec = radix_spec_of_int_conv iconv in
      make_pad_prec k acc rest pad prec (format_int64_spec rspec)
  | Float (fconv, pad, prec, rest) ->
      let fspec = float_spec_of_conv fconv in
      make_pad_prec k acc rest pad prec (format_float_spec fspec)
  | Bool (pad, rest) ->
      make_val_pad k acc rest pad (fun bv -> if bv then "true" else "false")
  | Flush rest -> make_printf k (Acc_flush acc) rest
  | String_literal (s, rest) -> make_printf k (Acc_string_lit (acc, s)) rest
  | Char_literal (c, rest) -> make_printf k (Acc_char_lit (acc, c)) rest
  | Format_arg (pad_opt, _ty, rest) ->
      fun (Format (_sub_fmt, sub_str)) ->
        let txt =
          match pad_opt with
          | None -> sub_str
          | Some w -> pad_text (pad_mode_of_lit false Right w) sub_str
        in
        make_printf k (Acc_data_string (acc, txt)) rest
  | Format_subst (_pad_opt, fmtty_rel, rest) ->
      fun (Format (sub_fmt, _sub_str)) ->
        make_printf k acc (concat_fmt (recast sub_fmt fmtty_rel) rest)
  | Alpha rest ->
      fun fn arg -> make_printf k (Acc_delay (acc, fun out -> fn out arg)) rest
  | Theta rest -> fun fn -> make_printf k (Acc_delay (acc, fn)) rest
  | Formatting_lit (flit, rest) -> make_printf k (Acc_formatting_lit (acc, flit)) rest
  | Formatting_gen (Open_tag (Format (hfmt, _)), rest) ->
      make_printf
        (fun hacc -> make_printf k (Acc_formatting_gen (acc, Acc_open_tag hacc)) rest)
        End_of_acc
        hfmt
  | Formatting_gen (Open_box (Format (hfmt, _)), rest) ->
      make_printf
        (fun hacc -> make_printf k (Acc_formatting_gen (acc, Acc_open_box hacc)) rest)
        End_of_acc
        hfmt
  | Reader rest -> fun _x -> make_printf k acc rest
  | Scan_char_set (_w_opt, _cs, rest) ->
      fun s -> make_printf k (Acc_data_string (acc, s)) rest
  | Scan_get_counter (_cnt, rest) ->
      fun n -> make_printf k (Acc_data_string (acc, string_of_int n)) rest
  | Scan_next_char rest -> fun ch -> make_printf k (Acc_data_char (acc, ch)) rest
  | Ignored_param (ign, rest) -> make_ignored_printf k acc ign rest
  | Custom (arity, mk_fn, rest) ->
      apply_custom arity (mk_fn ()) (fun s -> make_printf k (Acc_data_string (acc, s)) rest)

(** Helper interpreting `(x, string -> a) padding` for `%s` and `%S`. *)
and make_string_pad :
    type x a b c d e f.
    ((b, c) acc -> f) ->
    (b, c) acc ->
    (a, b, c, d, e, f) fmt ->
    (x, string -> a) padding ->
    (string -> string) ->
    x =
 fun k acc rest pad xform ->
  make_val_pad k acc rest pad xform

(** Generic helper interpreting `(x, v -> a) padding` for non-numeric conversions. *)
and make_val_pad :
    type x v a b c d e f.
    ((b, c) acc -> f) ->
    (b, c) acc ->
    (a, b, c, d, e, f) fmt ->
    (x, v -> a) padding ->
    (v -> string) ->
    x =
 fun k acc rest pad render ->
  match pad with
  | No_padding -> fun v -> make_printf k (Acc_data_string (acc, render v)) rest
  | Lit_padding (pty, w) ->
      let pm = pad_mode_of_lit false pty w in
      fun v -> make_printf k (Acc_data_string (acc, pad_text pm (render v))) rest
  | Arg_padding pty ->
      fun w v ->
        let pm = pad_mode_of_arg false pty w in
        make_printf k (Acc_data_string (acc, pad_text pm (render v))) rest

(** Helper interpreting `(x, y) padding` and `(y, v -> a) precision` for numeric conversions. *)
and make_pad_prec :
    type x y v a b c d e f.
    ((b, c) acc -> f) ->
    (b, c) acc ->
    (a, b, c, d, e, f) fmt ->
    (x, y) padding ->
    (y, v -> a) precision ->
    (pad_mode -> int option -> v -> string) ->
    x =
 fun k acc rest pad prec render ->
  match pad with
  | No_padding -> make_prec_only k acc rest Pad_none prec render
  | Lit_padding (pty, w) ->
      make_prec_only k acc rest (pad_mode_of_lit true pty w) prec render
  | Arg_padding pty ->
      fun w -> make_prec_only k acc rest (pad_mode_of_arg true pty w) prec render

(** Helper interpreting `(y, v -> a) precision` once [pad_m] is resolved. *)
and make_prec_only :
    type y v a b c d e f.
    ((b, c) acc -> f) ->
    (b, c) acc ->
    (a, b, c, d, e, f) fmt ->
    pad_mode ->
    (y, v -> a) precision ->
    (pad_mode -> int option -> v -> string) ->
    y =
 fun k acc rest pad_m prec render ->
  match prec with
  | No_precision -> fun v -> make_printf k (Acc_data_string (acc, render pad_m None v)) rest
  | Lit_precision p ->
      fun v -> make_printf k (Acc_data_string (acc, render pad_m (Some p) v)) rest
  | Arg_precision ->
      fun p v ->
        let cl = if p < 0 then 0 else p in
        make_printf k (Acc_data_string (acc, render pad_m (Some cl) v)) rest

(** Helper handling `%_` [Ignored_param] nodes inside {!make_printf}. *)
and make_ignored_printf :
    type a b c d y x e f.
    ((b, c) acc -> f) ->
    (b, c) acc ->
    (a, b, c, d, y, x) ignored ->
    (x, b, c, y, e, f) fmt ->
    a =
 fun k acc ign rest ->
  match ign with
  | Ignored_char -> make_printf k acc rest
  | Ignored_caml_char -> make_printf k acc rest
  | Ignored_string _ -> make_printf k acc rest
  | Ignored_caml_string _ -> make_printf k acc rest
  | Ignored_int _ -> make_printf k acc rest
  | Ignored_int32 _ -> make_printf k acc rest
  | Ignored_nativeint _ -> make_printf k acc rest
  | Ignored_int64 _ -> make_printf k acc rest
  | Ignored_float _ -> make_printf k acc rest
  | Ignored_bool _ -> make_printf k acc rest
  | Ignored_format_arg _ -> make_printf k acc rest
  | Ignored_format_subst (_, sub_ty) ->
      delay_by_fmtty sub_ty (fun () -> make_printf k acc rest)
  | Ignored_reader -> make_printf k acc rest
  | Ignored_scan_char_set _ -> make_printf k acc rest
  | Ignored_scan_get_counter _ -> make_printf k acc rest
  | Ignored_scan_next_char -> make_printf k acc rest

(** [make_iprintf k state fmt] consumes all curried arguments of [fmt] without formatting.
    @param k final continuation receiving [state].
    @param state opaque receiver witness.
    @param fmt typed {!fmt} GADT tree.
    @return curried silent consumer of type ['a]. *)
let make_iprintf :
    type s a b c d e f. (s -> f) -> s -> (a, b, c, d, e, f) fmt -> a =
 fun k state fmt -> delay_by_fmtty (fmtty_of_fmt fmt) (fun () -> k state)

(** Parses consecutive ASCII decimal digits starting at [idx] in [s]. *)
let parse_uint_digits (s : string) (idx : int) : int * int =
  let slen = str_len s in
  let rec loop (i : int) (acc : int) : int * int =
    if i >= slen then (acc, i)
    else (
      let code = char_to_code (str_unsafe_get s i) in
      if code >= 48 && code <= 57 then loop (i + 1) ((acc * 10) + (code - 48)) else (acc, i))
  in
  loop idx 0

(** Untyped padding token for runtime format-string parsing. *)
type raw_pad_tok =
  | Rpad_none
  | Rpad_lit of padty * int
  | Rpad_arg of padty

(** Untyped precision token for runtime format-string parsing. *)
type raw_prec_tok =
  | Rprec_none
  | Rprec_lit of int
  | Rprec_arg

(** Untyped parsed format directive used by {!format_of_string_fmtty}. *)
type raw_fmt_tok =
  | Rtok_str_lit of string
  | Rtok_chr_lit of char
  | Rtok_flush
  | Rtok_fmt_lit of formatting_lit
  | Rtok_open_box of string
  | Rtok_open_tag of string
  | Rtok_char of bool
  | Rtok_scan_next_char
  | Rtok_string of bool * raw_pad_tok
  | Rtok_bool of raw_pad_tok
  | Rtok_int of char * int_conv * raw_pad_tok * raw_prec_tok
  | Rtok_float of float_conv * raw_pad_tok * raw_prec_tok
  | Rtok_alpha
  | Rtok_theta
  | Rtok_reader
  | Rtok_charset of int option * string
  | Rtok_counter of counter
  | Rtok_subfmt of bool * int option * string
  | Rtok_ignored_reader
  | Rtok_ignored_plain of (unit, unit, unit, unit, unit, unit) ignored

(** Builds a 32-byte `char_set` bitmap string for `%[...]` starting right after `[` in [fstr]. *)
let parse_runtime_charset (fstr : string) (start : int) : int * string =
  let slen = str_len fstr in
  let i = ref start in
  let negated =
    if !i < slen && str_unsafe_get fstr !i = '^' then (
      incr i;
      true)
    else false
  in
  let bmp = caml_create_bytes 32 in
  caml_fill_bytes bmp 0 32 (code_to_char 0);
  let set_bit (code : int) : unit =
    let byte_i = code lsr 3 in
    let mask = 1 lsl (code land 7) in
    let cur = char_to_code (caml_bytes_unsafe_get bmp byte_i) in
    caml_bytes_unsafe_set bmp byte_i (code_to_char (cur lor mask))
  in
  if !i < slen && (str_unsafe_get fstr !i = ']' || str_unsafe_get fstr !i = '-') then (
    set_bit (char_to_code (str_unsafe_get fstr !i));
    incr i);
  while !i < slen && str_unsafe_get fstr !i <> ']' do
    let lo = char_to_code (str_unsafe_get fstr !i) in
    if
      !i + 2 < slen
      && str_unsafe_get fstr (!i + 1) = '-'
      && str_unsafe_get fstr (!i + 2) <> ']'
    then (
      let hi = char_to_code (str_unsafe_get fstr (!i + 2)) in
      for c = lo to hi do
        set_bit c
      done;
      i := !i + 3)
    else (
      set_bit lo;
      incr i)
  done;
  if !i >= slen then failwith "format_of_string: unclosed character set %[...]";
  if negated then
    for bi = 0 to 31 do
      let cur = char_to_code (caml_bytes_unsafe_get bmp bi) in
      caml_bytes_unsafe_set bmp bi (code_to_char (cur lxor 0xff))
    done;
  (!i + 1, caml_string_of_bytes bmp)

(** Finds matching `%}` or `%)` delimiter starting at [start] in [fstr]. *)
let find_subfmt_end (fstr : string) (start : int) (close_ch : char) : int * string =
  let slen = str_len fstr in
  let rec loop (i : int) (depth : int) : int =
    if i + 1 >= slen then failwith "format_of_string: unclosed sub-format"
    else if str_unsafe_get fstr i = '%' then (
      let nxt = str_unsafe_get fstr (i + 1) in
      if nxt = '%' then loop (i + 2) depth
      else if nxt = close_ch then
        if depth = 0 then i else loop (i + 2) (depth - 1)
      else if (close_ch = '}' && nxt = '{') || (close_ch = ')' && nxt = '(') then
        loop (i + 2) (depth + 1)
      else loop (i + 2) depth)
    else loop (i + 1) depth
  in
  let end_i = loop start 0 in
  let b = create_char_buffer (end_i - start + 1) in
  if end_i > start then buffer_add_substring b fstr start (end_i - start);
  (end_i + 2, buffer_contents b)

(** Maps `(conv_ch, plus, space, alt)` to {!int_conv}. *)
let make_runtime_int_conv (conv : char) (plus : bool) (space : bool) (alt : bool) : int_conv =
  match conv with
  | 'd' -> if plus then Int_pd else if space then Int_sd else Int_d
  | 'i' -> if plus then Int_pi else if space then Int_si else Int_i
  | 'u' -> Int_u
  | 'x' -> if alt then Int_Cx else Int_x
  | 'X' -> if alt then Int_CX else Int_X
  | 'o' -> if alt then Int_Co else Int_o
  | 'b' -> if alt then Int_Cb else Int_b
  | _ -> failwith "format_of_string: invalid int conversion"

(** Parses runtime format string [fstr] into untyped {!raw_fmt_tok} items. *)
let parse_raw_fmt_tokens (fstr : string) : raw_fmt_tok list =
  let slen = str_len fstr in
  let lit_buf = create_char_buffer 32 in
  let flush_lit (acc : raw_fmt_tok list) : raw_fmt_tok list =
    let n = buffer_length lit_buf in
    if n = 0 then acc
    else if n = 1 then (
      let s = buffer_contents lit_buf in
      buffer_clear lit_buf;
      Rtok_chr_lit (str_unsafe_get s 0) :: acc)
    else (
      let s = buffer_contents lit_buf in
      buffer_clear lit_buf;
      Rtok_str_lit s :: acc)
  in
  let rec rev_toks (acc : raw_fmt_tok list) (rem : raw_fmt_tok list) : raw_fmt_tok list =
    match rem with [] -> acc | h :: t -> rev_toks (h :: acc) t
  in
  let rec parse_flags (i : int) (left : bool) (zero : bool) (plus : bool) (space : bool) (alt : bool)
      =
    if i >= slen then failwith "format_of_string: trailing '%'"
    else
      match str_unsafe_get fstr i with
      | '-' -> parse_flags (i + 1) true zero plus space alt
      | '0' -> parse_flags (i + 1) left true plus space alt
      | '+' -> parse_flags (i + 1) left zero true space alt
      | ' ' -> parse_flags (i + 1) left zero plus true alt
      | '#' -> parse_flags (i + 1) left zero plus space true
      | _ -> (i, left, zero, plus, space, alt)
  in
  let rec scan (i : int) (acc : raw_fmt_tok list) : raw_fmt_tok list =
    if i >= slen then rev_toks [] (flush_lit acc)
    else
      let ch = str_unsafe_get fstr i in
      if ch = '@' then
        if i + 1 >= slen then failwith "format_of_string: trailing '@'"
        else (
          let acc1 = flush_lit acc in
          let nxt = str_unsafe_get fstr (i + 1) in
          match nxt with
          | ']' -> scan (i + 2) (Rtok_fmt_lit Close_box :: acc1)
          | '}' -> scan (i + 2) (Rtok_fmt_lit Close_tag :: acc1)
          | '?' -> scan (i + 2) (Rtok_fmt_lit FFlush :: acc1)
          | '\n' -> scan (i + 2) (Rtok_fmt_lit Force_newline :: acc1)
          | '.' -> scan (i + 2) (Rtok_fmt_lit Flush_newline :: acc1)
          | '@' -> scan (i + 2) (Rtok_fmt_lit Escaped_at :: acc1)
          | ' ' -> scan (i + 2) (Rtok_fmt_lit (Break ("@ ", 1, 0)) :: acc1)
          | ',' -> scan (i + 2) (Rtok_fmt_lit (Break ("@,", 0, 0)) :: acc1)
          | '[' | '{' ->
              if i + 2 < slen && str_unsafe_get fstr (i + 2) = '<' then (
                let rec find_gt (j : int) : int =
                  if j >= slen then failwith "format_of_string: unclosed '@[<'"
                  else if str_unsafe_get fstr j = '>' then j
                  else find_gt (j + 1)
                in
                let gt = find_gt (i + 3) in
                let hb = create_char_buffer (gt - i) in
                buffer_add_substring hb fstr (i + 2) (gt - i - 1);
                let hdr = buffer_contents hb in
                let tok = if nxt = '[' then Rtok_open_box hdr else Rtok_open_tag hdr in
                scan (gt + 1) (tok :: acc1))
              else
                let tok = if nxt = '[' then Rtok_open_box "" else Rtok_open_tag "" in
                scan (i + 2) (tok :: acc1)
          | ';' ->
              if i + 2 < slen && str_unsafe_get fstr (i + 2) = '<' then (
                let rec find_gt (j : int) : int =
                  if j >= slen then failwith "format_of_string: unclosed '@;<'"
                  else if str_unsafe_get fstr j = '>' then j
                  else find_gt (j + 1)
                in
                let gt = find_gt (i + 3) in
                let w, p1 = parse_uint_digits fstr (i + 3) in
                let p2 =
                  if p1 < gt && str_unsafe_get fstr p1 = ' ' then p1 + 1 else p1
                in
                let neg_o, p3 =
                  if p2 < gt && str_unsafe_get fstr p2 = '-' then (true, p2 + 1) else (false, p2)
                in
                let o_mag, _ = parse_uint_digits fstr p3 in
                let off = if neg_o then -o_mag else o_mag in
                let tb = create_char_buffer (gt - i + 2) in
                buffer_add_substring tb fstr i (gt - i + 1);
                scan (gt + 1) (Rtok_fmt_lit (Break (buffer_contents tb, w, off)) :: acc1))
              else scan (i + 2) (Rtok_fmt_lit (Break ("@;", 1, 0)) :: acc1)
          | other -> scan (i + 2) (Rtok_fmt_lit (Scan_indic other) :: acc1))
      else if ch <> '%' then (
        buffer_add_char lit_buf ch;
        scan (i + 1) acc)
      else if i + 1 >= slen then failwith "format_of_string: trailing '%'"
      else
        match str_unsafe_get fstr (i + 1) with
        | '%' ->
            buffer_add_char lit_buf '%';
            scan (i + 2) acc
        | '@' ->
            buffer_add_char lit_buf '@';
            scan (i + 2) acc
        | ',' -> scan (i + 2) acc
        | '!' ->
            let acc1 = flush_lit acc in
            scan (i + 2) (Rtok_flush :: acc1)
        | _ ->
            let acc1 = flush_lit acc in
            let is_ign, i_start =
              if str_unsafe_get fstr (i + 1) = '_' then (true, i + 2) else (false, i + 1)
            in
            let i1, left, zero, plus, space, alt =
              parse_flags i_start false false false false false
            in
            let pty = if left then Left else if zero then Zeros else Right in
            let rpad, pad_opt, i2 =
              if i1 < slen && str_unsafe_get fstr i1 = '*' then
                if is_ign then failwith "format_of_string: '%_*' unsupported"
                else (Rpad_arg pty, None, i1 + 1)
              else
                let w, nx = parse_uint_digits fstr i1 in
                if nx > i1 then (Rpad_lit (pty, w), Some w, nx)
                else if zero then (Rpad_lit (Zeros, 0), Some 0, i1)
                else (Rpad_none, None, i1)
            in
            let rprec, prec_opt, i3 =
              if i2 < slen && str_unsafe_get fstr i2 = '.' then
                if i2 + 1 < slen && str_unsafe_get fstr (i2 + 1) = '*' then
                  if is_ign then failwith "format_of_string: '%_.*' unsupported"
                  else (Rprec_arg, None, i2 + 2)
                else
                  let p, nx = parse_uint_digits fstr (i2 + 1) in
                  (Rprec_lit p, Some p, nx)
              else (Rprec_none, None, i2)
            in
            let imod, i4 =
              if i3 + 1 < slen then
                match str_unsafe_get fstr i3 with
                | ('l' | 'n' | 'L') as m -> (
                    match str_unsafe_get fstr (i3 + 1) with
                    | 'd' | 'i' | 'u' | 'x' | 'X' | 'o' | 'b' -> (m, i3 + 1)
                    | _ -> ('i', i3))
                | _ -> ('i', i3)
              else ('i', i3)
            in
            if i4 >= slen then failwith "format_of_string: incomplete '%'"
            else
              let conv = str_unsafe_get fstr i4 in
              if is_ign then
                match conv with
                | 'c' ->
                    let ig = if pad_opt = Some 0 then Ignored_scan_next_char else Ignored_char in
                    scan (i4 + 1) (Rtok_ignored_plain ig :: acc1)
                | 'C' -> scan (i4 + 1) (Rtok_ignored_plain Ignored_caml_char :: acc1)
                | 's' -> scan (i4 + 1) (Rtok_ignored_plain (Ignored_string pad_opt) :: acc1)
                | 'S' -> scan (i4 + 1) (Rtok_ignored_plain (Ignored_caml_string pad_opt) :: acc1)
                | 'B' -> scan (i4 + 1) (Rtok_ignored_plain (Ignored_bool pad_opt) :: acc1)
                | 'b' when imod = 'i' && not alt && not plus && not space && not zero ->
                    scan (i4 + 1) (Rtok_ignored_plain (Ignored_bool pad_opt) :: acc1)
                | 'd' | 'i' | 'u' | 'x' | 'X' | 'o' | 'b' ->
                    let ic = make_runtime_int_conv conv plus space alt in
                    let ig =
                      match imod with
                      | 'l' -> Ignored_int32 (ic, pad_opt)
                      | 'n' -> Ignored_nativeint (ic, pad_opt)
                      | 'L' -> Ignored_int64 (ic, pad_opt)
                      | _ -> Ignored_int (ic, pad_opt)
                    in
                    scan (i4 + 1) (Rtok_ignored_plain ig :: acc1)
                | 'f' | 'F' | 'e' | 'E' | 'g' | 'G' | 'h' | 'H' ->
                    scan (i4 + 1) (Rtok_ignored_plain (Ignored_float (pad_opt, prec_opt)) :: acc1)
                | 'r' -> scan (i4 + 1) (Rtok_ignored_reader :: acc1)
                | '[' ->
                    let nx, cs = parse_runtime_charset fstr (i4 + 1) in
                    scan nx (Rtok_ignored_plain (Ignored_scan_char_set (pad_opt, cs)) :: acc1)
                | 'l' ->
                    scan (i4 + 1) (Rtok_ignored_plain (Ignored_scan_get_counter Line_counter) :: acc1)
                | 'n' ->
                    scan (i4 + 1) (Rtok_ignored_plain (Ignored_scan_get_counter Char_counter) :: acc1)
                | 'N' | 'L' ->
                    scan (i4 + 1) (Rtok_ignored_plain (Ignored_scan_get_counter Token_counter) :: acc1)
                | _ -> failwith "format_of_string: unsupported ignored conversion"
              else
                match conv with
                | 'c' ->
                    let tok = if pad_opt = Some 0 then Rtok_scan_next_char else Rtok_char false in
                    scan (i4 + 1) (tok :: acc1)
                | 'C' -> scan (i4 + 1) (Rtok_char true :: acc1)
                | 's' -> scan (i4 + 1) (Rtok_string (false, rpad) :: acc1)
                | 'S' -> scan (i4 + 1) (Rtok_string (true, rpad) :: acc1)
                | 'B' -> scan (i4 + 1) (Rtok_bool rpad :: acc1)
                | 'b' when imod = 'i' && not alt && not plus && not space && not zero ->
                    scan (i4 + 1) (Rtok_bool rpad :: acc1)
                | 'd' | 'i' | 'u' | 'x' | 'X' | 'o' | 'b' ->
                    let ic = make_runtime_int_conv conv plus space alt in
                    scan (i4 + 1) (Rtok_int (imod, ic, rpad, rprec) :: acc1)
                | ('f' | 'F' | 'e' | 'E' | 'g' | 'G' | 'h' | 'H') as fk ->
                    let fconv_flag =
                      if plus then Float_flag_plus
                      else if space then Float_flag_space
                      else Float_flag_plain
                    in
                    let fconv_kind =
                      match fk with
                      | 'f' -> Float_f
                      | 'e' -> Float_e
                      | 'E' -> Float_E
                      | 'g' -> Float_g
                      | 'G' -> Float_G
                      | 'F' -> Float_F
                      | 'h' -> Float_h
                      | _ -> Float_H
                    in
                    scan (i4 + 1) (Rtok_float ({ fconv_flag; fconv_kind }, rpad, rprec) :: acc1)
                | 'a' -> scan (i4 + 1) (Rtok_alpha :: acc1)
                | 't' -> scan (i4 + 1) (Rtok_theta :: acc1)
                | 'r' -> scan (i4 + 1) (Rtok_reader :: acc1)
                | '[' ->
                    let nx, cs = parse_runtime_charset fstr (i4 + 1) in
                    scan nx (Rtok_charset (pad_opt, cs) :: acc1)
                | 'l' -> scan (i4 + 1) (Rtok_counter Line_counter :: acc1)
                | 'n' -> scan (i4 + 1) (Rtok_counter Char_counter :: acc1)
                | 'N' | 'L' -> scan (i4 + 1) (Rtok_counter Token_counter :: acc1)
                | '{' ->
                    let nx, sub = find_subfmt_end fstr (i4 + 1) '}' in
                    scan nx (Rtok_subfmt (false, pad_opt, sub) :: acc1)
                | '(' ->
                    let nx, sub = find_subfmt_end fstr (i4 + 1) ')' in
                    scan nx (Rtok_subfmt (true, pad_opt, sub) :: acc1)
                | _ -> failwith "format_of_string: invalid conversion specifier"
  in
  scan 0 []

(** Re-indexes a parameterless {!ignored} witness across arbitrary `(a, b, c, d)` indices. *)
let retype_plain_ignored :
    type a b c d.
    (unit, unit, unit, unit, unit, unit) ignored -> (a, b, c, d, d, a) ignored = function
  | Ignored_char -> Ignored_char
  | Ignored_caml_char -> Ignored_caml_char
  | Ignored_string p -> Ignored_string p
  | Ignored_caml_string p -> Ignored_caml_string p
  | Ignored_int (c, p) -> Ignored_int (c, p)
  | Ignored_int32 (c, p) -> Ignored_int32 (c, p)
  | Ignored_nativeint (c, p) -> Ignored_nativeint (c, p)
  | Ignored_int64 (c, p) -> Ignored_int64 (c, p)
  | Ignored_float (p, q) -> Ignored_float (p, q)
  | Ignored_bool p -> Ignored_bool p
  | Ignored_scan_char_set (p, cs) -> Ignored_scan_char_set (p, cs)
  | Ignored_scan_get_counter cnt -> Ignored_scan_get_counter cnt
  | Ignored_scan_next_char -> Ignored_scan_next_char
  | _ -> Ignored_char

(** Type-checks untyped [toks] against target [fmtty] GADT witness. *)
let rec check_toks_against_fmtty :
    type a b c d e f.
    raw_fmt_tok list -> (a, b, c, d, e, f) fmtty -> (a, b, c, d, e, f) fmt =
 fun toks fmtty ->
  match toks with
  | [] -> (
      match fmtty with
      | End_of_fmtty -> End_of_format
      | _ -> failwith "format_of_string: premature end of format string")
  | Rtok_str_lit s :: rest -> String_literal (s, check_toks_against_fmtty rest fmtty)
  | Rtok_chr_lit c :: rest -> Char_literal (c, check_toks_against_fmtty rest fmtty)
  | Rtok_flush :: rest -> Flush (check_toks_against_fmtty rest fmtty)
  | Rtok_fmt_lit fl :: rest -> Formatting_lit (fl, check_toks_against_fmtty rest fmtty)
  | Rtok_open_box hdr :: rest ->
      let hfmt =
        if str_len hdr = 0 then End_of_format else String_literal (hdr, End_of_format)
      in
      Formatting_gen (Open_box (Format (hfmt, hdr)), check_toks_against_fmtty rest fmtty)
  | Rtok_open_tag hdr :: rest ->
      let hfmt =
        if str_len hdr = 0 then End_of_format else String_literal (hdr, End_of_format)
      in
      Formatting_gen (Open_tag (Format (hfmt, hdr)), check_toks_against_fmtty rest fmtty)
  | Rtok_ignored_plain ig :: rest ->
      Ignored_param (retype_plain_ignored ig, check_toks_against_fmtty rest fmtty)
  | Rtok_ignored_reader :: rest -> (
      match fmtty with
      | Ignored_reader_ty r -> Ignored_param (Ignored_reader, check_toks_against_fmtty rest r)
      | _ -> failwith "format_of_string: unexpected %_r")
  | Rtok_char is_caml :: rest -> (
      match fmtty with
      | Char_ty r ->
          let tl = check_toks_against_fmtty rest r in
          if is_caml then Caml_char tl else Char tl
      | _ -> failwith "format_of_string: %c/%C type mismatch")
  | Rtok_scan_next_char :: rest -> (
      match fmtty with
      | Char_ty r -> Scan_next_char (check_toks_against_fmtty rest r)
      | _ -> failwith "format_of_string: %0c type mismatch")
  | Rtok_string (is_caml, rpad) :: rest -> (
      match (rpad, fmtty) with
      | Rpad_none, String_ty r ->
          let tl = check_toks_against_fmtty rest r in
          if is_caml then Caml_string (No_padding, tl) else String (No_padding, tl)
      | Rpad_lit (p, w), String_ty r ->
          let tl = check_toks_against_fmtty rest r in
          if is_caml then Caml_string (Lit_padding (p, w), tl)
          else String (Lit_padding (p, w), tl)
      | Rpad_arg p, Int_ty (String_ty r) ->
          let tl = check_toks_against_fmtty rest r in
          if is_caml then Caml_string (Arg_padding p, tl) else String (Arg_padding p, tl)
      | _ -> failwith "format_of_string: %s/%S type mismatch")
  | Rtok_bool rpad :: rest -> (
      match (rpad, fmtty) with
      | Rpad_none, Bool_ty r -> Bool (No_padding, check_toks_against_fmtty rest r)
      | Rpad_lit (p, w), Bool_ty r -> Bool (Lit_padding (p, w), check_toks_against_fmtty rest r)
      | Rpad_arg p, Int_ty (Bool_ty r) -> Bool (Arg_padding p, check_toks_against_fmtty rest r)
      | _ -> failwith "format_of_string: %B/%b type mismatch")
  | Rtok_charset (w, cs) :: rest -> (
      match fmtty with
      | String_ty r -> Scan_char_set (w, cs, check_toks_against_fmtty rest r)
      | _ -> failwith "format_of_string: %[...] type mismatch")
  | Rtok_counter cnt :: rest -> (
      match fmtty with
      | Int_ty r -> Scan_get_counter (cnt, check_toks_against_fmtty rest r)
      | _ -> failwith "format_of_string: counter type mismatch")
  | Rtok_alpha :: rest -> (
      match fmtty with
      | Alpha_ty r -> Alpha (check_toks_against_fmtty rest r)
      | _ -> failwith "format_of_string: %a type mismatch")
  | Rtok_theta :: rest -> (
      match fmtty with
      | Theta_ty r -> Theta (check_toks_against_fmtty rest r)
      | _ -> failwith "format_of_string: %t type mismatch")
  | Rtok_reader :: rest -> (
      match fmtty with
      | Reader_ty r -> Reader (check_toks_against_fmtty rest r)
      | _ -> failwith "format_of_string: %r type mismatch")
  | Rtok_subfmt (false, pad_opt, sub_str) :: rest -> (
      match fmtty with
      | Format_arg_ty (sub_ty, r) ->
          let _ = check_toks_against_fmtty (parse_raw_fmt_tokens sub_str) sub_ty in
          Format_arg (pad_opt, sub_ty, check_toks_against_fmtty rest r)
      | _ -> failwith "format_of_string: %{...%} type mismatch")
  | Rtok_subfmt (true, pad_opt, sub_str) :: rest -> (
      match fmtty with
      | Format_subst_ty (sub_rel1, sub_rel2, r) -> (
          match unify_fmtty_rel_tails sub_rel1 sub_rel2 with
          | Type_refl, Type_refl ->
              let _ =
                check_toks_against_fmtty (parse_raw_fmt_tokens sub_str) (erase_rel sub_rel1)
              in
              Format_subst (pad_opt, sub_rel1, check_toks_against_fmtty rest r))
      | _ -> failwith "format_of_string: %(...%) type mismatch")
  | Rtok_float (fc, rpad, rprec) :: rest ->
      check_float_tok fc rpad rprec rest fmtty
  | Rtok_int (imod, ic, rpad, rprec) :: rest ->
      check_int_tok imod ic rpad rprec rest fmtty

(** Type-checks a floating-point conversion token against [fmtty]. *)
and check_float_tok :
    type a b c d e f.
    float_conv ->
    raw_pad_tok ->
    raw_prec_tok ->
    raw_fmt_tok list ->
    (a, b, c, d, e, f) fmtty ->
    (a, b, c, d, e, f) fmt =
 fun fc rpad rprec rest fmtty ->
  let sp () = match rpad with Rpad_lit (p, w) -> Lit_padding (p, w) | _ -> No_padding in
  let sq () = match rprec with Rprec_lit q -> Lit_precision q | _ -> No_precision in
  match (rpad, rprec, fmtty) with
  | (Rpad_none | Rpad_lit _), (Rprec_none | Rprec_lit _), Float_ty r ->
      Float (fc, sp (), sq (), check_toks_against_fmtty rest r)
  | Rpad_arg p, (Rprec_none | Rprec_lit _), Int_ty (Float_ty r) ->
      Float (fc, Arg_padding p, sq (), check_toks_against_fmtty rest r)
  | (Rpad_none | Rpad_lit _), Rprec_arg, Int_ty (Float_ty r) ->
      Float (fc, sp (), Arg_precision, check_toks_against_fmtty rest r)
  | Rpad_arg p, Rprec_arg, Int_ty (Int_ty (Float_ty r)) ->
      Float (fc, Arg_padding p, Arg_precision, check_toks_against_fmtty rest r)
  | _ -> failwith "format_of_string: float conversion type mismatch"

(** Type-checks an integer conversion token (`int`, `int32`, `nativeint`, `int64`) against [fmtty]. *)
and check_int_tok :
    type a b c d e f.
    char ->
    int_conv ->
    raw_pad_tok ->
    raw_prec_tok ->
    raw_fmt_tok list ->
    (a, b, c, d, e, f) fmtty ->
    (a, b, c, d, e, f) fmt =
 fun imod ic rpad rprec rest fmtty ->
  let sp () = match rpad with Rpad_lit (p, w) -> Lit_padding (p, w) | _ -> No_padding in
  let sq () = match rprec with Rprec_lit q -> Lit_precision q | _ -> No_precision in
  match (imod, rpad, rprec, fmtty) with
  | 'i', (Rpad_none | Rpad_lit _), (Rprec_none | Rprec_lit _), Int_ty r ->
      Int (ic, sp (), sq (), check_toks_against_fmtty rest r)
  | 'i', Rpad_arg p, (Rprec_none | Rprec_lit _), Int_ty (Int_ty r) ->
      Int (ic, Arg_padding p, sq (), check_toks_against_fmtty rest r)
  | 'i', (Rpad_none | Rpad_lit _), Rprec_arg, Int_ty (Int_ty r) ->
      Int (ic, sp (), Arg_precision, check_toks_against_fmtty rest r)
  | 'i', Rpad_arg p, Rprec_arg, Int_ty (Int_ty (Int_ty r)) ->
      Int (ic, Arg_padding p, Arg_precision, check_toks_against_fmtty rest r)
  | 'l', (Rpad_none | Rpad_lit _), (Rprec_none | Rprec_lit _), Int32_ty r ->
      Int32 (ic, sp (), sq (), check_toks_against_fmtty rest r)
  | 'l', Rpad_arg p, (Rprec_none | Rprec_lit _), Int_ty (Int32_ty r) ->
      Int32 (ic, Arg_padding p, sq (), check_toks_against_fmtty rest r)
  | 'l', (Rpad_none | Rpad_lit _), Rprec_arg, Int_ty (Int32_ty r) ->
      Int32 (ic, sp (), Arg_precision, check_toks_against_fmtty rest r)
  | 'l', Rpad_arg p, Rprec_arg, Int_ty (Int_ty (Int32_ty r)) ->
      Int32 (ic, Arg_padding p, Arg_precision, check_toks_against_fmtty rest r)
  | 'n', (Rpad_none | Rpad_lit _), (Rprec_none | Rprec_lit _), Nativeint_ty r ->
      Nativeint (ic, sp (), sq (), check_toks_against_fmtty rest r)
  | 'n', Rpad_arg p, (Rprec_none | Rprec_lit _), Int_ty (Nativeint_ty r) ->
      Nativeint (ic, Arg_padding p, sq (), check_toks_against_fmtty rest r)
  | 'n', (Rpad_none | Rpad_lit _), Rprec_arg, Int_ty (Nativeint_ty r) ->
      Nativeint (ic, sp (), Arg_precision, check_toks_against_fmtty rest r)
  | 'n', Rpad_arg p, Rprec_arg, Int_ty (Int_ty (Nativeint_ty r)) ->
      Nativeint (ic, Arg_padding p, Arg_precision, check_toks_against_fmtty rest r)
  | 'L', (Rpad_none | Rpad_lit _), (Rprec_none | Rprec_lit _), Int64_ty r ->
      Int64 (ic, sp (), sq (), check_toks_against_fmtty rest r)
  | 'L', Rpad_arg p, (Rprec_none | Rprec_lit _), Int_ty (Int64_ty r) ->
      Int64 (ic, Arg_padding p, sq (), check_toks_against_fmtty rest r)
  | 'L', (Rpad_none | Rpad_lit _), Rprec_arg, Int_ty (Int64_ty r) ->
      Int64 (ic, sp (), Arg_precision, check_toks_against_fmtty rest r)
  | 'L', Rpad_arg p, Rprec_arg, Int_ty (Int_ty (Int64_ty r)) ->
      Int64 (ic, Arg_padding p, Arg_precision, check_toks_against_fmtty rest r)
  | _ -> failwith "format_of_string: integer conversion type mismatch"

(** [format_of_string_fmtty str fmtty] parses runtime format string [str] against [fmtty].
    @param str runtime format specification string.
    @param fmtty target format-type GADT witness.
    @return validated {!format6} value. *)
let format_of_string_fmtty
    (str : string)
    (fmtty : ('a, 'b, 'c, 'd, 'e, 'f) fmtty) : ('a, 'b, 'c, 'd, 'e, 'f) format6 =
  let toks = parse_raw_fmt_tokens str in
  Format (check_toks_against_fmtty toks fmtty, str)

(** [format_of_string_format str witness] parses runtime format string [str] against [witness].
    @param str runtime format specification string.
    @param witness static {!format6} witness.
    @return validated {!format6} value. *)
let format_of_string_format
    (str : string)
    (Format (wfmt, _wstr) : ('a, 'b, 'c, 'd, 'e, 'f) format6) :
    ('a, 'b, 'c, 'd, 'e, 'f) format6 =
  format_of_string_fmtty str (fmtty_of_fmt wfmt)

(** [tokenize_format_string fmt_str] tokenizes OCaml `%` conversions and literal runs in [fmt_str].
    @param fmt_str raw format string.
    @return ordered list of {!format_segment} items. *)
let tokenize_format_string (fmt_str : string) : format_segment list =
  let slen = str_len fmt_str in
  let lit_buf = create_char_buffer 32 in
  let flush_lit (acc : format_segment list) : format_segment list =
    if buffer_length lit_buf = 0 then acc
    else (
      let s = buffer_contents lit_buf in
      buffer_clear lit_buf;
      Seg_literal s :: acc)
  in
  let rec rev_segs (acc : format_segment list) (rem : format_segment list) : format_segment list =
    match rem with [] -> acc | h :: t -> rev_segs (h :: acc) t
  in
  let rec parse_flags (i : int) (left : bool) (zero : bool) (plus : bool) (space : bool) (alt : bool)
      : int * bool * bool * bool * bool * bool =
    if i >= slen then invalid_arg "CamlinternalFormat.tokenize_format_string: trailing '%'"
    else
      match str_unsafe_get fmt_str i with
      | '-' -> parse_flags (i + 1) true zero plus space alt
      | '0' -> parse_flags (i + 1) left true plus space alt
      | '+' -> parse_flags (i + 1) left zero true space alt
      | ' ' -> parse_flags (i + 1) left zero plus true alt
      | '#' -> parse_flags (i + 1) left zero plus space true
      | _ -> (i, left, zero, plus, space, alt)
  in
  let rec scan (i : int) (acc : format_segment list) : format_segment list =
    if i >= slen then rev_segs [] (flush_lit acc)
    else if str_unsafe_get fmt_str i <> '%' then (
      buffer_add_char lit_buf (str_unsafe_get fmt_str i);
      scan (i + 1) acc)
    else if i + 1 < slen && str_unsafe_get fmt_str (i + 1) = '%' then (
      buffer_add_char lit_buf '%';
      scan (i + 2) acc)
    else if i + 1 < slen && str_unsafe_get fmt_str (i + 1) = '!' then (
      let acc1 = flush_lit acc in
      scan (i + 2) (Seg_flush :: acc1))
    else (
      let acc1 = flush_lit acc in
      let i1, left, zero, plus, space, alt = parse_flags (i + 1) false false false false false in
      let width, i2 = parse_uint_digits fmt_str i1 in
      let has_width = i2 > i1 in
      let pad =
        if not has_width then Pad_none
        else if left then Pad_left width
        else if zero then Pad_zeros width
        else Pad_right width
      in
      let prec, i3 =
        if i2 < slen && str_unsafe_get fmt_str i2 = '.' then (
          let p, next_i = parse_uint_digits fmt_str (i2 + 1) in
          (Some p, next_i))
        else (None, i2)
      in
      let len_mod, i4 =
        if i3 < slen then
          match str_unsafe_get fmt_str i3 with
          | ('l' | 'L' | 'n') as m -> (m, i3 + 1)
          | _ -> ('i', i3)
        else ('i', i3)
      in
      if i4 >= slen then invalid_arg "CamlinternalFormat.tokenize_format_string: incomplete '%'"
      else (
        let conv = str_unsafe_get fmt_str i4 in
        let seg =
          match conv with
          | 'c' -> Seg_char pad
          | 's' -> Seg_string pad
          | 'B' -> Seg_bool pad
          | 'b' when not alt && len_mod = 'i' && not plus && not space && not zero -> Seg_bool pad
          | 'd' | 'i' ->
              let rspec =
                if plus then Spec_dec_plus else if space then Spec_dec_space else Spec_dec_signed
              in
              Seg_int (rspec, pad, prec, len_mod)
          | 'u' -> Seg_int (Spec_dec_unsigned, pad, prec, len_mod)
          | 'x' -> Seg_int (Spec_hex_lower alt, pad, prec, len_mod)
          | 'X' -> Seg_int (Spec_hex_upper alt, pad, prec, len_mod)
          | 'o' -> Seg_int (Spec_octal alt, pad, prec, len_mod)
          | 'b' -> Seg_int (Spec_binary_lower alt, pad, prec, len_mod)
          | ('f' | 'F' | 'e' | 'E' | 'g' | 'G' | 'h' | 'H') as fk ->
              Seg_float ({ flt_plus = plus; flt_space = space; flt_kind = fk }, pad, prec)
          | _ -> invalid_arg "CamlinternalFormat.tokenize_format_string: unsupported specifier"
        in
        scan (i4 + 1) (seg :: acc1)))
  in
  scan 0 []
