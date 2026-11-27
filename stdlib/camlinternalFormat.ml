(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [CamlinternalFormat] — compiler-internal
    implementation of growable formatting buffers, linear-time accumulators, integer/float
    formatting codecs, and format-string tokenization. *)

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

(** Reverse-ordered formatting accumulator avoiding quadratic intermediate string concatenation. *)
type ('b, 'c) acc =
  [ `Step_string_lit of string
  | `Step_char_lit of char
  | `Step_data_string of string
  | `Step_data_char of char
  | `Step_delay of < run_delay : 'b -> 'c >
  | `Step_flush
  | `Step_invalid_arg of string ]
  list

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

(** Returns the byte length of [b]. *)
external caml_ml_bytes_length : bytes -> int = "caml_ml_bytes_length"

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

(** 64-bit signed subtraction. *)
external i64_sub : int64 -> int64 -> int64 = "%int64_sub"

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
        if rlen > 0 && (str_unsafe_get raw 0 = '-' || str_unsafe_get raw 0 = '+' || str_unsafe_get raw 0 = ' ') then (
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
    @param prec optional precision.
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
      else if spec.flt_kind = 'F' then (if sign_bit then "-infinity" else pos_pfx ^ "infinity")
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
        "%" ^ flag ^ "." ^ string_of_int p ^ (
          let b = create_char_buffer 1 in
          buffer_add_char b kind_ch;
          buffer_contents b)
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

(** Reverses a formatting step list tail-recursively into emission order. *)
let rev_acc_steps (steps : ('b, 'c) acc) : ('b, 'c) acc =
  let rec loop (acc : ('b, 'c) acc) (rem : ('b, 'c) acc) : ('b, 'c) acc =
    match rem with
    | [] -> acc
    | h :: t -> loop (h :: acc) t
  in
  loop [] steps

(** [output_acc out put_str put_chr flush_fn acc] emits [acc] in forward order.
    @param out destination stream/state.
    @param put_str string writer callback.
    @param put_chr character writer callback.
    @param flush_fn stream flush callback.
    @param acc reverse-ordered formatting accumulator. *)
let output_acc
    (out : 'b)
    (put_str : 'b -> string -> unit)
    (put_chr : 'b -> char -> unit)
    (flush_fn : 'b -> unit)
    (acc : ('b, unit) acc) : unit =
  let rec emit_all (steps : ('b, unit) acc) : unit =
    match steps with
    | [] -> ()
    | step :: rest ->
        (match step with
        | `Step_string_lit s | `Step_data_string s -> put_str out s
        | `Step_char_lit c | `Step_data_char c -> put_chr out c
        | `Step_delay d -> d#run_delay out
        | `Step_flush -> flush_fn out
        | `Step_invalid_arg msg -> invalid_arg msg);
        emit_all rest
  in
  emit_all (rev_acc_steps acc)

(** [bufput_acc buf acc] writes [acc] into [buf] in linear time.
    @param buf destination formatting byte buffer.
    @param acc reverse-ordered formatting accumulator. *)
let bufput_acc (buf : mutable_char_buffer) (acc : (mutable_char_buffer, unit) acc) : unit =
  output_acc buf buffer_add_string buffer_add_char (fun (_b : mutable_char_buffer) -> ()) acc

(** [strput_acc acc] renders pure string accumulator [acc] into a fresh [string].
    @param acc reverse-ordered formatting accumulator.
    @return formatted [string]. *)
let strput_acc (acc : (unit, unit) acc) : string =
  let buf = create_char_buffer 32 in
  let rec emit_all (steps : (unit, unit) acc) : unit =
    match steps with
    | [] -> ()
    | step :: rest ->
        (match step with
        | `Step_string_lit s | `Step_data_string s -> buffer_add_string buf s
        | `Step_char_lit c | `Step_data_char c -> buffer_add_char buf c
        | `Step_delay d -> d#run_delay ()
        | `Step_flush -> ()
        | `Step_invalid_arg msg -> invalid_arg msg);
        emit_all rest
  in
  emit_all (rev_acc_steps acc);
  buffer_contents buf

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
    match rem with
    | [] -> acc
    | h :: t -> rev_segs (h :: acc) t
  in
  let rec parse_flags (i : int) (left : bool) (zero : bool) (plus : bool) (space : bool) (alt : bool) :
      int * bool * bool * bool * bool * bool =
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
    else if (i + 1) < slen && str_unsafe_get fmt_str (i + 1) = '%' then (
      buffer_add_char lit_buf '%';
      scan (i + 2) acc)
    else if (i + 1) < slen && str_unsafe_get fmt_str (i + 1) = '!' then (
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
