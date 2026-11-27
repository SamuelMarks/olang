(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [CamlinternalFormat] — compiler-internal
    formatting accumulator engine, growable byte buffer, padded integer/floating-point/string
    renderers, and format-directive tokenizer powering [Printf], [Format], and [Scanf]. *)

(** Self-contained amortized-doubling byte buffer used by string formatting drivers without
    cyclic dependencies on [Buffer]. *)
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

(** [create_char_buffer cap] allocates a growable formatting buffer with initial capacity [cap].
    @param cap requested initial byte capacity (clamped to at least 16 bytes).
    @return empty {!mutable_char_buffer}. *)
val create_char_buffer : int -> mutable_char_buffer

(** [buffer_clear buf] resets [buf] to length zero without releasing its underlying byte storage.
    @param buf formatting buffer to reset. *)
val buffer_clear : mutable_char_buffer -> unit

(** [buffer_length buf] returns the number of bytes currently written into [buf].
    @param buf formatting buffer to inspect.
    @return current byte count. *)
val buffer_length : mutable_char_buffer -> int

(** [buffer_contents buf] copies the active prefix of [buf] into a fresh immutable [string].
    @param buf formatting buffer to snapshot.
    @return formatted [string] contents. *)
val buffer_contents : mutable_char_buffer -> string

(** [buffer_add_char buf ch] appends single byte [ch] to [buf], doubling capacity if full.
    @param buf target formatting buffer.
    @param ch character to append. *)
val buffer_add_char : mutable_char_buffer -> char -> unit

(** [buffer_add_substring buf s ofs len] appends [len] bytes from [s] starting at [ofs] into [buf].
    Raises [Invalid_argument] if [ofs] and [len] do not designate a valid range of [s].
    @param buf target formatting buffer.
    @param s source string.
    @param ofs starting byte offset in [s].
    @param len substring byte count. *)
val buffer_add_substring : mutable_char_buffer -> string -> int -> int -> unit

(** [buffer_add_string buf s] appends all of [s] to [buf].
    @param buf target formatting buffer.
    @param s source string to append. *)
val buffer_add_string : mutable_char_buffer -> string -> unit

(** [pad_text mode raw] applies field-width alignment [mode] to pre-formatted text [raw].
    @param mode padding alignment and minimum width.
    @param raw unpadded text payload.
    @return padded [string] of length `max (String.length raw) width`. *)
val pad_text : pad_mode -> string -> string

(** [format_int64_spec spec pad prec v] formats 64-bit integer [v] according to radix/sign [spec],
    optional minimum digit precision [prec], and field-width [pad].
    @param spec integer radix, sign, and `#` prefix descriptor.
    @param pad field-width alignment mode.
    @param prec optional minimum digit count (`None` for default `1`).
    @param v 64-bit integer value to format.
    @return formatted [string]. *)
val format_int64_spec : int_radix_spec -> pad_mode -> int option -> int64 -> string

(** [format_int_spec spec pad prec v] formats native OCaml [int] [v] using {!format_int64_spec}.
    @param spec integer radix, sign, and `#` prefix descriptor.
    @param pad field-width alignment mode.
    @param prec optional minimum digit count.
    @param v integer value to format.
    @return formatted [string]. *)
val format_int_spec : int_radix_spec -> pad_mode -> int option -> int -> string

(** [format_int32_spec spec pad prec v] formats 32-bit integer [v] (preserving 32-bit unsigned
    bit width for `%lx`, `%lo`, `%lu`, `%lb`).
    @param spec integer radix, sign, and `#` prefix descriptor.
    @param pad field-width alignment mode.
    @param prec optional minimum digit count.
    @param v 32-bit integer value to format.
    @return formatted [string]. *)
val format_int32_spec : int_radix_spec -> pad_mode -> int option -> int32 -> string

(** [format_nativeint_spec spec pad prec v] formats native-word integer [v].
    @param spec integer radix, sign, and `#` prefix descriptor.
    @param pad field-width alignment mode.
    @param prec optional minimum digit count.
    @param v nativeint value to format.
    @return formatted [string]. *)
val format_nativeint_spec : int_radix_spec -> pad_mode -> int option -> nativeint -> string

(** [format_float_spec spec pad prec x] formats IEEE-754 double [x] according to [spec], optional
    precision [prec] (defaulting to [6]), and field-width [pad], handling `nan`, `inf`, `-inf`,
    `-0.0`, decimal styles (`f`/`F`/`e`/`E`/`g`/`G`), and hexadecimal style (`h`/`H`).
    @param spec sign-flag and presentation kind descriptor.
    @param pad field-width alignment mode.
    @param prec optional fractional/significant digit count.
    @param x floating-point value to format.
    @return formatted [string]. *)
val format_float_spec : float_spec -> pad_mode -> int option -> float -> string

(** [output_acc out put_str put_chr flush_fn acc] traverses accumulator [acc] in emission order,
    invoking [put_str], [put_chr], [flush_fn], and delayed callbacks against [out].
    @param out output destination handle (e.g. channel or formatter).
    @param put_str callback writing a string to [out].
    @param put_chr callback writing a character to [out].
    @param flush_fn callback flushing [out].
    @param acc reverse-linked formatting accumulator. *)
val output_acc :
  'b ->
  ('b -> string -> unit) ->
  ('b -> char -> unit) ->
  ('b -> unit) ->
  ('b, unit) acc ->
  unit

(** [bufput_acc buf acc] materializes accumulator [acc] into {!mutable_char_buffer} [buf] in
    linear time.
    @param buf destination formatting byte buffer.
    @param acc reverse-linked formatting accumulator. *)
val bufput_acc : mutable_char_buffer -> (mutable_char_buffer, unit) acc -> unit

(** [strput_acc acc] materializes pure string accumulator [acc] directly into a fresh [string].
    @param acc reverse-linked formatting accumulator with [unit] output state.
    @return concatenated [string]. *)
val strput_acc : (unit, unit) acc -> string

(** [tokenize_format_string fmt_str] parses raw OCaml format text [fmt_str] into ordered
    {!format_segment} directives, raising [Invalid_argument] on malformed `%` conversions.
    @param fmt_str raw format string (`"%04d: %s"`).
    @return ordered list of {!format_segment} items. *)
val tokenize_format_string : string -> format_segment list
