(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [CamlinternalFormat] — compiler-internal
    GADT format interpreter, formatting accumulator engine, growable byte buffer, padded
    integer/floating-point/string renderers, and typed runtime format-string parser powering
    [Printf], [Format], and [Scanf]. *)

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

(** Reverse-linked nominal formatting accumulator avoiding quadratic string concatenation. *)
type ('b, 'c) acc =
  | Acc_formatting_lit of ('b, 'c) acc * CamlinternalFormatBasics.formatting_lit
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
    @param buf target formatting buffer.
    @param s source string.
    @param ofs starting byte offset in [s].
    @param len substring byte count. *)
val buffer_add_substring : mutable_char_buffer -> string -> int -> int -> unit

(** [buffer_add_string buf s] appends all of [s] to [buf].
    @param buf target formatting buffer.
    @param s source string to append. *)
val buffer_add_string : mutable_char_buffer -> string -> unit

(** [escape_ocaml_string s] formats [s] as a double-quoted OCaml string literal for `%S`.
    @param s raw input string.
    @return escaped and quoted string literal. *)
val escape_ocaml_string : string -> string

(** [escape_ocaml_char c] formats [c] as a single-quoted OCaml character literal for `%C`.
    @param c raw input character.
    @return escaped and single-quoted character literal. *)
val escape_ocaml_char : char -> string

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

(** [format_int32_spec spec pad prec v] formats 32-bit integer [v].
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
    precision [prec] (defaulting to [12] for `%F` and [6] otherwise), and field-width [pad].
    @param spec sign-flag and presentation kind descriptor.
    @param pad field-width alignment mode.
    @param prec optional fractional/significant digit count.
    @param x floating-point value to format.
    @return formatted [string]. *)
val format_float_spec : float_spec -> pad_mode -> int option -> float -> string

(** [open_box_of_string box_hdr] parses an Oppen `@[<kind indent>` header into `(indent, is_tbox, block_type)`.
    @param box_hdr raw box header string (`""`, `"<hov 2>"`, `"<v>"`, `"<t>"`).
    @return triple `(indent, is_tbox, block_type)`. *)
val open_box_of_string : string -> int * bool * CamlinternalFormatBasics.block_type

(** [acc_to_string_flat acc] materializes literal/data text inside a header accumulator [acc] into a [string].
    @param acc header formatting accumulator.
    @return flattened header text. *)
val acc_to_string_flat : ('b, 'c) acc -> string

(** [output_acc_gen out put_str put_chr flush_fn acc] emits [acc] in forward order to generic sink [out].
    @param out destination stream or buffer handle.
    @param put_str callback writing a string to [out].
    @param put_chr callback writing a character to [out].
    @param flush_fn callback flushing [out].
    @param acc reverse-linked formatting accumulator. *)
val output_acc_gen :
  'b ->
  ('b -> string -> unit) ->
  ('b -> char -> unit) ->
  ('b -> unit) ->
  ('b, unit) acc ->
  unit

(** [output_acc oc acc] emits channel accumulator [acc] in forward order to [oc].
    @param oc destination [Stdlib.out_channel].
    @param acc reverse-linked formatting accumulator. *)
val output_acc : Stdlib.out_channel -> (Stdlib.out_channel, unit) acc -> unit

(** [bufput_acc buf acc] materializes accumulator [acc] into {!mutable_char_buffer} [buf].
    @param buf destination formatting byte buffer.
    @param acc reverse-linked formatting accumulator. *)
val bufput_acc : mutable_char_buffer -> (mutable_char_buffer, unit) acc -> unit

(** [strput_acc buf acc] materializes string-producing accumulator [acc] (`%a` / `%t` returning [string])
    into {!mutable_char_buffer} [buf].
    @param buf destination formatting byte buffer.
    @param acc reverse-linked string accumulator. *)
val strput_acc : mutable_char_buffer -> (unit, string) acc -> unit

(** [make_printf k acc fmt] interprets typed GADT [fmt] into a curried argument consumer building
    an {!acc} chain and passing it to continuation [k] at [End_of_format].
    @param k continuation consuming the completed {!acc}.
    @param acc initial formatting accumulator (`End_of_acc`).
    @param fmt typed {!CamlinternalFormatBasics.fmt} GADT tree.
    @return curried formatting function of static type ['a]. *)
val make_printf :
  (('b, 'c) acc -> 'f) ->
  ('b, 'c) acc ->
  ('a, 'b, 'c, 'd, 'e, 'f) CamlinternalFormatBasics.fmt ->
  'a

(** [make_iprintf k state fmt] consumes all curried arguments demanded by [fmt] without formatting
    or invoking `%a`/`%t` callbacks, concluding with `k state`.
    @param k final continuation receiving [state].
    @param state opaque receiver witness (`out_channel`, `Buffer.t`, `formatter`).
    @param fmt typed {!CamlinternalFormatBasics.fmt} GADT tree.
    @return curried silent argument consumer of static type ['a]. *)
val make_iprintf :
  ('s -> 'f) ->
  's ->
  ('a, 'b, 'c, 'd, 'e, 'f) CamlinternalFormatBasics.fmt ->
  'a

(** [symm rel] swaps the left and right 6-tuples of relational witness [rel].
    @param rel relational format-type GADT witness.
    @return symmetric inverse relational witness. *)
val symm :
  ('a1, 'b1, 'c1, 'd1, 'e1, 'f1, 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) CamlinternalFormatBasics.fmtty_rel ->
  ('a2, 'b2, 'c2, 'd2, 'e2, 'f2, 'a1, 'b1, 'c1, 'd1, 'e1, 'f1) CamlinternalFormatBasics.fmtty_rel

(** [fmtty_of_fmt fmt] extracts the symmetric 6-parameter {!CamlinternalFormatBasics.fmtty} witness of [fmt].
    @param fmt typed {!CamlinternalFormatBasics.fmt} GADT tree.
    @return corresponding {!CamlinternalFormatBasics.fmtty} witness. *)
val fmtty_of_fmt :
  ('a, 'b, 'c, 'd, 'e, 'f) CamlinternalFormatBasics.fmt ->
  ('a, 'b, 'c, 'd, 'e, 'f) CamlinternalFormatBasics.fmtty

(** [format_of_string_fmtty str fmtty] parses runtime format string [str] and validates it against [fmtty].
    Raises [Failure] if [str] is syntactically invalid or its conversions do not match [fmtty].
    @param str runtime format specification string.
    @param fmtty target format-type GADT witness.
    @return validated {!CamlinternalFormatBasics.format6} value. *)
val format_of_string_fmtty :
  string ->
  ('a, 'b, 'c, 'd, 'e, 'f) CamlinternalFormatBasics.fmtty ->
  ('a, 'b, 'c, 'd, 'e, 'f) CamlinternalFormatBasics.format6

(** [format_of_string_format str witness] parses runtime format string [str] against the static
    type witness of [witness] (`Scanf.format_from_string` engine).
    Raises [Failure] if [str] is incompatible with [witness].
    @param str runtime format specification string.
    @param witness static {!CamlinternalFormatBasics.format6} witness.
    @return validated {!CamlinternalFormatBasics.format6} value. *)
val format_of_string_format :
  string ->
  ('a, 'b, 'c, 'd, 'e, 'f) CamlinternalFormatBasics.format6 ->
  ('a, 'b, 'c, 'd, 'e, 'f) CamlinternalFormatBasics.format6

(** [tokenize_format_string fmt_str] parses raw OCaml format text [fmt_str] into ordered
    {!format_segment} directives, raising [Invalid_argument] on malformed `%` conversions.
    @param fmt_str raw format string (`"%04d: %s"`).
    @return ordered list of {!format_segment} items. *)
val tokenize_format_string : string -> format_segment list
