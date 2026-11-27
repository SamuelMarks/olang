(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [CamlinternalFormatBasics] — compiler-internal
    format-string type witnesses ([fmt], [fmtty_rel], [format6]), padding/precision descriptors,
    and Oppen pretty-printing literal primitives shared by [Printf], [Format], and [Scanf]. *)

(** Alignment mode for padded conversions (`-` left, default right, `0` zero-padded). *)
type padty =
  | Left
  | Right
  | Zeros

(** Integer conversion specifier variant covering decimal, hexadecimal, octal, unsigned, and OCaml 5 binary formats. *)
type int_conv =
  | Int_d
  | Int_pd
  | Int_sd
  | Int_i
  | Int_pi
  | Int_si
  | Int_x
  | Int_Cx
  | Int_X
  | Int_CX
  | Int_o
  | Int_Co
  | Int_u
  | Int_b
  | Int_Cb

(** Sign-prefix flag attached to floating-point conversions. *)
type float_flag_conv =
  | Float_flag_plain
  | Float_flag_plus
  | Float_flag_space

(** Presentation style for floating-point conversions (fixed, scientific, general, OCaml lexical, IEEE hex). *)
type float_kind_conv =
  | Float_f
  | Float_e
  | Float_E
  | Float_g
  | Float_G
  | Float_F
  | Float_h
  | Float_H

(** Combined sign-flag and presentation descriptor for floating-point format specifiers. *)
type float_conv = {
  fconv_flag : float_flag_conv;
  fconv_kind : float_kind_conv;
}

(** 256-bit character set bitmap encoded as a 32-byte string for [Scanf] `%[...]` classes. *)
type char_set = string

(** Static or omitted field-width padding specification. *)
type padding =
  | No_padding
  | Lit_padding of padty * int

(** Static or omitted precision specification. *)
type precision =
  | No_precision
  | Lit_precision of int

(** Oppen pretty-printing box layout discipline for [Format] `@[...` directives. *)
type block_type =
  | Pp_hbox
  | Pp_vbox
  | Pp_hvbox
  | Pp_hovbox
  | Pp_box
  | Pp_fits

(** Atomic pretty-printing and scan-indicator literals embedded in format strings. *)
type formatting_lit =
  | Close_box
  | Close_tag
  | Break of string * int * int
  | FFlush
  | Force_newline
  | Flush_newline
  | Magic_size of string * int
  | Escaped_at
  | Escaped_percent
  | Scan_indic of char

(** Erased runtime format node sequence backing a typed {!fmt} witness. *)
type fmt_node

(** Relational type-equality witness relating two 6-parameter format type signatures. *)
type ('a1, 'b1, 'c1, 'd1, 'e1, 'f1, 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel =
  ('a1 -> 'b1 -> 'c1 -> 'd1 -> 'e1 -> 'f1 -> 'a2 -> 'b2 -> 'c2 -> 'd2 -> 'e2 -> 'f2 -> unit) option * int

(** Six-parameter symmetric format-type witness abbreviation. *)
type ('a, 'b, 'c, 'd, 'e, 'f) fmtty =
  ('a -> 'b -> 'c -> 'd -> 'e -> 'f -> 'a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * int

(** Typed 6-parameter format witness pairing phantom argument/return types with serialized directive tags. *)
type ('a, 'b, 'c, 'd, 'e, 'f) fmt =
  ('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list

(** Six-parameter format value pairing a typed {!fmt} witness with its canonical source text. *)
type ('a, 'b, 'c, 'd, 'e, 'f) format6 =
  (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) * string

(** Terminal empty relational format-type witness. *)
val end_of_fmtty :
  unit ->
  ('f -> 'b -> 'c -> 'd -> 'd -> 'f -> 'f2 -> 'b2 -> 'c2 -> 'd2 -> 'd2 -> 'f2 -> unit) option * int

(** Prepends a [char] argument requirement onto a relational format-type witness.
    @param rest tail relational witness.
    @return extended relational witness consuming a [char]. *)
val char_fmtty :
  (('a1 -> 'b1 -> 'c1 -> 'd1 -> 'e1 -> 'f1 -> 'a2 -> 'b2 -> 'c2 -> 'd2 -> 'e2 -> 'f2 -> unit) option * int) ->
  ((char -> 'a1) -> 'b1 -> 'c1 -> 'd1 -> 'e1 -> 'f1 -> (char -> 'a2) -> 'b2 -> 'c2 -> 'd2 -> 'e2 -> 'f2 -> unit) option * int

(** Prepends a [string] argument requirement onto a relational format-type witness.
    @param rest tail relational witness.
    @return extended relational witness consuming a [string]. *)
val string_fmtty :
  (('a1 -> 'b1 -> 'c1 -> 'd1 -> 'e1 -> 'f1 -> 'a2 -> 'b2 -> 'c2 -> 'd2 -> 'e2 -> 'f2 -> unit) option * int) ->
  ((string -> 'a1) -> 'b1 -> 'c1 -> 'd1 -> 'e1 -> 'f1 -> (string -> 'a2) -> 'b2 -> 'c2 -> 'd2 -> 'e2 -> 'f2 -> unit) option * int

(** Prepends an [int] argument requirement onto a relational format-type witness.
    @param rest tail relational witness.
    @return extended relational witness consuming an [int]. *)
val int_fmtty :
  (('a1 -> 'b1 -> 'c1 -> 'd1 -> 'e1 -> 'f1 -> 'a2 -> 'b2 -> 'c2 -> 'd2 -> 'e2 -> 'f2 -> unit) option * int) ->
  ((int -> 'a1) -> 'b1 -> 'c1 -> 'd1 -> 'e1 -> 'f1 -> (int -> 'a2) -> 'b2 -> 'c2 -> 'd2 -> 'e2 -> 'f2 -> unit) option * int

(** Prepends a [float] argument requirement onto a relational format-type witness.
    @param rest tail relational witness.
    @return extended relational witness consuming a [float]. *)
val float_fmtty :
  (('a1 -> 'b1 -> 'c1 -> 'd1 -> 'e1 -> 'f1 -> 'a2 -> 'b2 -> 'c2 -> 'd2 -> 'e2 -> 'f2 -> unit) option * int) ->
  ((float -> 'a1) -> 'b1 -> 'c1 -> 'd1 -> 'e1 -> 'f1 -> (float -> 'a2) -> 'b2 -> 'c2 -> 'd2 -> 'e2 -> 'f2 -> unit) option * int

(** Prepends a [bool] argument requirement onto a relational format-type witness.
    @param rest tail relational witness.
    @return extended relational witness consuming a [bool]. *)
val bool_fmtty :
  (('a1 -> 'b1 -> 'c1 -> 'd1 -> 'e1 -> 'f1 -> 'a2 -> 'b2 -> 'c2 -> 'd2 -> 'e2 -> 'f2 -> unit) option * int) ->
  ((bool -> 'a1) -> 'b1 -> 'c1 -> 'd1 -> 'e1 -> 'f1 -> (bool -> 'a2) -> 'b2 -> 'c2 -> 'd2 -> 'e2 -> 'f2 -> unit) option * int

(** [erase_rel rel] projects the left-hand type indices of [rel] into a symmetric {!fmtty} witness.
    @param rel relational format-type witness.
    @return symmetric 6-parameter {!fmtty} witness. *)
val erase_rel :
  (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> 'g -> 'h -> 'i -> 'j -> 'k -> 'l -> unit) option * int) ->
  ('a -> 'b -> 'c -> 'd -> 'e -> 'f -> 'a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * int

(** [concat_fmtty rel1 rel2] concatenates two relational format-type witnesses sequentially.
    @param rel1 prefix relational witness.
    @param rel2 suffix relational witness whose input state matches [rel1]'s output state.
    @return composed relational witness. *)
val concat_fmtty :
  (('g1 -> 'b1 -> 'c1 -> 'j1 -> 'd1 -> 'a1 -> 'g2 -> 'b2 -> 'c2 -> 'j2 -> 'd2 -> 'a2 -> unit) option * int) ->
  (('a1 -> 'b1 -> 'c1 -> 'd1 -> 'e1 -> 'f1 -> 'a2 -> 'b2 -> 'c2 -> 'd2 -> 'e2 -> 'f2 -> unit) option * int) ->
  ('g1 -> 'b1 -> 'c1 -> 'j1 -> 'e1 -> 'f1 -> 'g2 -> 'b2 -> 'c2 -> 'j2 -> 'e2 -> 'f2 -> unit) option * int

(** Terminal empty format AST witness (`""`). *)
val end_of_format :
  unit -> ('f -> 'b -> 'c -> 'e -> 'e -> 'f -> unit) option * string list

(** Constructs a `%c` character format AST node.
    @param rest tail format AST witness.
    @return format AST consuming a [char]. *)
val char_fmt :
  (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) ->
  ((char -> 'a) -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list

(** Constructs a padded `%s` string format AST node.
    @param pad field-width padding specification.
    @param rest tail format AST witness.
    @return format AST consuming a [string]. *)
val string_fmt :
  padding ->
  (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) ->
  ((string -> 'a) -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list

(** Constructs an integer format AST node (`%d`, `%x`, `%o`, `%u`, `%b`, etc.).
    @param conv integer conversion variant.
    @param pad field-width padding specification.
    @param prec precision specification.
    @param rest tail format AST witness.
    @return format AST consuming an [int]. *)
val int_fmt :
  int_conv ->
  padding ->
  precision ->
  (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) ->
  ((int -> 'a) -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list

(** Constructs a 32-bit integer format AST node (`%ld`, `%lx`, etc.).
    @param conv integer conversion variant.
    @param pad field-width padding specification.
    @param prec precision specification.
    @param rest tail format AST witness.
    @return format AST consuming an [int32]. *)
val int32_fmt :
  int_conv ->
  padding ->
  precision ->
  (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) ->
  ((int32 -> 'a) -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list

(** Constructs a native-width integer format AST node (`%nd`, `%nx`, etc.).
    @param conv integer conversion variant.
    @param pad field-width padding specification.
    @param prec precision specification.
    @param rest tail format AST witness.
    @return format AST consuming a [nativeint]. *)
val nativeint_fmt :
  int_conv ->
  padding ->
  precision ->
  (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) ->
  ((nativeint -> 'a) -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list

(** Constructs a 64-bit integer format AST node (`%Ld`, `%Lx`, etc.).
    @param conv integer conversion variant.
    @param pad field-width padding specification.
    @param prec precision specification.
    @param rest tail format AST witness.
    @return format AST consuming an [int64]. *)
val int64_fmt :
  int_conv ->
  padding ->
  precision ->
  (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) ->
  ((int64 -> 'a) -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list

(** Constructs a floating-point format AST node (`%f`, `%e`, `%g`, `%h`, etc.).
    @param conv float flag and presentation record.
    @param pad field-width padding specification.
    @param prec precision specification.
    @param rest tail format AST witness.
    @return format AST consuming a [float]. *)
val float_fmt :
  float_conv ->
  padding ->
  precision ->
  (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) ->
  ((float -> 'a) -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list

(** Constructs a `%B` / `%b` boolean format AST node.
    @param pad field-width padding specification.
    @param rest tail format AST witness.
    @return format AST consuming a [bool]. *)
val bool_fmt :
  padding ->
  (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) ->
  ((bool -> 'a) -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list

(** Constructs a `%!` output-flush format AST node.
    @param rest tail format AST witness.
    @return format AST triggering a channel/formatter flush. *)
val flush_fmt :
  (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) ->
  ('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list

(** Constructs a constant string-literal format AST node.
    @param lit constant UTF-8 substring.
    @param rest tail format AST witness.
    @return format AST emitting [lit]. *)
val string_literal_fmt :
  string ->
  (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) ->
  ('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list

(** Constructs a constant single-character format AST node.
    @param ch constant character literal.
    @param rest tail format AST witness.
    @return format AST emitting [ch]. *)
val char_literal_fmt :
  char ->
  (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) ->
  ('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list

(** Constructs an Oppen pretty-printing literal format AST node (`@;`, `@ `, `@]`, `@.`, etc.).
    @param flit pretty-printing literal directive.
    @param rest tail format AST witness.
    @return format AST emitting [flit]. *)
val formatting_lit_fmt :
  formatting_lit ->
  (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) ->
  ('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list

(** Constructs an `@[` pretty-printing box-opening format AST node.
    @param inner inner format6 descriptor specifying box type and indentation.
    @param rest tail format AST witness.
    @return format AST opening a box before [rest]. *)
val open_box_fmt :
  ((('a -> 'b -> 'c -> 'd -> 'e -> 'a -> unit) option * string list) * string) ->
  (('f -> 'b -> 'c -> 'e -> 'g -> 'h -> unit) option * string list) ->
  ('f -> 'b -> 'c -> 'd -> 'g -> 'h -> unit) option * string list

(** Constructs an `@{` semantic-tag-opening format AST node.
    @param inner inner format6 descriptor specifying the tag name.
    @param rest tail format AST witness.
    @return format AST opening a semantic tag before [rest]. *)
val open_tag_fmt :
  ((('a -> 'b -> 'c -> 'd -> 'e -> 'a -> unit) option * string list) * string) ->
  (('f -> 'b -> 'c -> 'e -> 'g -> 'h -> unit) option * string list) ->
  ('f -> 'b -> 'c -> 'd -> 'g -> 'h -> unit) option * string list

(** Constructs a `%a` custom two-argument printer format AST node (`('b -> 'x -> 'c) -> 'x -> ...`).
    @param rest tail format AST witness.
    @return format AST consuming a custom printer callback and its target value. *)
val alpha_fmt :
  (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) ->
  ((('b -> 'x -> 'c) -> 'x -> 'a) -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list

(** Constructs a `%t` custom thunk printer format AST node (`('b -> 'c) -> ...`).
    @param rest tail format AST witness.
    @return format AST consuming a thunk callback. *)
val theta_fmt :
  (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) ->
  ((('b -> 'c) -> 'a) -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list

(** [concat_fmt fmt1 fmt2] concatenates two typed format AST witnesses (`^^` operator).
    @param fmt1 prefix format AST witness.
    @param fmt2 suffix format AST witness.
    @return concatenated format AST witness. *)
val concat_fmt :
  (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) ->
  (('f -> 'b -> 'c -> 'e -> 'g -> 'h -> unit) option * string list) ->
  ('a -> 'b -> 'c -> 'd -> 'g -> 'h -> unit) option * string list
