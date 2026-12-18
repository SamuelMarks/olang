(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [CamlinternalFormatBasics] — recursive GADT
    format-string type witnesses ([fmt], [fmtty_rel], [format6]), relational witness erasure, and
    typed polymorphic-recursive format concatenation. *)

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

(** [Scanf] input stream counter selector (`%l` line, `%n` char, `%N`/`%L` token). *)
type counter =
  | Line_counter
  | Char_counter
  | Token_counter

(** GADT field-width padding specification (`No_padding`, static `Lit_padding`, or `%*` `Arg_padding`). *)
type ('a, 'b) padding =
  | No_padding : ('a, 'a) padding
  | Lit_padding : padty * int -> ('a, 'a) padding
  | Arg_padding : padty -> (int -> 'a, 'a) padding

(** Optional static padding width for `%_` ignored conversions. *)
type pad_option = int option

(** GADT precision specification (`No_precision`, static `Lit_precision`, or `%.*` `Arg_precision`). *)
type ('a, 'b) precision =
  | No_precision : ('a, 'a) precision
  | Lit_precision : int -> ('a, 'a) precision
  | Arg_precision : (int -> 'a, 'a) precision

(** Optional static precision count for `%_` ignored conversions. *)
type prec_option = int option

(** GADT arity witness for custom formatters (`Custom`). *)
type ('a, 'b, 'c) custom_arity =
  | Custom_zero : ('a, string, 'a) custom_arity
  | Custom_succ : ('a, 'b, 'c) custom_arity -> ('a, 'x -> 'b, 'x -> 'c) custom_arity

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

(** Compound box/tag opening directives carrying their header {!format6} AST. *)
type ('a, 'b, 'c, 'd, 'e, 'f) formatting_gen =
  | Open_tag : ('a, 'b, 'c, 'd, 'e, 'f) format6 -> ('a, 'b, 'c, 'd, 'e, 'f) formatting_gen
  | Open_box : ('a, 'b, 'c, 'd, 'e, 'f) format6 -> ('a, 'b, 'c, 'd, 'e, 'f) formatting_gen

(** Relational type-equality GADT relating two 6-parameter format type signatures. *)
and ('a1, 'b1, 'c1, 'd1, 'e1, 'f1, 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel =
  | Char_ty :
      ('a1, 'b1, 'c1, 'd1, 'e1, 'f1, 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel ->
      (char -> 'a1, 'b1, 'c1, 'd1, 'e1, 'f1, char -> 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel
  | String_ty :
      ('a1, 'b1, 'c1, 'd1, 'e1, 'f1, 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel ->
      (string -> 'a1, 'b1, 'c1, 'd1, 'e1, 'f1, string -> 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel
  | Int_ty :
      ('a1, 'b1, 'c1, 'd1, 'e1, 'f1, 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel ->
      (int -> 'a1, 'b1, 'c1, 'd1, 'e1, 'f1, int -> 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel
  | Int32_ty :
      ('a1, 'b1, 'c1, 'd1, 'e1, 'f1, 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel ->
      (int32 -> 'a1, 'b1, 'c1, 'd1, 'e1, 'f1, int32 -> 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel
  | Nativeint_ty :
      ('a1, 'b1, 'c1, 'd1, 'e1, 'f1, 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel ->
      (nativeint -> 'a1, 'b1, 'c1, 'd1, 'e1, 'f1, nativeint -> 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel
  | Int64_ty :
      ('a1, 'b1, 'c1, 'd1, 'e1, 'f1, 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel ->
      (int64 -> 'a1, 'b1, 'c1, 'd1, 'e1, 'f1, int64 -> 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel
  | Float_ty :
      ('a1, 'b1, 'c1, 'd1, 'e1, 'f1, 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel ->
      (float -> 'a1, 'b1, 'c1, 'd1, 'e1, 'f1, float -> 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel
  | Bool_ty :
      ('a1, 'b1, 'c1, 'd1, 'e1, 'f1, 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel ->
      (bool -> 'a1, 'b1, 'c1, 'd1, 'e1, 'f1, bool -> 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel
  | Format_arg_ty :
      ('g, 'h, 'i, 'j, 'k, 'l) fmtty *
      ('a1, 'b1, 'c1, 'd1, 'e1, 'f1, 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel ->
      (('g, 'h, 'i, 'j, 'k, 'l) format6 -> 'a1, 'b1, 'c1, 'd1, 'e1, 'f1,
       ('g, 'h, 'i, 'j, 'k, 'l) format6 -> 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel
  | Format_subst_ty :
      ('g, 'h, 'i, 'j, 'k, 'l, 'g1, 'b1, 'c1, 'j1, 'd1, 'a1) fmtty_rel *
      ('g, 'h, 'i, 'j, 'k, 'l, 'g2, 'b2, 'c2, 'j2, 'd2, 'a2) fmtty_rel *
      ('a1, 'b1, 'c1, 'd1, 'e1, 'f1, 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel ->
      (('g, 'h, 'i, 'j, 'k, 'l) format6 -> 'g1, 'b1, 'c1, 'j1, 'e1, 'f1,
       ('g, 'h, 'i, 'j, 'k, 'l) format6 -> 'g2, 'b2, 'c2, 'j2, 'e2, 'f2) fmtty_rel
  | Alpha_ty :
      ('a1, 'b1, 'c1, 'd1, 'e1, 'f1, 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel ->
      (('b1 -> 'x -> 'c1) -> 'x -> 'a1, 'b1, 'c1, 'd1, 'e1, 'f1,
       ('b2 -> 'x -> 'c2) -> 'x -> 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel
  | Theta_ty :
      ('a1, 'b1, 'c1, 'd1, 'e1, 'f1, 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel ->
      (('b1 -> 'c1) -> 'a1, 'b1, 'c1, 'd1, 'e1, 'f1,
       ('b2 -> 'c2) -> 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel
  | Any_ty :
      ('a1, 'b1, 'c1, 'd1, 'e1, 'f1, 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel ->
      ('x -> 'a1, 'b1, 'c1, 'd1, 'e1, 'f1, 'x -> 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel
  | Reader_ty :
      ('a1, 'b1, 'c1, 'd1, 'e1, 'f1, 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel ->
      ('x -> 'a1, 'b1, 'c1, ('b1 -> 'x) -> 'd1, 'e1, 'f1,
       'x -> 'a2, 'b2, 'c2, ('b2 -> 'x) -> 'd2, 'e2, 'f2) fmtty_rel
  | Ignored_reader_ty :
      ('a1, 'b1, 'c1, 'd1, 'e1, 'f1, 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) fmtty_rel ->
      ('a1, 'b1, 'c1, ('b1 -> 'x) -> 'd1, 'e1, 'f1,
       'a2, 'b2, 'c2, ('b2 -> 'x) -> 'd2, 'e2, 'f2) fmtty_rel
  | End_of_fmtty :
      ('f1, 'b1, 'c1, 'd1, 'd1, 'f1, 'f2, 'b2, 'c2, 'd2, 'd2, 'f2) fmtty_rel

(** Six-parameter symmetric format-type witness abbreviation. *)
and ('a, 'b, 'c, 'd, 'e, 'f) fmtty =
  ('a, 'b, 'c, 'd, 'e, 'f, 'a, 'b, 'c, 'd, 'e, 'f) fmtty_rel

(** Ignored `%_` conversion payload GADT (`CamlinternalFormatBasics.ignored`). *)
and ('a, 'b, 'c, 'd, 'e, 'f) ignored =
  | Ignored_char : ('a, 'b, 'c, 'd, 'd, 'a) ignored
  | Ignored_caml_char : ('a, 'b, 'c, 'd, 'd, 'a) ignored
  | Ignored_string : pad_option -> ('a, 'b, 'c, 'd, 'd, 'a) ignored
  | Ignored_caml_string : pad_option -> ('a, 'b, 'c, 'd, 'd, 'a) ignored
  | Ignored_int : int_conv * pad_option -> ('a, 'b, 'c, 'd, 'd, 'a) ignored
  | Ignored_int32 : int_conv * pad_option -> ('a, 'b, 'c, 'd, 'd, 'a) ignored
  | Ignored_nativeint : int_conv * pad_option -> ('a, 'b, 'c, 'd, 'd, 'a) ignored
  | Ignored_int64 : int_conv * pad_option -> ('a, 'b, 'c, 'd, 'd, 'a) ignored
  | Ignored_float : pad_option * prec_option -> ('a, 'b, 'c, 'd, 'd, 'a) ignored
  | Ignored_bool : pad_option -> ('a, 'b, 'c, 'd, 'd, 'a) ignored
  | Ignored_format_arg :
      pad_option * ('g, 'h, 'i, 'j, 'k, 'l) fmtty -> ('a, 'b, 'c, 'd, 'd, 'a) ignored
  | Ignored_format_subst :
      pad_option * ('a, 'b, 'c, 'd, 'e, 'f) fmtty -> ('a, 'b, 'c, 'd, 'e, 'f) ignored
  | Ignored_reader : ('a, 'b, 'c, ('b -> 'x) -> 'd, 'd, 'a) ignored
  | Ignored_scan_char_set : pad_option * char_set -> ('a, 'b, 'c, 'd, 'd, 'a) ignored
  | Ignored_scan_get_counter : counter -> ('a, 'b, 'c, 'd, 'd, 'a) ignored
  | Ignored_scan_next_char : ('a, 'b, 'c, 'd, 'd, 'a) ignored

(** Recursive typed 6-parameter format GADT constructor tree (`CamlinternalFormatBasics.fmt`). *)
and ('a, 'b, 'c, 'd, 'e, 'f) fmt =
  | Char : ('a, 'b, 'c, 'd, 'e, 'f) fmt -> (char -> 'a, 'b, 'c, 'd, 'e, 'f) fmt
  | Caml_char : ('a, 'b, 'c, 'd, 'e, 'f) fmt -> (char -> 'a, 'b, 'c, 'd, 'e, 'f) fmt
  | String :
      ('x, string -> 'a) padding * ('a, 'b, 'c, 'd, 'e, 'f) fmt -> ('x, 'b, 'c, 'd, 'e, 'f) fmt
  | Caml_string :
      ('x, string -> 'a) padding * ('a, 'b, 'c, 'd, 'e, 'f) fmt -> ('x, 'b, 'c, 'd, 'e, 'f) fmt
  | Int :
      int_conv * ('x, 'y) padding * ('y, int -> 'a) precision * ('a, 'b, 'c, 'd, 'e, 'f) fmt ->
      ('x, 'b, 'c, 'd, 'e, 'f) fmt
  | Int32 :
      int_conv * ('x, 'y) padding * ('y, int32 -> 'a) precision * ('a, 'b, 'c, 'd, 'e, 'f) fmt ->
      ('x, 'b, 'c, 'd, 'e, 'f) fmt
  | Nativeint :
      int_conv * ('x, 'y) padding * ('y, nativeint -> 'a) precision * ('a, 'b, 'c, 'd, 'e, 'f) fmt ->
      ('x, 'b, 'c, 'd, 'e, 'f) fmt
  | Int64 :
      int_conv * ('x, 'y) padding * ('y, int64 -> 'a) precision * ('a, 'b, 'c, 'd, 'e, 'f) fmt ->
      ('x, 'b, 'c, 'd, 'e, 'f) fmt
  | Float :
      float_conv * ('x, 'y) padding * ('y, float -> 'a) precision * ('a, 'b, 'c, 'd, 'e, 'f) fmt ->
      ('x, 'b, 'c, 'd, 'e, 'f) fmt
  | Bool :
      ('x, bool -> 'a) padding * ('a, 'b, 'c, 'd, 'e, 'f) fmt -> ('x, 'b, 'c, 'd, 'e, 'f) fmt
  | Flush : ('a, 'b, 'c, 'd, 'e, 'f) fmt -> ('a, 'b, 'c, 'd, 'e, 'f) fmt
  | String_literal : string * ('a, 'b, 'c, 'd, 'e, 'f) fmt -> ('a, 'b, 'c, 'd, 'e, 'f) fmt
  | Char_literal : char * ('a, 'b, 'c, 'd, 'e, 'f) fmt -> ('a, 'b, 'c, 'd, 'e, 'f) fmt
  | Format_arg :
      pad_option * ('g, 'h, 'i, 'j, 'k, 'l) fmtty * ('a, 'b, 'c, 'd, 'e, 'f) fmt ->
      (('g, 'h, 'i, 'j, 'k, 'l) format6 -> 'a, 'b, 'c, 'd, 'e, 'f) fmt
  | Format_subst :
      pad_option *
      ('g, 'h, 'i, 'j, 'k, 'l, 'g2, 'b, 'c, 'j2, 'd, 'a) fmtty_rel *
      ('a, 'b, 'c, 'd, 'e, 'f) fmt ->
      (('g, 'h, 'i, 'j, 'k, 'l) format6 -> 'g2, 'b, 'c, 'j2, 'e, 'f) fmt
  | Alpha :
      ('a, 'b, 'c, 'd, 'e, 'f) fmt -> (('b -> 'x -> 'c) -> 'x -> 'a, 'b, 'c, 'd, 'e, 'f) fmt
  | Theta :
      ('a, 'b, 'c, 'd, 'e, 'f) fmt -> (('b -> 'c) -> 'a, 'b, 'c, 'd, 'e, 'f) fmt
  | Formatting_lit :
      formatting_lit * ('a, 'b, 'c, 'd, 'e, 'f) fmt -> ('a, 'b, 'c, 'd, 'e, 'f) fmt
  | Formatting_gen :
      ('a1, 'b, 'c, 'd1, 'e1, 'f1) formatting_gen * ('f1, 'b, 'c, 'e1, 'e2, 'f2) fmt ->
      ('a1, 'b, 'c, 'd1, 'e2, 'f2) fmt
  | Reader :
      ('a, 'b, 'c, 'd, 'e, 'f) fmt -> ('x -> 'a, 'b, 'c, ('b -> 'x) -> 'd, 'e, 'f) fmt
  | Scan_char_set :
      pad_option * char_set * ('a, 'b, 'c, 'd, 'e, 'f) fmt -> (string -> 'a, 'b, 'c, 'd, 'e, 'f) fmt
  | Scan_get_counter :
      counter * ('a, 'b, 'c, 'd, 'e, 'f) fmt -> (int -> 'a, 'b, 'c, 'd, 'e, 'f) fmt
  | Scan_next_char :
      ('a, 'b, 'c, 'd, 'e, 'f) fmt -> (char -> 'a, 'b, 'c, 'd, 'e, 'f) fmt
  | Ignored_param :
      ('a, 'b, 'c, 'd, 'y, 'x) ignored * ('x, 'b, 'c, 'y, 'e, 'f) fmt ->
      ('a, 'b, 'c, 'd, 'e, 'f) fmt
  | Custom :
      ('a, 'x, 'y) custom_arity * (unit -> 'x) * ('a, 'b, 'c, 'd, 'e, 'f) fmt ->
      ('y, 'b, 'c, 'd, 'e, 'f) fmt
  | End_of_format : ('f, 'b, 'c, 'e, 'e, 'f) fmt

(** Six-parameter format value pairing a typed {!fmt} GADT tree with its canonical source string. *)
and ('a, 'b, 'c, 'd, 'e, 'f) format6 =
  | Format of ('a, 'b, 'c, 'd, 'e, 'f) fmt * string

(** [erase_rel rel] projects the left-hand type indices of [rel] into a symmetric {!fmtty} witness.
    @param rel Relational format-type GADT witness.
    @return Symmetric 6-parameter {!fmtty} witness. *)
let rec erase_rel :
    type a b c d e f g h i j k l.
    (a, b, c, d, e, f, g, h, i, j, k, l) fmtty_rel -> (a, b, c, d, e, f) fmtty = function
  | End_of_fmtty -> End_of_fmtty
  | Char_ty rest -> Char_ty (erase_rel rest)
  | String_ty rest -> String_ty (erase_rel rest)
  | Int_ty rest -> Int_ty (erase_rel rest)
  | Int32_ty rest -> Int32_ty (erase_rel rest)
  | Nativeint_ty rest -> Nativeint_ty (erase_rel rest)
  | Int64_ty rest -> Int64_ty (erase_rel rest)
  | Float_ty rest -> Float_ty (erase_rel rest)
  | Bool_ty rest -> Bool_ty (erase_rel rest)
  | Format_arg_ty (ty, rest) -> Format_arg_ty (ty, erase_rel rest)
  | Format_subst_ty (ty1, _ty2, rest) -> Format_subst_ty (ty1, ty1, erase_rel rest)
  | Alpha_ty rest -> Alpha_ty (erase_rel rest)
  | Theta_ty rest -> Theta_ty (erase_rel rest)
  | Any_ty rest -> Any_ty (erase_rel rest)
  | Reader_ty rest -> Reader_ty (erase_rel rest)
  | Ignored_reader_ty rest -> Ignored_reader_ty (erase_rel rest)

(** [concat_fmtty rel1 rel2] concatenates two relational format-type GADT witnesses sequentially.
    @param rel1 Prefix relational witness.
    @param rel2 Suffix relational witness.
    @return Composed relational witness. *)
let rec concat_fmtty :
    type g1 b1 c1 j1 d1 a1 g2 b2 c2 j2 d2 a2 e1 e2 f1 f2.
    (g1, b1, c1, j1, d1, a1, g2, b2, c2, j2, d2, a2) fmtty_rel ->
    (a1, b1, c1, d1, e1, f1, a2, b2, c2, d2, e2, f2) fmtty_rel ->
    (g1, b1, c1, j1, e1, f1, g2, b2, c2, j2, e2, f2) fmtty_rel =
 fun rel1 rel2 ->
  match rel1 with
  | End_of_fmtty -> rel2
  | Char_ty rest -> Char_ty (concat_fmtty rest rel2)
  | String_ty rest -> String_ty (concat_fmtty rest rel2)
  | Int_ty rest -> Int_ty (concat_fmtty rest rel2)
  | Int32_ty rest -> Int32_ty (concat_fmtty rest rel2)
  | Nativeint_ty rest -> Nativeint_ty (concat_fmtty rest rel2)
  | Int64_ty rest -> Int64_ty (concat_fmtty rest rel2)
  | Float_ty rest -> Float_ty (concat_fmtty rest rel2)
  | Bool_ty rest -> Bool_ty (concat_fmtty rest rel2)
  | Format_arg_ty (ty, rest) -> Format_arg_ty (ty, concat_fmtty rest rel2)
  | Format_subst_ty (ty1, ty2, rest) -> Format_subst_ty (ty1, ty2, concat_fmtty rest rel2)
  | Alpha_ty rest -> Alpha_ty (concat_fmtty rest rel2)
  | Theta_ty rest -> Theta_ty (concat_fmtty rest rel2)
  | Any_ty rest -> Any_ty (concat_fmtty rest rel2)
  | Reader_ty rest -> Reader_ty (concat_fmtty rest rel2)
  | Ignored_reader_ty rest -> Ignored_reader_ty (concat_fmtty rest rel2)

(** [concat_fmt fmt1 fmt2] concatenates two typed {!fmt} GADT trees (`^^` operator).
    @param fmt1 Prefix format GADT tree.
    @param fmt2 Suffix format GADT tree.
    @return Concatenated format GADT tree. *)
let rec concat_fmt :
    type a b c d e f g h.
    (a, b, c, d, e, f) fmt ->
    (f, b, c, e, g, h) fmt ->
    (a, b, c, d, g, h) fmt =
 fun fmt1 fmt2 ->
  match fmt1 with
  | End_of_format -> fmt2
  | Char rest -> Char (concat_fmt rest fmt2)
  | Caml_char rest -> Caml_char (concat_fmt rest fmt2)
  | String (pad, rest) -> String (pad, concat_fmt rest fmt2)
  | Caml_string (pad, rest) -> Caml_string (pad, concat_fmt rest fmt2)
  | Int (conv, pad, prec, rest) -> Int (conv, pad, prec, concat_fmt rest fmt2)
  | Int32 (conv, pad, prec, rest) -> Int32 (conv, pad, prec, concat_fmt rest fmt2)
  | Nativeint (conv, pad, prec, rest) -> Nativeint (conv, pad, prec, concat_fmt rest fmt2)
  | Int64 (conv, pad, prec, rest) -> Int64 (conv, pad, prec, concat_fmt rest fmt2)
  | Float (conv, pad, prec, rest) -> Float (conv, pad, prec, concat_fmt rest fmt2)
  | Bool (pad, rest) -> Bool (pad, concat_fmt rest fmt2)
  | Flush rest -> Flush (concat_fmt rest fmt2)
  | String_literal (lit, rest) -> String_literal (lit, concat_fmt rest fmt2)
  | Char_literal (ch, rest) -> Char_literal (ch, concat_fmt rest fmt2)
  | Format_arg (pad, ty, rest) -> Format_arg (pad, ty, concat_fmt rest fmt2)
  | Format_subst (pad, ty, rest) -> Format_subst (pad, ty, concat_fmt rest fmt2)
  | Alpha rest -> Alpha (concat_fmt rest fmt2)
  | Theta rest -> Theta (concat_fmt rest fmt2)
  | Formatting_lit (flit, rest) -> Formatting_lit (flit, concat_fmt rest fmt2)
  | Formatting_gen (fgen, rest) -> Formatting_gen (fgen, concat_fmt rest fmt2)
  | Reader rest -> Reader (concat_fmt rest fmt2)
  | Scan_char_set (width_opt, cset, rest) -> Scan_char_set (width_opt, cset, concat_fmt rest fmt2)
  | Scan_get_counter (cnt, rest) -> Scan_get_counter (cnt, concat_fmt rest fmt2)
  | Scan_next_char rest -> Scan_next_char (concat_fmt rest fmt2)
  | Ignored_param (ign, rest) -> Ignored_param (ign, concat_fmt rest fmt2)
  | Custom (arity, fn, rest) -> Custom (arity, fn, concat_fmt rest fmt2)
