(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [CamlinternalFormatBasics] — compiler-internal
    implementation of GADT format-string type witnesses, relational type erasure, and typed
    format concatenation. *)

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

(** Erased runtime format node backing a typed {!fmt} witness. *)
type fmt_node =
  | Node_char
  | Node_string of padding
  | Node_int of int_conv * padding * precision
  | Node_int32 of int_conv * padding * precision
  | Node_nativeint of int_conv * padding * precision
  | Node_int64 of int_conv * padding * precision
  | Node_float of float_conv * padding * precision
  | Node_bool of padding
  | Node_flush
  | Node_string_lit of string
  | Node_char_lit of char
  | Node_formatting_lit of formatting_lit
  | Node_open_box of string
  | Node_open_tag of string
  | Node_alpha
  | Node_theta

(** Internal GADT witness verifying relational format-type composition in the compiler. *)
type ('a1, 'b1, 'c1, 'd1, 'e1, 'f1, 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) gadt_fmtty_rel =
  | GChar_ty :
      ('a1, 'b1, 'c1, 'd1, 'e1, 'f1, 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) gadt_fmtty_link ->
      (char -> 'a1, 'b1, 'c1, 'd1, 'e1, 'f1, char -> 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) gadt_fmtty_rel
  | GEnd_of_fmtty : ('f1, 'b1, 'c1, 'd1, 'd1, 'f1, 'f2, 'b2, 'c2, 'd2, 'd2, 'f2) gadt_fmtty_rel

(** Single-field record link continuing an internal {!gadt_fmtty_rel} chain. *)
and ('a1, 'b1, 'c1, 'd1, 'e1, 'f1, 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) gadt_fmtty_link = {
  grel_next : ('a1, 'b1, 'c1, 'd1, 'e1, 'f1, 'a2, 'b2, 'c2, 'd2, 'e2, 'f2) gadt_fmtty_rel;
}

(** Counts the arity of an internal {!gadt_fmtty_rel} witness via GADT polymorphic recursion. *)
let rec gadt_rel_arity :
    type a1 b1 c1 d1 e1 f1 a2 b2 c2 d2 e2 f2.
    (a1, b1, c1, d1, e1, f1, a2, b2, c2, d2, e2, f2) gadt_fmtty_rel -> int = function
  | GEnd_of_fmtty -> 0
  | GChar_ty link -> 1 + gadt_rel_arity link.grel_next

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

(** Appends two directive tag lists tail-recursively. *)
let append_nodes (xs : string list) (ys : string list) : string list =
  let rec rev_acc (acc : string list) (rem : string list) : string list =
    match rem with
    | [] -> acc
    | h :: t -> rev_acc (h :: acc) t
  in
  let rev_xs = rev_acc [] xs in
  rev_acc ys rev_xs

(** Encodes a {!fmt_node} into its canonical descriptor tag string. *)
let tag_of_node (node : fmt_node) : string =
  match node with
  | Node_char -> "%c"
  | Node_string _ -> "%s"
  | Node_int _ -> "%d"
  | Node_int32 _ -> "%ld"
  | Node_nativeint _ -> "%nd"
  | Node_int64 _ -> "%Ld"
  | Node_float _ -> "%f"
  | Node_bool _ -> "%B"
  | Node_flush -> "%!"
  | Node_string_lit s -> s
  | Node_char_lit _ -> "c"
  | Node_formatting_lit _ -> "@"
  | Node_open_box s -> "@[" ^ s
  | Node_open_tag s -> "@{" ^ s
  | Node_alpha -> "%a"
  | Node_theta -> "%t"

(** Terminal empty relational format-type witness. *)
let end_of_fmtty () = (None, gadt_rel_arity GEnd_of_fmtty)

(** Prepends a [char] argument requirement onto a relational format-type witness. *)
let char_fmtty (_, n) = (None, n + 1)

(** Prepends a [string] argument requirement onto a relational format-type witness. *)
let string_fmtty (_, n) = (None, n + 1)

(** Prepends an [int] argument requirement onto a relational format-type witness. *)
let int_fmtty (_, n) = (None, n + 1)

(** Prepends a [float] argument requirement onto a relational format-type witness. *)
let float_fmtty (_, n) = (None, n + 1)

(** Prepends a [bool] argument requirement onto a relational format-type witness. *)
let bool_fmtty (_, n) = (None, n + 1)

(** [erase_rel rel] projects the left-hand type indices of [rel] into a symmetric {!fmtty} witness. *)
let erase_rel (_, n) = (None, n)

(** [concat_fmtty rel1 rel2] concatenates two relational format-type witnesses sequentially. *)
let concat_fmtty (_, n1) (_, n2) = (None, n1 + n2)

(** Terminal empty format AST witness (`""`). *)
let end_of_format () = (None, [])

(** Constructs a `%c` character format AST node. *)
let char_fmt (_, nodes) = (None, tag_of_node (Node_char) :: nodes)

(** Constructs a padded `%s` string format AST node. *)
let string_fmt (pad : padding) (_, nodes) = (None, tag_of_node (Node_string pad) :: nodes)

(** Constructs an integer format AST node. *)
let int_fmt (conv : int_conv) (pad : padding) (prec : precision) (_, nodes) =
  (None, tag_of_node (Node_int (conv, pad, prec)) :: nodes)

(** Constructs a 32-bit integer format AST node. *)
let int32_fmt (conv : int_conv) (pad : padding) (prec : precision) (_, nodes) =
  (None, tag_of_node (Node_int32 (conv, pad, prec)) :: nodes)

(** Constructs a native-width integer format AST node. *)
let nativeint_fmt (conv : int_conv) (pad : padding) (prec : precision) (_, nodes) =
  (None, tag_of_node (Node_nativeint (conv, pad, prec)) :: nodes)

(** Constructs a 64-bit integer format AST node. *)
let int64_fmt (conv : int_conv) (pad : padding) (prec : precision) (_, nodes) =
  (None, tag_of_node (Node_int64 (conv, pad, prec)) :: nodes)

(** Constructs a floating-point format AST node. *)
let float_fmt (conv : float_conv) (pad : padding) (prec : precision) (_, nodes) =
  (None, tag_of_node (Node_float (conv, pad, prec)) :: nodes)

(** Constructs a boolean format AST node. *)
let bool_fmt (pad : padding) (_, nodes) = (None, tag_of_node (Node_bool pad) :: nodes)

(** Constructs a `%!` flush format AST node. *)
let flush_fmt (_, nodes) = (None, tag_of_node (Node_flush) :: nodes)

(** Constructs a constant string-literal format AST node. *)
let string_literal_fmt (lit : string) (_, nodes) =
  (None, tag_of_node (Node_string_lit lit) :: nodes)

(** Constructs a constant single-character format AST node. *)
let char_literal_fmt (ch : char) (_, nodes) = (None, tag_of_node (Node_char_lit ch) :: nodes)

(** Constructs an Oppen pretty-printing literal format AST node. *)
let formatting_lit_fmt (flit : formatting_lit) (_, nodes) =
  (None, tag_of_node (Node_formatting_lit flit) :: nodes)

(** Constructs an `@[` pretty-printing box-opening format AST node. *)
let open_box_fmt (_, raw) (_, nodes) = (None, tag_of_node (Node_open_box raw) :: nodes)

(** Constructs an `@{` semantic-tag-opening format AST node. *)
let open_tag_fmt (_, raw) (_, nodes) = (None, tag_of_node (Node_open_tag raw) :: nodes)

(** Constructs a `%a` custom two-argument printer format AST node. *)
let alpha_fmt (_, nodes) = (None, tag_of_node (Node_alpha) :: nodes)

(** Constructs a `%t` custom thunk printer format AST node. *)
let theta_fmt (_, nodes) = (None, tag_of_node (Node_theta) :: nodes)

(** [concat_fmt fmt1 fmt2] concatenates two typed format AST witnesses (`^^`). *)
let concat_fmt (_, n1) (_, n2) = (None, append_nodes n1 n2)
