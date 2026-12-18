(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Format] — Oppen streaming box-layout
    pretty-printing engine (`@[`, `@]`, `@ `, `@,`, semantic tags, and domain-safe formatters). *)

(** Mutable pretty-printing state machine managing Oppen boxes, breaks, and output callbacks. *)
type formatter

(** Re-exported disjoint sum type matching {!Either.t}. *)
type ('a, 'b) either = ('a, 'b) Either.t =
  | Left of 'a
  | Right of 'b

(** Four-parameter format-string alias matching {!CamlinternalFormatBasics.format6}. *)
type ('a, 'b, 'c, 'd) format4 =
  ('a, 'b, 'c, 'c, 'c, 'd) CamlinternalFormatBasics.format6

(** Three-parameter format-string alias over [format4]. *)
type ('a, 'b, 'c) format = ('a, 'b, 'c, 'c) format4

(** Extensible semantic tag type attached via [pp_open_stag] and [pp_close_stag]. *)
type stag = ..

(** Standard string-valued semantic tag constructor (`@{<tag>...}`). *)
type stag += String_tag of string

(** Low-level output driver callbacks consumed by a [formatter]. *)
type formatter_out_functions = {
  out_string : string -> int -> int -> unit;
  out_flush : unit -> unit;
  out_newline : unit -> unit;
  out_spaces : int -> unit;
  out_indent : int -> unit;
}

(** Callbacks rendering semantic tags (`mark_open_stag`/`mark_close_stag` and side-effect hooks). *)
type formatter_stag_functions = {
  mark_open_stag : stag -> string;
  mark_close_stag : stag -> string;
  print_open_stag : stag -> unit;
  print_close_stag : stag -> unit;
}

(** [pp_open_box ppf indent] opens a general structural/hov pretty-printing box (`@[`).
    @param ppf Target formatter.
    @param indent Additional indentation added when a break inside the box wraps to a new line. *)
val pp_open_box : formatter -> int -> unit

(** [open_box indent] opens a pretty-printing box on [std_formatter]. *)
val open_box : int -> unit

(** [pp_close_box ppf ()] closes the innermost open pretty-printing box on [ppf] (`@]`).
    @param ppf Target formatter. *)
val pp_close_box : formatter -> unit -> unit

(** [close_box ()] closes the innermost open box on [std_formatter]. *)
val close_box : unit -> unit

(** [pp_open_hbox ppf ()] opens a horizontal box (`@[<h>`) that never wraps break hints. *)
val pp_open_hbox : formatter -> unit -> unit

(** [open_hbox ()] opens a horizontal box on [std_formatter]. *)
val open_hbox : unit -> unit

(** [pp_open_vbox ppf indent] opens a vertical box (`@[<v>`) where every break hint wraps. *)
val pp_open_vbox : formatter -> int -> unit

(** [open_vbox indent] opens a vertical box on [std_formatter]. *)
val open_vbox : int -> unit

(** [pp_open_hvbox ppf indent] opens an all-or-nothing horizontal/vertical box (`@[<hv>`). *)
val pp_open_hvbox : formatter -> int -> unit

(** [open_hvbox indent] opens an hvbox on [std_formatter]. *)
val open_hvbox : int -> unit

(** [pp_open_hovbox ppf indent] opens a packing horizontal-or-vertical box (`@[<hov>`). *)
val pp_open_hovbox : formatter -> int -> unit

(** [open_hovbox indent] opens an hovbox on [std_formatter]. *)
val open_hovbox : int -> unit

(** [pp_open_tbox ppf ()] opens a tabulation box on [ppf]. *)
val pp_open_tbox : formatter -> unit -> unit

(** [open_tbox ()] opens a tabulation box on [std_formatter]. *)
val open_tbox : unit -> unit

(** [pp_close_tbox ppf ()] closes the innermost tabulation box on [ppf]. *)
val pp_close_tbox : formatter -> unit -> unit

(** [close_tbox ()] closes the innermost tabulation box on [std_formatter]. *)
val close_tbox : unit -> unit

(** [pp_set_tab ppf ()] records a tab stop at the current column on [ppf]. *)
val pp_set_tab : formatter -> unit -> unit

(** [set_tab ()] records a tab stop on [std_formatter]. *)
val set_tab : unit -> unit

(** [pp_print_tab ppf ()] advances to the next tab stop on [ppf]. *)
val pp_print_tab : formatter -> unit -> unit

(** [print_tab ()] advances to the next tab stop on [std_formatter]. *)
val print_tab : unit -> unit

(** [pp_print_tbreak ppf width offset] emits a tabular break hint on [ppf]. *)
val pp_print_tbreak : formatter -> int -> int -> unit

(** [print_tbreak width offset] emits a tabular break hint on [std_formatter]. *)
val print_tbreak : int -> int -> unit

(** [pp_print_string ppf s] enqueues string [s] with display width [String.length s] on [ppf]. *)
val pp_print_string : formatter -> string -> unit

(** [print_string s] prints [s] on [std_formatter]. *)
val print_string : string -> unit

(** [pp_print_bytes ppf b] enqueues mutable byte sequence [b] as text on [ppf]. *)
val pp_print_bytes : formatter -> bytes -> unit

(** [pp_print_as ppf len s] enqueues [s] while accounting for logical column width [len].
    @param ppf Target formatter.
    @param len Logical column width (`0` for invisible ANSI escape codes).
    @param s Raw text emitted to output. *)
val pp_print_as : formatter -> int -> string -> unit

(** [pp_print_int ppf n] prints signed integer [n] on [ppf]. *)
val pp_print_int : formatter -> int -> unit

(** [print_int n] prints [n] on [std_formatter]. *)
val print_int : int -> unit

(** [pp_print_float ppf f] prints floating-point number [f] on [ppf]. *)
val pp_print_float : formatter -> float -> unit

(** [print_float f] prints [f] on [std_formatter]. *)
val print_float : float -> unit

(** [pp_print_char ppf c] prints single character [c] on [ppf]. *)
val pp_print_char : formatter -> char -> unit

(** [print_char c] prints [c] on [std_formatter]. *)
val print_char : char -> unit

(** [pp_print_bool ppf b] prints `"true"` or `"false"` on [ppf]. *)
val pp_print_bool : formatter -> bool -> unit

(** [print_bool b] prints [b] on [std_formatter]. *)
val print_bool : bool -> unit

(** [pp_print_nothing ppf ()] produces no output on [ppf] (identity printer). *)
val pp_print_nothing : formatter -> unit -> unit

(** [pp_print_space ppf ()] emits a `@ ` break hint (`pp_print_break ppf 1 0`). *)
val pp_print_space : formatter -> unit -> unit

(** [print_space ()] emits a `@ ` break hint on [std_formatter]. *)
val print_space : unit -> unit

(** [pp_print_cut ppf ()] emits a zero-width `@,` break hint (`pp_print_break ppf 0 0`). *)
val pp_print_cut : formatter -> unit -> unit

(** [print_cut ()] emits a `@,` break hint on [std_formatter]. *)
val print_cut : unit -> unit

(** [pp_print_break ppf nspaces offset] emits a general break hint `@;<nspaces offset>`.
    @param ppf Target formatter.
    @param nspaces Spaces emitted when the break does NOT wrap.
    @param offset Extra indentation added to the enclosing box indent when wrapping. *)
val pp_print_break : formatter -> int -> int -> unit

(** [print_break nspaces offset] emits a break hint on [std_formatter]. *)
val print_break : int -> int -> unit

(** [pp_print_custom_break ppf ~fits ~breaks] emits a break hint with custom strings for
    non-wrapping (`fits = (pre, width, post)`) and wrapping (`breaks = (pre, offset, post)`) modes. *)
val pp_print_custom_break :
  formatter ->
  fits:(string * int * string) ->
  breaks:(string * int * string) ->
  unit

(** [pp_force_newline ppf ()] forces an unconditional newline (`@
`) inside the active box. *)
val pp_force_newline : formatter -> unit -> unit

(** [force_newline ()] forces an unconditional newline on [std_formatter]. *)
val force_newline : unit -> unit

(** [pp_print_if_newline ppf ()] skips the next break/item unless the preceding token just wrapped. *)
val pp_print_if_newline : formatter -> unit -> unit

(** [print_if_newline ()] invokes [pp_print_if_newline] on [std_formatter]. *)
val print_if_newline : unit -> unit

(** [pp_print_flush ppf ()] closes all open boxes and flushes [ppf]'s pending queue (`@?`). *)
val pp_print_flush : formatter -> unit -> unit

(** [print_flush ()] flushes [std_formatter]. *)
val print_flush : unit -> unit

(** [pp_print_newline ppf ()] closes all open boxes, emits a newline, and flushes [ppf] (`@.`). *)
val pp_print_newline : formatter -> unit -> unit

(** [print_newline ()] emits `@.` on [std_formatter]. *)
val print_newline : unit -> unit

(** [pp_set_margin ppf m] sets the right-hand line width target of [ppf] to [m] columns. *)
val pp_set_margin : formatter -> int -> unit

(** [pp_get_margin ppf ()] returns the right-hand line width target of [ppf]. *)
val pp_get_margin : formatter -> unit -> int

(** [pp_set_max_indent ppf d] bounds the maximum box indentation column of [ppf] to [d]. *)
val pp_set_max_indent : formatter -> int -> unit

(** [pp_get_max_indent ppf ()] returns the maximum box indentation column of [ppf]. *)
val pp_get_max_indent : formatter -> unit -> int

(** Geometry record pairing [margin] and [max_indent] (`max_indent < margin`). *)
type geometry = {
  max_indent : int;
  margin : int;
}

(** [check_geometry geom] returns [true] iff `1 < geom.max_indent && geom.max_indent < geom.margin`. *)
val check_geometry : geometry -> bool

(** [pp_set_geometry ppf ~max_indent ~margin] atomically validates and updates [ppf]'s geometry. *)
val pp_set_geometry : formatter -> max_indent:int -> margin:int -> unit

(** [pp_safe_set_geometry ppf ~max_indent ~margin] updates [ppf]'s geometry if valid, ignoring invalid values. *)
val pp_safe_set_geometry : formatter -> max_indent:int -> margin:int -> unit

(** [pp_get_geometry ppf ()] returns the active [geometry] of [ppf]. *)
val pp_get_geometry : formatter -> unit -> geometry

(** [pp_set_max_boxes ppf n] bounds nested open boxes before elision with [ellipsis_text]. *)
val pp_set_max_boxes : formatter -> int -> unit

(** [pp_get_max_boxes ppf ()] returns the maximum box nesting depth of [ppf]. *)
val pp_get_max_boxes : formatter -> unit -> int

(** [pp_over_max_boxes ppf ()] reports whether [ppf] has exceeded its [max_boxes] limit. *)
val pp_over_max_boxes : formatter -> unit -> bool

(** [pp_set_ellipsis_text ppf s] sets the placeholder printed for elided deep boxes (default `"."`). *)
val pp_set_ellipsis_text : formatter -> string -> unit

(** [pp_get_ellipsis_text ppf ()] returns the deep-box ellipsis placeholder of [ppf]. *)
val pp_get_ellipsis_text : formatter -> unit -> string

(** [pp_open_stag ppf tag] opens semantic tag [tag] on [ppf]. *)
val pp_open_stag : formatter -> stag -> unit

(** [pp_close_stag ppf ()] closes the innermost open semantic tag on [ppf]. *)
val pp_close_stag : formatter -> unit -> unit

(** [pp_set_tags ppf b] enables or disables both tag printing and tag marking on [ppf]. *)
val pp_set_tags : formatter -> bool -> unit

(** [pp_set_print_tags ppf b] enables or disables [print_open_stag]/[print_close_stag] callbacks. *)
val pp_set_print_tags : formatter -> bool -> unit

(** [pp_set_mark_tags ppf b] enables or disables inline [mark_open_stag]/[mark_close_stag] strings. *)
val pp_set_mark_tags : formatter -> bool -> unit

(** [pp_get_print_tags ppf ()] reports whether semantic tag printing callbacks are active. *)
val pp_get_print_tags : formatter -> unit -> bool

(** [pp_get_mark_tags ppf ()] reports whether semantic tag marker strings are active. *)
val pp_get_mark_tags : formatter -> unit -> bool

(** [pp_set_formatter_out_functions ppf fns] replaces the output driver callbacks of [ppf]. *)
val pp_set_formatter_out_functions : formatter -> formatter_out_functions -> unit

(** [pp_get_formatter_out_functions ppf ()] returns the output driver callbacks of [ppf]. *)
val pp_get_formatter_out_functions : formatter -> unit -> formatter_out_functions

(** [pp_set_formatter_stag_functions ppf fns] replaces the semantic tag callbacks of [ppf]. *)
val pp_set_formatter_stag_functions : formatter -> formatter_stag_functions -> unit

(** [pp_get_formatter_stag_functions ppf ()] returns the semantic tag callbacks of [ppf]. *)
val pp_get_formatter_stag_functions : formatter -> unit -> formatter_stag_functions

(** [formatter_of_out_functions fns] creates a new [formatter] driven by [fns]. *)
val formatter_of_out_functions : formatter_out_functions -> formatter

(** [make_formatter out_fn flush_fn] creates a [formatter] writing substrings via [out_fn]
    and flushing via [flush_fn]. *)
val make_formatter : (string -> int -> int -> unit) -> (unit -> unit) -> formatter

(** [formatter_of_out_channel oc] creates a [formatter] writing to output channel [oc]. *)
val formatter_of_out_channel : Stdlib.out_channel -> formatter

(** [formatter_of_buffer buf] creates a [formatter] appending into [Buffer.t] [buf]. *)
val formatter_of_buffer : Buffer.t -> formatter

(** [make_synchronized_formatter out_fn flush_fn] creates a domain-local [DLS]-isolated formatter
    key flushing atomically through a shared mutex into [out_fn]/[flush_fn]. *)
val make_synchronized_formatter :
  (string -> int -> int -> unit) ->
  (unit -> unit) ->
  formatter Domain.DLS.key

(** Root-domain standard output formatter. *)
val std_formatter : formatter

(** Root-domain standard error formatter. *)
val err_formatter : formatter

(** Root-domain shared string-building formatter paired with [flush_str_formatter]. *)
val str_formatter : formatter

(** [get_std_formatter ()] returns the calling domain's synchronized stdout formatter. *)
val get_std_formatter : unit -> formatter

(** [get_err_formatter ()] returns the calling domain's synchronized stderr formatter. *)
val get_err_formatter : unit -> formatter

(** [get_str_formatter ()] returns the calling domain's isolated string formatter. *)
val get_str_formatter : unit -> formatter

(** [flush_str_formatter ()] flushes the calling domain's string formatter and extracts its contents. *)
val flush_str_formatter : unit -> string

(** [pp_print_list ?pp_sep pp_v ppf lst] prints elements of [lst] separated by [pp_sep] (default [pp_print_cut]). *)
val pp_print_list :
  ?pp_sep:(formatter -> unit -> unit) ->
  (formatter -> 'a -> unit) ->
  formatter ->
  'a list ->
  unit

(** [pp_print_seq ?pp_sep pp_v ppf seq] prints elements of [seq] separated by [pp_sep]. *)
val pp_print_seq :
  ?pp_sep:(formatter -> unit -> unit) ->
  (formatter -> 'a -> unit) ->
  formatter ->
  'a Seq.t ->
  unit

(** [pp_print_array ?pp_sep pp_v ppf arr] prints elements of [arr] separated by [pp_sep]. *)
val pp_print_array :
  ?pp_sep:(formatter -> unit -> unit) ->
  (formatter -> 'a -> unit) ->
  formatter ->
  'a array ->
  unit

(** [pp_print_option ?none pp_v ppf opt] prints [Some v] via [pp_v] or [None] via [none]. *)
val pp_print_option :
  ?none:(formatter -> unit -> unit) ->
  (formatter -> 'a -> unit) ->
  formatter ->
  'a option ->
  unit

(** [pp_print_result ~ok ~error ppf res] prints [Ok v] via [ok] or [Error e] via [error]. *)
val pp_print_result :
  ok:(formatter -> 'a -> unit) ->
  error:(formatter -> 'e -> unit) ->
  formatter ->
  ('a, 'e) result ->
  unit

(** [pp_print_either ~left ~right ppf e] prints [Either.Left l] or [Either.Right r]. *)
val pp_print_either :
  left:(formatter -> 'a -> unit) ->
  right:(formatter -> 'b -> unit) ->
  formatter ->
  ('a, 'b) either ->
  unit

(** [pp_print_iter ?pp_sep iter pp_v ppf coll] prints elements yielded by higher-order [iter]. *)
val pp_print_iter :
  ?pp_sep:(formatter -> unit -> unit) ->
  (('a -> unit) -> 'b -> unit) ->
  (formatter -> 'a -> unit) ->
  formatter ->
  'b ->
  unit

(** [pp_print_text ppf s] prints free-flowing prose [s], converting spaces into `@ ` break hints
    and newlines into `@
` forced breaks. *)
val pp_print_text : formatter -> string -> unit

(** [fprintf ppf fmt ...] pretty-prints formatted directives (`@[`, `@]`, `@ `, `@,`, `%a`, ...) to [ppf]. *)
val fprintf : formatter -> ('a, formatter, unit) format -> 'a

(** [printf fmt ...] pretty-prints to the calling domain's stdout formatter. *)
val printf : ('a, formatter, unit) format -> 'a

(** [eprintf fmt ...] pretty-prints to the calling domain's stderr formatter. *)
val eprintf : ('a, formatter, unit) format -> 'a

(** [ifprintf ppf fmt ...] consumes all format arguments without emitting output to [ppf]. *)
val ifprintf : formatter -> ('a, formatter, unit) format -> 'a

(** [kfprintf k ppf fmt ...] pretty-prints to [ppf] and invokes [k ppf] upon completion. *)
val kfprintf :
  (formatter -> 'd) ->
  formatter ->
  ('a, formatter, unit, 'd) format4 ->
  'a

(** [ikfprintf k ppf fmt ...] consumes all format arguments silently and invokes [k ppf]. *)
val ikfprintf :
  ('b -> 'd) ->
  'b ->
  ('a, 'b, 'c, 'd) format4 ->
  'a

(** [asprintf fmt ...] pretty-prints into a fresh buffer and returns the formatted [string]. *)
val asprintf : ('a, formatter, unit, string) format4 -> 'a

(** [kasprintf k fmt ...] pretty-prints into a fresh buffer and passes the resulting string to [k]. *)
val kasprintf : (string -> 'd) -> ('a, formatter, unit, 'd) format4 -> 'a

(** [dprintf fmt ...] captures formatted arguments as a deferred closure `formatter -> unit`. *)
val dprintf : ('a, formatter, unit, formatter -> unit) format4 -> 'a

(** [kdprintf k fmt ...] passes a deferred `formatter -> unit` printer closure to [k]. *)
val kdprintf :
  ((formatter -> unit) -> 'd) ->
  ('a, formatter, unit, 'd) format4 ->
  'a

(** [sprintf fmt ...] legacy string pretty-printer returning the formatted [string]. *)
val sprintf : ('a, unit, string) format -> 'a

(** [ksprintf k fmt ...] legacy continuation string pretty-printer. *)
val ksprintf : (string -> 'd) -> ('a, unit, string, 'd) format4 -> 'a

(** OCaml 5.5 heterogeneous argument list GADT enabling list-style `l*printf` pretty-printing (`[x; y]`). *)
module Args : sig
  (** Heterogeneous argument list consuming curried function type ['a] to yield ['b]. *)
  type ('a, 'b) t =
    | [] : ('a, 'a) t
    | ( :: ) : 'a * ('b, 'c) t -> ('a -> 'b, 'c) t
end

(** [lkfprintf k ppf fmt args] pretty-prints heterogeneous argument list [args] to [ppf] and calls [k ppf].
    @param k Final continuation receiving [ppf].
    @param ppf Target formatter.
    @param fmt Typed format specification.
    @param args Heterogeneous argument list matching [fmt].
    @return Result of [k ppf]. *)
val lkfprintf :
  (formatter -> 'd) ->
  formatter ->
  ('a, formatter, unit, 'd) format4 ->
  ('a, 'd) Args.t ->
  'd

(** [lfprintf ppf fmt args] pretty-prints heterogeneous argument list [args] to [ppf].
    @param ppf Target formatter.
    @param fmt Typed format specification.
    @param args Heterogeneous argument list matching [fmt]. *)
val lfprintf : formatter -> ('a, formatter, unit) format -> ('a, unit) Args.t -> unit

(** [lprintf fmt args] pretty-prints heterogeneous argument list [args] to the active stdout formatter.
    @param fmt Typed format specification.
    @param args Heterogeneous argument list matching [fmt]. *)
val lprintf : ('a, formatter, unit) format -> ('a, unit) Args.t -> unit

(** [leprintf fmt args] pretty-prints heterogeneous argument list [args] to the active stderr formatter.
    @param fmt Typed format specification.
    @param args Heterogeneous argument list matching [fmt]. *)
val leprintf : ('a, formatter, unit) format -> ('a, unit) Args.t -> unit

(** [lkasprintf k fmt args] pretty-prints heterogeneous argument list [args] into a [string] passed to [k].
    @param k Final continuation receiving the formatted [string].
    @param fmt Typed format specification.
    @param args Heterogeneous argument list matching [fmt].
    @return Result of [k str]. *)
val lkasprintf :
  (string -> 'd) ->
  ('a, formatter, unit, 'd) format4 ->
  ('a, 'd) Args.t ->
  'd

(** [lasprintf fmt args] pretty-prints heterogeneous argument list [args] into a fresh [string].
    @param fmt Typed format specification.
    @param args Heterogeneous argument list matching [fmt].
    @return Formatted [string]. *)
val lasprintf : ('a, formatter, unit, string) format4 -> ('a, string) Args.t -> string
