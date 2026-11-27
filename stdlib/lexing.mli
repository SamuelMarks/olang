(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Lexing] — source positions,
    sliding-window lexer buffers, and table-driven DFA [lex_engine] / [new_lex_engine]
    drivers for [ocamllex]-generated scanners. *)

(** Source-code byte and line location tracked by a {!lexbuf}. *)
type position = {
  pos_fname : string;
  pos_lnum : int;
  pos_bol : int;
  pos_cnum : int;
}

(** Sentinel position used when position tracking is disabled ([pos_cnum = -1]). *)
val dummy_pos : position

(** Mutable sliding-window lexer buffer state. *)
type lexbuf = {
  refill_buff : lexbuf -> unit;
  mutable lex_buffer : bytes;
  mutable lex_buffer_len : int;
  mutable lex_abs_pos : int;
  mutable lex_start_pos : int;
  mutable lex_curr_pos : int;
  mutable lex_last_pos : int;
  mutable lex_last_action : int;
  mutable lex_eof_reached : bool;
  mutable lex_mem : int array;
  mutable lex_start_p : position;
  mutable lex_curr_p : position;
}

(** Creates a {!lexbuf} reading bytes from input channel [ic].
    @param with_positions Track {!position} records when [true] (default [true]).
    @param ic Source input channel.
    @return Fresh lexer buffer. *)
val from_channel : ?with_positions:bool -> Stdlib.in_channel -> lexbuf

(** Creates an in-memory {!lexbuf} scanning string [s] with zero refill copies.
    @param with_positions Track {!position} records when [true] (default [true]).
    @param s Source string.
    @return Fresh lexer buffer. *)
val from_string : ?with_positions:bool -> string -> lexbuf

(** Creates a {!lexbuf} refilled via custom reader [f dst max_len -> bytes_read].
    @param with_positions Track {!position} records when [true] (default [true]).
    @param f Custom byte source returning [0] on EOF.
    @return Fresh lexer buffer. *)
val from_function : ?with_positions:bool -> (bytes -> int -> int) -> lexbuf

(** Overrides the current source position (line, column, offset) of [lexbuf].
    @param lexbuf Target lexer buffer.
    @param position Replacement {!position}. *)
val set_position : lexbuf -> position -> unit

(** Sets [pos_fname] on [lex_curr_p] (and [lex_start_p]) of [lexbuf].
    @param lexbuf Target lexer buffer.
    @param filename Source filename label. *)
val set_filename : lexbuf -> string -> unit

(** Reports whether [lexbuf] is actively tracking line/offset {!position} records.
    @param lexbuf Source lexer buffer.
    @return [true] if position tracking is enabled. *)
val with_positions : lexbuf -> bool

(** Extracts the matched token string [lex_start_pos .. lex_curr_pos - 1].
    @param lexbuf Active lexer buffer.
    @return Matched lexeme string. *)
val lexeme : lexbuf -> string

(** Returns character [i] (0-indexed from token start) of the matched lexeme.
    @param lexbuf Active lexer buffer.
    @param i Offset within matched lexeme.
    @return Character at [lex_start_pos + i].
    @raise Invalid_argument if [i] is outside the current lexeme. *)
val lexeme_char : lexbuf -> int -> char

(** Returns the absolute byte offset of the start of the matched lexeme.
    @param lexbuf Active lexer buffer.
    @return Absolute start offset (>= 0). *)
val lexeme_start : lexbuf -> int

(** Returns the absolute byte offset immediately past the end of the matched lexeme.
    @param lexbuf Active lexer buffer.
    @return Absolute end offset (>= 0). *)
val lexeme_end : lexbuf -> int

(** Returns the {!position} at the start of the matched lexeme (or {!dummy_pos}).
    @param lexbuf Active lexer buffer.
    @return Start {!position}. *)
val lexeme_start_p : lexbuf -> position

(** Returns the {!position} at the end of the matched lexeme (or {!dummy_pos}).
    @param lexbuf Active lexer buffer.
    @return End {!position}. *)
val lexeme_end_p : lexbuf -> position

(** Advances [lex_curr_p] line counter by [1] and sets [pos_bol] to the current offset.
    @param lexbuf Target lexer buffer. *)
val new_line : lexbuf -> unit

(** Discards buffered unread input in [lexbuf] while preserving absolute offset.
    @param lexbuf Target lexer buffer. *)
val flush_input : lexbuf -> unit

(** Extracts sub-lexeme between buffer offsets [p1] and [p2] (used by [as] bindings).
    @param lexbuf Active lexer buffer.
    @param p1 Start buffer index.
    @param p2 End buffer index.
    @return Extracted substring. *)
val sub_lexeme : lexbuf -> int -> int -> string

(** Optional sub-lexeme extraction returning [None] when [p1 < 0].
    @param lexbuf Active lexer buffer.
    @param p1 Start buffer index ([-1] when unmatched).
    @param p2 End buffer index.
    @return Optional extracted substring. *)
val sub_lexeme_opt : lexbuf -> int -> int -> string option

(** Returns single character at buffer index [p] (used by single-char [as] bindings).
    @param lexbuf Active lexer buffer.
    @param p Buffer index.
    @return Character at [p]. *)
val sub_lexeme_char : lexbuf -> int -> char

(** Optional single-character extraction returning [None] when [p < 0].
    @param lexbuf Active lexer buffer.
    @param p Buffer index ([-1] when unmatched).
    @return Optional character. *)
val sub_lexeme_char_opt : lexbuf -> int -> char option

(** Compressed 16-bit little-endian DFA transition tables emitted by [ocamllex]. *)
type lex_tables = {
  lex_base : string;
  lex_backtrk : string;
  lex_default : string;
  lex_trans : string;
  lex_check : string;
  lex_base_code : string;
  lex_backtrk_code : string;
  lex_default_code : string;
  lex_trans_code : string;
  lex_check_code : string;
  lex_code : string;
}

(** Executes the classic table-driven DFA engine starting from [start_state]
    (standard entry point invoked by [ocamllex]-generated scanners).
    @param tbl Compressed DFA tables.
    @param start_state Initial state (>= 0) or negative continuation state.
    @param buf Lexer buffer.
    @return Matched action number.
    @raise Failure with ["lexing: empty token"] if no accepting transition matches. *)
val engine : lex_tables -> int -> lexbuf -> int

(** Executes the tagged-DFA engine supporting sub-lexeme [as] capture slots in [lex_mem]
    (standard entry point invoked by [ocamllex]-generated tagged scanners).
    @param tbl Compressed tagged DFA tables.
    @param start_state Initial state (>= 0) or negative continuation state.
    @param buf Lexer buffer.
    @return Matched action number.
    @raise Failure with ["lexing: empty token"] if no accepting transition matches. *)
val new_engine : lex_tables -> int -> lexbuf -> int

(** Alias for {!engine} executing the classic table-driven DFA engine.
    @param tbl Compressed DFA tables.
    @param start_state Initial state (>= 0) or negative continuation state.
    @param buf Lexer buffer.
    @return Matched action number.
    @raise Failure with ["lexing: empty token"] if no accepting transition matches. *)
val lex_engine : lex_tables -> int -> lexbuf -> int

(** Alias for {!new_engine} executing the tagged-DFA engine.
    @param tbl Compressed tagged DFA tables.
    @param start_state Initial state (>= 0) or negative continuation state.
    @param buf Lexer buffer.
    @return Matched action number.
    @raise Failure with ["lexing: empty token"] if no accepting transition matches. *)
val new_lex_engine : lex_tables -> int -> lexbuf -> int
