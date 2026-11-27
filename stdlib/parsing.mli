(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Parsing] — LALR(1)
    shift/reduce state-stack automaton driver ([yyparse]) and semantic-action
    source-location inspection helpers for [ocamlyacc]-compatible parsers. *)

(** Re-exported {!Lexing.position} source location record. *)
type position = Lexing.position = {
  pos_fname : string;
  pos_lnum : int;
  pos_bol : int;
  pos_cnum : int;
}

(** Re-exported {!Lexing.lexbuf} sliding-window lexer buffer state. *)
type lexbuf = Lexing.lexbuf = {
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

(** Returns the start byte offset of the entire LHS phrase being reduced.
    @return Absolute start byte offset (>= 0). *)
val symbol_start : unit -> int

(** Returns the end byte offset of the entire LHS phrase being reduced.
    @return Absolute end byte offset (>= 0). *)
val symbol_end : unit -> int

(** Returns the start byte offset of 1-indexed RHS item [n] of the active rule.
    @param n 1-based RHS symbol index.
    @return Absolute start byte offset.
    @raise Invalid_argument if [n < 1] or [n] exceeds rule length. *)
val rhs_start : int -> int

(** Returns the end byte offset of 1-indexed RHS item [n] of the active rule.
    @param n 1-based RHS symbol index.
    @return Absolute end byte offset.
    @raise Invalid_argument if [n < 1] or [n] exceeds rule length. *)
val rhs_end : int -> int

(** Returns the start {!Lexing.position} of the entire LHS phrase being reduced.
    @return Start {!Lexing.position}. *)
val symbol_start_pos : unit -> Lexing.position

(** Returns the end {!Lexing.position} of the entire LHS phrase being reduced.
    @return End {!Lexing.position}. *)
val symbol_end_pos : unit -> Lexing.position

(** Returns the start {!Lexing.position} of 1-indexed RHS item [n] of the active rule.
    @param n 1-based RHS symbol index.
    @return Start {!Lexing.position}. *)
val rhs_start_pos : int -> Lexing.position

(** Returns the end {!Lexing.position} of 1-indexed RHS item [n] of the active rule.
    @param n 1-based RHS symbol index.
    @return End {!Lexing.position}. *)
val rhs_end_pos : int -> Lexing.position

(** Clears semantic value slots retained on the parser stack so GC can reclaim them. *)
val clear_parser : unit -> unit

(** Raised when [yyparse] encounters an unrecoverable syntax error. *)
exception Parse_error

(** Enables or disables LALR(1) automaton trace flag, returning the previous setting.
    @param trace New trace flag.
    @return Previous trace flag. *)
val set_trace : bool -> bool

(** Abstract LALR(1) parser stack environment passed to generated semantic actions. *)
type parser_env

(** Compressed LALR(1) parser tables emitted by [ocamlyacc]. *)
type parse_tables = {
  actions : (parser_env -> Obj.t) array;
  transl_const : int array;
  transl_block : int array;
  lhs : string;
  len : string;
  defred : string;
  dgoto : string;
  sindex : string;
  rindex : string;
  gindex : string;
  tablesize : int;
  table : string;
  check : string;
  error_function : string -> unit;
  names_const : string;
  names_block : string;
}

(** Internal exception raised by start-symbol acceptance actions to exit {!yyparse}. *)
exception YYexit of Obj.t

(** Executes the LALR(1) state-stack automaton starting at [start] over [lexbuf]
    with scanner [lexfun].
    @param tables Compressed LALR(1) tables.
    @param start Entry start-state index.
    @param lexfun Scanner producing token values from [lexbuf].
    @param lexbuf Source lexer buffer.
    @return Parsed start-symbol semantic value.
    @raise Parse_error on unrecovered syntax error. *)
val yyparse : parse_tables -> int -> (Lexing.lexbuf -> 'a) -> Lexing.lexbuf -> 'b

(** Reads semantic value at offset [n] from top of semantic value stack during an action.
    @param env Active {!parser_env}.
    @param n Zero-based distance below [asp].
    @return Semantic value coerced to ['a]. *)
val peek_val : parser_env -> int -> 'a

(** Tests whether [tok] matches the current lookahead token during error actions.
    @param tok Candidate token constructor value.
    @return [true] if [tok] has the same terminal code as the active lookahead. *)
val is_current_lookahead : 'a -> bool

(** Default error callback hook (no-op unless overridden in {!parse_tables}).
    @param msg Diagnostic string (typically ["syntax error"]). *)
val parse_error : string -> unit
