(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Parsing] — pure-OCaml
    LALR(1) shift/reduce state-stack driver ([yyparse]) with domain-local
    active parser state via [Domain.DLS]. *)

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

(** Erases static type to uniform {!Obj.t} for heterogeneous semantic value stacks. *)
external repr_of : 'a -> Obj.t = "%identity"

(** Restores static type from uniform {!Obj.t} during typed semantic actions. *)
external repr_to : Obj.t -> 'a = "%identity"

(** Tests whether an OCaml value is an unboxed tagged immediate ([bit 0 = 1]). *)
external obj_is_int : 'a -> bool = "%obj_is_int"

(** Extracts the zero-based integer index of a constant variant constructor. *)
external imm_tag_index : 'a -> int = "%identity"

(** Extracts the heap header tag ([0 .. 245]) of a non-constant variant block. *)
external obj_block_tag : 'a -> int = "caml_obj_tag" [@@noalloc]

(** Returns the word size of a heap block. *)
external obj_block_size : 'a -> int = "%obj_size"

(** Reads field [i] of a heap block as uniform {!Obj.t}. *)
external obj_block_field : 'a -> int -> Obj.t = "%obj_field"

(** Extracts unsigned byte integer [0 .. 255] from [char]. *)
external char_code : char -> int = "%identity"

(** Raised when [yyparse] fails to recover from a syntax error. *)
exception Parse_error

(** Raised by entry-point acceptance semantic actions to return the parsed value. *)
exception YYexit of Obj.t

(** Mutable LALR(1) parser stack and rule-reduction frame. *)
type parser_env = {
  mutable s_stack : int array;
  mutable v_stack : Obj.t array;
  mutable symb_start_stack : Lexing.position array;
  mutable symb_end_stack : Lexing.position array;
  mutable stacksize : int;
  mutable stackbase : int;
  mutable curr_char : int;
  mutable lval : Obj.t;
  mutable symb_start : Lexing.position;
  mutable symb_end : Lexing.position;
  mutable asp : int;
  mutable rule_len : int;
  mutable rule_number : int;
  mutable sp : int;
  mutable state : int;
  mutable errflag : int;
}

(** Compressed 16-bit little-endian LALR(1) parser tables. *)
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

(** Allocates a fresh initial {!parser_env} with 100-slot stacks. *)
let make_fresh_env () : parser_env =
  let init_sz = 100 in
  {
    s_stack = Array.make init_sz 0;
    v_stack = Array.make init_sz (repr_of ());
    symb_start_stack = Array.make init_sz Lexing.dummy_pos;
    symb_end_stack = Array.make init_sz Lexing.dummy_pos;
    stacksize = init_sz;
    stackbase = 0;
    curr_char = -1;
    lval = repr_of ();
    symb_start = Lexing.dummy_pos;
    symb_end = Lexing.dummy_pos;
    asp = 0;
    rule_len = 0;
    rule_number = 0;
    sp = 0;
    state = 0;
    errflag = 0;
  }

(** Domain-local active parser environment + current tables reference. *)
type dls_slot = {
  mutable env : parser_env;
  mutable curr_tables : parse_tables option;
  mutable trace : bool;
}

(** Creates an independent domain-local parser slot. *)
let make_dls_slot () : dls_slot =
  { env = make_fresh_env (); curr_tables = None; trace = false }

(** Domain-local key isolating active parser stacks across concurrent domains. *)
let parser_dls : dls_slot Domain.DLS.key =
  Domain.DLS.new_key ~split_from_parent:(Some (fun _ -> make_dls_slot ())) make_dls_slot

(** Doubles all four parser stacks in [env] when [sp >= env.stacksize]. *)
let grow_stacks (env : parser_env) : unit =
  let oldsize = env.stacksize in
  let newsize = oldsize lsl 1 in
  let new_s = Array.make newsize 0 in
  let new_v = Array.make newsize (repr_of ()) in
  let new_start = Array.make newsize Lexing.dummy_pos in
  let new_end = Array.make newsize Lexing.dummy_pos in
  Array.blit env.s_stack 0 new_s 0 oldsize;
  Array.blit env.v_stack 0 new_v 0 oldsize;
  Array.blit env.symb_start_stack 0 new_start 0 oldsize;
  Array.blit env.symb_end_stack 0 new_end 0 oldsize;
  env.s_stack <- new_s;
  env.v_stack <- new_v;
  env.symb_start_stack <- new_start;
  env.symb_end_stack <- new_end;
  env.stacksize <- newsize

(** Clears semantic values in the calling domain's parser stack for GC reclamation. *)
let clear_parser () : unit =
  let slot = Domain.DLS.get parser_dls in
  let env = slot.env in
  Array.fill env.v_stack 0 env.stacksize (repr_of ());
  env.lval <- repr_of ()

(** Toggles parser trace flag on the calling domain, returning the prior value. *)
let set_trace (flag : bool) : bool =
  let slot = Domain.DLS.get parser_dls in
  let prev = slot.trace in
  slot.trace <- flag;
  prev

(** Computes start {!Lexing.position} of the entire reduced LHS phrase. *)
let symbol_start_pos () : Lexing.position =
  let env = (Domain.DLS.get parser_dls).env in
  let rec loop (i : int) : Lexing.position =
    if i <= 0 then
      Array.get env.symb_end_stack env.asp
    else begin
      let st = Array.get env.symb_start_stack (env.asp - i + 1) in
      let en = Array.get env.symb_end_stack (env.asp - i + 1) in
      if st <> en then st else loop (i - 1)
    end
  in
  loop env.rule_len

(** Computes end {!Lexing.position} of the entire reduced LHS phrase. *)
let symbol_end_pos () : Lexing.position =
  let env = (Domain.DLS.get parser_dls).env in
  Array.get env.symb_end_stack env.asp

(** Computes 1-indexed RHS item [n] start {!Lexing.position}. *)
let rhs_start_pos (n : int) : Lexing.position =
  let env = (Domain.DLS.get parser_dls).env in
  if n < 1 || n > env.rule_len then
    invalid_arg "Parsing.rhs_start_pos"
  else
    Array.get env.symb_start_stack (env.asp - (env.rule_len - n))

(** Computes 1-indexed RHS item [n] end {!Lexing.position}. *)
let rhs_end_pos (n : int) : Lexing.position =
  let env = (Domain.DLS.get parser_dls).env in
  if n < 1 || n > env.rule_len then
    invalid_arg "Parsing.rhs_end_pos"
  else
    Array.get env.symb_end_stack (env.asp - (env.rule_len - n))

(** Start byte offset of the reduced LHS phrase. *)
let symbol_start () : int =
  (symbol_start_pos ()).Lexing.pos_cnum

(** End byte offset of the reduced LHS phrase. *)
let symbol_end () : int =
  (symbol_end_pos ()).Lexing.pos_cnum

(** Start byte offset of 1-indexed RHS item [n]. *)
let rhs_start (n : int) : int =
  (rhs_start_pos n).Lexing.pos_cnum

(** End byte offset of 1-indexed RHS item [n]. *)
let rhs_end (n : int) : int =
  (rhs_end_pos n).Lexing.pos_cnum

(** Peeks semantic value at distance [n] below [env.asp]. *)
let peek_val (env : parser_env) (n : int) : 'a =
  repr_to (Array.unsafe_get env.v_stack (env.asp - n))

(** Default no-op error hook. *)
let parse_error (_msg : string) : unit = ()

(** Translates a lexer token value into its integer terminal symbol code + payload. *)
let translate_token (tables : parse_tables) (tok : 'a) : int * Obj.t =
  if obj_is_int tok then
    (Array.unsafe_get tables.transl_const (imm_tag_index tok), repr_of ())
  else begin
    let tag = obj_block_tag tok in
    let payload = if obj_block_size tok > 0 then obj_block_field tok 0 else repr_of () in
    (Array.unsafe_get tables.transl_block tag, payload)
  end

(** Tests whether [tok] matches the current lookahead terminal code. *)
let is_current_lookahead (tok : 'a) : bool =
  let slot = Domain.DLS.get parser_dls in
  match slot.curr_tables with
  | None -> false
  | Some tables ->
    let (code, _) = translate_token tables tok in
    code = slot.env.curr_char

(** Reads a signed 16-bit little-endian integer at slot [idx] (byte offset [2 * idx]). *)
let read_s16 (tbl_str : string) (idx : int) : int =
  let ofs = idx lsl 1 in
  let lo = char_code tbl_str.[ofs] in
  let hi = char_code tbl_str.[ofs + 1] in
  let u = lo lor (hi lsl 8) in
  if u >= 0x8000 then u - 0x10000 else u

(** Error-token terminal symbol code in [ocamlyacc] tables. *)
let error_token_code : int = 256

(** Step transitions inside the LALR(1) driver loop. *)
type driver_step =
  | StepLoop
  | StepShift of int
  | StepShiftRecover of int
  | StepReduce of int
  | StepError

(** Full LALR(1) state-stack automaton driver supporting nested re-entrant invocations. *)
let yyparse
    (tables : parse_tables)
    (start : int)
    (lexfun : Lexing.lexbuf -> 'a)
    (lexbuf : Lexing.lexbuf) : 'b =
  let slot = Domain.DLS.get parser_dls in
  let env = slot.env in
  let saved_tables = slot.curr_tables in
  let init_asp = env.asp in
  let init_sp = env.sp in
  let init_stackbase = env.stackbase in
  let init_state = env.state in
  let init_curr_char = env.curr_char in
  let init_lval = env.lval in
  let init_errflag = env.errflag in
  slot.curr_tables <- Some tables;
  env.stackbase <- env.sp + 1;
  env.curr_char <- start;
  env.symb_end <- lexbuf.Lexing.lex_curr_p;
  let restore () : unit =
    env.asp <- init_asp;
    env.sp <- init_sp;
    env.stackbase <- init_stackbase;
    env.state <- init_state;
    env.curr_char <- init_curr_char;
    env.lval <- init_lval;
    env.errflag <- init_errflag;
    slot.curr_tables <- saved_tables
  in
  try
    env.state <- 0;
    env.errflag <- 0;
    let next_action = ref StepLoop in
    while true do
      match !next_action with
      | StepLoop ->
        let def = read_s16 tables.defred env.state in
        if def <> 0 then
          next_action := StepReduce def
        else begin
          if env.curr_char < 0 then begin
            let tok = lexfun lexbuf in
            let (code, payload) = translate_token tables tok in
            env.curr_char <- code;
            env.lval <- payload;
            env.symb_start <- lexbuf.Lexing.lex_start_p;
            env.symb_end <- lexbuf.Lexing.lex_curr_p
          end;
          let sbase = read_s16 tables.sindex env.state in
          let idx1 = sbase + env.curr_char in
          if sbase <> 0
             && idx1 >= 0
             && idx1 <= tables.tablesize
             && read_s16 tables.check idx1 = env.curr_char
          then
            next_action := StepShift (read_s16 tables.table idx1)
          else begin
            let rbase = read_s16 tables.rindex env.state in
            let idx2 = rbase + env.curr_char in
            if rbase <> 0
               && idx2 >= 0
               && idx2 <= tables.tablesize
               && read_s16 tables.check idx2 = env.curr_char
            then
              next_action := StepReduce (read_s16 tables.table idx2)
            else
              next_action := StepError
          end
        end
      | StepShift new_state ->
        env.curr_char <- -1;
        if env.errflag > 0 then
          env.errflag <- env.errflag - 1;
        next_action := StepShiftRecover new_state
      | StepShiftRecover new_state ->
        env.sp <- env.sp + 1;
        if env.sp >= env.stacksize then
          grow_stacks env;
        Array.unsafe_set env.s_stack env.sp env.state;
        Array.unsafe_set env.v_stack env.sp env.lval;
        Array.unsafe_set env.symb_start_stack env.sp env.symb_start;
        Array.unsafe_set env.symb_end_stack env.sp env.symb_end;
        env.state <- new_state;
        next_action := StepLoop
      | StepReduce rule ->
        let m = read_s16 tables.len rule in
        env.asp <- env.sp;
        env.rule_number <- rule;
        env.rule_len <- m;
        env.sp <- env.sp - m + 1;
        if env.sp >= env.stacksize then
          grow_stacks env;
        if m = 0 then
          Array.unsafe_set env.s_stack env.sp env.state;
        let lhs_sym = read_s16 tables.lhs rule in
        let top_state = Array.unsafe_get env.s_stack env.sp in
        let semval = (Array.unsafe_get tables.actions rule) env in
        Array.unsafe_set env.v_stack env.sp semval;
        if m = 0 then begin
          Array.unsafe_set env.symb_start_stack env.sp env.symb_end;
          Array.unsafe_set env.symb_end_stack env.sp env.symb_end
        end else
          Array.unsafe_set
            env.symb_end_stack
            env.sp
            (Array.unsafe_get env.symb_end_stack env.asp);
        let gbase = read_s16 tables.gindex lhs_sym in
        let gidx = gbase + top_state in
        env.state <-
          (if gbase <> 0
              && gidx >= 0
              && gidx <= tables.tablesize
              && read_s16 tables.check gidx = top_state
           then
             read_s16 tables.table gidx
           else
             read_s16 tables.dgoto lhs_sym);
        next_action := StepLoop
      | StepError ->
        if env.errflag = 0 then
          tables.error_function "syntax error";
        if env.errflag < 3 then begin
          env.errflag <- 3;
          let recovered = ref None in
          let searching = ref true in
          while !searching do
            let sbase = read_s16 tables.sindex env.state in
            let eidx = sbase + error_token_code in
            if sbase <> 0
               && eidx >= 0
               && eidx <= tables.tablesize
               && read_s16 tables.check eidx = error_token_code
            then begin
              recovered := Some (read_s16 tables.table eidx);
              searching := false
            end else if env.sp < env.stackbase then
              raise Parse_error
            else begin
              env.state <- Array.unsafe_get env.s_stack env.sp;
              env.sp <- env.sp - 1
            end
          done;
          match !recovered with
          | Some target_state -> next_action := StepShiftRecover target_state
          | None -> raise Parse_error
        end else if env.curr_char = 0 then
          raise Parse_error
        else begin
          env.curr_char <- -1;
          next_action := StepLoop
        end
    done;
    raise Parse_error
  with
  | YYexit v ->
    restore ();
    repr_to v
  | exn ->
    restore ();
    raise exn
