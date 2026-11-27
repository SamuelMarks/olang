(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Lexing] — sliding-window
    lexer buffers and pure-OCaml table-driven DFA & tagged-DFA engines. *)

type in_channel = Stdlib.in_channel

(** Allocates a mutable [bytes] buffer of length [n]. *)
external create_bytes : int -> bytes = "caml_create_bytes"

(** Returns byte length of [b]. *)
external bytes_length : bytes -> int = "caml_ml_bytes_length" [@@noalloc]

(** Unchecked byte read at [i] in [b]. *)
external bytes_unsafe_get : bytes -> int -> char = "%bytes_unsafe_get"

(** Copies [len] bytes from [src] at [srcoff] into [dst] at [dstoff]. *)
external blit_bytes : bytes -> int -> bytes -> int -> int -> unit = "caml_blit_bytes" [@@noalloc]

(** Copies [len] bytes from [string] [src] at [srcoff] into [dst] at [dstoff]. *)
external blit_string : string -> int -> bytes -> int -> int -> unit = "caml_blit_string" [@@noalloc]

(** Freezes a freshly allocated private [bytes] buffer into an immutable [string]. *)
external unsafe_to_string : bytes -> string = "caml_string_of_bytes"

(** Extracts unsigned byte integer [0 .. 255] from [char]. *)
external char_code : char -> int = "%identity"

(** Reads up to [len] bytes from [ic] into [dst] at [ofs]. *)
external ml_input : in_channel -> bytes -> int -> int -> int = "caml_ml_input"

(** Source-code byte and line location record. *)
type position = {
  pos_fname : string;
  pos_lnum : int;
  pos_bol : int;
  pos_cnum : int;
}

(** Sentinel position indicating disabled position tracking. *)
let dummy_pos : position = {
  pos_fname = "";
  pos_lnum = 0;
  pos_bol = 0;
  pos_cnum = -1;
}

(** Initial position at line 1, column 0, byte offset 0. *)
let zero_pos : position = {
  pos_fname = "";
  pos_lnum = 1;
  pos_bol = 0;
  pos_cnum = 0;
}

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

(** Compressed 16-bit signed little-endian DFA tables. *)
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

(** Refills [lexbuf] using [read_fun], sliding active token bytes to index [0]
    and geometrically doubling [lex_buffer] whenever the active token fills half the buffer. *)
let lex_refill (read_fun : bytes -> int -> int) (aux_buf : bytes) (lexbuf : lexbuf) : unit =
  let read_len = read_fun aux_buf (bytes_length aux_buf) in
  let n =
    if read_len > 0 then
      read_len
    else begin
      lexbuf.lex_eof_reached <- true;
      0
    end
  in
  if lexbuf.lex_buffer_len + n > bytes_length lexbuf.lex_buffer then begin
    if lexbuf.lex_buffer_len - lexbuf.lex_start_pos + n <= bytes_length lexbuf.lex_buffer then
      blit_bytes
        lexbuf.lex_buffer
        lexbuf.lex_start_pos
        lexbuf.lex_buffer
        0
        (lexbuf.lex_buffer_len - lexbuf.lex_start_pos)
    else begin
      let new_len =
        let doubled = bytes_length lexbuf.lex_buffer lsl 1 in
        let needed = lexbuf.lex_buffer_len - lexbuf.lex_start_pos + n in
        if doubled >= needed then doubled else needed
      in
      let new_buf = create_bytes new_len in
      blit_bytes
        lexbuf.lex_buffer
        lexbuf.lex_start_pos
        new_buf
        0
        (lexbuf.lex_buffer_len - lexbuf.lex_start_pos);
      lexbuf.lex_buffer <- new_buf
    end;
    let s = lexbuf.lex_start_pos in
    lexbuf.lex_abs_pos <- lexbuf.lex_abs_pos + s;
    lexbuf.lex_curr_pos <- lexbuf.lex_curr_pos - s;
    lexbuf.lex_start_pos <- 0;
    if lexbuf.lex_last_pos >= 0 then
      lexbuf.lex_last_pos <- lexbuf.lex_last_pos - s;
    lexbuf.lex_buffer_len <- lexbuf.lex_buffer_len - s;
    let t = lexbuf.lex_mem in
    for i = 0 to Array.length t - 1 do
      let v = Array.unsafe_get t i in
      if v >= 0 then
        Array.unsafe_set t i (v - s)
    done
  end;
  if n > 0 then begin
    blit_bytes aux_buf 0 lexbuf.lex_buffer lexbuf.lex_buffer_len n;
    lexbuf.lex_buffer_len <- lexbuf.lex_buffer_len + n
  end

(** Creates a {!lexbuf} backed by custom reader [f]. *)
let from_function ?(with_positions : bool = true) (f : bytes -> int -> int) : lexbuf =
  let pos = if with_positions then zero_pos else dummy_pos in
  {
    refill_buff = lex_refill f (create_bytes 512);
    lex_buffer = create_bytes 1024;
    lex_buffer_len = 0;
    lex_abs_pos = 0;
    lex_start_pos = 0;
    lex_curr_pos = 0;
    lex_last_pos = 0;
    lex_last_action = 0;
    lex_eof_reached = false;
    lex_mem = [||];
    lex_start_p = pos;
    lex_curr_p = pos;
  }

(** Creates a {!lexbuf} reading from input channel [ic]. *)
let from_channel ?(with_positions : bool = true) (ic : in_channel) : lexbuf =
  from_function ?with_positions:(Some with_positions) (fun buf n -> ml_input ic buf 0 n)

(** Creates an in-memory {!lexbuf} scanning [s]. *)
let from_string ?(with_positions : bool = true) (s : string) : lexbuf =
  let pos = if with_positions then zero_pos else dummy_pos in
  let n = String.length s in
  let b = create_bytes n in
  if n > 0 then blit_string s 0 b 0 n;
  {
    refill_buff = (fun lb -> lb.lex_eof_reached <- true);
    lex_buffer = b;
    lex_buffer_len = n;
    lex_abs_pos = 0;
    lex_start_pos = 0;
    lex_curr_pos = 0;
    lex_last_pos = 0;
    lex_last_action = 0;
    lex_eof_reached = true;
    lex_mem = [||];
    lex_start_p = pos;
    lex_curr_p = pos;
  }

(** Reports whether [lexbuf] tracks positions. *)
let with_positions (lexbuf : lexbuf) : bool =
  lexbuf.lex_curr_p != dummy_pos

(** Sets current {!position} on [lexbuf], adjusting [lex_abs_pos]. *)
let set_position (lexbuf : lexbuf) (position : position) : unit =
  lexbuf.lex_curr_p <- { position with pos_bol = position.pos_bol };
  lexbuf.lex_abs_pos <- position.pos_cnum - lexbuf.lex_curr_pos

(** Sets [pos_fname] on [lexbuf] positions. *)
let set_filename (lexbuf : lexbuf) (fname : string) : unit =
  if with_positions lexbuf then begin
    lexbuf.lex_curr_p <- { lexbuf.lex_curr_p with pos_fname = fname };
    lexbuf.lex_start_p <- { lexbuf.lex_start_p with pos_fname = fname }
  end

(** Extracts substring [p1 .. p2 - 1] from [lexbuf.lex_buffer]. *)
let sub_lexeme (lexbuf : lexbuf) (p1 : int) (p2 : int) : string =
  let len = p2 - p1 in
  if p1 < 0 || len < 0 || p2 > lexbuf.lex_buffer_len then
    invalid_arg "Lexing.sub_lexeme"
  else begin
    let out = create_bytes len in
    if len > 0 then blit_bytes lexbuf.lex_buffer p1 out 0 len;
    unsafe_to_string out
  end

(** Optional sub-lexeme extraction returning [None] when [p1 < 0]. *)
let sub_lexeme_opt (lexbuf : lexbuf) (p1 : int) (p2 : int) : string option =
  if p1 < 0 then None else Some (sub_lexeme lexbuf p1 p2)

(** Returns character at buffer offset [p]. *)
let sub_lexeme_char (lexbuf : lexbuf) (p : int) : char =
  if p < 0 || p >= lexbuf.lex_buffer_len then
    invalid_arg "Lexing.sub_lexeme_char"
  else
    bytes_unsafe_get lexbuf.lex_buffer p

(** Optional character extraction returning [None] when [p < 0]. *)
let sub_lexeme_char_opt (lexbuf : lexbuf) (p : int) : char option =
  if p < 0 then None else Some (sub_lexeme_char lexbuf p)

(** Extracts the matched token string. *)
let lexeme (lexbuf : lexbuf) : string =
  sub_lexeme lexbuf lexbuf.lex_start_pos lexbuf.lex_curr_pos

(** Returns character [i] within the matched lexeme. *)
let lexeme_char (lexbuf : lexbuf) (i : int) : char =
  let idx = lexbuf.lex_start_pos + i in
  if i < 0 || idx >= lexbuf.lex_curr_pos then
    invalid_arg "Lexing.lexeme_char"
  else
    bytes_unsafe_get lexbuf.lex_buffer idx

(** Absolute byte offset of start of matched lexeme. *)
let lexeme_start (lexbuf : lexbuf) : int =
  lexbuf.lex_abs_pos + lexbuf.lex_start_pos

(** Absolute byte offset past end of matched lexeme. *)
let lexeme_end (lexbuf : lexbuf) : int =
  lexbuf.lex_abs_pos + lexbuf.lex_curr_pos

(** Start {!position} of matched lexeme. *)
let lexeme_start_p (lexbuf : lexbuf) : position =
  lexbuf.lex_start_p

(** End {!position} of matched lexeme. *)
let lexeme_end_p (lexbuf : lexbuf) : position =
  lexbuf.lex_curr_p

(** Advances line number and beginning-of-line offset in [lex_curr_p]. *)
let new_line (lexbuf : lexbuf) : unit =
  let lcp = lexbuf.lex_curr_p in
  if lcp != dummy_pos then
    lexbuf.lex_curr_p <-
      {
        lcp with
        pos_lnum = lcp.pos_lnum + 1;
        pos_bol = lexbuf.lex_abs_pos + lexbuf.lex_curr_pos;
      }

(** Flushes buffered input while resetting position to line 1, column 0 and preserving [pos_fname]. *)
let flush_input (lb : lexbuf) : unit =
  lb.lex_curr_pos <- 0;
  lb.lex_abs_pos <- 0;
  let lcp = lb.lex_curr_p in
  if lcp != dummy_pos then
    lb.lex_curr_p <- { zero_pos with pos_fname = lcp.pos_fname };
  lb.lex_buffer_len <- 0

(** Reads a signed 16-bit little-endian integer at slot [idx] (byte offset [2 * idx]). *)
let read_s16 (tbl_str : string) (idx : int) : int =
  let byte_ofs = idx lsl 1 in
  let lo = char_code tbl_str.[byte_ofs] in
  let hi = char_code tbl_str.[byte_ofs + 1] in
  let u = lo lor (hi lsl 8) in
  if u >= 0x8000 then u - 0x10000 else u

(** Updates [lex_curr_p.pos_cnum] when position tracking is active. *)
let sync_curr_pos (buf : lexbuf) : unit =
  let lcp = buf.lex_curr_p in
  if lcp != dummy_pos then
    buf.lex_curr_p <- { lcp with pos_cnum = buf.lex_abs_pos + buf.lex_curr_pos }

(** Reads the next input symbol ([0 .. 255], or [256] at EOF), refilling when needed. *)
let next_input_symbol (buf : lexbuf) : int =
  if buf.lex_curr_pos >= buf.lex_buffer_len && not buf.lex_eof_reached then
    buf.refill_buff buf;
  if buf.lex_curr_pos >= buf.lex_buffer_len then
    256
  else begin
    let p = buf.lex_curr_pos in
    let sym = char_code (bytes_unsafe_get buf.lex_buffer p) in
    buf.lex_curr_pos <- p + 1;
    sym
  end

(** Resolves next DFA state from [state] on symbol [c] by walking [lex_default] chain. *)
let rec resolve_transition (tbl : lex_tables) (state : int) (c : int) : int =
  let base = read_s16 tbl.lex_base state in
  let n = base + c in
  if n >= 0 && (n lsl 1) + 1 < String.length tbl.lex_check && read_s16 tbl.lex_check n = state then
    read_s16 tbl.lex_trans n
  else begin
    let def_state = read_s16 tbl.lex_default state in
    if def_state < 0 then
      def_state
    else
      resolve_transition tbl def_state c
  end

(** Classic table-driven DFA engine matching longest prefix. *)
let lex_engine (tbl : lex_tables) (start_state : int) (buf : lexbuf) : int =
  let state = ref start_state in
  if !state >= 0 then begin
    buf.lex_start_pos <- buf.lex_curr_pos;
    buf.lex_last_pos <- -1;
    buf.lex_last_action <- -1;
    if buf.lex_curr_p != dummy_pos then
      buf.lex_start_p <- buf.lex_curr_p
  end else
    state := - !state - 1;
  let result = ref (-1) in
  while !result < 0 do
    let base = read_s16 tbl.lex_base !state in
    if base < 0 then begin
      sync_curr_pos buf;
      result := -base - 1
    end else begin
      let backtrk = read_s16 tbl.lex_backtrk !state in
      if backtrk >= 0 then begin
        buf.lex_last_pos <- buf.lex_curr_pos;
        buf.lex_last_action <- backtrk
      end;
      let c = next_input_symbol buf in
      let pstate = resolve_transition tbl !state c in
      if pstate < 0 then begin
        if buf.lex_last_pos < 0 then
          failwith "lexing: empty token"
        else begin
          buf.lex_curr_pos <- buf.lex_last_pos;
          sync_curr_pos buf;
          result := buf.lex_last_action
        end
      end else begin
        if c = 256 then buf.lex_eof_reached <- false;
        state := pstate
      end
    end
  done;
  !result

(** Interprets tagged-DFA memory instructions in [code] starting at [pc0] until [0xFF]. *)
let run_mem_code (code : string) (pc0 : int) (mem : int array) (curr_pos : int) : unit =
  let pc = ref pc0 in
  let lim = String.length code in
  let cont = ref (!pc >= 0 && !pc < lim) in
  while !cont do
    let dst = char_code code.[!pc] in
    if dst = 0xFF then
      cont := false
    else begin
      let src = char_code code.[!pc + 1] in
      pc := !pc + 2;
      if src = 0xFF then
        Array.unsafe_set mem dst curr_pos
      else
        Array.unsafe_set mem dst (Array.unsafe_get mem src);
      cont := !pc < lim
    end
  done

(** Interprets backtrack tag movement bytecode in [code] starting at [pc0]. *)
let run_tag_move (code : string) (pc0 : int) (mem : int array) : unit =
  let pc = ref pc0 in
  let lim = String.length code in
  let cont = ref (!pc >= 0 && !pc < lim) in
  while !cont do
    let dst = char_code code.[!pc] in
    if dst = 0xFF then
      cont := false
    else begin
      let src = char_code code.[!pc + 1] in
      pc := !pc + 2;
      if src = 0xFF then
        Array.unsafe_set mem dst (-1)
      else
        Array.unsafe_set mem dst (Array.unsafe_get mem src);
      cont := !pc < lim
    end
  done

(** Resolves next tagged-DFA state while executing transition tag instructions. *)
let rec resolve_tagged_transition
    (tbl : lex_tables)
    (buf : lexbuf)
    (pos_before_char : int)
    (state : int)
    (c : int) : int =
  let base = read_s16 tbl.lex_base state in
  let n = base + c in
  if n >= 0 && (n lsl 1) + 1 < String.length tbl.lex_check && read_s16 tbl.lex_check n = state then begin
    if String.length tbl.lex_check_code > (n lsl 1) + 1
       && read_s16 tbl.lex_check_code n = state
    then
      run_mem_code tbl.lex_code (read_s16 tbl.lex_trans_code n) buf.lex_mem pos_before_char;
    read_s16 tbl.lex_trans n
  end else begin
    if String.length tbl.lex_default_code > (state lsl 1) + 1 then
      run_mem_code tbl.lex_code (read_s16 tbl.lex_default_code state) buf.lex_mem pos_before_char;
    let def_state = read_s16 tbl.lex_default state in
    if def_state < 0 then
      def_state
    else
      resolve_tagged_transition tbl buf pos_before_char def_state c
  end

(** Tagged-DFA engine supporting sub-lexeme capture slots in [buf.lex_mem]. *)
let new_lex_engine (tbl : lex_tables) (start_state : int) (buf : lexbuf) : int =
  let state = ref start_state in
  if !state >= 0 then begin
    buf.lex_start_pos <- buf.lex_curr_pos;
    buf.lex_last_pos <- -1;
    buf.lex_last_action <- -1;
    if buf.lex_curr_p != dummy_pos then
      buf.lex_start_p <- buf.lex_curr_p
  end else
    state := - !state - 1;
  let backtrack_pc = ref (-1) in
  let result = ref (-1) in
  while !result < 0 do
    let base = read_s16 tbl.lex_base !state in
    if base < 0 then begin
      if String.length tbl.lex_base_code > (!state lsl 1) + 1 then begin
        let pc_ofs = read_s16 tbl.lex_base_code !state in
        run_tag_move tbl.lex_code pc_ofs buf.lex_mem
      end;
      sync_curr_pos buf;
      result := -base - 1
    end else begin
      let backtrk = read_s16 tbl.lex_backtrk !state in
      if backtrk >= 0 then begin
        buf.lex_last_pos <- buf.lex_curr_pos;
        buf.lex_last_action <- backtrk;
        backtrack_pc :=
          if String.length tbl.lex_backtrk_code > (!state lsl 1) + 1 then
            read_s16 tbl.lex_backtrk_code !state
          else
            -1
      end;
      if buf.lex_curr_pos >= buf.lex_buffer_len && not buf.lex_eof_reached then
        buf.refill_buff buf;
      let pos_before = buf.lex_curr_pos in
      let c =
        if pos_before >= buf.lex_buffer_len then
          256
        else begin
          buf.lex_curr_pos <- pos_before + 1;
          char_code (bytes_unsafe_get buf.lex_buffer pos_before)
        end
      in
      let pstate = resolve_tagged_transition tbl buf pos_before !state c in
      if pstate < 0 then begin
        if buf.lex_last_pos < 0 then
          failwith "lexing: empty token"
        else begin
          if !backtrack_pc >= 0 then
            run_tag_move tbl.lex_code !backtrack_pc buf.lex_mem;
          buf.lex_curr_pos <- buf.lex_last_pos;
          sync_curr_pos buf;
          result := buf.lex_last_action
        end
      end else begin
        if c = 256 then buf.lex_eof_reached <- false;
        state := pstate
      end
    end
  done;
  !result

(** Standard [ocamllex] DFA engine entry point aliasing {!lex_engine}.
    @param tbl Compressed DFA tables.
    @param start_state Initial state or negative continuation state.
    @param buf Lexer buffer.
    @return Matched action number. *)
let engine : lex_tables -> int -> lexbuf -> int = lex_engine

(** Standard [ocamllex] tagged-DFA engine entry point aliasing {!new_lex_engine}.
    @param tbl Compressed tagged DFA tables.
    @param start_state Initial state or negative continuation state.
    @param buf Lexer buffer.
    @return Matched action number. *)
let new_engine : lex_tables -> int -> lexbuf -> int = new_lex_engine
