(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 companion system library module: [Str] — bytecode NFA/backtracking
    regex engine with [Domain.DLS]-isolated capture registers and [OSEC-2026-21] bounds safety. *)

(** Tagged segment returned by [full_split] and [bounded_full_split]. *)
type split_result =
  | Text of string
  | Delim of string

(** ASCII line-feed (`0x0A`). *)
let ch_lf : char = Char.chr 10

(** ASCII backslash (`0x5C`). *)
let ch_bslash : char = Char.chr 92

(** Lowercases an ASCII byte (`'A'..'Z'` -> `'a'..'z'`). *)
let fold_char (fold : bool) (c : char) : char =
  if fold && c >= 'A' && c <= 'Z' then Char.chr (Char.code c + 32) else c

(** Tests whether [c] is a word constituent (`'a'..'z'`, `'A'..'Z'`, `'0'..'9'`, `'_'`). *)
let is_word_char (c : char) : bool =
  (c >= 'a' && c <= 'z')
  || (c >= 'A' && c <= 'Z')
  || (c >= '0' && c <= '9')
  || c = '_'

(** Regex AST constructed by our clean-room recursive-descent parser. *)
type re_ast =
  | Re_empty
  | Re_char of char
  | Re_any
  | Re_charset of bool array
  | Re_bol
  | Re_eol
  | Re_word_bound
  | Re_not_word_bound
  | Re_word_beg
  | Re_word_end
  | Re_backref of int
  | Re_group of int * re_ast
  | Re_seq of re_ast list
  | Re_alt of re_ast * re_ast
  | Re_rep of int * int option * re_ast

(** Bytecode VM instructions enabling explicit [OSEC-2026-21] program-counter bounds verification. *)
type inst =
  | I_char of char
  | I_any
  | I_charset of bool array
  | I_bol
  | I_eol
  | I_word_bound
  | I_not_word_bound
  | I_word_beg
  | I_word_end
  | I_backref of int
  | I_save of int
  | I_jump of int
  | I_split of int * int
  | I_accept

(** Compiled regular expression bundling its instruction array, case-fold flag, and capture group count. *)
type regexp = {
  prog : inst array;
  case_fold : bool;
  num_groups : int;
}

(** Parses character class `[...]` starting immediately after `[`. *)
let parse_charset (pat : string) (start : int) (case_fold : bool) : int * bool array =
  let plen = String.length pat in
  let i = ref start in
  let negated =
    if !i < plen && pat.[!i] = '^' then (
      incr i;
      true)
    else
      false
  in
  let tbl = Array.make 256 false in
  let set_ch c =
    if case_fold then (
      let lo = fold_char true c in
      tbl.(Char.code lo) <- true;
      if lo >= 'a' && lo <= 'z' then tbl.(Char.code lo - 32) <- true)
    else
      tbl.(Char.code c) <- true
  in
  if !i < plen && (pat.[!i] = ']' || pat.[!i] = '-') then (
    set_ch pat.[!i];
    incr i);
  while !i < plen && pat.[!i] <> ']' do
    let c1 = pat.[!i] in
    if !i + 2 < plen && pat.[!i + 1] = '-' && pat.[!i + 2] <> ']' then (
      let c2 = pat.[!i + 2] in
      for code = Char.code c1 to Char.code c2 do
        set_ch (Char.chr code)
      done;
      i := !i + 3)
    else (
      set_ch c1;
      incr i)
  done;
  if !i >= plen then failwith "Str.regexp: unmatched '['";
  if negated then
    for code = 0 to 255 do
      tbl.(code) <- not tbl.(code)
    done;
  (!i + 1, tbl)

(** Parses [Str] pattern syntax into [(re_ast, num_groups)] with unbounded capture groups. *)
let parse_re (pat : string) (case_fold : bool) : re_ast * int =
  let plen = String.length pat in
  let pos = ref 0 in
  let next_grp = ref 0 in
  let rec parse_alt stop_on_rparen : re_ast =
    let lhs = parse_seq stop_on_rparen in
    if !pos + 1 < plen && pat.[!pos] = ch_bslash && pat.[!pos + 1] = '|' then (
      pos := !pos + 2;
      let rhs = parse_alt stop_on_rparen in
      Re_alt (lhs, rhs))
    else
      lhs
  and parse_seq stop_on_rparen : re_ast =
    let items = ref [] in
    let cont = ref true in
    while !cont && !pos < plen do
      if pat.[!pos] = ch_bslash && !pos + 1 < plen && pat.[!pos + 1] = '|' then
        cont := false
      else if pat.[!pos] = ch_bslash && !pos + 1 < plen && pat.[!pos + 1] = ')' then
        if stop_on_rparen then cont := false
        else failwith "Str.regexp: unmatched closing group"
      else
        items := parse_quantified () :: !items
    done;
    match List.rev !items with
    | [] -> Re_empty
    | [ single ] -> single
    | many -> Re_seq many
  and parse_quantified () : re_ast =
    let atom = parse_atom () in
    let rec apply_postfix base =
      if !pos < plen then
        match pat.[!pos] with
        | '*' ->
            incr pos;
            apply_postfix (Re_rep (0, None, base))
        | '+' ->
            incr pos;
            apply_postfix (Re_rep (1, None, base))
        | '?' ->
            incr pos;
            apply_postfix (Re_rep (0, Some 1, base))
        | _ -> base
      else
        base
    in
    apply_postfix atom
  and parse_atom () : re_ast =
    let c = pat.[!pos] in
    incr pos;
    if c = '^' then Re_bol
    else if c = '$' then Re_eol
    else if c = '.' then Re_any
    else if c = '[' then (
      let next_p, tbl = parse_charset pat !pos case_fold in
      pos := next_p;
      Re_charset tbl)
    else if c = ch_bslash then (
      if !pos >= plen then failwith "Str.regexp: trailing backslash";
      let esc = pat.[!pos] in
      incr pos;
      match esc with
      | '(' ->
          incr next_grp;
          let gid = !next_grp in
          let inner = parse_alt true in
          if !pos + 1 >= plen || pat.[!pos] <> ch_bslash || pat.[!pos + 1] <> ')' then
            failwith "Str.regexp: unclosed capturing group";
          pos := !pos + 2;
          Re_group (gid, inner)
      | '1' .. '9' -> Re_backref (Char.code esc - 48)
      | 'b' -> Re_word_bound
      | 'B' -> Re_not_word_bound
      | '<' -> Re_word_beg
      | '>' -> Re_word_end
      | _ -> Re_char (fold_char case_fold esc))
    else
      Re_char (fold_char case_fold c)
  in
  let ast = parse_alt false in
  (ast, !next_grp)

(** Compiles [re_ast] with [num_groups] capture groups into a flat array of [inst] instructions ending with [I_accept]. *)
let compile_ast (ast : re_ast) (num_groups : int) (case_fold : bool) : regexp =
  let buf : inst option array ref = ref (Array.make 64 None) in
  let count = ref 0 in
  let emit op : int =
    let idx = !count in
    if idx >= Array.length !buf then (
      let grown = Array.make (Array.length !buf * 2) None in
      Array.blit !buf 0 grown 0 (Array.length !buf);
      buf := grown);
    (!buf).(idx) <- Some op;
    incr count;
    idx
  in
  let patch idx op = (!buf).(idx) <- Some op in
  let rec gen = function
    | Re_empty -> ()
    | Re_char c -> ignore (emit (I_char c))
    | Re_any -> ignore (emit I_any)
    | Re_charset t -> ignore (emit (I_charset t))
    | Re_bol -> ignore (emit I_bol)
    | Re_eol -> ignore (emit I_eol)
    | Re_word_bound -> ignore (emit I_word_bound)
    | Re_not_word_bound -> ignore (emit I_not_word_bound)
    | Re_word_beg -> ignore (emit I_word_beg)
    | Re_word_end -> ignore (emit I_word_end)
    | Re_backref g -> ignore (emit (I_backref g))
    | Re_group (g, sub) ->
        ignore (emit (I_save (2 * g)));
        gen sub;
        ignore (emit (I_save ((2 * g) + 1)))
    | Re_seq lst -> List.iter gen lst
    | Re_alt (a, b) ->
        let sp = emit (I_split (0, 0)) in
        let l1 = !count in
        gen a;
        let jmp = emit (I_jump 0) in
        let l2 = !count in
        gen b;
        let after = !count in
        patch sp (I_split (l1, l2));
        patch jmp (I_jump after)
    | Re_rep (0, None, body) ->
        let sp = emit (I_split (0, 0)) in
        let body_pc = !count in
        gen body;
        ignore (emit (I_jump sp));
        let after = !count in
        patch sp (I_split (body_pc, after))
    | Re_rep (1, None, body) ->
        let body_pc = !count in
        gen body;
        let sp = emit (I_split (0, 0)) in
        let after = !count in
        patch sp (I_split (body_pc, after))
    | Re_rep (0, Some 1, body) ->
        let sp = emit (I_split (0, 0)) in
        let body_pc = !count in
        gen body;
        let after = !count in
        patch sp (I_split (body_pc, after))
    | Re_rep (min_n, max_opt, body) ->
        for _ = 1 to min_n do
          gen body
        done;
        (match max_opt with
        | None -> gen (Re_rep (0, None, body))
        | Some max_n ->
            for _ = 1 to max_n - min_n do
              gen (Re_rep (0, Some 1, body))
            done)
  in
  ignore (emit (I_save 0));
  gen ast;
  ignore (emit (I_save 1));
  ignore (emit I_accept);
  let prog =
    Array.init !count (fun i ->
        match (!buf).(i) with
        | Some op -> op
        | None -> I_accept)
  in
  { prog; case_fold; num_groups }

(** [regexp pat] compiles case-sensitive [pat]. *)
let regexp (pat : string) : regexp =
  let ast, num_groups = parse_re pat false in
  compile_ast ast num_groups false

(** [regexp_case_fold pat] compiles case-insensitive [pat]. *)
let regexp_case_fold (pat : string) : regexp =
  let ast, num_groups = parse_re pat true in
  compile_ast ast num_groups true

(** [quote s] escapes all [Str] metacharacters (`\ . ^ $ * + ? [ ]`). *)
let quote (s : string) : string =
  let len = String.length s in
  let b = Buffer.create (len * 2) in
  for i = 0 to len - 1 do
    let c = s.[i] in
    if
      c = ch_bslash || c = '.' || c = '^' || c = '$' || c = '*' || c = '+' || c = '?'
      || c = '[' || c = ']'
    then
      Buffer.add_char b ch_bslash;
    Buffer.add_char b c
  done;
  Buffer.contents b

(** [regexp_string s] compiles [quote s]. *)
let regexp_string (s : string) : regexp = regexp (quote s)

(** [regexp_string_case_fold s] compiles [quote s] case-insensitively. *)
let regexp_string_case_fold (s : string) : regexp = regexp_case_fold (quote s)

(** Per-domain register file storing `2 * (num_groups + 1)` capture offsets (`(beg, end)` pairs, `-1` if unset). *)
let match_regs_dls : int array option ref Domain.DLS.key =
  Domain.DLS.new_key (fun () -> ref None)

(** Evaluates zero-width boundary assertions at byte index [pos] inside [s]. *)
let check_boundary (s : string) (slen : int) (pos : int) (op : inst) : bool =
  let prev_word = pos > 0 && is_word_char s.[pos - 1] in
  let curr_word = pos < slen && is_word_char s.[pos] in
  match op with
  | I_bol -> pos = 0 || (pos > 0 && s.[pos - 1] = ch_lf)
  | I_eol -> pos = slen || (pos < slen && s.[pos] = ch_lf)
  | I_word_bound -> prev_word <> curr_word
  | I_not_word_bound -> prev_word = curr_word
  | I_word_beg -> (not prev_word) && curr_word
  | I_word_end -> prev_word && not curr_word
  | _ -> false

(** Explicit backtracking stack frame for the stack-based [Str] VM (`O(1)` heap overhead per offset). *)
type backtrack_frame =
  | Bt_alt of int * int * int list
  | Bt_restore of int * int

(** Tests whether [pc] has already been traversed along the active zero-width [eps_path]. *)
let rec mem_eps (pc : int) (eps_path : int list) : bool =
  match eps_path with
  | [] -> false
  | hd :: tl -> hd = pc || mem_eps pc tl

(** Nominal outcome of comparing a captured backreference substring against the active input cursor. *)
type backref_cmp =
  | Br_matched
  | Br_partial
  | Br_failed

(** Core stack-based backtracking VM with per-branch epsilon-loop guard (`eps_path`),
    exact capture-register undo (`Bt_restore`) preserving backreference soundness,
    and explicit [OSEC-2026-21] partial-suffix & string bounds verification.
    Allocates zero `plen * span` matrices (`O(1)` setup). *)
let exec_vm_into
    (r : regexp)
    (s : string)
    (start : int)
    (partial : bool)
    (regs : int array) : bool =
  let slen = String.length s in
  if start < 0 || start > slen then
    invalid_arg "Str: start index out of bounds (OSEC-2026-21)";
  let plen = Array.length r.prog in
  if plen = 0 then
    false
  else (
    Array.fill regs 0 (Array.length regs) (-1);
    let rec backtrack (stack : backtrack_frame list) : bool =
      match stack with
      | [] -> false
      | Bt_restore (slot, prev) :: rest ->
          regs.(slot) <- prev;
          (backtrack [@tailcall]) rest
      | Bt_alt (pc, pos, eps_path) :: rest ->
          (step [@tailcall]) pc pos eps_path rest
    and step (pc : int) (pos : int) (eps_path : int list) (stack : backtrack_frame list) : bool =
      (* OSEC-2026-21: Strictly verify both program-counter and string-cursor bounds on every transition. *)
      if pc < 0 || pc >= plen || pos < start || pos > slen then
        (backtrack [@tailcall]) stack
      else
        match r.prog.(pc) with
        | I_accept -> true
        | I_jump target ->
            if mem_eps pc eps_path then
              (backtrack [@tailcall]) stack
            else
              (step [@tailcall]) target pos (pc :: eps_path) stack
        | I_split (t1, t2) ->
            if mem_eps pc eps_path then
              (backtrack [@tailcall]) stack
            else
              let eps' = pc :: eps_path in
              (step [@tailcall]) t1 pos eps' (Bt_alt (t2, pos, eps') :: stack)
        | I_save slot ->
            if slot < 0 || slot >= Array.length regs || mem_eps pc eps_path then
              (backtrack [@tailcall]) stack
            else
              let prev = regs.(slot) in
              regs.(slot) <- pos;
              (step [@tailcall]) (pc + 1) pos (pc :: eps_path) (Bt_restore (slot, prev) :: stack)
        | (I_bol | I_eol | I_word_bound | I_not_word_bound | I_word_beg | I_word_end) as bop ->
            if mem_eps pc eps_path then
              (backtrack [@tailcall]) stack
            else if partial && pos = slen && bop <> I_bol then
              let eps' = pc :: eps_path in
              if check_boundary s slen pos bop then
                if bop <> I_eol then
                  (step [@tailcall]) (pc + 1) pos eps' (Bt_alt (plen - 1, pos, []) :: stack)
                else
                  (step [@tailcall]) (pc + 1) pos eps' stack
              else if bop <> I_eol then
                true
              else
                (backtrack [@tailcall]) stack
            else if check_boundary s slen pos bop then
              (step [@tailcall]) (pc + 1) pos (pc :: eps_path) stack
            else
              (backtrack [@tailcall]) stack
        | I_char expected ->
            if pos = slen then
              if partial then true else (backtrack [@tailcall]) stack
            else
              let actual = fold_char r.case_fold s.[pos] in
              if actual = expected then
                (step [@tailcall]) (pc + 1) (pos + 1) [] stack
              else
                (backtrack [@tailcall]) stack
        | I_any ->
            if pos = slen then
              if partial then true else (backtrack [@tailcall]) stack
            else if s.[pos] <> ch_lf then
              (step [@tailcall]) (pc + 1) (pos + 1) [] stack
            else
              (backtrack [@tailcall]) stack
        | I_charset tbl ->
            if pos = slen then
              if partial then true else (backtrack [@tailcall]) stack
            else
              let code = Char.code s.[pos] in
              if code >= 0 && code < 256 && tbl.(code) then
                (step [@tailcall]) (pc + 1) (pos + 1) [] stack
              else
                (backtrack [@tailcall]) stack
        | I_backref g ->
            let b_idx = 2 * g in
            let e_idx = b_idx + 1 in
            if
              b_idx < 0
              || e_idx >= Array.length regs
              || regs.(b_idx) < 0
              || regs.(e_idx) < regs.(b_idx)
            then
              (backtrack [@tailcall]) stack
            else
              let g_start = regs.(b_idx) in
              let g_len = regs.(e_idx) - g_start in
              if g_len = 0 then
                if mem_eps pc eps_path then
                  (backtrack [@tailcall]) stack
                else
                  (step [@tailcall]) (pc + 1) pos (pc :: eps_path) stack
              else
                let rec cmp (k : int) : backref_cmp =
                  if k >= g_len then
                    Br_matched
                  else if pos + k >= slen then
                    if partial then Br_partial else Br_failed
                  else
                    let ca = fold_char r.case_fold s.[g_start + k] in
                    let cb = fold_char r.case_fold s.[pos + k] in
                    if ca = cb then cmp (k + 1) else Br_failed
                in
                (match cmp 0 with
                | Br_matched -> (step [@tailcall]) (pc + 1) (pos + g_len) [] stack
                | Br_partial -> true
                | Br_failed -> (backtrack [@tailcall]) stack)
    in
    let matched = step 0 start [] [] in
    if matched then (
      if Array.length regs > 1 && regs.(1) < 0 then regs.(1) <- slen;
      let slot = Domain.DLS.get match_regs_dls in
      slot := Some (Array.copy regs);
      true)
    else
      false)

(** Runs [exec_vm_into] with a fresh `2 * (r.num_groups + 1)`-slot register vector. *)
let exec_vm (r : regexp) (s : string) (start : int) (partial : bool) : bool =
  let reg_len = 2 * (r.num_groups + 1) in
  let regs = Array.make reg_len (-1) in
  exec_vm_into r s start partial regs

(** [string_match r s start] matches [r] anchored at [start]. *)
let string_match (r : regexp) (s : string) (start : int) : bool =
  exec_vm r s start false

(** [string_partial_match r s start] tests partial prefix match of [r] from [start] (`OSEC-2026-21`). *)
let string_partial_match (r : regexp) (s : string) (start : int) : bool =
  exec_vm r s start true

(** [search_forward r s start] scans forward from [start] to `String.length s` reusing a dynamically sized scratch buffer. *)
let search_forward (r : regexp) (s : string) (start : int) : int =
  let slen = String.length s in
  if start < 0 || start > slen then
    invalid_arg "Str.search_forward: start index out of bounds";
  let reg_len = 2 * (r.num_groups + 1) in
  let regs = Array.make reg_len (-1) in
  let rec loop i =
    if i > slen then raise Not_found
    else if exec_vm_into r s i false regs then i
    else loop (i + 1)
  in
  loop start

(** [search_backward r s last] scans backward from [last] down to `0` reusing a dynamically sized scratch buffer. *)
let search_backward (r : regexp) (s : string) (last : int) : int =
  let slen = String.length s in
  if last < 0 || last > slen then
    invalid_arg "Str.search_backward: start index out of bounds";
  let reg_len = 2 * (r.num_groups + 1) in
  let regs = Array.make reg_len (-1) in
  let rec loop i =
    if i < 0 then raise Not_found
    else if exec_vm_into r s i false regs then i
    else loop (i - 1)
  in
  loop last

(** Retrieves the active capture offsets `(beg, end)` for group [g] on the calling domain,
    raising [Invalid_argument "Str.matched_group"] when [g < 0] or [g] exceeds the compiled
    capture group count, or [Not_found] when no match is active or group [g] did not match. *)
let require_regs (g : int) : int * int =
  if g < 0 then invalid_arg "Str.matched_group";
  match !(Domain.DLS.get match_regs_dls) with
  | None -> raise Not_found
  | Some regs ->
      if g >= Array.length regs / 2 || (2 * g) + 1 >= Array.length regs then
        invalid_arg "Str.matched_group";
      let b = regs.(2 * g) in
      let e = regs.((2 * g) + 1) in
      if b < 0 || e < b then raise Not_found else (b, e)

(** [match_beginning ()] returns inclusive start of group `0`. *)
let match_beginning () : int = fst (require_regs 0)

(** [match_end ()] returns exclusive end of group `0`. *)
let match_end () : int = snd (require_regs 0)

(** [matched_string s] extracts `String.sub s beg (end - beg)`. *)
let matched_string (s : string) : string =
  let b, e = require_regs 0 in
  String.sub s b (e - b)

(** [group_beginning n] returns inclusive start of group [n]. *)
let group_beginning (n : int) : int = fst (require_regs n)

(** [group_end n] returns exclusive end of group [n]. *)
let group_end (n : int) : int = snd (require_regs n)

(** [matched_group n s] returns captured substring of group [n]. *)
let matched_group (n : int) (s : string) : string =
  let b, e = require_regs n in
  String.sub s b (e - b)

(** [replace_matched templ s] expands `\0`..`\9`, `\&`, and `` in [templ] against [s]. *)
let replace_matched (templ : string) (s : string) : string =
  let tlen = String.length templ in
  let b = Buffer.create (tlen + 16) in
  let i = ref 0 in
  while !i < tlen do
    let c = templ.[!i] in
    if c <> ch_bslash || !i + 1 >= tlen then (
      Buffer.add_char b c;
      incr i)
    else (
      let esc = templ.[!i + 1] in
      i := !i + 2;
      match esc with
      | '&' | '0' -> Buffer.add_string b (matched_string s)
      | '1' .. '9' ->
          let g = Char.code esc - 48 in
          Buffer.add_string b (matched_group g s)
      | _ ->
          if esc = ch_bslash then Buffer.add_char b ch_bslash
          else (
            Buffer.add_char b ch_bslash;
            Buffer.add_char b esc))
  done;
  Buffer.contents b

(** [global_substitute r subst s] replaces all non-overlapping matches of [r] in [s]. *)
let global_substitute (r : regexp) (subst : string -> string) (s : string) : string =
  let slen = String.length s in
  let b = Buffer.create slen in
  let rec loop pos after_empty =
    if pos > slen then
      Buffer.contents b
    else
      match
        if after_empty then
          if pos >= slen then None
          else (
            Buffer.add_char b s.[pos];
            Some (-1, pos + 1))
        else
          try Some (search_forward r s pos, match_end ()) with Not_found -> None
      with
      | None ->
          if pos < slen then Buffer.add_substring b s pos (slen - pos);
          Buffer.contents b
      | Some pair ->
          let m_beg, m_end = pair in
          if m_beg = -1 then
            loop m_end false
          else (
            if m_beg > pos then Buffer.add_substring b s pos (m_beg - pos);
            Buffer.add_string b (subst s);
            loop m_end (m_end = m_beg))
  in
  loop 0 false

(** [substitute_first r subst s] replaces only the first match of [r] in [s]. *)
let substitute_first (r : regexp) (subst : string -> string) (s : string) : string =
  match search_forward r s 0 with
  | m_beg ->
      let m_end = match_end () in
      let repl = subst s in
      String.sub s 0 m_beg ^ repl ^ String.sub s m_end (String.length s - m_end)
  | exception Not_found -> s

(** [global_replace r templ s] delegates to [global_substitute] with [replace_matched templ]. *)
let global_replace (r : regexp) (templ : string) (s : string) : string =
  global_substitute r (replace_matched templ) s

(** [replace_first r templ s] delegates to [substitute_first] with [replace_matched templ]. *)
let replace_first (r : regexp) (templ : string) (s : string) : string =
  substitute_first r (replace_matched templ) s

(** [bounded_split_delim r s max_pieces] splits [s] preserving leading/trailing empties. *)
let bounded_split_delim (r : regexp) (s : string) (max_pieces : int) : string list =
  let slen = String.length s in
  if slen = 0 then
    []
  else
    let limit = if max_pieces <= 0 then -1 lsr 1 else max_pieces in
    let rec collect pos pieces_left acc =
      if pieces_left = 1 then
        List.rev (String.sub s pos (slen - pos) :: acc)
      else
        match search_forward r s pos with
        | m_beg ->
            let m_end = match_end () in
            if m_end = m_beg then
              if m_beg + 1 > slen then
                List.rev ("" :: acc)
              else
                match search_forward r s (pos + 1) with
                | m2 ->
                    let e2 = match_end () in
                    collect e2 (pieces_left - 1) (String.sub s pos (m2 - pos) :: acc)
                | exception Not_found -> List.rev (String.sub s pos (slen - pos) :: acc)
            else
              collect m_end (pieces_left - 1) (String.sub s pos (m_beg - pos) :: acc)
        | exception Not_found -> List.rev (String.sub s pos (slen - pos) :: acc)
    in
    collect 0 limit []

(** [split_delim r s] splits [s] with unbounded piece count preserving empties. *)
let split_delim (r : regexp) (s : string) : string list = bounded_split_delim r s 0

(** [bounded_split r s max_pieces] strips a leading delimiter match and drops a trailing
    delimiter match only when splitting reaches the end of [s], preserving any trailing
    delimiter inside the unsplit remainder when [max_pieces] stops splitting early. *)
let bounded_split (r : regexp) (s : string) (max_pieces : int) : string list =
  let slen = String.length s in
  if slen = 0 then
    []
  else
    let start_pos =
      if string_match r s 0 then
        let e0 = match_end () in
        if e0 > 0 then e0 else 0
      else
        0
    in
    let limit = if max_pieces <= 0 then -1 lsr 1 else max_pieces in
    let rec collect (pos : int) (pieces_left : int) (acc : string list) : string list =
      if pos >= slen then
        List.rev acc
      else if pieces_left = 1 then
        List.rev (String.sub s pos (slen - pos) :: acc)
      else
        match search_forward r s pos with
        | m_beg ->
            let m_end = match_end () in
            if m_end = m_beg then
              if m_beg + 1 >= slen then
                List.rev (String.sub s pos (slen - pos) :: acc)
              else
                (match search_forward r s (pos + 1) with
                | m2 ->
                    let e2 = match_end () in
                    collect e2 (pieces_left - 1) (String.sub s pos (m2 - pos) :: acc)
                | exception Not_found -> List.rev (String.sub s pos (slen - pos) :: acc))
            else
              collect m_end (pieces_left - 1) (String.sub s pos (m_beg - pos) :: acc)
        | exception Not_found -> List.rev (String.sub s pos (slen - pos) :: acc)
    in
    collect start_pos limit []

(** [split r s] splits [s] stripping leading/trailing delimiters. *)
let split (r : regexp) (s : string) : string list = bounded_split r s 0

(** [bounded_full_split r s max_pieces] splits [s] into [Text] and [Delim] tokens. *)
let bounded_full_split (r : regexp) (s : string) (max_pieces : int) : split_result list =
  let slen = String.length s in
  if slen = 0 then
    []
  else
    let limit = if max_pieces <= 0 then -1 lsr 1 else max_pieces in
    let rec loop pos rem acc =
      if pos >= slen then
        List.rev acc
      else if rem = 1 then
        List.rev (Text (String.sub s pos (slen - pos)) :: acc)
      else
        match search_forward r s pos with
        | m_beg ->
            let m_end = match_end () in
            if m_end = m_beg then
              if pos + 1 >= slen then
                List.rev (Text (String.sub s pos (slen - pos)) :: acc)
              else (
                let ch_tok = String.sub s pos 1 in
                let acc' =
                  match acc with
                  | Text prev :: rest -> Text (prev ^ ch_tok) :: rest
                  | _ -> Text ch_tok :: acc
                in
                loop (pos + 1) rem acc')
            else if m_beg > pos then
              let txt = Text (String.sub s pos (m_beg - pos)) in
              if rem = 2 then
                List.rev (Text (String.sub s m_beg (slen - m_beg)) :: txt :: acc)
              else
                let dlm = Delim (String.sub s m_beg (m_end - m_beg)) in
                loop m_end (rem - 2) (dlm :: txt :: acc)
            else
              let dlm = Delim (String.sub s m_beg (m_end - m_beg)) in
              loop m_end (rem - 1) (dlm :: acc)
        | exception Not_found ->
            List.rev (Text (String.sub s pos (slen - pos)) :: acc)
    in
    loop 0 limit []

(** [full_split r s] splits [s] into unbounded [Text]/[Delim] tokens. *)
let full_split (r : regexp) (s : string) : split_result list = bounded_full_split r s 0

(** [string_before s n] returns `String.sub s 0 n`. *)
let string_before (s : string) (n : int) : string = String.sub s 0 n

(** [string_after s n] returns `String.sub s n (String.length s - n)`. *)
let string_after (s : string) (n : int) : string = String.sub s n (String.length s - n)

(** [first_chars s n] returns `String.sub s 0 n`. *)
let first_chars (s : string) (n : int) : string = String.sub s 0 n

(** [last_chars s n] returns the last [n] bytes of [s]. *)
let last_chars (s : string) (n : int) : string =
  String.sub s (String.length s - n) n
