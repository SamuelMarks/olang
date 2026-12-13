(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [StringLabels] — labeled-argument interface
    to {!String} including OCaml 5.5 Crochemore-Perrin Two-Way search, replacement, splitting,
    and affix operations. *)

(** Immutable string type alias. *)
type t = string

(** Converts [char] to unsigned byte `[0..255]`. *)
external char_code : char -> int = "%identity"

(** Returns the byte length of [s]. *)
let length (s : string) : int = String.length s

(** Bounds-checked character read at [i]. *)
let get (s : string) (i : int) : char = String.get s i

(** Allocates [n] copies of [c]. *)
let make (n : int) (c : char) : string = String.make n c

(** Allocates [n] characters initialized with `f i`. *)
let init (n : int) ~(f : int -> char) : string = String.init n f

(** Empty string `""`. *)
let empty : string = String.empty

(** Returns [true] iff `length s = 0`. *)
let is_empty (s : string) : bool = String.is_empty s

(** Returns a 1-byte string containing [c]. *)
let of_char (c : char) : string = String.of_char c

(** Extracts `[pos .. pos + len)` into a fresh string. *)
let sub (s : string) ~(pos : int) ~(len : int) : string = String.sub s pos len

(** Copies [len] bytes from [src] into mutable [dst]. *)
let blit ~(src : string) ~(src_pos : int) ~(dst : bytes) ~(dst_pos : int) ~(len : int) : unit =
  String.blit src src_pos dst dst_pos len

(** Joins [xs] separated by [sep]. *)
let concat ~(sep : string) (xs : string list) : string = String.concat sep xs

(** Concatenates two strings. *)
let cat (s1 : string) (s2 : string) : string = String.cat s1 s2

(** Applies [f] to each character of [s]. *)
let iter ~(f : char -> unit) (s : string) : unit = String.iter f s

(** Applies `f i c` to each indexed character of [s]. *)
let iteri ~(f : int -> char -> unit) (s : string) : unit = String.iteri f s

(** Maps [f] over [s]. *)
let map ~(f : char -> char) (s : string) : string = String.map f s

(** Maps `f i c` over [s]. *)
let mapi ~(f : int -> char -> char) (s : string) : string = String.mapi f s

(** Left fold over [s]. *)
let fold_left ~(f : 'acc -> char -> 'acc) ~(init : 'acc) (s : string) : 'acc =
  String.fold_left f init s

(** Right fold over [s]. *)
let fold_right ~(f : char -> 'acc -> 'acc) (s : string) ~(init : 'acc) : 'acc =
  String.fold_right f s init

(** Universal quantifier over [s]. *)
let for_all ~(f : char -> bool) (s : string) : bool = String.for_all f s

(** Existential quantifier over [s]. *)
let exists ~(f : char -> bool) (s : string) : bool = String.exists f s

(** Strips leading and trailing ASCII whitespace. *)
let trim (s : string) : string = String.trim s

(** Escapes special and non-printable bytes. *)
let escaped (s : string) : string = String.escaped s

(** Uppercases ASCII letters. *)
let uppercase_ascii (s : string) : string = String.uppercase_ascii s

(** Lowercases ASCII letters. *)
let lowercase_ascii (s : string) : string = String.lowercase_ascii s

(** Prefix check. *)
let starts_with ~(prefix : string) (s : string) : bool = String.starts_with ~prefix s

(** Suffix check. *)
let ends_with ~(suffix : string) (s : string) : bool = String.ends_with ~suffix s

(** Substring membership via Two-Way search. *)
let includes ~(affix : string) (s : string) : bool = String.includes ~affix s

(** Strips [prefix] when present. *)
let drop_prefix ~(prefix : string) (s : string) : string option = String.drop_prefix ~prefix s

(** Strips [suffix] when present. *)
let drop_suffix ~(suffix : string) (s : string) : string option = String.drop_suffix ~suffix s

(** Strips both [prefix] and [suffix] when present. *)
let cut_affix ~(prefix : string) ~(suffix : string) (s : string) : string option =
  String.cut_affix ~prefix ~suffix s

(** Takes at most the first [n] bytes of [s]. *)
let take_first (n : int) (s : string) : string = String.take_first n s

(** Takes at most the last [n] bytes of [s]. *)
let take_last (n : int) (s : string) : string = String.take_last n s

(** Drops at most the first [n] bytes of [s]. *)
let drop_first (n : int) (s : string) : string = String.drop_first n s

(** Drops at most the last [n] bytes of [s]. *)
let drop_last (n : int) (s : string) : string = String.drop_last n s

(** Splits [s] into `(take_first n s, drop_first n s)`. *)
let cut_first (n : int) (s : string) : string * string = String.cut_first n s

(** Splits [s] into `(drop_last n s, take_last n s)`. *)
let cut_last (n : int) (s : string) : string * string = String.cut_last n s

(** Crochemore-Perrin `O(m)` / `O(1)`-space maximal lexicographical suffix computation. *)
let cp_max_suffix (pat_byte : int -> int) (m : int) (use_le : bool) : int * int =
  let rec loop (ms : int) (j : int) (k : int) (p : int) : int * int =
    if j + k >= m then (ms, p)
    else (
      let a = pat_byte (j + k) in
      let b = pat_byte (ms + k) in
      if if use_le then a < b else a > b then
        let j' = j + k in
        loop ms j' 1 (j' - ms)
      else if a = b then
        if k <> p then loop ms j (k + 1) p else loop ms (j + p) 1 p
      else
        let ms' = j in
        loop ms' (ms' + 1) 1 1)
  in
  loop (-1) 0 1 1

(** Computes Crochemore-Perrin critical factorization `(ell, period, is_periodic)`. *)
let cp_factorize (pat_byte : int -> int) (m : int) : int * int * bool =
  let ms1, p1 = cp_max_suffix pat_byte m true in
  let ms2, p2 = cp_max_suffix pat_byte m false in
  let ell, per = if ms1 > ms2 then (ms1, p1) else (ms2, p2) in
  let rec eq_prefix (i : int) : bool =
    if i > ell then true
    else if pat_byte i = pat_byte (per + i) then eq_prefix (i + 1)
    else false
  in
  let periodic = ell + 1 <= m - per && eq_prefix 0 in
  let aperiodic_shift =
    let left_len = ell + 1 in
    let right_len = m - ell - 1 in
    (if left_len > right_len then left_len else right_len) + 1
  in
  (ell, (if periodic then per else aperiodic_shift), periodic)

(** Steps Crochemore-Perrin Two-Way state machine to the next match. *)
let cp_search_next
    (txt_byte : int -> int)
    (n : int)
    (pat_byte : int -> int)
    (m : int)
    (ell : int)
    (per : int)
    (periodic : bool)
    (init_pos : int)
    (init_mem : int) : (int * int * int) option =
  let limit = n - m in
  let rec search_periodic (pos : int) (mem : int) : (int * int * int) option =
    if pos > limit then None
    else (
      let start_r = if ell + 1 > mem + 1 then ell + 1 else mem + 1 in
      let rec scan_right (i : int) : int =
        if i >= m then m
        else if txt_byte (pos + i) = pat_byte i then scan_right (i + 1)
        else i
      in
      let r_idx = scan_right start_r in
      if r_idx < m then search_periodic (pos + (r_idx - ell)) (-1)
      else (
        let rec scan_left (i : int) : int =
          if i <= mem then mem
          else if txt_byte (pos + i) = pat_byte i then scan_left (i - 1)
          else i
        in
        let l_idx = scan_left ell in
        if l_idx <= mem then Some (pos, pos + per, m - per - 1)
        else search_periodic (pos + per) (m - per - 1)))
  in
  let rec search_aperiodic (pos : int) : (int * int * int) option =
    if pos > limit then None
    else (
      let rec scan_right (i : int) : int =
        if i >= m then m
        else if txt_byte (pos + i) = pat_byte i then scan_right (i + 1)
        else i
      in
      let r_idx = scan_right (ell + 1) in
      if r_idx < m then search_aperiodic (pos + (r_idx - ell))
      else (
        let rec scan_left (i : int) : int =
          if i < 0 then -1
          else if txt_byte (pos + i) = pat_byte i then scan_left (i - 1)
          else i
        in
        let l_idx = scan_left ell in
        if l_idx < 0 then Some (pos, pos + per, -1) else search_aperiodic (pos + per)))
  in
  if periodic then search_periodic init_pos init_mem else search_aperiodic init_pos

(** Leftmost match of [sub] at or after [start]. *)
let find_first ?(start : int = 0) ~(sub : string) (s : string) : int option =
  let n = String.length s in
  let m = String.length sub in
  if start < 0 || start > n then invalid_arg "StringLabels.find_first"
  else if m = 0 then Some start
  else if start > n - m then None
  else (
    let pat_b (i : int) : int = char_code (String.unsafe_get sub i) in
    let txt_b (i : int) : int = char_code (String.unsafe_get s i) in
    let ell, per, periodic = cp_factorize pat_b m in
    match cp_search_next txt_b n pat_b m ell per periodic start (-1) with
    | Some triple ->
        let pos, _, _ = triple in
        Some pos
    | None -> None)

(** Rightmost match of [sub] at or before [start]. *)
let find_last ?start ~(sub : string) (s : string) : int option =
  let n = String.length s in
  let m = String.length sub in
  let st : int = match start with Some idx -> idx | None -> n in
  if st < 0 || st > n then invalid_arg "StringLabels.find_last"
  else if m = 0 then Some st
  else if n < m then None
  else (
    let max_pos = if st < n - m then st else n - m in
    let init_rofs = n - m - max_pos in
    let rpat_b (i : int) : int = char_code (String.unsafe_get sub (m - 1 - i)) in
    let rtxt_b (i : int) : int = char_code (String.unsafe_get s (n - 1 - i)) in
    let rell, rper, rperiodic = cp_factorize rpat_b m in
    match cp_search_next rtxt_b n rpat_b m rell rper rperiodic init_rofs (-1) with
    | Some triple ->
        let rofs, _, _ = triple in
        Some (n - m - rofs)
    | None -> None)

(** Folds [f] across all matches of [sub] in [s]. *)
let find_all
    ?(overlap : bool = false)
    ?(start : int = 0)
    ~(sub : string)
    ~(f : int -> 'acc -> 'acc)
    (s : string)
    ~(init : 'acc) : 'acc =
  let n = String.length s in
  let m = String.length sub in
  if start < 0 || start > n then invalid_arg "StringLabels.find_all"
  else if m = 0 then (
    let rec loop_empty (i : int) (acc : 'acc) : 'acc =
      if i > n then acc else loop_empty (i + 1) (f i acc)
    in
    loop_empty start init)
  else if start > n - m then init
  else (
    let pat_b (i : int) : int = char_code (String.unsafe_get sub i) in
    let txt_b (i : int) : int = char_code (String.unsafe_get s i) in
    let ell, per, periodic = cp_factorize pat_b m in
    let rec loop (pos : int) (mem : int) (acc : 'acc) : 'acc =
      match cp_search_next txt_b n pat_b m ell per periodic pos mem with
      | None -> acc
      | Some triple ->
          let hit, ov_pos, ov_mem = triple in
          let acc' = f hit acc in
          if overlap then loop ov_pos ov_mem acc' else loop (hit + m) (-1) acc'
    in
    loop start (-1) init)

(** Replaces slice `[idx .. idx + m)` of [s] with [by]. *)
let splice_one (s : string) (idx : int) (m : int) (by : string) : string =
  let n = String.length s in
  let blen = String.length by in
  let out = Bytes.create (n - m + blen) in
  if idx > 0 then Bytes.unsafe_blit_string s 0 out 0 idx;
  if blen > 0 then Bytes.unsafe_blit_string by 0 out idx blen;
  let tail_len = n - (idx + m) in
  if tail_len > 0 then Bytes.unsafe_blit_string s (idx + m) out (idx + blen) tail_len;
  Bytes.unsafe_to_string out

(** Replaces leftmost occurrence of [sub] with [by]. *)
let replace_first ?(start : int = 0) ~(sub : string) ~(by : string) (s : string) : string =
  match find_first ~start ~sub s with
  | None -> s
  | Some idx -> splice_one s idx (String.length sub) by

(** Replaces rightmost occurrence of [sub] with [by]. *)
let replace_last ?start ~(sub : string) ~(by : string) (s : string) : string =
  let found =
    match start with None -> find_last ~sub s | Some st -> find_last ~start:st ~sub s
  in
  match found with
  | None -> s
  | Some idx -> splice_one s idx (String.length sub) by

(** Reverses an [int list] tail-recursively. *)
let rev_ints (xs : int list) : int list =
  let rec loop (acc : int list) (rem : int list) : int list =
    match rem with [] -> acc | h :: t -> loop (h :: acc) t
  in
  loop [] xs

(** Counts an [int list]. *)
let count_ints (xs : int list) : int =
  let rec loop (acc : int) (rem : int list) : int =
    match rem with [] -> acc | _ :: t -> loop (acc + 1) t
  in
  loop 0 xs

(** Replaces all non-overlapping occurrences of [sub] with [by]. *)
let replace_all ?(start : int = 0) ~(sub : string) ~(by : string) (s : string) : string =
  let rev_hits = find_all ~overlap:false ~start ~sub ~f:(fun idx acc -> idx :: acc) s ~init:[] in
  match rev_hits with
  | [] -> s
  | _ ->
      let hits = rev_ints rev_hits in
      let k = count_ints hits in
      let n = String.length s in
      let m = String.length sub in
      let blen = String.length by in
      let out = Bytes.create (n + (k * (blen - m))) in
      let rec emit (src_pos : int) (dst_pos : int) (rem : int list) : unit =
        match rem with
        | [] ->
            let rest_len = n - src_pos in
            if rest_len > 0 then Bytes.unsafe_blit_string s src_pos out dst_pos rest_len
        | hit :: tl ->
            let gap = hit - src_pos in
            if gap > 0 then Bytes.unsafe_blit_string s src_pos out dst_pos gap;
            if blen > 0 then Bytes.unsafe_blit_string by 0 out (dst_pos + gap) blen;
            emit (hit + m) (dst_pos + gap + blen) tl
      in
      emit 0 0 hits;
      Bytes.unsafe_to_string out

(** Splits around first occurrence of [sep]. *)
let split_first ~(sep : string) (s : string) : (string * string) option =
  String.split_first ~sep s

(** Splits around last occurrence of [sep]. *)
let split_last ~(sep : string) (s : string) : (string * string) option =
  String.split_last ~sep s

(** Reverses a [string list] tail-recursively. *)
let rev_strs (xs : string list) : string list =
  let rec loop (acc : string list) (rem : string list) : string list =
    match rem with [] -> acc | h :: t -> loop (h :: acc) t
  in
  loop [] xs

(** Drops leading elements satisfying [pred]. *)
let rec drop_while_str (pred : string -> bool) (xs : string list) : string list =
  match xs with
  | [] -> []
  | h :: tl -> if pred h then drop_while_str pred tl else xs

(** Splits on all non-overlapping occurrences of [sep]. *)
let split_all ?drop ~(sep : string) (s : string) : string list =
  let m = String.length sep in
  if m = 0 then invalid_arg "StringLabels.split_all: sep is empty"
  else (
    let rev_hits = find_all ~overlap:false ~start:0 ~sub:sep ~f:(fun idx acc -> idx :: acc) s ~init:[] in
    let hits = rev_ints rev_hits in
    let rec extract (src_pos : int) (acc : string list) (rem : int list) : string list =
      match rem with
      | [] -> rev_strs (String.sub s src_pos (String.length s - src_pos) :: acc)
      | hit :: tl -> extract (hit + m) (String.sub s src_pos (hit - src_pos) :: acc) tl
    in
    let parts = extract 0 [] hits in
    match (drop : (string -> bool) option) with
    | None -> parts
    | Some p -> rev_strs (drop_while_str p (rev_strs (drop_while_str p parts))))

(** Splits on single-character delimiter [sep]. *)
let split_on_char ~(sep : char) (s : string) : string list = String.split_on_char sep s

(** Lexicographical unsigned-byte comparison. *)
let compare (s1 : t) (s2 : t) : int = String.compare s1 s2

(** Byte equality. *)
let equal (s1 : t) (s2 : t) : bool = String.equal s1 s2

(** Seeded 30-bit string hash. *)
let seeded_hash (seed : int) (s : t) : int = String.seeded_hash seed s

(** Unseeded 30-bit string hash. *)
let hash (s : t) : int = String.hash s

(** Returns a lazy sequence of characters in [s]. *)
let to_seq (s : string) : char Stdlib.Seq_base.t = String.to_seq s

(** Returns an indexed lazy sequence of characters in [s]. *)
let to_seqi (s : string) : (int * char) Stdlib.Seq_base.t = String.to_seqi s

(** Materializes character sequence [seq] into a fresh immutable [string]. *)
let of_seq (seq : char Stdlib.Seq_base.t) : string = String.of_seq seq

(** UTF-8 Damerau-Levenshtein edit distance capped at [limit]. *)
let edit_distance ?(limit : int option) (s0 : string) (s1 : string) : int =
  String.edit_distance ?limit s0 s1

(** Spellchecker selecting closest words from [iter_dict] within `max_dist s`. *)
let spellcheck
    ?(max_dist : (string -> int) option)
    (iter_dict : (string -> unit) -> unit)
    (s : string) : string list =
  String.spellcheck ?max_dist iter_dict s
