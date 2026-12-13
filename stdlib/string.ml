(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [String] — immutable strings, UTF codecs,
    binary readers, and OCaml 5.5 Crochemore-Perrin Two-Way `O(n + m)` / `O(1)`-space substring
    search, replacement, splitting, and affix combinators. *)

(** Immutable string type alias. *)
type t = string

(** 21-bit Unicode scalar value alias compatible with [Uchar.t]. *)
type uchar = int

(** Unboxed UTF decode result alias compatible with [Uchar.utf_decode]. *)
type utf_decode = int

(** Returns the byte length of [s]. *)
external length : string -> int = "caml_ml_string_length"

(** Unchecked byte read at [i]. *)
external unsafe_get : string -> int -> char = "caml_string_unsafe_get"

(** Converts [char] to unsigned byte `[0..255]`. *)
external char_code : char -> int = "%identity"

(** Empty string `""`. *)
let empty : string = ""

(** Returns [true] iff `length s = 0` (OCaml 5.5). *)
let is_empty (s : string) : bool = length s = 0

(** Allocates an array without depending on Tier-4 [Array]. *)
external make_int_vect : int -> int -> int array = "caml_make_vect"

(** Bounds-checked byte read at [i]. *)
let get (s : string) (i : int) : char =
  if i < 0 || i >= length s then invalid_arg "index out of bounds" else unsafe_get s i

(** Allocates an immutable string of length [n] filled with [c]. *)
let make (n : int) (c : char) : string = Bytes.unsafe_to_string (Bytes.make n c)

(** Returns a 1-byte string containing [c] (OCaml 5.5). *)
let of_char (c : char) : string = make 1 c

(** Allocates a string of length [n] with index [i] set to `f i`. *)
let init (n : int) (f : int -> char) : string = Bytes.unsafe_to_string (Bytes.init n f)

(** Copies [b] into a fresh immutable [string]. *)
let of_bytes (b : bytes) : string = Bytes.to_string b

(** Copies [s] into a fresh mutable [bytes] buffer. *)
let to_bytes (s : string) : bytes = Bytes.of_string s

(** Extracts `[pos .. pos + len)` into a fresh [string]. *)
let sub (s : string) (pos : int) (len : int) : string =
  let slen = length s in
  if pos < 0 || len < 0 || pos > slen - len then invalid_arg "String.sub / Bytes.sub"
  else if len = 0 then ""
  else (
    let out = Bytes.create len in
    Bytes.unsafe_blit_string s pos out 0 len;
    Bytes.unsafe_to_string out)

(** Copies [len] bytes from [src] at [src_pos] into mutable [dst] at [dst_pos]. *)
let blit (src : string) (src_pos : int) (dst : bytes) (dst_pos : int) (len : int) : unit =
  Bytes.blit_string src src_pos dst dst_pos len

(** Concatenates [s1] and [s2]. *)
let cat (s1 : string) (s2 : string) : string = s1 ^ s2

(** Joins [xs] separated by [sep]. *)
let concat (sep : string) (xs : string list) : string =
  match xs with
  | [] -> ""
  | [ single ] -> single
  | first :: rest ->
      let slen = length sep in
      let rec sum_len (acc : int) (rem : string list) : int =
        match rem with
        | [] -> acc
        | h :: tl -> sum_len (acc + slen + length h) tl
      in
      let total = sum_len (length first) rest in
      let out = Bytes.create total in
      let l0 = length first in
      if l0 > 0 then Bytes.unsafe_blit_string first 0 out 0 l0;
      let rec emit (pos : int) (rem : string list) : unit =
        match rem with
        | [] -> ()
        | h :: tl ->
            if slen > 0 then Bytes.unsafe_blit_string sep 0 out pos slen;
            let hl = length h in
            if hl > 0 then Bytes.unsafe_blit_string h 0 out (pos + slen) hl;
            emit (pos + slen + hl) tl
      in
      emit l0 rest;
      Bytes.unsafe_to_string out

(** Sequential character iteration. *)
let iter (f : char -> unit) (s : string) : unit =
  let n = length s in
  let rec loop (i : int) : unit =
    if i < n then (
      f (unsafe_get s i);
      loop (i + 1))
  in
  loop 0

(** Indexed sequential character iteration. *)
let iteri (f : int -> char -> unit) (s : string) : unit =
  let n = length s in
  let rec loop (i : int) : unit =
    if i < n then (
      f i (unsafe_get s i);
      loop (i + 1))
  in
  loop 0

(** Maps [f] over [s]. *)
let map (f : char -> char) (s : string) : string =
  let n = length s in
  if n = 0 then ""
  else (
    let out = Bytes.create n in
    let rec loop (i : int) : unit =
      if i < n then (
        Bytes.unsafe_set out i (f (unsafe_get s i));
        loop (i + 1))
    in
    loop 0;
    Bytes.unsafe_to_string out)

(** Maps `f i s.[i]` over [s]. *)
let mapi (f : int -> char -> char) (s : string) : string =
  let n = length s in
  if n = 0 then ""
  else (
    let out = Bytes.create n in
    let rec loop (i : int) : unit =
      if i < n then (
        Bytes.unsafe_set out i (f i (unsafe_get s i));
        loop (i + 1))
    in
    loop 0;
    Bytes.unsafe_to_string out)

(** Left fold over [s]. *)
let fold_left (f : 'acc -> char -> 'acc) (init_acc : 'acc) (s : string) : 'acc =
  let n = length s in
  let rec loop (i : int) (acc : 'acc) : 'acc =
    if i >= n then acc else loop (i + 1) (f acc (unsafe_get s i))
  in
  loop 0 init_acc

(** Right fold over [s]. *)
let fold_right (f : char -> 'acc -> 'acc) (s : string) (init_acc : 'acc) : 'acc =
  let rec loop (i : int) (acc : 'acc) : 'acc =
    if i < 0 then acc else loop (i - 1) (f (unsafe_get s i) acc)
  in
  loop (length s - 1) init_acc

(** Universal quantifier over [s]. *)
let for_all (p : char -> bool) (s : string) : bool =
  let n = length s in
  let rec loop (i : int) : bool =
    if i >= n then true else if p (unsafe_get s i) then loop (i + 1) else false
  in
  loop 0

(** Existential quantifier over [s]. *)
let exists (p : char -> bool) (s : string) : bool =
  let n = length s in
  let rec loop (i : int) : bool =
    if i >= n then false else if p (unsafe_get s i) then true else loop (i + 1)
  in
  loop 0

(** Strips leading and trailing ASCII whitespace. *)
let trim (s : string) : string =
  let is_sp (c : char) : bool =
    let k = char_code c in
    k = 32 || (k >= 9 && k <= 13)
  in
  let n = length s in
  let rec lo_idx (i : int) : int =
    if i >= n then n else if is_sp (unsafe_get s i) then lo_idx (i + 1) else i
  in
  let lo = lo_idx 0 in
  if lo = n then ""
  else (
    let rec hi_idx (j : int) : int =
      if j <= lo then lo else if is_sp (unsafe_get s j) then hi_idx (j - 1) else j
    in
    let hi = hi_idx (n - 1) in
    if lo = 0 && hi = n - 1 then s else sub s lo (hi - lo + 1))

(** Escapes special and non-printable bytes in [s]. *)
let escaped (s : string) : string =
  Bytes.unsafe_to_string (Bytes.escaped (Bytes.unsafe_of_string s))

(** Uppercases ASCII `'a'..'z'`. *)
let uppercase_ascii (s : string) : string =
  Bytes.unsafe_to_string (Bytes.uppercase_ascii (Bytes.unsafe_of_string s))

(** Lowercases ASCII `'A'..'Z'`. *)
let lowercase_ascii (s : string) : string =
  Bytes.unsafe_to_string (Bytes.lowercase_ascii (Bytes.unsafe_of_string s))

(** Uppercases byte 0 if ASCII. *)
let capitalize_ascii (s : string) : string =
  if s = "" then "" else Bytes.unsafe_to_string (Bytes.capitalize_ascii (Bytes.unsafe_of_string s))

(** Lowercases byte 0 if ASCII. *)
let uncapitalize_ascii (s : string) : string =
  if s = "" then "" else Bytes.unsafe_to_string (Bytes.uncapitalize_ascii (Bytes.unsafe_of_string s))

(** Forward character search from [i]. *)
let index_from_opt (s : string) (i : int) (c : char) : int option =
  Bytes.index_from_opt (Bytes.unsafe_of_string s) i c

(** Forward character search from [i], raising [Not_found] if absent. *)
let index_from (s : string) (i : int) (c : char) : int =
  Bytes.index_from (Bytes.unsafe_of_string s) i c

(** First occurrence of [c] as option. *)
let index_opt (s : string) (c : char) : int option = index_from_opt s 0 c

(** First occurrence of [c], raising [Not_found] if absent. *)
let index (s : string) (c : char) : int = index_from s 0 c

(** Backward character search from [i]. *)
let rindex_from_opt (s : string) (i : int) (c : char) : int option =
  Bytes.rindex_from_opt (Bytes.unsafe_of_string s) i c

(** Backward character search from [i], raising [Not_found] if absent. *)
let rindex_from (s : string) (i : int) (c : char) : int =
  Bytes.rindex_from (Bytes.unsafe_of_string s) i c

(** Last occurrence of [c] as option. *)
let rindex_opt (s : string) (c : char) : int option = rindex_from_opt s (length s - 1) c

(** Last occurrence of [c], raising [Not_found] if absent. *)
let rindex (s : string) (c : char) : int = rindex_from s (length s - 1) c

(** Tests whether [c] appears at or after [i]. *)
let contains_from (s : string) (i : int) (c : char) : bool =
  Bytes.contains_from (Bytes.unsafe_of_string s) i c

(** Tests whether [c] appears in [s]. *)
let contains (s : string) (c : char) : bool = contains_from s 0 c

(** Tests whether [c] appears at or before [i]. *)
let rcontains_from (s : string) (i : int) (c : char) : bool =
  Bytes.rcontains_from (Bytes.unsafe_of_string s) i c

(** Prefix check. *)
let starts_with ~(prefix : string) (s : string) : bool =
  Bytes.starts_with ~prefix:(Bytes.unsafe_of_string prefix) (Bytes.unsafe_of_string s)

(** Suffix check. *)
let ends_with ~(suffix : string) (s : string) : bool =
  Bytes.ends_with ~suffix:(Bytes.unsafe_of_string suffix) (Bytes.unsafe_of_string s)

(** Strips [prefix] if present. *)
let drop_prefix ~(prefix : string) (s : string) : string option =
  if starts_with ~prefix s then (
    let plen = length prefix in
    Some (sub s plen (length s - plen)))
  else None

(** Strips [suffix] if present. *)
let drop_suffix ~(suffix : string) (s : string) : string option =
  if ends_with ~suffix s then (
    let slen = length suffix in
    Some (sub s 0 (length s - slen)))
  else None

(** Strips non-overlapping [prefix] and [suffix] when both match. *)
let cut_affix ~(prefix : string) ~(suffix : string) (s : string) : string option =
  let plen = length prefix in
  let slen = length suffix in
  let n = length s in
  if plen + slen > n then None
  else if starts_with ~prefix s && ends_with ~suffix s then Some (sub s plen (n - plen - slen))
  else None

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

(** Computes Crochemore-Perrin critical factorization `(ell, period, is_periodic)` in `O(m)` time and `O(1)` space. *)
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

(** Steps Crochemore-Perrin Two-Way state machine to the next match `(pos, next_pos_if_overlap, next_mem_if_overlap)`. *)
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

(** [find_first ?start ~sub s] finds the leftmost match of [sub] at index `>= start` in `O(n + m)` time and `O(1)` space. *)
let find_first ?(start : int = 0) ~(sub : string) (s : string) : int option =
  let n = length s in
  let m = length sub in
  if start < 0 || start > n then invalid_arg "String.find_first"
  else if m = 0 then Some start
  else if start > n - m then None
  else (
    let pat_b (i : int) : int = char_code (unsafe_get sub i) in
    let txt_b (i : int) : int = char_code (unsafe_get s i) in
    let ell, per, periodic = cp_factorize pat_b m in
    match cp_search_next txt_b n pat_b m ell per periodic start (-1) with
    | Some triple ->
        let pos, _, _ = triple in
        Some pos
    | None -> None)

(** [find_last ?start ~sub s] finds the rightmost match of [sub] at index `<= start` in `O(n + m)` time and `O(1)` space. *)
let find_last ?start ~(sub : string) (s : string) : int option =
  let n = length s in
  let m = length sub in
  let st : int = match start with Some idx -> idx | None -> n in
  if st < 0 || st > n then invalid_arg "String.find_last"
  else if m = 0 then Some st
  else if n < m then None
  else (
    let max_pos = if st < n - m then st else n - m in
    let init_rofs = n - m - max_pos in
    let rpat_b (i : int) : int = char_code (unsafe_get sub (m - 1 - i)) in
    let rtxt_b (i : int) : int = char_code (unsafe_get s (n - 1 - i)) in
    let rell, rper, rperiodic = cp_factorize rpat_b m in
    match cp_search_next rtxt_b n rpat_b m rell rper rperiodic init_rofs (-1) with
    | Some triple ->
        let rofs, _, _ = triple in
        Some (n - m - rofs)
    | None -> None)

(** [includes ~affix s] tests substring membership via Two-Way search. *)
let includes ~(affix : string) (s : string) : bool =
  match find_first ~start:0 ~sub:affix s with Some _ -> true | None -> false

(** [find_all ?overlap ?start ~sub f s acc] folds [f] left-to-right across all matches of [sub]. *)
let find_all
    ?(overlap : bool = false)
    ?(start : int = 0)
    ~(sub : string)
    (f : int -> 'acc -> 'acc)
    (s : string)
    (init_acc : 'acc) : 'acc =
  let n = length s in
  let m = length sub in
  if start < 0 || start > n then invalid_arg "String.find_all"
  else if m = 0 then (
    let rec loop_empty (i : int) (acc : 'acc) : 'acc =
      if i > n then acc else loop_empty (i + 1) (f i acc)
    in
    loop_empty start init_acc)
  else if start > n - m then init_acc
  else (
    let pat_b (i : int) : int = char_code (unsafe_get sub i) in
    let txt_b (i : int) : int = char_code (unsafe_get s i) in
    let ell, per, periodic = cp_factorize pat_b m in
    let rec loop (pos : int) (mem : int) (acc : 'acc) : 'acc =
      match cp_search_next txt_b n pat_b m ell per periodic pos mem with
      | None -> acc
      | Some triple ->
          let hit, ov_pos, ov_mem = triple in
          let acc' = f hit acc in
          if overlap then loop ov_pos ov_mem acc' else loop (hit + m) (-1) acc'
    in
    loop start (-1) init_acc)

(** [replace_first ?start ~sub ~by s] substitutes [by] for the first occurrence of [sub] at or after [start]. *)
let replace_first ?(start : int = 0) ~(sub : string) ~(by : string) (s : string) : string =
  let sub_s = sub in
  match find_first ~start ~sub:sub_s s with
  | None -> s
  | Some idx ->
      let n = length s in
      let m = length sub_s in
      let blen = length by in
      let out = Bytes.create (n - m + blen) in
      if idx > 0 then Bytes.unsafe_blit_string s 0 out 0 idx;
      if blen > 0 then Bytes.unsafe_blit_string by 0 out idx blen;
      let tail_len = n - (idx + m) in
      if tail_len > 0 then Bytes.unsafe_blit_string s (idx + m) out (idx + blen) tail_len;
      Bytes.unsafe_to_string out

(** [replace_last ?start ~sub ~by s] substitutes [by] for the last occurrence of [sub] at or before [start]. *)
let replace_last ?start ~(sub : string) ~(by : string) (s : string) : string =
  let sub_s = sub in
  let found =
    match start with
    | None -> find_last ~sub:sub_s s
    | Some st -> find_last ~start:st ~sub:sub_s s
  in
  match found with
  | None -> s
  | Some idx ->
      let n = length s in
      let m = length sub_s in
      let blen = length by in
      let out = Bytes.create (n - m + blen) in
      if idx > 0 then Bytes.unsafe_blit_string s 0 out 0 idx;
      if blen > 0 then Bytes.unsafe_blit_string by 0 out idx blen;
      let tail_len = n - (idx + m) in
      if tail_len > 0 then Bytes.unsafe_blit_string s (idx + m) out (idx + blen) tail_len;
      Bytes.unsafe_to_string out

(** Reverses an [int list] tail-recursively. *)
let rev_ints (xs : int list) : int list =
  let rec loop (acc : int list) (rem : int list) : int list =
    match rem with [] -> acc | h :: t -> loop (h :: acc) t
  in
  loop [] xs

(** Counts elements in an [int list]. *)
let count_ints (xs : int list) : int =
  let rec loop (acc : int) (rem : int list) : int =
    match rem with [] -> acc | _ :: t -> loop (acc + 1) t
  in
  loop 0 xs

(** [replace_all ?start ~sub ~by s] replaces all non-overlapping occurrences of [sub] at or after [start]. *)
let replace_all ?(start : int = 0) ~(sub : string) ~(by : string) (s : string) : string =
  let sub_s = sub in
  let rev_hits = find_all ~overlap:false ~start ~sub:sub_s (fun idx acc -> idx :: acc) s [] in
  match rev_hits with
  | [] -> s
  | _ ->
      let hits = rev_ints rev_hits in
      let k = count_ints hits in
      let n = length s in
      let m = length sub_s in
      let blen = length by in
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

(** [split_first ~sep s] splits [s] around the first occurrence of [sep]. *)
let split_first ~(sep : string) (s : string) : (string * string) option =
  match find_first ~start:0 ~sub:sep s with
  | None -> None
  | Some idx ->
      let m = length sep in
      Some (sub s 0 idx, sub s (idx + m) (length s - idx - m))

(** [split_last ~sep s] splits [s] around the last occurrence of [sep]. *)
let split_last ~(sep : string) (s : string) : (string * string) option =
  match find_last ~sub:sep s with
  | None -> None
  | Some idx ->
      let m = length sep in
      Some (sub s 0 idx, sub s (idx + m) (length s - idx - m))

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

(** [split_all ?drop ~sep s] splits [s] on all non-overlapping occurrences of non-empty [sep]. *)
let split_all ?drop ~(sep : string) (s : string) : string list =
  let m = length sep in
  if m = 0 then invalid_arg "String.split_all: sep is empty"
  else (
    let rev_hits = find_all ~overlap:false ~start:0 ~sub:sep (fun idx acc -> idx :: acc) s [] in
    let hits = rev_ints rev_hits in
    let rec extract (src_pos : int) (acc : string list) (rem : int list) : string list =
      match rem with
      | [] -> rev_strs (sub s src_pos (length s - src_pos) :: acc)
      | hit :: tl -> extract (hit + m) (sub s src_pos (hit - src_pos) :: acc) tl
    in
    let parts = extract 0 [] hits in
    match (drop : (string -> bool) option) with
    | None -> parts
    | Some p -> rev_strs (drop_while_str p (rev_strs (drop_while_str p parts))))

(** [split_on_char sep s] splits [s] around single-character delimiter [sep]. *)
let split_on_char (sep : char) (s : string) : string list =
  let n = length s in
  let rec scan (i : int) (seg_end : int) (acc : string list) : string list =
    if i < 0 then sub s 0 seg_end :: acc
    else if unsafe_get s i = sep then
      scan (i - 1) i (sub s (i + 1) (seg_end - i - 1) :: acc)
    else scan (i - 1) seg_end acc
  in
  scan (n - 1) n []

(** Lexicographical unsigned-byte comparison. *)
let compare (s1 : t) (s2 : t) : int =
  Bytes.compare (Bytes.unsafe_of_string s1) (Bytes.unsafe_of_string s2)

(** Byte equality. *)
let equal (s1 : t) (s2 : t) : bool =
  Bytes.equal (Bytes.unsafe_of_string s1) (Bytes.unsafe_of_string s2)

(** Seeded 30-bit FNV/Murmur-style string hash. *)
let seeded_hash (seed : int) (s : t) : int =
  let n = length s in
  let rec loop (i : int) (h : int) : int =
    if i >= n then (
      let h2 = (h lxor (h lsr 16)) * 0x85ebca6b in
      (h2 lxor (h2 lsr 13)) land 0x3fffffff)
    else
      let h' = ((h lxor char_code (unsafe_get s i)) * 0x01000193) land 0x7fffffff in
      loop (i + 1) h'
  in
  loop 0 (seed lxor 0x811c9dc5)

(** Unseeded 30-bit string hash. *)
let hash (s : t) : int = seeded_hash 0 s

(** Decodes one UTF-8 scalar value at [i]. *)
let get_utf_8_uchar (s : string) (i : int) : utf_decode =
  Bytes.get_utf_8_uchar (Bytes.unsafe_of_string s) i

(** Validates UTF-8 across [s]. *)
let is_valid_utf_8 (s : string) : bool = Bytes.is_valid_utf_8 (Bytes.unsafe_of_string s)

(** Decodes one UTF-16LE scalar value at [i]. *)
let get_utf_16le_uchar (s : string) (i : int) : utf_decode =
  Bytes.get_utf_16le_uchar (Bytes.unsafe_of_string s) i

(** Validates UTF-16LE across [s]. *)
let is_valid_utf_16le (s : string) : bool = Bytes.is_valid_utf_16le (Bytes.unsafe_of_string s)

(** Decodes one UTF-16BE scalar value at [i]. *)
let get_utf_16be_uchar (s : string) (i : int) : utf_decode =
  Bytes.get_utf_16be_uchar (Bytes.unsafe_of_string s) i

(** Validates UTF-16BE across [s]. *)
let is_valid_utf_16be (s : string) : bool = Bytes.is_valid_utf_16be (Bytes.unsafe_of_string s)

(** Reads unsigned 8-bit integer at [i]. *)
let get_uint8 (s : string) (i : int) : int = Bytes.get_uint8 (Bytes.unsafe_of_string s) i

(** Reads signed 8-bit integer at [i]. *)
let get_int8 (s : string) (i : int) : int = Bytes.get_int8 (Bytes.unsafe_of_string s) i

(** Reads unsigned 16-bit native-endian integer at [i]. *)
let get_uint16_ne (s : string) (i : int) : int = Bytes.get_uint16_ne (Bytes.unsafe_of_string s) i

(** Reads unsigned 16-bit big-endian integer at [i]. *)
let get_uint16_be (s : string) (i : int) : int = Bytes.get_uint16_be (Bytes.unsafe_of_string s) i

(** Reads unsigned 16-bit little-endian integer at [i]. *)
let get_uint16_le (s : string) (i : int) : int = Bytes.get_uint16_le (Bytes.unsafe_of_string s) i

(** Reads signed 16-bit native-endian integer at [i]. *)
let get_int16_ne (s : string) (i : int) : int = Bytes.get_int16_ne (Bytes.unsafe_of_string s) i

(** Reads signed 16-bit big-endian integer at [i]. *)
let get_int16_be (s : string) (i : int) : int = Bytes.get_int16_be (Bytes.unsafe_of_string s) i

(** Reads signed 16-bit little-endian integer at [i]. *)
let get_int16_le (s : string) (i : int) : int = Bytes.get_int16_le (Bytes.unsafe_of_string s) i

(** Reads 32-bit native-endian integer at [i]. *)
let get_int32_ne (s : string) (i : int) : int32 = Bytes.get_int32_ne (Bytes.unsafe_of_string s) i

(** Reads 32-bit big-endian integer at [i]. *)
let get_int32_be (s : string) (i : int) : int32 = Bytes.get_int32_be (Bytes.unsafe_of_string s) i

(** Reads 32-bit little-endian integer at [i]. *)
let get_int32_le (s : string) (i : int) : int32 = Bytes.get_int32_le (Bytes.unsafe_of_string s) i

(** Reads 64-bit native-endian integer at [i]. *)
let get_int64_ne (s : string) (i : int) : int64 = Bytes.get_int64_ne (Bytes.unsafe_of_string s) i

(** Reads 64-bit big-endian integer at [i]. *)
let get_int64_be (s : string) (i : int) : int64 = Bytes.get_int64_be (Bytes.unsafe_of_string s) i

(** Reads 64-bit little-endian integer at [i]. *)
let get_int64_le (s : string) (i : int) : int64 = Bytes.get_int64_le (Bytes.unsafe_of_string s) i

(** Takes at most the first [n] bytes of [s] (OCaml 5.5). *)
let take_first (n : int) (s : string) : string =
  if n <= 0 then ""
  else
    let len = length s in
    if n >= len then s else sub s 0 n

(** Takes at most the last [n] bytes of [s] (OCaml 5.5). *)
let take_last (n : int) (s : string) : string =
  if n <= 0 then ""
  else
    let len = length s in
    if n >= len then s else sub s (len - n) n

(** Drops at most the first [n] bytes of [s] (OCaml 5.5). *)
let drop_first (n : int) (s : string) : string =
  if n <= 0 then s
  else
    let len = length s in
    if n >= len then "" else sub s n (len - n)

(** Drops at most the last [n] bytes of [s] (OCaml 5.5). *)
let drop_last (n : int) (s : string) : string =
  if n <= 0 then s
  else
    let len = length s in
    if n >= len then "" else sub s 0 (len - n)

(** Splits [s] at byte [n] from the start into `(take_first n s, drop_first n s)` (OCaml 5.5). *)
let cut_first (n : int) (s : string) : string * string =
  if n <= 0 then ("", s)
  else
    let len = length s in
    if n >= len then (s, "") else (sub s 0 n, sub s n (len - n))

(** Splits [s] at byte [n] from the end into `(drop_last n s, take_last n s)` (OCaml 5.5). *)
let cut_last (n : int) (s : string) : string * string =
  if n <= 0 then (s, "")
  else
    let len = length s in
    if n >= len then ("", s) else (sub s 0 (len - n), sub s (len - n) n)

(** Helper lazily yielding characters of [s] from index [i]. *)
let rec to_seq_aux (s : string) (len : int) (i : int) () : char Stdlib.Seq_base.node =
  if i >= len then Stdlib.Seq_base.Nil
  else Stdlib.Seq_base.Cons (unsafe_get s i, to_seq_aux s len (i + 1))

(** Returns a lazy sequence of characters in [s]. *)
let to_seq (s : string) : char Stdlib.Seq_base.t = to_seq_aux s (length s) 0

(** Helper lazily yielding [(index, char)] pairs of [s] from index [i]. *)
let rec to_seqi_aux (s : string) (len : int) (i : int) () : (int * char) Stdlib.Seq_base.node =
  if i >= len then Stdlib.Seq_base.Nil
  else Stdlib.Seq_base.Cons ((i, unsafe_get s i), to_seqi_aux s len (i + 1))

(** Returns an indexed lazy sequence of characters in [s]. *)
let to_seqi (s : string) : (int * char) Stdlib.Seq_base.t = to_seqi_aux s (length s) 0

(** Materializes character sequence [seq] into a fresh immutable [string]. *)
let of_seq (seq : char Stdlib.Seq_base.t) : string = Bytes.unsafe_to_string (Bytes.of_seq seq)

(** Counts decoded UTF-8 scalar values in [s]. *)
let utf_8_uchar_length (s : string) : int =
  let slen = length s in
  let rec count (i : int) (acc : int) : int =
    if i >= slen then acc
    else
      let d = get_utf_8_uchar s i in
      count (i + Uchar.utf_decode_length d) (acc + 1)
  in
  count 0 0

(** Decodes [s] into an array of UTF-8 scalar code points. *)
let decode_utf_8_uchars (s : string) : int array * int =
  let n = utf_8_uchar_length s in
  if n = 0 then ([||], 0)
  else (
    let arr = make_int_vect n 0 in
    let slen = length s in
    let rec fill (byte_i : int) (idx : int) : unit =
      if byte_i < slen && idx < n then (
        let d = get_utf_8_uchar s byte_i in
        arr.(idx) <- Uchar.to_int (Uchar.utf_decode_uchar d);
        fill (byte_i + Uchar.utf_decode_length d) (idx + 1))
    in
    fill 0 0;
    (arr, n))

(** Computes UTF-8 optimal string alignment (Damerau-Levenshtein) edit distance capped at [limit]. *)
let edit_distance ?(limit : int = Int.max_int) (s0 : string) (s1 : string) : int =
  if limit <= 0 then 0
  else if equal s0 s1 then 0
  else (
    let raw_u0, raw_n0 = decode_utf_8_uchars s0 in
    let raw_u1, raw_n1 = decode_utf_8_uchars s1 in
    let u0, n0, u1, n1 =
      if raw_n0 <= raw_n1 then (raw_u0, raw_n0, raw_u1, raw_n1)
      else (raw_u1, raw_n1, raw_u0, raw_n0)
    in
    if n1 - n0 >= limit then limit
    else if n0 = 0 then if n1 < limit then n1 else limit
    else (
      let v_prev2 = ref (make_int_vect (n0 + 1) 0) in
      let v_prev1 = ref (make_int_vect (n0 + 1) 0) in
      let v_curr = ref (make_int_vect (n0 + 1) 0) in
      for i = 0 to n0 do
        (!v_prev1).(i) <- i
      done;
      let j = ref 1 in
      let aborted = ref false in
      while !j <= n1 && not !aborted do
        let curr = !v_curr in
        let prev1 = !v_prev1 in
        let prev2 = !v_prev2 in
        let jj = !j in
        curr.(0) <- jj;
        let row_min = ref jj in
        let ch1 = u1.(jj - 1) in
        for i = 1 to n0 do
          let ch0 = u0.(i - 1) in
          let cost = if ch0 = ch1 then 0 else 1 in
          let del = prev1.(i) + 1 in
          let ins = curr.(i - 1) + 1 in
          let sub_c = prev1.(i - 1) + cost in
          let d0 = if del < ins then del else ins in
          let d1 = if d0 < sub_c then d0 else sub_c in
          let d =
            if i > 1 && jj > 1 && ch0 = u1.(jj - 2) && u0.(i - 2) = ch1 then
              let tr = prev2.(i - 2) + 1 in
              if tr < d1 then tr else d1
            else d1
          in
          curr.(i) <- d;
          if d < !row_min then row_min := d
        done;
        if !row_min >= limit then aborted := true
        else (
          v_prev2 := prev1;
          v_prev1 := curr;
          v_curr := prev2;
          j := jj + 1)
      done;
      if !aborted then limit
      else
        let ans = (!v_prev1).(n0) in
        if ans < limit then ans else limit))

(** Default maximum edit distance heuristic for {!spellcheck} based on UTF-8 length. *)
let default_max_dist (s : string) : int =
  match utf_8_uchar_length s with
  | 0 | 1 | 2 -> 0
  | 3 | 4 -> 1
  | _ -> 2

(** Tests string membership in [xs]. *)
let rec mem_str (target : string) (xs : string list) : bool =
  match xs with [] -> false | h :: t -> equal target h || mem_str target t

(** Returns the closest dictionary words yielded by [iter_dict] within `max_dist s` edits of [s]. *)
let spellcheck
    ?(max_dist : string -> int = default_max_dist)
    (iter_dict : (string -> unit) -> unit)
    (s : string) : string list =
  let max_d = max_dist s in
  if max_d < 0 then []
  else (
    let min_d = ref (if max_d = Int.max_int then Int.max_int else max_d + 1) in
    let rev_acc = ref [] in
    iter_dict (fun word ->
        let lim = !min_d in
        let d = edit_distance ~limit:lim s word in
        if d < lim then (
          min_d := d;
          rev_acc := [ word ])
        else if d = lim && d <= max_d then
          rev_acc := word :: !rev_acc);
    if !min_d > max_d then []
    else if !min_d = 0 && mem_str s !rev_acc then [ s ]
    else rev_strs !rev_acc)
