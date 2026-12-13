(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Bytes] — mutable byte sequences,
    overlap-safe [blit], RFC 3629 UTF-8 / UTF-16LE / UTF-16BE codecs, and multi-endian
    8/16/32/64-bit integer codecs. *)

(** Mutable byte sequence type alias. *)
type t = bytes

(** 21-bit Unicode scalar value alias compatible with [Uchar.t]. *)
type uchar = int

(** Unboxed UTF decode result alias compatible with [Uchar.utf_decode]. *)
type utf_decode = int

(** Returns the byte length of [b]. *)
external length : bytes -> int = "caml_ml_bytes_length"

(** Returns the byte length of string [s]. *)
external str_len : string -> int = "caml_ml_string_length"

(** Unchecked byte read at [i]. *)
external unsafe_get : bytes -> int -> char = "caml_bytes_unsafe_get"

(** Unchecked byte write at [i]. *)
external unsafe_set : bytes -> int -> char -> unit = "caml_bytes_unsafe_set"

(** Allocates a zero-initialized mutable byte buffer of length [n]. *)
external raw_create_bytes : int -> bytes = "caml_create_bytes"

(** Fills `[pos .. pos + len)` with [c] without bounds checks. *)
external unsafe_fill : bytes -> int -> int -> char -> unit = "caml_fill_bytes"

(** Overlap-safe runtime C `memmove` blit on [bytes]. *)
external unsafe_blit : bytes -> int -> bytes -> int -> int -> unit = "caml_blit_bytes"

(** Unchecked string-to-bytes copy. *)
external unsafe_blit_string : string -> int -> bytes -> int -> int -> unit = "caml_blit_string"

(** Zero-copy bytes-to-string ownership transfer. *)
external unsafe_to_string : bytes -> string = "caml_string_of_bytes"

(** Zero-copy string-to-bytes ownership transfer. *)
external unsafe_of_string : string -> bytes = "caml_bytes_of_string"

(** Converts [char] to unsigned byte `[0..255]`. *)
external char_code : char -> int = "%identity"

(** Converts integer `[0..255]` to [char]. *)
external unsafe_chr : int -> char = "%identity"

(** Int-to-int32 narrowing. *)
external i32_of_int : int -> int32 = "%int32_of_int"

(** Int32-to-int sign-extension. *)
external i32_to_int : int32 -> int = "%int32_to_int"

(** Int32 bitwise OR. *)
external i32_or : int32 -> int32 -> int32 = "%int32_or"

(** Int32 shift left. *)
external i32_lsl : int32 -> int -> int32 = "%int32_lsl"

(** Int32 logical shift right. *)
external i32_lsr : int32 -> int -> int32 = "%int32_lsr"

(** Int-to-int64 widening. *)
external i64_of_int : int -> int64 = "%int64_of_int"

(** Int64-to-int narrowing. *)
external i64_to_int : int64 -> int = "%int64_to_int"

(** Int64 bitwise OR. *)
external i64_or : int64 -> int64 -> int64 = "%int64_or"

(** Int64 bitwise AND. *)
external i64_and : int64 -> int64 -> int64 = "%int64_and"

(** Int64 shift left. *)
external i64_lsl : int64 -> int -> int64 = "%int64_lsl"

(** Int64 logical shift right. *)
external i64_lsr : int64 -> int -> int64 = "%int64_lsr"

(** Queries whether native host endianness is big-endian (`false` on x86_64/arm64). *)
external host_big_endian : unit -> bool = "caml_sys_const_big_endian"

(** Validated allocation of [n] bytes. *)
let create (n : int) : bytes =
  if n < 0 then invalid_arg "Bytes.create" else raw_create_bytes n

(** Empty byte sequence. *)
let empty : bytes = raw_create_bytes 0

(** Bounds-checked byte read. *)
let get (b : bytes) (i : int) : char =
  if i < 0 || i >= length b then invalid_arg "index out of bounds" else unsafe_get b i

(** Bounds-checked byte write. *)
let set (b : bytes) (i : int) (c : char) : unit =
  if i < 0 || i >= length b then invalid_arg "index out of bounds" else unsafe_set b i c

(** Allocates [n] bytes filled with [c]. *)
let make (n : int) (c : char) : bytes =
  let b = create n in
  if n > 0 then unsafe_fill b 0 n c;
  b

(** Allocates [n] bytes populated with `f i`. *)
let init (n : int) (f : int -> char) : bytes =
  let b = create n in
  let rec loop (i : int) : unit =
    if i < n then (
      unsafe_set b i (f i);
      loop (i + 1))
  in
  loop 0;
  b

(** Fresh copy of [b]. *)
let copy (b : bytes) : bytes =
  let n = length b in
  let out = raw_create_bytes n in
  if n > 0 then unsafe_blit b 0 out 0 n;
  out

(** Copies immutable [s] into a fresh [bytes] buffer. *)
let of_string (s : string) : bytes =
  let n = str_len s in
  let out = raw_create_bytes n in
  if n > 0 then unsafe_blit_string s 0 out 0 n;
  out

(** Copies [b] into a fresh immutable [string]. *)
let to_string (b : bytes) : string = unsafe_to_string (copy b)

(** Extracts `[pos .. pos + len)` into a fresh [bytes] buffer. *)
let sub (b : bytes) (pos : int) (len : int) : bytes =
  let blen = length b in
  if pos < 0 || len < 0 || pos > blen - len then invalid_arg "String.sub / Bytes.sub"
  else (
    let out = raw_create_bytes len in
    if len > 0 then unsafe_blit b pos out 0 len;
    out)

(** Extracts `[pos .. pos + len)` into a fresh immutable [string]. *)
let sub_string (b : bytes) (pos : int) (len : int) : string =
  unsafe_to_string (sub b pos len)

(** Extends or trims [b] on both ends by [left] and [right] bytes. *)
let extend (b : bytes) (left : int) (right : int) : bytes =
  let blen = length b in
  let new_len = blen + left + right in
  if new_len < 0 then invalid_arg "Bytes.extend"
  else (
    let out = raw_create_bytes new_len in
    let src_ofs, dst_ofs = if left < 0 then (-left, 0) else (0, left) in
    let avail_src = blen - src_ofs in
    let avail_dst = new_len - dst_ofs in
    let copy_len = if avail_src < avail_dst then avail_src else avail_dst in
    if copy_len > 0 then unsafe_blit b src_ofs out dst_ofs copy_len;
    out)

(** Bounds-checked fill on `[pos .. pos + len)`. *)
let fill (b : bytes) (pos : int) (len : int) (c : char) : unit =
  let blen = length b in
  if pos < 0 || len < 0 || pos > blen - len then invalid_arg "String.fill / Bytes.fill"
  else if len > 0 then unsafe_fill b pos len c

(** Overlap-safe bounds-checked blit from [src] to [dst]. *)
let blit (src : bytes) (src_pos : int) (dst : bytes) (dst_pos : int) (len : int) : unit =
  let slen = length src in
  let dlen = length dst in
  if len < 0 || src_pos < 0 || src_pos > slen - len || dst_pos < 0 || dst_pos > dlen - len then
    invalid_arg "Bytes.blit"
  else if len > 0 then
    if src == dst && src_pos < dst_pos && dst_pos < src_pos + len then (
      let rec rev_cp (i : int) : unit =
        if i >= 0 then (
          unsafe_set dst (dst_pos + i) (unsafe_get src (src_pos + i));
          rev_cp (i - 1))
      in
      rev_cp (len - 1))
    else unsafe_blit src src_pos dst dst_pos len

(** Bounds-checked blit from immutable [src] into [dst]. *)
let blit_string (src : string) (src_pos : int) (dst : bytes) (dst_pos : int) (len : int) : unit =
  let slen = str_len src in
  let dlen = length dst in
  if len < 0 || src_pos < 0 || src_pos > slen - len || dst_pos < 0 || dst_pos > dlen - len then
    invalid_arg "String.blit / Bytes.blit_string"
  else if len > 0 then unsafe_blit_string src src_pos dst dst_pos len

(** Concatenates [b1] and [b2]. *)
let cat (b1 : bytes) (b2 : bytes) : bytes =
  let l1 = length b1 in
  let l2 = length b2 in
  let out = create (l1 + l2) in
  if l1 > 0 then unsafe_blit b1 0 out 0 l1;
  if l2 > 0 then unsafe_blit b2 0 out l1 l2;
  out

(** Joins [xs] separated by [sep]. *)
let concat (sep : bytes) (xs : bytes list) : bytes =
  match xs with
  | [] -> empty
  | first :: rest ->
      let slen = length sep in
      let rec total_len (acc : int) (rem : bytes list) : int =
        match rem with
        | [] -> acc
        | h :: tl -> total_len (acc + slen + length h) tl
      in
      let out_len = total_len (length first) rest in
      let out = create out_len in
      let l0 = length first in
      if l0 > 0 then unsafe_blit first 0 out 0 l0;
      let rec write_rest (pos : int) (rem : bytes list) : unit =
        match rem with
        | [] -> ()
        | h :: tl ->
            if slen > 0 then unsafe_blit sep 0 out pos slen;
            let hl = length h in
            if hl > 0 then unsafe_blit h 0 out (pos + slen) hl;
            write_rest (pos + slen + hl) tl
      in
      write_rest l0 rest;
      out

(** Sequential byte iteration. *)
let iter (f : char -> unit) (b : bytes) : unit =
  let n = length b in
  let rec loop (i : int) : unit =
    if i < n then (
      f (unsafe_get b i);
      loop (i + 1))
  in
  loop 0

(** Indexed byte iteration. *)
let iteri (f : int -> char -> unit) (b : bytes) : unit =
  let n = length b in
  let rec loop (i : int) : unit =
    if i < n then (
      f i (unsafe_get b i);
      loop (i + 1))
  in
  loop 0

(** Functional byte map. *)
let map (f : char -> char) (b : bytes) : bytes =
  let n = length b in
  let out = raw_create_bytes n in
  let rec loop (i : int) : unit =
    if i < n then (
      unsafe_set out i (f (unsafe_get b i));
      loop (i + 1))
  in
  loop 0;
  out

(** Indexed functional byte map. *)
let mapi (f : int -> char -> char) (b : bytes) : bytes =
  let n = length b in
  let out = raw_create_bytes n in
  let rec loop (i : int) : unit =
    if i < n then (
      unsafe_set out i (f i (unsafe_get b i));
      loop (i + 1))
  in
  loop 0;
  out

(** Left fold over [b]. *)
let fold_left (f : 'acc -> char -> 'acc) (init_acc : 'acc) (b : bytes) : 'acc =
  let n = length b in
  let rec loop (i : int) (acc : 'acc) : 'acc =
    if i >= n then acc else loop (i + 1) (f acc (unsafe_get b i))
  in
  loop 0 init_acc

(** Right fold over [b]. *)
let fold_right (f : char -> 'acc -> 'acc) (b : bytes) (init_acc : 'acc) : 'acc =
  let rec loop (i : int) (acc : 'acc) : 'acc =
    if i < 0 then acc else loop (i - 1) (f (unsafe_get b i) acc)
  in
  loop (length b - 1) init_acc

(** Universal predicate over [b]. *)
let for_all (p : char -> bool) (b : bytes) : bool =
  let n = length b in
  let rec loop (i : int) : bool =
    if i >= n then true else if p (unsafe_get b i) then loop (i + 1) else false
  in
  loop 0

(** Existential predicate over [b]. *)
let exists (p : char -> bool) (b : bytes) : bool =
  let n = length b in
  let rec loop (i : int) : bool =
    if i >= n then false else if p (unsafe_get b i) then true else loop (i + 1)
  in
  loop 0

(** Tests ASCII whitespace (`' '`, `	`, `
`, `\x0b`, `\x0c`, ``). *)
let is_ascii_space (c : char) : bool =
  let k = char_code c in
  k = 32 || (k >= 9 && k <= 13)

(** Strips leading and trailing ASCII whitespace. *)
let trim (b : bytes) : bytes =
  let n = length b in
  let rec find_lo (i : int) : int =
    if i >= n then n else if is_ascii_space (unsafe_get b i) then find_lo (i + 1) else i
  in
  let lo = find_lo 0 in
  if lo = n then empty
  else (
    let rec find_hi (j : int) : int =
      if j <= lo then lo else if is_ascii_space (unsafe_get b j) then find_hi (j - 1) else j
    in
    let hi = find_hi (n - 1) in
    sub b lo (hi - lo + 1))

(** Escapes double quotes, backslashes, and non-printable bytes in [b]. *)
let escaped (b : bytes) : bytes =
  let n = length b in
  let escaped_char_len (k : int) : int =
    if k = 34 || k = 92 || k = 10 || k = 9 || k = 13 || k = 8 then 2
    else if k >= 32 && k <= 126 then 1
    else 4
  in
  let rec calc_len (i : int) (acc : int) : int =
    if i >= n then acc else calc_len (i + 1) (acc + escaped_char_len (char_code (unsafe_get b i)))
  in
  let total = calc_len 0 0 in
  if total = n then copy b
  else (
    let out = create total in
    let put_esc2 (pos : int) (tag : char) : int =
      unsafe_set out pos (unsafe_chr 92);
      unsafe_set out (pos + 1) tag;
      pos + 2
    in
    let rec emit (i : int) (pos : int) : unit =
      if i < n then (
        let c = unsafe_get b i in
        let k = char_code c in
        let next_pos =
          if k = 34 then put_esc2 pos (unsafe_chr 34)
          else if k = 92 then put_esc2 pos (unsafe_chr 92)
          else if k = 10 then put_esc2 pos 'n'
          else if k = 9 then put_esc2 pos 't'
          else if k = 13 then put_esc2 pos 'r'
          else if k = 8 then put_esc2 pos 'b'
          else if k >= 32 && k <= 126 then (
            unsafe_set out pos c;
            pos + 1)
          else (
            unsafe_set out pos (unsafe_chr 92);
            unsafe_set out (pos + 1) (unsafe_chr (48 + (k / 100)));
            unsafe_set out (pos + 2) (unsafe_chr (48 + ((k / 10) mod 10)));
            unsafe_set out (pos + 3) (unsafe_chr (48 + (k mod 10)));
            pos + 4)
        in
        emit (i + 1) next_pos)
    in
    emit 0 0;
    out)

(** Forward search from [i] returning `Some idx` or `None`. *)
let index_from_opt (b : bytes) (i : int) (c : char) : int option =
  let n = length b in
  if i < 0 || i > n then invalid_arg "String.index_from_opt / Bytes.index_from_opt"
  else (
    let rec loop (k : int) : int option =
      if k >= n then None else if unsafe_get b k = c then Some k else loop (k + 1)
    in
    loop i)

(** Forward search from [i] raising [Not_found] if absent. *)
let index_from (b : bytes) (i : int) (c : char) : int =
  match index_from_opt b i c with Some idx -> idx | None -> raise Not_found

(** First index of [c] as option. *)
let index_opt (b : bytes) (c : char) : int option = index_from_opt b 0 c

(** First index of [c] raising [Not_found] if absent. *)
let index (b : bytes) (c : char) : int = index_from b 0 c

(** Backward search from [i] returning `Some idx` or `None`. *)
let rindex_from_opt (b : bytes) (i : int) (c : char) : int option =
  let n = length b in
  if i < -1 || i >= n then invalid_arg "String.rindex_from_opt / Bytes.rindex_from_opt"
  else (
    let rec loop (k : int) : int option =
      if k < 0 then None else if unsafe_get b k = c then Some k else loop (k - 1)
    in
    loop i)

(** Backward search from [i] raising [Not_found] if absent. *)
let rindex_from (b : bytes) (i : int) (c : char) : int =
  match rindex_from_opt b i c with Some idx -> idx | None -> raise Not_found

(** Last index of [c] as option. *)
let rindex_opt (b : bytes) (c : char) : int option = rindex_from_opt b (length b - 1) c

(** Last index of [c] raising [Not_found] if absent. *)
let rindex (b : bytes) (c : char) : int = rindex_from b (length b - 1) c

(** Tests whether [c] appears at or after [i]. *)
let contains_from (b : bytes) (i : int) (c : char) : bool =
  match index_from_opt b i c with Some _ -> true | None -> false

(** Tests whether [c] appears in [b]. *)
let contains (b : bytes) (c : char) : bool = contains_from b 0 c

(** Tests whether [c] appears at or before [i]. *)
let rcontains_from (b : bytes) (i : int) (c : char) : bool =
  let n = length b in
  if i < 0 || i >= n then invalid_arg "String.rcontains_from / Bytes.rcontains_from"
  else match rindex_from_opt b i c with Some _ -> true | None -> false

(** Uppercases ASCII `'a'..'z'`. *)
let up_char (c : char) : char =
  let k = char_code c in
  if k >= 97 && k <= 122 then unsafe_chr (k - 32) else c

(** Lowercases ASCII `'A'..'Z'`. *)
let lo_char (c : char) : char =
  let k = char_code c in
  if k >= 65 && k <= 90 then unsafe_chr (k + 32) else c

(** Maps ASCII lowercase bytes to uppercase. *)
let uppercase_ascii (b : bytes) : bytes = map up_char b

(** Maps ASCII uppercase bytes to lowercase. *)
let lowercase_ascii (b : bytes) : bytes = map lo_char b

(** Uppercases byte 0 if ASCII. *)
let capitalize_ascii (b : bytes) : bytes =
  if length b = 0 then empty
  else (
    let out = copy b in
    unsafe_set out 0 (up_char (unsafe_get out 0));
    out)

(** Lowercases byte 0 if ASCII. *)
let uncapitalize_ascii (b : bytes) : bytes =
  if length b = 0 then empty
  else (
    let out = copy b in
    unsafe_set out 0 (lo_char (unsafe_get out 0));
    out)

(** Lexicographical unsigned-byte comparison. *)
let compare (b1 : t) (b2 : t) : int =
  if b1 == b2 then 0
  else (
    let l1 = length b1 in
    let l2 = length b2 in
    let lim = if l1 < l2 then l1 else l2 in
    let rec loop (i : int) : int =
      if i >= lim then if l1 < l2 then -1 else if l1 > l2 then 1 else 0
      else (
        let d = char_code (unsafe_get b1 i) - char_code (unsafe_get b2 i) in
        if d <> 0 then d else loop (i + 1))
    in
    loop 0)

(** Byte equality. *)
let equal (b1 : t) (b2 : t) : bool = length b1 = length b2 && compare b1 b2 = 0

(** Prefix check. *)
let starts_with ~(prefix : bytes) (b : bytes) : bool =
  let plen = length prefix in
  if plen > length b then false
  else (
    let rec loop (i : int) : bool =
      if i >= plen then true
      else if unsafe_get prefix i = unsafe_get b i then loop (i + 1)
      else false
    in
    loop 0)

(** Suffix check. *)
let ends_with ~(suffix : bytes) (b : bytes) : bool =
  let slen = length suffix in
  let blen = length b in
  if slen > blen then false
  else (
    let ofs = blen - slen in
    let rec loop (i : int) : bool =
      if i >= slen then true
      else if unsafe_get suffix i = unsafe_get b (ofs + i) then loop (i + 1)
      else false
    in
    loop 0)

(** Packs a valid [utf_decode] immediate matching [Uchar.utf_decode]. *)
let pack_utf_ok (n : int) (u : uchar) : utf_decode = (1 lsl 27) lor (n lsl 24) lor u

(** Packs an invalid [utf_decode] immediate (`U+FFFD`) matching [Uchar.utf_decode_invalid]. *)
let pack_utf_err (n : int) : utf_decode = (n lsl 24) lor 0xFFFD

(** Tests `(b land 0xC0) = 0x80` UTF-8 continuation byte. *)
let is_cont (byte : int) : bool = byte land 0xC0 = 0x80

(** RFC 3629 UTF-8 decoder with maximal-subpart error recovery. *)
let get_utf_8_uchar (b : bytes) (i : int) : utf_decode =
  let n = length b in
  if i < 0 || i >= n then invalid_arg "Bytes.get_utf_8_uchar"
  else (
    let b0 = char_code (unsafe_get b i) in
    if b0 <= 0x7F then pack_utf_ok 1 b0
    else if b0 >= 0xC2 && b0 <= 0xDF then
      if i + 1 >= n then pack_utf_err 1
      else (
        let b1 = char_code (unsafe_get b (i + 1)) in
        if not (is_cont b1) then pack_utf_err 1
        else pack_utf_ok 2 (((b0 land 0x1F) lsl 6) lor (b1 land 0x3F)))
    else if b0 >= 0xE0 && b0 <= 0xEF then
      if i + 1 >= n then pack_utf_err 1
      else (
        let b1 = char_code (unsafe_get b (i + 1)) in
        let b1_ok =
          if b0 = 0xE0 then b1 >= 0xA0 && b1 <= 0xBF
          else if b0 = 0xED then b1 >= 0x80 && b1 <= 0x9F
          else is_cont b1
        in
        if not b1_ok then pack_utf_err 1
        else if i + 2 >= n then pack_utf_err 2
        else (
          let b2 = char_code (unsafe_get b (i + 2)) in
          if not (is_cont b2) then pack_utf_err 2
          else
            pack_utf_ok 3
              (((b0 land 0x0F) lsl 12) lor ((b1 land 0x3F) lsl 6) lor (b2 land 0x3F))))
    else if b0 >= 0xF0 && b0 <= 0xF4 then
      if i + 1 >= n then pack_utf_err 1
      else (
        let b1 = char_code (unsafe_get b (i + 1)) in
        let b1_ok =
          if b0 = 0xF0 then b1 >= 0x90 && b1 <= 0xBF
          else if b0 = 0xF4 then b1 >= 0x80 && b1 <= 0x8F
          else is_cont b1
        in
        if not b1_ok then pack_utf_err 1
        else if i + 2 >= n then pack_utf_err 2
        else (
          let b2 = char_code (unsafe_get b (i + 2)) in
          if not (is_cont b2) then pack_utf_err 2
          else if i + 3 >= n then pack_utf_err 3
          else (
            let b3 = char_code (unsafe_get b (i + 3)) in
            if not (is_cont b3) then pack_utf_err 3
            else
              pack_utf_ok 4
                (((b0 land 0x07) lsl 18)
                lor ((b1 land 0x3F) lsl 12)
                lor ((b2 land 0x3F) lsl 6)
                lor (b3 land 0x3F)))))
    else pack_utf_err 1)

(** Encodes [u] as UTF-8 starting at [i], returning `0` if insufficient space remains. *)
let set_utf_8_uchar (b : bytes) (i : int) (u : uchar) : int =
  let n = length b in
  if i < 0 || i > n then invalid_arg "Bytes.set_utf_8_uchar"
  else if u <= 0x007F then
    if i + 1 > n then 0
    else (
      unsafe_set b i (unsafe_chr u);
      1)
  else if u <= 0x07FF then
    if i + 2 > n then 0
    else (
      unsafe_set b i (unsafe_chr (0xC0 lor (u lsr 6)));
      unsafe_set b (i + 1) (unsafe_chr (0x80 lor (u land 0x3F)));
      2)
  else if u <= 0xFFFF then
    if i + 3 > n then 0
    else (
      unsafe_set b i (unsafe_chr (0xE0 lor (u lsr 12)));
      unsafe_set b (i + 1) (unsafe_chr (0x80 lor ((u lsr 6) land 0x3F)));
      unsafe_set b (i + 2) (unsafe_chr (0x80 lor (u land 0x3F)));
      3)
  else if i + 4 > n then 0
  else (
    unsafe_set b i (unsafe_chr (0xF0 lor (u lsr 18)));
    unsafe_set b (i + 1) (unsafe_chr (0x80 lor ((u lsr 12) land 0x3F)));
    unsafe_set b (i + 2) (unsafe_chr (0x80 lor ((u lsr 6) land 0x3F)));
    unsafe_set b (i + 3) (unsafe_chr (0x80 lor (u land 0x3F)));
    4)

(** Validates that [b] contains only well-formed UTF-8 scalar sequences. *)
let is_valid_utf_8 (b : bytes) : bool =
  let n = length b in
  let rec loop (i : int) : bool =
    if i >= n then true
    else (
      let d = get_utf_8_uchar b i in
      if (d lsr 27) land 1 = 0 then false else loop (i + ((d lsr 24) land 7)))
  in
  loop 0

(** Internal UTF-16 decoder parameterized by 16-bit code-unit reader. *)
let decode_utf16 (b : bytes) (i : int) (big : bool) : utf_decode =
  let n = length b in
  if i < 0 || i >= n then invalid_arg "Bytes.get_utf_16_uchar"
  else if i + 1 >= n then pack_utf_err 1
  else (
    let read_u16 (ofs : int) : int =
      let x = char_code (unsafe_get b ofs) in
      let y = char_code (unsafe_get b (ofs + 1)) in
      if big then (x lsl 8) lor y else x lor (y lsl 8)
    in
    let u0 = read_u16 i in
    if u0 < 0xD800 || u0 > 0xDFFF then pack_utf_ok 2 u0
    else if u0 >= 0xDC00 then pack_utf_err 2
    else if i + 3 >= n then pack_utf_err 2
    else (
      let u1 = read_u16 (i + 2) in
      if u1 < 0xDC00 || u1 > 0xDFFF then pack_utf_err 2
      else pack_utf_ok 4 (0x10000 + (((u0 - 0xD800) lsl 10) lor (u1 - 0xDC00)))))

(** Internal UTF-16 encoder parameterized by endianness. *)
let encode_utf16 (b : bytes) (i : int) (u : uchar) (big : bool) : int =
  let n = length b in
  if i < 0 || i > n then invalid_arg "Bytes.set_utf_16_uchar"
  else (
    let write_u16 (ofs : int) (w : int) : unit =
      if big then (
        unsafe_set b ofs (unsafe_chr ((w lsr 8) land 0xFF));
        unsafe_set b (ofs + 1) (unsafe_chr (w land 0xFF)))
      else (
        unsafe_set b ofs (unsafe_chr (w land 0xFF));
        unsafe_set b (ofs + 1) (unsafe_chr ((w lsr 8) land 0xFF)))
    in
    if u <= 0xFFFF then
      if i + 2 > n then 0
      else (
        write_u16 i u;
        2)
    else if i + 4 > n then 0
    else (
      let v = u - 0x10000 in
      write_u16 i (0xD800 lor (v lsr 10));
      write_u16 (i + 2) (0xDC00 lor (v land 0x3FF));
      4))

(** UTF-16LE decoder. *)
let get_utf_16le_uchar (b : bytes) (i : int) : utf_decode = decode_utf16 b i false

(** UTF-16LE encoder. *)
let set_utf_16le_uchar (b : bytes) (i : int) (u : uchar) : int = encode_utf16 b i u false

(** UTF-16LE validator. *)
let is_valid_utf_16le (b : bytes) : bool =
  let n = length b in
  let rec loop (i : int) : bool =
    if i >= n then true
    else (
      let d = get_utf_16le_uchar b i in
      if (d lsr 27) land 1 = 0 then false else loop (i + ((d lsr 24) land 7)))
  in
  loop 0

(** UTF-16BE decoder. *)
let get_utf_16be_uchar (b : bytes) (i : int) : utf_decode = decode_utf16 b i true

(** UTF-16BE encoder. *)
let set_utf_16be_uchar (b : bytes) (i : int) (u : uchar) : int = encode_utf16 b i u true

(** UTF-16BE validator. *)
let is_valid_utf_16be (b : bytes) : bool =
  let n = length b in
  let rec loop (i : int) : bool =
    if i >= n then true
    else (
      let d = get_utf_16be_uchar b i in
      if (d lsr 27) land 1 = 0 then false else loop (i + ((d lsr 24) land 7)))
  in
  loop 0

(** Checks that `[i .. i + width)` lies within [b]. *)
let check_span (b : bytes) (i : int) (width : int) : unit =
  if i < 0 || i > length b - width then invalid_arg "index out of bounds"

(** Reads unsigned 8-bit integer at [i]. *)
let get_uint8 (b : bytes) (i : int) : int = char_code (get b i)

(** Reads signed 8-bit integer at [i]. *)
let get_int8 (b : bytes) (i : int) : int =
  let u = get_uint8 b i in
  if u >= 128 then u - 256 else u

(** Writes low 8 bits of [v] at [i]. *)
let set_uint8 (b : bytes) (i : int) (v : int) : unit = set b i (unsafe_chr (v land 0xFF))

(** Writes low 8 bits of [v] at [i]. *)
let set_int8 (b : bytes) (i : int) (v : int) : unit = set_uint8 b i v

(** Reads unsigned 16-bit little-endian integer at [i]. *)
let get_uint16_le (b : bytes) (i : int) : int =
  check_span b i 2;
  char_code (unsafe_get b i) lor (char_code (unsafe_get b (i + 1)) lsl 8)

(** Reads unsigned 16-bit big-endian integer at [i]. *)
let get_uint16_be (b : bytes) (i : int) : int =
  check_span b i 2;
  (char_code (unsafe_get b i) lsl 8) lor char_code (unsafe_get b (i + 1))

(** Reads unsigned 16-bit native-endian integer at [i]. *)
let get_uint16_ne (b : bytes) (i : int) : int =
  if host_big_endian () then get_uint16_be b i else get_uint16_le b i

(** Sign-extends a 16-bit unsigned integer. *)
let sign16 (u : int) : int = if u >= 0x8000 then u - 0x10000 else u

(** Reads signed 16-bit little-endian integer at [i]. *)
let get_int16_le (b : bytes) (i : int) : int = sign16 (get_uint16_le b i)

(** Reads signed 16-bit big-endian integer at [i]. *)
let get_int16_be (b : bytes) (i : int) : int = sign16 (get_uint16_be b i)

(** Reads signed 16-bit native-endian integer at [i]. *)
let get_int16_ne (b : bytes) (i : int) : int = sign16 (get_uint16_ne b i)

(** Writes 16-bit little-endian integer at [i]. *)
let set_uint16_le (b : bytes) (i : int) (v : int) : unit =
  check_span b i 2;
  unsafe_set b i (unsafe_chr (v land 0xFF));
  unsafe_set b (i + 1) (unsafe_chr ((v lsr 8) land 0xFF))

(** Writes 16-bit big-endian integer at [i]. *)
let set_uint16_be (b : bytes) (i : int) (v : int) : unit =
  check_span b i 2;
  unsafe_set b i (unsafe_chr ((v lsr 8) land 0xFF));
  unsafe_set b (i + 1) (unsafe_chr (v land 0xFF))

(** Writes 16-bit native-endian integer at [i]. *)
let set_uint16_ne (b : bytes) (i : int) (v : int) : unit =
  if host_big_endian () then set_uint16_be b i v else set_uint16_le b i v

(** Writes signed 16-bit little-endian integer at [i]. *)
let set_int16_le (b : bytes) (i : int) (v : int) : unit = set_uint16_le b i v

(** Writes signed 16-bit big-endian integer at [i]. *)
let set_int16_be (b : bytes) (i : int) (v : int) : unit = set_uint16_be b i v

(** Writes signed 16-bit native-endian integer at [i]. *)
let set_int16_ne (b : bytes) (i : int) (v : int) : unit = set_uint16_ne b i v

(** Reads 32-bit little-endian integer at [i]. *)
let get_int32_le (b : bytes) (i : int) : int32 =
  check_span b i 4;
  let b0 = i32_of_int (char_code (unsafe_get b i)) in
  let b1 = i32_lsl (i32_of_int (char_code (unsafe_get b (i + 1)))) 8 in
  let b2 = i32_lsl (i32_of_int (char_code (unsafe_get b (i + 2)))) 16 in
  let b3 = i32_lsl (i32_of_int (char_code (unsafe_get b (i + 3)))) 24 in
  i32_or (i32_or b0 b1) (i32_or b2 b3)

(** Reads 32-bit big-endian integer at [i]. *)
let get_int32_be (b : bytes) (i : int) : int32 =
  check_span b i 4;
  let b0 = i32_lsl (i32_of_int (char_code (unsafe_get b i))) 24 in
  let b1 = i32_lsl (i32_of_int (char_code (unsafe_get b (i + 1)))) 16 in
  let b2 = i32_lsl (i32_of_int (char_code (unsafe_get b (i + 2)))) 8 in
  let b3 = i32_of_int (char_code (unsafe_get b (i + 3))) in
  i32_or (i32_or b0 b1) (i32_or b2 b3)

(** Reads 32-bit native-endian integer at [i]. *)
let get_int32_ne (b : bytes) (i : int) : int32 =
  if host_big_endian () then get_int32_be b i else get_int32_le b i

(** Writes 32-bit little-endian integer at [i]. *)
let set_int32_le (b : bytes) (i : int) (v : int32) : unit =
  check_span b i 4;
  unsafe_set b i (unsafe_chr (i32_to_int v land 0xFF));
  unsafe_set b (i + 1) (unsafe_chr (i32_to_int (i32_lsr v 8) land 0xFF));
  unsafe_set b (i + 2) (unsafe_chr (i32_to_int (i32_lsr v 16) land 0xFF));
  unsafe_set b (i + 3) (unsafe_chr (i32_to_int (i32_lsr v 24) land 0xFF))

(** Writes 32-bit big-endian integer at [i]. *)
let set_int32_be (b : bytes) (i : int) (v : int32) : unit =
  check_span b i 4;
  unsafe_set b i (unsafe_chr (i32_to_int (i32_lsr v 24) land 0xFF));
  unsafe_set b (i + 1) (unsafe_chr (i32_to_int (i32_lsr v 16) land 0xFF));
  unsafe_set b (i + 2) (unsafe_chr (i32_to_int (i32_lsr v 8) land 0xFF));
  unsafe_set b (i + 3) (unsafe_chr (i32_to_int v land 0xFF))

(** Writes 32-bit native-endian integer at [i]. *)
let set_int32_ne (b : bytes) (i : int) (v : int32) : unit =
  if host_big_endian () then set_int32_be b i v else set_int32_le b i v

(** Reads 64-bit little-endian integer at [i]. *)
let get_int64_le (b : bytes) (i : int) : int64 =
  check_span b i 8;
  let rec loop (k : int) (acc : int64) : int64 =
    if k >= 8 then acc
    else (
      let byte = i64_of_int (char_code (unsafe_get b (i + k))) in
      loop (k + 1) (i64_or acc (i64_lsl byte (k * 8))))
  in
  loop 0 0L

(** Reads 64-bit big-endian integer at [i]. *)
let get_int64_be (b : bytes) (i : int) : int64 =
  check_span b i 8;
  let rec loop (k : int) (acc : int64) : int64 =
    if k >= 8 then acc
    else (
      let byte = i64_of_int (char_code (unsafe_get b (i + k))) in
      loop (k + 1) (i64_or (i64_lsl acc 8) byte))
  in
  loop 0 0L

(** Reads 64-bit native-endian integer at [i]. *)
let get_int64_ne (b : bytes) (i : int) : int64 =
  if host_big_endian () then get_int64_be b i else get_int64_le b i

(** Writes 64-bit little-endian integer at [i]. *)
let set_int64_le (b : bytes) (i : int) (v : int64) : unit =
  check_span b i 8;
  let rec loop (k : int) (cur : int64) : unit =
    if k < 8 then (
      unsafe_set b (i + k) (unsafe_chr (i64_to_int (i64_and cur 0xFFL)));
      loop (k + 1) (i64_lsr cur 8))
  in
  loop 0 v

(** Writes 64-bit big-endian integer at [i]. *)
let set_int64_be (b : bytes) (i : int) (v : int64) : unit =
  check_span b i 8;
  let rec loop (k : int) (cur : int64) : unit =
    if k >= 0 then (
      unsafe_set b (i + k) (unsafe_chr (i64_to_int (i64_and cur 0xFFL)));
      loop (k - 1) (i64_lsr cur 8))
  in
  loop 7 v

(** Writes 64-bit native-endian integer at [i]. *)
let set_int64_ne (b : bytes) (i : int) (v : int64) : unit =
  if host_big_endian () then set_int64_be b i v else set_int64_le b i v

(** Helper reading live bytes of [b] from [i] upward. *)
let rec to_seq_aux (b : bytes) (i : int) () : char Stdlib.Seq_base.node =
  if i >= length b then Stdlib.Seq_base.Nil
  else Stdlib.Seq_base.Cons (unsafe_get b i, to_seq_aux b (i + 1))

(** Returns a lazy sequence reading live bytes of [b]. *)
let to_seq (b : bytes) : char Stdlib.Seq_base.t = to_seq_aux b 0

(** Helper reading live indexed bytes of [b] from [i] upward. *)
let rec to_seqi_aux (b : bytes) (i : int) () : (int * char) Stdlib.Seq_base.node =
  if i >= length b then Stdlib.Seq_base.Nil
  else Stdlib.Seq_base.Cons ((i, unsafe_get b i), to_seqi_aux b (i + 1))

(** Returns an indexed lazy sequence reading live bytes of [b]. *)
let to_seqi (b : bytes) : (int * char) Stdlib.Seq_base.t = to_seqi_aux b 0

(** Materializes character sequence [s] into a fresh [bytes] buffer via geometric growth. *)
let of_seq (s : char Stdlib.Seq_base.t) : bytes =
  let rec loop (buf : bytes) (len : int) (cap : int) (cur : char Stdlib.Seq_base.t) : bytes =
    match cur () with
    | Stdlib.Seq_base.Nil -> if len = cap then buf else sub buf 0 len
    | Stdlib.Seq_base.Cons (c, tl) ->
        let buf', cap' =
          if len < cap then (buf, cap)
          else (
            let next_cap = if cap = 0 then 16 else cap * 2 in
            let grown = create next_cap in
            if len > 0 then unsafe_blit buf 0 grown 0 len;
            (grown, next_cap))
        in
        unsafe_set buf' len c;
        loop buf' (len + 1) cap' tl
  in
  loop empty 0 0 s
