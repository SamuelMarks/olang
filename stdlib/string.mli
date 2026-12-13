(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [String] — immutable byte/UTF-8 strings,
    UTF-8/UTF-16 codecs, binary integer readers, and OCaml 5.5 Crochemore-Perrin linear-time
    constant-space Two-Way substring search, replacement, splitting, and affix stripping. *)

(** Immutable string type alias. *)
type t = string

(** 21-bit Unicode scalar value alias compatible with [Uchar.t]. *)
type uchar = int

(** Unboxed UTF decode result alias compatible with [Uchar.utf_decode]. *)
type utf_decode = int

(** [length s] returns the number of bytes in [s]. *)
val length : string -> int

(** [get s i] returns byte [i] of [s] as a [char], raising [Invalid_argument] out of bounds. *)
val get : string -> int -> char

(** [make n c] allocates an immutable string of length [n] filled with [c]. *)
val make : int -> char -> string

(** [init n f] allocates a string of length [n] with index [i] set to `f i`. *)
val init : int -> (int -> char) -> string

(** Empty string `""`. *)
val empty : string

(** [is_empty s] returns [true] iff `length s = 0` (OCaml 5.5). *)
val is_empty : string -> bool

(** [of_char c] returns a 1-byte string containing [c] (OCaml 5.5). *)
val of_char : char -> string

(** Copies mutable [bytes] into a fresh immutable [string]. *)
val of_bytes : bytes -> string

(** Copies immutable [string] into a fresh mutable [bytes] buffer. *)
val to_bytes : string -> bytes

(** [sub s pos len] extracts `[pos .. pos + len)` into a fresh [string]. *)
val sub : string -> int -> int -> string

(** [blit src src_pos dst dst_pos len] copies [len] bytes from [src] into mutable [dst]. *)
val blit : string -> int -> bytes -> int -> int -> unit

(** [concat sep xs] joins [xs] separated by [sep]. *)
val concat : string -> string list -> string

(** [cat s1 s2] concatenates [s1] and [s2]. *)
val cat : string -> string -> string

(** Sequential character iteration over [s]. *)
val iter : (char -> unit) -> string -> unit

(** Indexed sequential character iteration over [s]. *)
val iteri : (int -> char -> unit) -> string -> unit

(** Maps [f] over [s] into a fresh string. *)
val map : (char -> char) -> string -> string

(** Maps `f i s.[i]` over [s] into a fresh string. *)
val mapi : (int -> char -> char) -> string -> string

(** Left fold over characters of [s]. *)
val fold_left : ('acc -> char -> 'acc) -> 'acc -> string -> 'acc

(** Right fold over characters of [s]. *)
val fold_right : (char -> 'acc -> 'acc) -> string -> 'acc -> 'acc

(** Universal quantifier over characters of [s]. *)
val for_all : (char -> bool) -> string -> bool

(** Existential quantifier over characters of [s]. *)
val exists : (char -> bool) -> string -> bool

(** Strips leading and trailing ASCII whitespace. *)
val trim : string -> string

(** Escapes special and non-printable bytes as OCaml string literal escapes. *)
val escaped : string -> string

(** Uppercases ASCII `'a'..'z'`. *)
val uppercase_ascii : string -> string

(** Lowercases ASCII `'A'..'Z'`. *)
val lowercase_ascii : string -> string

(** Uppercases byte 0 if ASCII. *)
val capitalize_ascii : string -> string

(** Lowercases byte 0 if ASCII. *)
val uncapitalize_ascii : string -> string

(** First index of [c] in [s]; raises [Not_found] if absent. *)
val index : string -> char -> int

(** First index of [c] in [s] as option. *)
val index_opt : string -> char -> int option

(** Last index of [c] in [s]; raises [Not_found] if absent. *)
val rindex : string -> char -> int

(** Last index of [c] in [s] as option. *)
val rindex_opt : string -> char -> int option

(** First index of [c] at or after [i]; raises [Not_found] if absent. *)
val index_from : string -> int -> char -> int

(** First index of [c] at or after [i] as option. *)
val index_from_opt : string -> int -> char -> int option

(** Last index of [c] at or before [i]; raises [Not_found] if absent. *)
val rindex_from : string -> int -> char -> int

(** Last index of [c] at or before [i] as option. *)
val rindex_from_opt : string -> int -> char -> int option

(** Returns [true] iff [c] appears in [s]. *)
val contains : string -> char -> bool

(** Returns [true] iff [c] appears in `s[i .. length s - 1]`. *)
val contains_from : string -> int -> char -> bool

(** Returns [true] iff [c] appears in `s[0 .. i]`. *)
val rcontains_from : string -> int -> char -> bool

(** [starts_with ~prefix s] returns [true] iff [prefix] is a byte prefix of [s]. *)
val starts_with : prefix:string -> string -> bool

(** [ends_with ~suffix s] returns [true] iff [suffix] is a byte suffix of [s]. *)
val ends_with : suffix:string -> string -> bool

(** [includes ~affix s] returns [true] iff [affix] occurs anywhere in [s] using Crochemore-Perrin Two-Way search (OCaml 5.5). *)
val includes : affix:string -> string -> bool

(** [drop_prefix ~prefix s] returns `Some rest` when `s = prefix ^ rest`, or `None` otherwise (OCaml 5.5). *)
val drop_prefix : prefix:string -> string -> string option

(** [drop_suffix ~suffix s] returns `Some body` when `s = body ^ suffix`, or `None` otherwise (OCaml 5.5). *)
val drop_suffix : suffix:string -> string -> string option

(** [cut_affix ~prefix ~suffix s] strips both [prefix] and [suffix] when `s = prefix ^ body ^ suffix`,
    returning `Some body` or `None` if either affix is missing or overlaps (OCaml 5.5). *)
val cut_affix : prefix:string -> suffix:string -> string -> string option

(** [take_first n s] returns at most the first [n] bytes of [s] (`""` when `n <= 0`, [s] when `n >= length s`) (OCaml 5.5). *)
val take_first : int -> string -> string

(** [take_last n s] returns at most the last [n] bytes of [s] (`""` when `n <= 0`, [s] when `n >= length s`) (OCaml 5.5). *)
val take_last : int -> string -> string

(** [drop_first n s] drops at most the first [n] bytes of [s] ([s] when `n <= 0`, `""` when `n >= length s`) (OCaml 5.5). *)
val drop_first : int -> string -> string

(** [drop_last n s] drops at most the last [n] bytes of [s] ([s] when `n <= 0`, `""` when `n >= length s`) (OCaml 5.5). *)
val drop_last : int -> string -> string

(** [cut_first n s] splits [s] into `(take_first n s, drop_first n s)` (OCaml 5.5). *)
val cut_first : int -> string -> string * string

(** [cut_last n s] splits [s] into `(drop_last n s, take_last n s)` (OCaml 5.5). *)
val cut_last : int -> string -> string * string

(** [find_first ?start ~sub s] finds the smallest index `i >= start` (default `0`) where [sub]
    occurs in [s], running in worst-case `O(n + m)` time and `O(1)` space via Crochemore-Perrin
    Two-Way critical factorization (OCaml 5.5). Raises [Invalid_argument] if `start < 0 || start > length s`. *)
val find_first : ?start:int -> sub:string -> string -> int option

(** [find_last ?start ~sub s] finds the greatest index `i <= start` (default `length s`) where [sub]
    occurs in [s], running in worst-case `O(n + m)` time and `O(1)` space via reverse Two-Way
    factorization (OCaml 5.5). Raises [Invalid_argument] if `start < 0 || start > length s`. *)
val find_last : ?start:int -> sub:string -> string -> int option

(** [find_all ?overlap ?start ~sub f s acc] folds [f] left-to-right over match indices of [sub] in
    [s] starting from [start] (default `0`). When [overlap] is [false] (default), matches are
    non-overlapping; when [true], overlapping matches are visited in `O(n + m)` time (OCaml 5.5). *)
val find_all :
  ?overlap:bool -> ?start:int -> sub:string -> (int -> 'acc -> 'acc) -> string -> 'acc -> 'acc

(** [replace_first ?start ~sub ~by s] replaces the first occurrence of [sub] at or after [start]
    (default `0`) with [by], returning [s] unchanged if [sub] is not found (OCaml 5.5). *)
val replace_first : ?start:int -> sub:string -> by:string -> string -> string

(** [replace_last ?start ~sub ~by s] replaces the last occurrence of [sub] at or before [start]
    (default `length s`) with [by], returning [s] unchanged if [sub] is not found (OCaml 5.5). *)
val replace_last : ?start:int -> sub:string -> by:string -> string -> string

(** [replace_all ?start ~sub ~by s] replaces all non-overlapping occurrences of [sub] at or after
    [start] (default `0`) with [by] in linear time (OCaml 5.5). *)
val replace_all : ?start:int -> sub:string -> by:string -> string -> string

(** [split_first ~sep s] splits [s] around the leftmost occurrence of [sep] into `Some (before, after)`,
    or `None` if [sep] does not occur in [s] (OCaml 5.5). *)
val split_first : sep:string -> string -> (string * string) option

(** [split_last ~sep s] splits [s] around the rightmost occurrence of [sep] into `Some (before, after)`,
    or `None` if [sep] does not occur in [s] (OCaml 5.5). *)
val split_last : sep:string -> string -> (string * string) option

(** [split_all ?drop ~sep s] splits [s] on all non-overlapping occurrences of non-empty [sep]
    (discarding leading/trailing segments satisfying optional predicate [drop]), raising
    [Invalid_argument] when `sep = ""` (OCaml 5.5). *)
val split_all : ?drop:(string -> bool) -> sep:string -> string -> string list

(** [split_on_char sep s] splits [s] into segments delimited by single character [sep]. *)
val split_on_char : char -> string -> string list

(** Lexicographical unsigned-byte comparison on strings. *)
val compare : t -> t -> int

(** Byte-for-byte equality on strings. *)
val equal : t -> t -> bool

(** Seeded 30-bit string hash function. *)
val seeded_hash : int -> t -> int

(** Unseeded 30-bit string hash function. *)
val hash : t -> int

(** Decodes one UTF-8 scalar value starting at byte [i] in [s]. *)
val get_utf_8_uchar : string -> int -> utf_decode

(** Returns [true] iff [s] is well-formed UTF-8. *)
val is_valid_utf_8 : string -> bool

(** Decodes one UTF-16LE scalar value starting at byte [i] in [s]. *)
val get_utf_16le_uchar : string -> int -> utf_decode

(** Returns [true] iff [s] is well-formed UTF-16LE. *)
val is_valid_utf_16le : string -> bool

(** Decodes one UTF-16BE scalar value starting at byte [i] in [s]. *)
val get_utf_16be_uchar : string -> int -> utf_decode

(** Returns [true] iff [s] is well-formed UTF-16BE. *)
val is_valid_utf_16be : string -> bool

(** Reads unsigned 8-bit integer at [i]. *)
val get_uint8 : string -> int -> int

(** Reads signed 8-bit integer at [i]. *)
val get_int8 : string -> int -> int

(** Reads unsigned 16-bit native-endian integer at [i]. *)
val get_uint16_ne : string -> int -> int

(** Reads unsigned 16-bit big-endian integer at [i]. *)
val get_uint16_be : string -> int -> int

(** Reads unsigned 16-bit little-endian integer at [i]. *)
val get_uint16_le : string -> int -> int

(** Reads signed 16-bit native-endian integer at [i]. *)
val get_int16_ne : string -> int -> int

(** Reads signed 16-bit big-endian integer at [i]. *)
val get_int16_be : string -> int -> int

(** Reads signed 16-bit little-endian integer at [i]. *)
val get_int16_le : string -> int -> int

(** Reads 32-bit native-endian integer at [i]. *)
val get_int32_ne : string -> int -> int32

(** Reads 32-bit big-endian integer at [i]. *)
val get_int32_be : string -> int -> int32

(** Reads 32-bit little-endian integer at [i]. *)
val get_int32_le : string -> int -> int32

(** Reads 64-bit native-endian integer at [i]. *)
val get_int64_ne : string -> int -> int64

(** Reads 64-bit big-endian integer at [i]. *)
val get_int64_be : string -> int -> int64

(** Reads 64-bit little-endian integer at [i]. *)
val get_int64_le : string -> int -> int64

(** Unchecked byte read at [i]. *)
val unsafe_get : string -> int -> char

(** [to_seq s] returns a lazy sequence over the characters of [s]. *)
val to_seq : string -> char Stdlib.Seq_base.t

(** [to_seqi s] returns an indexed lazy sequence of [(index, char)] pairs over [s]. *)
val to_seqi : string -> (int * char) Stdlib.Seq_base.t

(** [of_seq seq] materializes character sequence [seq] into a fresh immutable [string]. *)
val of_seq : char Stdlib.Seq_base.t -> string

(** [edit_distance ?limit s0 s1] computes the UTF-8 Damerau-Levenshtein (optimal string alignment)
    distance between [s0] and [s1], capped at [limit] (default `Int.max_int`) (OCaml 5.4/5.5). *)
val edit_distance : ?limit:int -> string -> string -> int

(** [spellcheck ?max_dist iter_dict s] returns the closest dictionary entries yielded by [iter_dict]
    within `max_dist s` UTF-8 edits of [s] (OCaml 5.4/5.5). *)
val spellcheck :
  ?max_dist:(string -> int) -> ((string -> unit) -> unit) -> string -> string list
