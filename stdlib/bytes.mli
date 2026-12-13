(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Bytes] — mutable byte sequences,
    overlap-safe [blit], UTF-8/UTF-16LE/UTF-16BE scalar codecs, and little/big/native-endian
    8/16/32/64-bit integer codecs. *)

(** Mutable byte sequence type alias. *)
type t = bytes

(** 21-bit Unicode scalar value alias compatible with [Uchar.t]. *)
type uchar = int

(** Unboxed UTF decode result alias compatible with [Uchar.utf_decode]. *)
type utf_decode = int

(** [length b] returns the number of bytes in [b]. *)
val length : bytes -> int

(** [get b i] returns byte [i] of [b] as a [char], raising [Invalid_argument] out of bounds. *)
val get : bytes -> int -> char

(** [set b i c] stores [c] at index [i] of [b], raising [Invalid_argument] out of bounds. *)
val set : bytes -> int -> char -> unit

(** [create n] allocates an uninitialized (zero-filled) byte sequence of length [n]. *)
val create : int -> bytes

(** [make n c] allocates a byte sequence of length [n] filled with [c]. *)
val make : int -> char -> bytes

(** [init n f] allocates a byte sequence of length [n] with index [i] initialized to `f i`. *)
val init : int -> (int -> char) -> bytes

(** Zero-length mutable byte sequence. *)
val empty : bytes

(** [copy b] returns a freshly allocated copy of [b]. *)
val copy : bytes -> bytes

(** [of_string s] copies immutable string [s] into a fresh mutable [bytes] buffer. *)
val of_string : string -> bytes

(** [to_string b] copies mutable [bytes] buffer [b] into a fresh immutable [string]. *)
val to_string : bytes -> string

(** [sub b pos len] copies `[pos .. pos + len)` of [b] into a fresh [bytes] buffer. *)
val sub : bytes -> int -> int -> bytes

(** [sub_string b pos len] copies `[pos .. pos + len)` of [b] into a fresh [string]. *)
val sub_string : bytes -> int -> int -> string

(** [extend b left right] allocates a fresh buffer of length `length b + left + right` copying [b] into the middle. *)
val extend : bytes -> int -> int -> bytes

(** [fill b pos len c] overwrites `[pos .. pos + len)` in [b] with [c]. *)
val fill : bytes -> int -> int -> char -> unit

(** [blit src src_pos dst dst_pos len] copies [len] bytes from [src] at [src_pos] into [dst] at
    [dst_pos], working correctly even when [src == dst] and the regions overlap. *)
val blit : bytes -> int -> bytes -> int -> int -> unit

(** [blit_string src src_pos dst dst_pos len] copies [len] bytes from immutable [src] into [dst]. *)
val blit_string : string -> int -> bytes -> int -> int -> unit

(** [concat sep xs] joins [xs] into a fresh buffer separated by [sep]. *)
val concat : bytes -> bytes list -> bytes

(** [cat b1 b2] concatenates [b1] and [b2] into a fresh buffer. *)
val cat : bytes -> bytes -> bytes

(** [iter f b] applies [f] sequentially to each byte of [b]. *)
val iter : (char -> unit) -> bytes -> unit

(** [iteri f b] applies `f i b.[i]` sequentially to each indexed byte of [b]. *)
val iteri : (int -> char -> unit) -> bytes -> unit

(** [map f b] maps [f] over [b] into a fresh buffer. *)
val map : (char -> char) -> bytes -> bytes

(** [mapi f b] maps `f i b.[i]` over [b] into a fresh buffer. *)
val mapi : (int -> char -> char) -> bytes -> bytes

(** [fold_left f acc b] folds [f] left-to-right across [b]. *)
val fold_left : ('acc -> char -> 'acc) -> 'acc -> bytes -> 'acc

(** [fold_right f b acc] folds [f] right-to-left across [b]. *)
val fold_right : (char -> 'acc -> 'acc) -> bytes -> 'acc -> 'acc

(** [for_all p b] returns [true] iff [p] holds for all bytes in [b]. *)
val for_all : (char -> bool) -> bytes -> bool

(** [exists p b] returns [true] iff [p] holds for at least one byte in [b]. *)
val exists : (char -> bool) -> bytes -> bool

(** [trim b] returns a copy of [b] without leading or trailing ASCII whitespace. *)
val trim : bytes -> bytes

(** [escaped b] returns a freshly allocated buffer with special/non-printable bytes escaped. *)
val escaped : bytes -> bytes

(** [index b c] returns the first index of [c] in [b], raising [Not_found] if absent. *)
val index : bytes -> char -> int

(** [index_opt b c] returns `Some i` for the first occurrence of [c], or `None`. *)
val index_opt : bytes -> char -> int option

(** [rindex b c] returns the last index of [c] in [b], raising [Not_found] if absent. *)
val rindex : bytes -> char -> int

(** [rindex_opt b c] returns `Some i` for the last occurrence of [c], or `None`. *)
val rindex_opt : bytes -> char -> int option

(** [index_from b i c] searches forward from [i] for [c], raising [Not_found] if absent. *)
val index_from : bytes -> int -> char -> int

(** [index_from_opt b i c] searches forward from [i] for [c], returning `None` if absent. *)
val index_from_opt : bytes -> int -> char -> int option

(** [rindex_from b i c] searches backward from [i] for [c], raising [Not_found] if absent. *)
val rindex_from : bytes -> int -> char -> int

(** [rindex_from_opt b i c] searches backward from [i] for [c], returning `None` if absent. *)
val rindex_from_opt : bytes -> int -> char -> int option

(** [contains b c] returns [true] iff [c] occurs in [b]. *)
val contains : bytes -> char -> bool

(** [contains_from b i c] returns [true] iff [c] occurs in `b[i .. length b - 1]`. *)
val contains_from : bytes -> int -> char -> bool

(** [rcontains_from b i c] returns [true] iff [c] occurs in `b[0 .. i]`. *)
val rcontains_from : bytes -> int -> char -> bool

(** Returns a copy of [b] with ASCII `'a'..'z'` mapped to `'A'..'Z'`. *)
val uppercase_ascii : bytes -> bytes

(** Returns a copy of [b] with ASCII `'A'..'Z'` mapped to `'a'..'z'`. *)
val lowercase_ascii : bytes -> bytes

(** Returns a copy of [b] with index [0] uppercased if ASCII. *)
val capitalize_ascii : bytes -> bytes

(** Returns a copy of [b] with index [0] lowercased if ASCII. *)
val uncapitalize_ascii : bytes -> bytes

(** Lexicographical unsigned-byte comparison on [bytes]. *)
val compare : t -> t -> int

(** Byte-for-byte equality on [bytes]. *)
val equal : t -> t -> bool

(** [starts_with ~prefix b] returns [true] iff [prefix] is a byte prefix of [b]. *)
val starts_with : prefix:bytes -> bytes -> bool

(** [ends_with ~suffix b] returns [true] iff [suffix] is a byte suffix of [b]. *)
val ends_with : suffix:bytes -> bytes -> bool

(** Decodes one UTF-8 scalar value starting at byte [i] in [b] according to RFC 3629. *)
val get_utf_8_uchar : bytes -> int -> utf_decode

(** Encodes [u] as UTF-8 starting at [i] in [b], returning written byte count (`1..4`, or `0` if insufficient space). *)
val set_utf_8_uchar : bytes -> int -> uchar -> int

(** Returns [true] iff all of [b] is well-formed UTF-8. *)
val is_valid_utf_8 : bytes -> bool

(** Decodes one UTF-16LE scalar value starting at byte [i] in [b]. *)
val get_utf_16le_uchar : bytes -> int -> utf_decode

(** Encodes [u] as UTF-16LE starting at [i] in [b], returning written byte count (`2` or `4`, or `0` if insufficient space). *)
val set_utf_16le_uchar : bytes -> int -> uchar -> int

(** Returns [true] iff all of [b] is well-formed UTF-16LE. *)
val is_valid_utf_16le : bytes -> bool

(** Decodes one UTF-16BE scalar value starting at byte [i] in [b]. *)
val get_utf_16be_uchar : bytes -> int -> utf_decode

(** Encodes [u] as UTF-16BE starting at [i] in [b], returning written byte count (`2` or `4`, or `0` if insufficient space). *)
val set_utf_16be_uchar : bytes -> int -> uchar -> int

(** Returns [true] iff all of [b] is well-formed UTF-16BE. *)
val is_valid_utf_16be : bytes -> bool

(** Reads unsigned 8-bit integer `[0..255]` at [i]. *)
val get_uint8 : bytes -> int -> int

(** Reads signed 8-bit integer `[-128..127]` at [i]. *)
val get_int8 : bytes -> int -> int

(** Reads unsigned 16-bit native-endian integer at [i]. *)
val get_uint16_ne : bytes -> int -> int

(** Reads unsigned 16-bit big-endian integer at [i]. *)
val get_uint16_be : bytes -> int -> int

(** Reads unsigned 16-bit little-endian integer at [i]. *)
val get_uint16_le : bytes -> int -> int

(** Reads signed 16-bit native-endian integer at [i]. *)
val get_int16_ne : bytes -> int -> int

(** Reads signed 16-bit big-endian integer at [i]. *)
val get_int16_be : bytes -> int -> int

(** Reads signed 16-bit little-endian integer at [i]. *)
val get_int16_le : bytes -> int -> int

(** Reads 32-bit native-endian integer at [i]. *)
val get_int32_ne : bytes -> int -> int32

(** Reads 32-bit big-endian integer at [i]. *)
val get_int32_be : bytes -> int -> int32

(** Reads 32-bit little-endian integer at [i]. *)
val get_int32_le : bytes -> int -> int32

(** Reads 64-bit native-endian integer at [i]. *)
val get_int64_ne : bytes -> int -> int64

(** Reads 64-bit big-endian integer at [i]. *)
val get_int64_be : bytes -> int -> int64

(** Reads 64-bit little-endian integer at [i]. *)
val get_int64_le : bytes -> int -> int64

(** Writes low 8 bits of [v] at [i]. *)
val set_uint8 : bytes -> int -> int -> unit

(** Writes low 8 bits of [v] at [i]. *)
val set_int8 : bytes -> int -> int -> unit

(** Writes 16-bit native-endian integer [v] at [i]. *)
val set_uint16_ne : bytes -> int -> int -> unit

(** Writes 16-bit big-endian integer [v] at [i]. *)
val set_uint16_be : bytes -> int -> int -> unit

(** Writes 16-bit little-endian integer [v] at [i]. *)
val set_uint16_le : bytes -> int -> int -> unit

(** Writes signed 16-bit native-endian integer [v] at [i]. *)
val set_int16_ne : bytes -> int -> int -> unit

(** Writes signed 16-bit big-endian integer [v] at [i]. *)
val set_int16_be : bytes -> int -> int -> unit

(** Writes signed 16-bit little-endian integer [v] at [i]. *)
val set_int16_le : bytes -> int -> int -> unit

(** Writes 32-bit native-endian integer [v] at [i]. *)
val set_int32_ne : bytes -> int -> int32 -> unit

(** Writes 32-bit big-endian integer [v] at [i]. *)
val set_int32_be : bytes -> int -> int32 -> unit

(** Writes 32-bit little-endian integer [v] at [i]. *)
val set_int32_le : bytes -> int -> int32 -> unit

(** Writes 64-bit native-endian integer [v] at [i]. *)
val set_int64_ne : bytes -> int -> int64 -> unit

(** Writes 64-bit big-endian integer [v] at [i]. *)
val set_int64_be : bytes -> int -> int64 -> unit

(** Writes 64-bit little-endian integer [v] at [i]. *)
val set_int64_le : bytes -> int -> int64 -> unit

(** Zero-copy ownership transfer from [bytes] to [string] when caller guarantees no further mutation. *)
val unsafe_to_string : bytes -> string

(** Zero-copy ownership transfer from [string] to [bytes] when caller guarantees exclusive ownership. *)
val unsafe_of_string : string -> bytes

(** Unchecked byte read at [i]. *)
val unsafe_get : bytes -> int -> char

(** Unchecked byte write at [i]. *)
val unsafe_set : bytes -> int -> char -> unit

(** Unchecked fill on `[pos .. pos + len)`. *)
val unsafe_fill : bytes -> int -> int -> char -> unit

(** Unchecked byte-to-byte blit. *)
val unsafe_blit : bytes -> int -> bytes -> int -> int -> unit

(** Unchecked string-to-bytes blit. *)
val unsafe_blit_string : string -> int -> bytes -> int -> int -> unit

(** [to_seq b] returns a lazy sequence reading live bytes of [b] from index [0] upward. *)
val to_seq : bytes -> char Stdlib.Seq_base.t

(** [to_seqi b] returns a lazy sequence of [(index, char)] pairs reading [b] live. *)
val to_seqi : bytes -> (int * char) Stdlib.Seq_base.t

(** [of_seq s] materializes lazy character sequence [s] into a fresh [bytes] buffer. *)
val of_seq : char Stdlib.Seq_base.t -> bytes
