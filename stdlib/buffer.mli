(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Buffer] — extensible
    amortized-doubling mutable byte buffers with UTF-8/UTF-16 encoders and
    little/big/native-endian binary integer writers. *)

(** Mutable extensible byte buffer. *)
type t = [ `Buffer_handle of bytes ]

(** Allocates an empty extensible buffer with initial internal capacity [n]
    (clamped to [>= 1]).
    @param n Requested initial byte capacity.
    @return Fresh empty buffer. *)
val create : int -> t

(** Returns a fresh immutable [string] copy of the bytes accumulated in [b].
    @param b Source buffer.
    @return Accumulated string contents. *)
val contents : t -> string

(** Returns a fresh mutable [bytes] copy of the bytes accumulated in [b].
    @param b Source buffer.
    @return Accumulated byte sequence copy. *)
val to_bytes : t -> bytes

(** Extracts substring [b.(ofs .. ofs + len - 1)] as a fresh [string].
    @param b Source buffer.
    @param ofs Byte offset (>= 0).
    @param len Substring byte length (>= 0).
    @return Extracted string slice.
    @raise Invalid_argument if [ofs < 0 || len < 0 || ofs + len > length b]. *)
val sub : t -> int -> int -> string

(** Copies [len] bytes from [src] starting at [srcoff] into [dst] starting at [dstoff].
    @param src Source buffer.
    @param srcoff Source byte offset.
    @param dst Destination [bytes].
    @param dstoff Destination byte offset.
    @param len Byte count.
    @raise Invalid_argument if either range is out of bounds. *)
val blit : t -> int -> bytes -> int -> int -> unit

(** Returns byte [n] of buffer [b] as a [char].
    @param b Source buffer.
    @param n Zero-based byte offset.
    @return Character at [n].
    @raise Invalid_argument if [n < 0 || n >= length b]. *)
val nth : t -> int -> char

(** Returns the number of bytes currently stored in [b].
    @param b Source buffer.
    @return Current byte length (>= 0). *)
val length : t -> int

(** Empties [b] by setting its write position to [0] while keeping internal storage.
    @param b Target buffer. *)
val clear : t -> unit

(** Empties [b] and shrinks its internal storage back to its initial size.
    @param b Target buffer. *)
val reset : t -> unit

(** Appends character [c] to [b] in amortized [O(1)] time.
    @param b Target buffer.
    @param c Character to append. *)
val add_char : t -> char -> unit

(** Appends the 1-to-4-byte UTF-8 encoding of Unicode scalar [u] to [b].
    @param b Target buffer.
    @param u Unicode scalar value. *)
val add_utf_8_uchar : t -> int -> unit

(** Appends the UTF-16LE encoding (2 or 4 bytes) of Unicode scalar [u] to [b].
    @param b Target buffer.
    @param u Unicode scalar value. *)
val add_utf_16le_uchar : t -> int -> unit

(** Appends the UTF-16BE encoding (2 or 4 bytes) of Unicode scalar [u] to [b].
    @param b Target buffer.
    @param u Unicode scalar value. *)
val add_utf_16be_uchar : t -> int -> unit

(** Appends [s] to [b].
    @param b Target buffer.
    @param s String to append. *)
val add_string : t -> string -> unit

(** Appends [s] to [b].
    @param b Target buffer.
    @param s Byte sequence to append. *)
val add_bytes : t -> bytes -> unit

(** Appends [len] bytes of [s] starting at [ofs] onto [b].
    @param b Target buffer.
    @param s Source string.
    @param ofs Start offset in [s].
    @param len Byte count.
    @raise Invalid_argument if [ofs] and [len] do not denote a valid slice of [s]. *)
val add_substring : t -> string -> int -> int -> unit

(** Appends [len] bytes of [s] starting at [ofs] onto [b].
    @param b Target buffer.
    @param s Source [bytes].
    @param ofs Start offset in [s].
    @param len Byte count.
    @raise Invalid_argument if [ofs] and [len] do not denote a valid slice of [s]. *)
val add_subbytes : t -> bytes -> int -> int -> unit

(** Appends [s] to [b], expanding [$ident], [$(ident)], and [${ident}] patterns via [f].
    @param b Target buffer.
    @param f Variable lookup mapping identifier string to replacement text.
    @param s Template string.
    @raise Not_found if an unclosed parenthesized/braced variable or trailing [$] occurs. *)
val add_substitute : t -> (string -> string) -> string -> unit

(** Appends the current contents of [b2] onto [b1] (safe even when [b1 == b2]).
    @param b1 Destination buffer.
    @param b2 Source buffer. *)
val add_buffer : t -> t -> unit

(** Reads exactly [len] bytes from [ic] and appends them to [b].
    @param b Target buffer.
    @param ic Source input channel.
    @param len Exact byte count to read (>= 0).
    @raise End_of_file if [ic] reaches EOF before [len] bytes are read.
    @raise Invalid_argument if [len < 0]. *)
val add_channel : t -> Stdlib.in_channel -> int -> unit

(** Writes the current contents of [b] to output channel [oc].
    @param oc Target output channel.
    @param b Source buffer. *)
val output_buffer : Stdlib.out_channel -> t -> unit

(** Truncates [b] to length [n].
    @param b Target buffer.
    @param n New length in [0 .. length b].
    @raise Invalid_argument if [n < 0 || n > length b]. *)
val truncate : t -> int -> unit

(** Returns a lazy sequence of characters in [b].
    @param b Source buffer.
    @return Lazy character sequence. *)
val to_seq : t -> unit -> unit -> char option

(** Returns an indexed lazy sequence of [(offset, char)] pairs in [b].
    @param b Source buffer.
    @return Indexed lazy character sequence. *)
val to_seqi : t -> unit -> unit -> (int * char) option

(** Appends every character of [s] onto [b].
    @param b Target buffer.
    @param s Source character sequence. *)
val add_seq : t -> (unit -> unit -> char option) -> unit

(** Creates a fresh buffer populated from [s].
    @param s Source character sequence.
    @return Fresh buffer. *)
val of_seq : (unit -> unit -> char option) -> t

(** Appends the low 8 unsigned bits of [x] to [b].
    @param b Target buffer.
    @param x Integer byte value. *)
val add_uint8 : t -> int -> unit

(** Appends the low 8 signed two's-complement bits of [x] to [b].
    @param b Target buffer.
    @param x Integer byte value. *)
val add_int8 : t -> int -> unit

(** Appends the low 16 bits of [x] in native-endian byte order.
    @param b Target buffer.
    @param x 16-bit integer value. *)
val add_uint16_ne : t -> int -> unit

(** Appends the low 16 bits of [x] in big-endian byte order.
    @param b Target buffer.
    @param x 16-bit integer value. *)
val add_uint16_be : t -> int -> unit

(** Appends the low 16 bits of [x] in little-endian byte order.
    @param b Target buffer.
    @param x 16-bit integer value. *)
val add_uint16_le : t -> int -> unit

(** Appends signed 16-bit [x] in native-endian byte order.
    @param b Target buffer.
    @param x Signed 16-bit integer value. *)
val add_int16_ne : t -> int -> unit

(** Appends signed 16-bit [x] in big-endian byte order.
    @param b Target buffer.
    @param x Signed 16-bit integer value. *)
val add_int16_be : t -> int -> unit

(** Appends signed 16-bit [x] in little-endian byte order.
    @param b Target buffer.
    @param x Signed 16-bit integer value. *)
val add_int16_le : t -> int -> unit

(** Appends 32-bit [x] in native-endian byte order.
    @param b Target buffer.
    @param x 32-bit integer value. *)
val add_int32_ne : t -> int32 -> unit

(** Appends 32-bit [x] in big-endian byte order.
    @param b Target buffer.
    @param x 32-bit integer value. *)
val add_int32_be : t -> int32 -> unit

(** Appends 32-bit [x] in little-endian byte order.
    @param b Target buffer.
    @param x 32-bit integer value. *)
val add_int32_le : t -> int32 -> unit

(** Appends 64-bit [x] in native-endian byte order.
    @param b Target buffer.
    @param x 64-bit integer value. *)
val add_int64_ne : t -> int64 -> unit

(** Appends 64-bit [x] in big-endian byte order.
    @param b Target buffer.
    @param x 64-bit integer value. *)
val add_int64_be : t -> int64 -> unit

(** Appends 64-bit [x] in little-endian byte order.
    @param b Target buffer.
    @param x 64-bit integer value. *)
val add_int64_le : t -> int64 -> unit
