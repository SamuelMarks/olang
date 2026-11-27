(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Digest] — message digests
    providing RFC 1321 [MD5] and RFC 7693 [BLAKE128] / [BLAKE256] / [BLAKE512]
    over strings, byte slices, files, channels, and hexadecimal encodings. *)

(** Shared signature implemented by {!MD5}, {!BLAKE128}, {!BLAKE256}, and {!BLAKE512}. *)
module type S = sig
  (** Binary digest represented as a raw byte [string] of length {!hash_length}. *)
  type t = string

  (** Exact binary digest length in bytes ([16], [32], or [64]). *)
  val hash_length : int

  (** Lexicographic byte comparison of two digests.
      @param d1 First digest.
      @param d2 Second digest.
      @return Negative, zero, or positive ordering integer. *)
  val compare : t -> t -> int

  (** Constant-length byte equality test of two digests.
      @param d1 First digest.
      @param d2 Second digest.
      @return [true] iff [d1] and [d2] are byte-for-byte identical. *)
  val equal : t -> t -> bool

  (** Computes the digest of string [s].
      @param s Input string.
      @return Binary digest of length {!hash_length}. *)
  val string : string -> t

  (** Computes the digest of mutable byte sequence [b].
      @param b Input [bytes].
      @return Binary digest of length {!hash_length}. *)
  val bytes : bytes -> t

  (** Computes the digest of substring [s.(ofs .. ofs + len - 1)].
      @param s Input string.
      @param ofs Start offset (>= 0).
      @param len Byte count (>= 0).
      @return Binary digest.
      @raise Invalid_argument if [ofs] and [len] are out of bounds. *)
  val substring : string -> int -> int -> t

  (** Computes the digest of byte slice [b.(ofs .. ofs + len - 1)].
      @param b Input [bytes].
      @param ofs Start offset (>= 0).
      @param len Byte count (>= 0).
      @return Binary digest.
      @raise Invalid_argument if [ofs] and [len] are out of bounds. *)
  val subbytes : bytes -> int -> int -> t

  (** Computes the digest of [len] bytes read from [ic], or reads until EOF when [len < 0].
      @param ic Input channel.
      @param len Exact byte count (>= 0), or negative to hash until EOF.
      @return Binary digest.
      @raise End_of_file if [len >= 0] and [ic] hits EOF early. *)
  val channel : Stdlib.in_channel -> int -> t

  (** Opens binary file [filename], hashes its entire contents, and closes it.
      @param filename Path to file.
      @return Binary digest. *)
  val file : string -> t

  (** Writes raw binary digest [d] ([hash_length] bytes) to [oc].
      @param oc Output channel.
      @param d Binary digest. *)
  val output : Stdlib.out_channel -> t -> unit

  (** Reads a raw binary digest ([hash_length] bytes) from [ic].
      @param ic Input channel.
      @return Binary digest.
      @raise End_of_file if fewer than {!hash_length} bytes remain. *)
  val input : Stdlib.in_channel -> t

  (** Formats binary digest [d] as a lowercase hexadecimal string of length [2 * hash_length].
      @param d Binary digest of length {!hash_length}.
      @return Lowercase hex string.
      @raise Invalid_argument if [String.length d <> hash_length]. *)
  val to_hex : t -> string

  (** Parses a hexadecimal string of length [2 * hash_length] (case-insensitive) into a binary digest.
      @param hex Hexadecimal digest string.
      @return Binary digest of length {!hash_length}.
      @raise Invalid_argument if [hex] has wrong length or non-hex characters. *)
  val of_hex : string -> t

  (** Alias for {!of_hex}.
      @param hex Hexadecimal digest string.
      @return Binary digest of length {!hash_length}. *)
  val from_hex : string -> t
end

(** Clean-room RFC 1321 128-bit (16-byte) MD5 digest module. *)
module MD5 : S

(** Clean-room RFC 7693 128-bit (16-byte) BLAKE2b-128 digest module (OCaml 5.2+). *)
module BLAKE128 : S

(** Clean-room RFC 7693 256-bit (32-byte) BLAKE2b-256 digest module (OCaml 5.2+). *)
module BLAKE256 : S

(** Clean-room RFC 7693 512-bit (64-byte) BLAKE2b-512 digest module (OCaml 5.2+). *)
module BLAKE512 : S

(** Default 16-byte MD5 digest type alias. *)
type t = MD5.t

(** Compares two 16-byte MD5 digests lexicographically.
    @param d1 First MD5 digest.
    @param d2 Second MD5 digest.
    @return Signed ordering integer. *)
val compare : t -> t -> int

(** Tests equality of two 16-byte MD5 digests.
    @param d1 First MD5 digest.
    @param d2 Second MD5 digest.
    @return [true] iff [d1] and [d2] match byte-for-byte. *)
val equal : t -> t -> bool

(** Computes the 16-byte MD5 digest of [s].
    @param s Input string.
    @return 16-byte binary MD5 digest. *)
val string : string -> t

(** Computes the 16-byte MD5 digest of [b].
    @param b Input byte sequence.
    @return 16-byte binary MD5 digest. *)
val bytes : bytes -> t

(** Computes the 16-byte MD5 digest of [s.(ofs .. ofs + len - 1)].
    @param s Source string.
    @param ofs Start byte offset (>= 0).
    @param len Slice byte length (>= 0).
    @return 16-byte binary MD5 digest.
    @raise Invalid_argument if [ofs] and [len] are out of bounds. *)
val substring : string -> int -> int -> t

(** Computes the 16-byte MD5 digest of [b.(ofs .. ofs + len - 1)].
    @param b Source byte sequence.
    @param ofs Start byte offset (>= 0).
    @param len Slice byte length (>= 0).
    @return 16-byte binary MD5 digest.
    @raise Invalid_argument if [ofs] and [len] are out of bounds. *)
val subbytes : bytes -> int -> int -> t

(** Computes the 16-byte MD5 digest of [len] bytes (or until EOF if [len < 0]) from [ic].
    @param ic Binary input channel.
    @param len Exact byte count (>= 0) or negative sentinel to read until EOF.
    @return 16-byte binary MD5 digest.
    @raise End_of_file if [len >= 0] and EOF is encountered early. *)
val channel : Stdlib.in_channel -> int -> t

(** Computes the 16-byte MD5 digest of file [filename].
    @param filename Path to input file.
    @return 16-byte binary MD5 digest. *)
val file : string -> t

(** Writes a 16-byte MD5 digest [d] to [oc].
    @param oc Target output channel.
    @param d 16-byte binary MD5 digest. *)
val output : Stdlib.out_channel -> t -> unit

(** Reads a raw 16-byte MD5 digest from [ic].
    @param ic Binary input channel.
    @return 16-byte binary MD5 digest.
    @raise End_of_file if fewer than 16 bytes remain. *)
val input : Stdlib.in_channel -> t

(** Formats a 16-byte MD5 digest as 32 lowercase hex characters.
    @param d 16-byte binary MD5 digest.
    @return 32-character lowercase hexadecimal string.
    @raise Invalid_argument if [String.length d <> 16]. *)
val to_hex : t -> string

(** Decodes 32 hex characters into a 16-byte MD5 digest.
    @param hex 32-character hexadecimal digest string.
    @return 16-byte binary MD5 digest.
    @raise Invalid_argument if [hex] is malformed. *)
val of_hex : string -> t

(** Alias for {!of_hex}.
    @param hex 32-character hexadecimal digest string.
    @return 16-byte binary MD5 digest. *)
val from_hex : string -> t
