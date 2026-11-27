(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Marshal] — binary value serialization and
    OCaml 5.5.2 [OSEC-2026-23] bounds-hardened deserialization. *)

(** Flags controlling sharing, closure code pointers, 32-bit compatibility, and compression. *)
type extern_flags =
  | No_sharing
  | Closures
  | Compat_32
  | Compression

(** [to_channel oc v flags] serializes [v] in binary format and writes it to [oc].
    @param oc Destination output channel.
    @param v OCaml value to serialize.
    @param flags Marshaling mode flags. *)
val to_channel : Stdlib.out_channel -> 'a -> extern_flags list -> unit

(** [to_bytes v flags] serializes [v] into a freshly allocated mutable [bytes] buffer.
    @param v OCaml value to serialize.
    @param flags Marshaling mode flags.
    @return Newly allocated [bytes] containing header and payload. *)
val to_bytes : 'a -> extern_flags list -> bytes

(** [to_string v flags] serializes [v] into an immutable [string].
    @param v OCaml value to serialize.
    @param flags Marshaling mode flags.
    @return Serialized binary string. *)
val to_string : 'a -> extern_flags list -> string

(** [to_buffer buff ofs len v flags] serializes [v] directly into [buff[ofs .. ofs + len - 1]].
    @param buff Destination mutable byte buffer.
    @param ofs Starting byte offset in [buff].
    @param len Maximum available byte capacity in [buff] starting at [ofs].
    @param v OCaml value to serialize.
    @param flags Marshaling mode flags.
    @return Number of bytes written into [buff].
    @raise Invalid_argument if [ofs] and [len] do not designate a valid slice of [buff].
    @raise Failure if [len] is too small to hold the serialized representation. *)
val to_buffer : bytes -> int -> int -> 'a -> extern_flags list -> int

(** [from_channel ic] reads and deserializes one value from [ic] using [OSEC-2026-23]-hardened
    header, [wosize], and back-reference validation in [olang-rt].
    @param ic Source input channel.
    @return Reconstructed value (unsafe if read at an incompatible static type ['a]).
    @raise End_of_file if [ic] reaches EOF before a complete frame.
    @raise Failure if the input header or payload violates [OSEC-2026-23] bounds invariants. *)
val from_channel : Stdlib.in_channel -> 'a

(** [from_bytes buff ofs] deserializes a value starting at [buff[ofs]] after validating full
    header and payload slice bounds (`OSEC-2026-23`).
    @param buff Source byte buffer.
    @param ofs Starting byte offset of the marshal header in [buff].
    @return Reconstructed value at type ['a].
    @raise Invalid_argument if [ofs] or the declared payload exceeds [Bytes.length buff].
    @raise Failure if the header magic or payload violates [OSEC-2026-23] invariants. *)
val from_bytes : bytes -> int -> 'a

(** [from_string str ofs] deserializes a value starting at [str.[ofs]] after validating full
    header and payload slice bounds (`OSEC-2026-23`).
    @param str Source binary string.
    @param ofs Starting byte offset of the marshal header in [str].
    @return Reconstructed value at type ['a].
    @raise Invalid_argument if [ofs] or the declared payload exceeds [String.length str].
    @raise Failure if the header magic or payload violates [OSEC-2026-23] invariants. *)
val from_string : string -> int -> 'a

(** Fixed byte size (`20`) of the binary marshal frame header inspectable via [data_size]. *)
val header_size : int

(** [data_size buff ofs] parses the 20-byte frame header at [buff[ofs]] and returns the declared
    payload byte length following the header (`OSEC-2026-23` non-negative overflow-checked).
    @param buff Buffer containing at least [header_size] bytes from [ofs].
    @param ofs Starting byte offset of the header.
    @return Non-negative payload byte size excluding [header_size].
    @raise Invalid_argument if fewer than [header_size] bytes remain at [ofs].
    @raise Failure if the magic number or payload size in the header is malformed. *)
val data_size : bytes -> int -> int

(** [total_size buff ofs] returns [header_size + data_size buff ofs] with overflow checking.
    @param buff Buffer containing at least [header_size] bytes from [ofs].
    @param ofs Starting byte offset of the header.
    @return Total frame byte length (`header_size + payload`). *)
val total_size : bytes -> int -> int
