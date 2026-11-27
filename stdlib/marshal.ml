(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Marshal] — delegating to [OSEC-2026-23]
    bounds-checked [olang-rt] serialization/deserialization primitives with pre-flight slice checks. *)

(** Flags controlling sharing, closure code pointers, 32-bit compatibility, and compression. *)
type extern_flags =
  | No_sharing
  | Closures
  | Compat_32
  | Compression

(** Fixed 20-byte size of an intranet/64-bit binary marshal header (`4`B magic + `16`B sizes). *)
let header_size : int = 20

(** Maximum signed 63-bit OCaml integer (`(1 lsl 62) - 1`) used for overflow-checked frame math. *)
let max_frame_int : int = -1 lsr 1

(** Serializes [v] to output channel [oc] in [olang-rt].
    @param oc Destination channel.
    @param v Value to serialize.
    @param flags Marshaling mode flags. *)
external to_channel :
  Stdlib.out_channel -> 'a -> extern_flags list -> unit = "caml_output_value"

(** Serializes [v] into a freshly allocated [bytes] buffer in [olang-rt].
    @param v Value to serialize.
    @param flags Marshaling mode flags.
    @return Serialized [bytes]. *)
external to_bytes : 'a -> extern_flags list -> bytes = "caml_output_value_to_bytes"

(** Serializes [v] into an immutable [string] in [olang-rt].
    @param v Value to serialize.
    @param flags Marshaling mode flags.
    @return Serialized [string]. *)
external to_string : 'a -> extern_flags list -> string = "caml_output_value_to_string"

(** Serializes [v] directly into validated slice [buff[ofs .. ofs + len - 1]].
    @param buff Destination [bytes].
    @param ofs Validated start offset.
    @param len Validated slice capacity.
    @param v Value to serialize.
    @param flags Marshaling mode flags.
    @return Bytes written. *)
external to_buffer_unsafe :
  bytes -> int -> int -> 'a -> extern_flags list -> int = "caml_output_value_to_buffer"

(** Deserializes one frame from [ic] using [OSEC-2026-23]-hardened [olang-rt] demarshaler.
    @param ic Source input channel.
    @return Reconstructed value. *)
external from_channel : Stdlib.in_channel -> 'a = "caml_input_value"

(** Parses the payload byte length from validated 20-byte header at [buff[ofs]].
    @param buff Source [bytes] buffer.
    @param ofs Validated start offset.
    @return Non-negative payload size in bytes. *)
external data_size_unsafe : bytes -> int -> int = "caml_marshal_data_size"

(** Deserializes a value from validated slice [buff[ofs .. ofs + total - 1]] (`OSEC-2026-23`).
    @param buff Source [bytes] buffer.
    @param ofs Validated start offset.
    @return Reconstructed value. *)
external from_bytes_unsafe : bytes -> int -> 'a = "caml_input_value_from_bytes"

(** Deserializes a value from validated slice [str[ofs .. ofs + total - 1]] (`OSEC-2026-23`).
    @param str Source [string].
    @param ofs Validated start offset.
    @return Reconstructed value. *)
external from_string_unsafe : string -> int -> 'a = "caml_input_value_from_string"

(** Parses the payload byte length from validated 20-byte header at [str[ofs]].
    @param str Source [string].
    @param ofs Validated start offset.
    @return Non-negative payload size in bytes. *)
external string_data_size_unsafe : string -> int -> int = "caml_marshal_string_data_size"

(** [to_buffer buff ofs len v flags] checks slice bounds before invoking [to_buffer_unsafe].
    @param buff Destination [bytes] buffer.
    @param ofs Start offset.
    @param len Slice capacity.
    @param v Value to serialize.
    @param flags Marshaling flags.
    @return Number of bytes written. *)
let to_buffer
    (buff : bytes)
    (ofs : int)
    (len : int)
    (v : 'a)
    (flags : extern_flags list) : int =
  let blen = Bytes.length buff in
  if ofs < 0 || len < 0 || ofs > blen - len then
    invalid_arg "Marshal.to_buffer: substring out of bounds"
  else
    to_buffer_unsafe buff ofs len v flags

(** [data_size buff ofs] enforces [OSEC-2026-23] header bounds and non-negative payload length.
    @param buff Source [bytes] buffer.
    @param ofs Header offset.
    @return Validated payload byte size. *)
let data_size (buff : bytes) (ofs : int) : int =
  let blen = Bytes.length buff in
  if ofs < 0 || blen < header_size || ofs > blen - header_size then
    invalid_arg "Marshal.data_size"
  else (
    let dsize = data_size_unsafe buff ofs in
    if dsize < 0 || dsize > max_frame_int - header_size then
      failwith "Marshal.data_size: malformed or overflowing frame size (OSEC-2026-23)";
    dsize)

(** [total_size buff ofs] returns overflow-checked [header_size + data_size buff ofs].
    @param buff Source [bytes] buffer.
    @param ofs Header offset.
    @return Total frame byte length. *)
let total_size (buff : bytes) (ofs : int) : int =
  header_size + data_size buff ofs

(** [from_bytes buff ofs] enforces [OSEC-2026-23] full-frame slice bounds prior to demarshaling.
    @param buff Source [bytes] buffer.
    @param ofs Header offset.
    @return Reconstructed value. *)
let from_bytes (buff : bytes) (ofs : int) : 'a =
  let blen = Bytes.length buff in
  if ofs < 0 || blen < header_size || ofs > blen - header_size then
    invalid_arg "Marshal.from_bytes"
  else (
    let dsize = data_size buff ofs in
    if dsize > blen - header_size - ofs then
      invalid_arg "Marshal.from_bytes: truncated frame payload (OSEC-2026-23)"
    else
      from_bytes_unsafe buff ofs)

(** [from_string str ofs] enforces [OSEC-2026-23] full-frame slice bounds prior to demarshaling.
    @param str Source [string].
    @param ofs Header offset.
    @return Reconstructed value. *)
let from_string (str : string) (ofs : int) : 'a =
  let slen = String.length str in
  if ofs < 0 || slen < header_size || ofs > slen - header_size then
    invalid_arg "Marshal.from_string"
  else (
    let dsize = string_data_size_unsafe str ofs in
    if dsize < 0 || dsize > max_frame_int - header_size then
      failwith "Marshal.from_string: malformed or overflowing frame size (OSEC-2026-23)";
    if dsize > slen - header_size - ofs then
      invalid_arg "Marshal.from_string: truncated frame payload (OSEC-2026-23)"
    else
      from_string_unsafe str ofs)
