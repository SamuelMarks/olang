(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Scanf] — buffered lookahead input
    streams ([Scanning.in_channel]), typed GADT format-directed lexical scanners, custom `%r`
    readers, `%n`/`%l`/`%N`/`%L` counters, `%(...%)` dynamic format replacement, and
    {!format_from_string}. *)

(** Buffered character lookahead streams powering [bscanf], [sscanf], and [scanf]. *)
module rec Scanning : sig
  (** Stateful one-character lookahead scanning buffer. *)
  type in_channel

  (** Deprecated alias for [in_channel]. *)
  type scanbuf = in_channel

  (** Shared scanning buffer reading from {!Stdlib.stdin}. *)
  val stdin : in_channel

  (** Operating-system file path alias. *)
  type file_name = string

  (** [open_in fname] opens [fname] in text mode wrapped in a fresh scanning buffer.
      @param fname Path to input file.
      @return Buffered [in_channel]. *)
  val open_in : file_name -> in_channel

  (** [open_in_bin fname] opens [fname] in binary mode wrapped in a fresh scanning buffer.
      @param fname Path to input file.
      @return Buffered binary [in_channel]. *)
  val open_in_bin : file_name -> in_channel

  (** [close_in ib] closes any underlying OS file descriptor owned by [ib].
      @param ib Scanning buffer to close. *)
  val close_in : in_channel -> unit

  (** [from_file fname] alias for [open_in fname].
      @param fname Path to input file.
      @return Buffered [in_channel]. *)
  val from_file : file_name -> in_channel

  (** [from_file_bin fname] alias for [open_in_bin fname].
      @param fname Path to input file.
      @return Buffered binary [in_channel]. *)
  val from_file_bin : file_name -> in_channel

  (** [from_string s] constructs an in-memory scanning buffer reading characters of [s].
      @param s Input string to scan.
      @return In-memory [in_channel]. *)
  val from_string : string -> in_channel

  (** [from_function next_char] constructs a scanning buffer pulling characters from [next_char ()]
      until it raises [End_of_file].
      @param next_char Producer callback returning the next character or raising [End_of_file].
      @return Function-backed [in_channel]. *)
  val from_function : (unit -> char) -> in_channel

  (** [from_channel ic] wraps an existing [Stdlib.in_channel] in a scanning buffer.
      @param ic Underlying standard input channel.
      @return Channel-backed [in_channel]. *)
  val from_channel : Stdlib.in_channel -> in_channel

  (** [end_of_input ib] peeks ahead without consuming characters to report whether [ib] is at EOF.
      @param ib Scanning buffer to inspect.
      @return [true] if no further characters remain, [false] otherwise. *)
  val end_of_input : in_channel -> bool

  (** [beginning_of_input ib] reports whether zero characters have been read from [ib] so far.
      @param ib Scanning buffer to inspect.
      @return [true] before the first character is read, [false] afterwards. *)
  val beginning_of_input : in_channel -> bool

  (** [name_of_input ib] returns a human-readable description of [ib]'s source.
      @param ib Scanning buffer.
      @return Source name (`"unnamed character string"`, filename, etc.). *)
  val name_of_input : in_channel -> string
end

(** Type of format-directed scanners accepting a {!CamlinternalFormatBasics.format6} and receiver ['a]. *)
type ('a, 'b, 'c, 'd) scanner =
  ('a, Scanning.in_channel, 'b, 'c, 'a -> 'd, 'd) CamlinternalFormatBasics.format6 -> 'c

(** Type of non-raising optional scanners returning [Some res] on match or [None] on failure/EOF. *)
type ('a, 'b, 'c, 'd) scanner_opt =
  ('a, Scanning.in_channel, 'b, 'c, 'a -> 'd option, 'd) CamlinternalFormatBasics.format6 -> 'c

(** Raised when input characters fail to match a conversion or literal in a [Scanf] format string. *)
exception Scan_failure of string

(** [bscanf ib fmt receiver] scans tokens from [ib] according to [fmt] and passes them to [receiver].
    @param ib Source scanning buffer.
    @return Scanner consuming [fmt], any `%r` readers, and [receiver]. *)
val bscanf : Scanning.in_channel -> ('a, 'b, 'c, 'd) scanner

(** [sscanf s fmt receiver] scans tokens from string [s] according to [fmt].
    @param s Input string to parse.
    @return Scanner consuming [fmt], any `%r` readers, and [receiver]. *)
val sscanf : string -> ('a, 'b, 'c, 'd) scanner

(** [scanf fmt receiver] scans tokens from {!Scanning.stdin} according to [fmt].
    @param fmt Typed format specification.
    @return Curried `%r` reader and receiver consumer. *)
val scanf : ('a, 'b, 'c, 'd) scanner

(** [kscanf ib ef fmt receiver] scans from [ib], invoking error handler [ef ib exn] if scanning
    raises {!Scan_failure}, [Failure], [End_of_file], or [Invalid_argument].
    @param ib Source scanning buffer.
    @param ef Error recovery continuation.
    @return Scanner consuming [fmt], any `%r` readers, and [receiver]. *)
val kscanf :
  Scanning.in_channel ->
  (Scanning.in_channel -> exn -> 'd) ->
  ('a, 'b, 'c, 'd) scanner

(** [ksscanf s ef fmt receiver] scans string [s] with error handler [ef].
    @param s Source input string.
    @param ef Error recovery continuation.
    @return Scanner consuming [fmt], any `%r` readers, and [receiver]. *)
val ksscanf :
  string ->
  (Scanning.in_channel -> exn -> 'd) ->
  ('a, 'b, 'c, 'd) scanner

(** [bscanf_opt ib fmt receiver] scans [ib], returning [Some v] on success or [None] on scan failure.
    @param ib Source scanning buffer.
    @return Optional scanner consuming [fmt], any `%r` readers, and [receiver]. *)
val bscanf_opt : Scanning.in_channel -> ('a, 'b, 'c, 'd option) scanner_opt

(** [sscanf_opt s fmt receiver] scans string [s], returning [Some v] or [None].
    @param s Input string to parse.
    @return Optional scanner consuming [fmt], any `%r` readers, and [receiver]. *)
val sscanf_opt : string -> ('a, 'b, 'c, 'd option) scanner_opt

(** [scanf_opt fmt receiver] scans {!Scanning.stdin}, returning [Some v] or [None].
    @param fmt Typed format specification.
    @return Curried `%r` reader and receiver consumer returning ['d option]. *)
val scanf_opt : ('a, 'b, 'c, 'd option) scanner_opt

(** [format_from_string str fmt] parses runtime format string [str] and validates that its
    conversions match the static {!CamlinternalFormatBasics.format6} witness [fmt], raising
    {!Scan_failure} on syntax or type mismatch.
    @param str Runtime format specification string.
    @param fmt Static format witness providing the expected type signature.
    @return Validated {!CamlinternalFormatBasics.format6} value. *)
val format_from_string :
  string ->
  ('a, 'b, 'c, 'd, 'e, 'f) CamlinternalFormatBasics.format6 ->
  ('a, 'b, 'c, 'd, 'e, 'f) CamlinternalFormatBasics.format6

(** [unescaped s] decodes OCaml backslash escape sequences inside [s].
    @param s Escaped string content.
    @return Decoded string. *)
val unescaped : string -> string
