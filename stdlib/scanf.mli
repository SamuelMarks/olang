(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Scanf] — buffered lookahead input
    streams ([Scanning.in_channel]) and format-directed lexical scanners. *)

(** Buffered character lookahead streams powering [bscanf], [sscanf], and [scanf]. *)
module rec Scanning : sig
  (** Stateful one-character lookahead scanning buffer. *)
  type in_channel = [ `Scanf_in_channel of bytes ]

  (** Deprecated alias for [in_channel]. *)
  type scanbuf = in_channel

  (** Shared scanning buffer reading from standard input (`stdin`). *)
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

  (** [from_file fname] alias for [open_in fname]. *)
  val from_file : file_name -> in_channel

  (** [from_file_bin fname] alias for [open_in_bin fname]. *)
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

  (** [from_channel ic] wraps an existing [Stdlib.in_channel] in a scanning buffer without taking
      close ownership unless [close_in] is explicitly invoked.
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

(** Type of format-directed scanners accepting a [format6] and receiver function ['a] to yield ['d]. *)
type ('a, 'b, 'c, 'd) scanner =
  (('a -> Scanning.in_channel -> 'b -> 'c -> ('a -> 'd) -> 'd -> unit) option * string list)
  * string ->
  'c

(** Type of non-raising optional scanners returning [Some res] on match or [None] on failure/EOF. *)
type ('a, 'b, 'c, 'd) scanner_opt =
  (('a -> Scanning.in_channel -> 'b -> 'c -> ('a -> 'd option) -> 'd -> unit) option * string list)
  * string ->
  'c

(** Raised when input characters fail to match a conversion or literal in a [Scanf] format string. *)
exception Scan_failure of string

(** [bscanf ib fmt receiver] scans tokens from [ib] according to [fmt] and passes them to [receiver].
    @param ib Source scanning buffer.
    @return Scanner consuming [fmt] and [receiver].
    @raise Scan_failure on lexical/type mismatch.
    @raise End_of_file on premature end of input. *)
val bscanf : Scanning.in_channel -> ('a, 'b, 'c, 'd) scanner

(** [sscanf s fmt receiver] scans tokens from string [s] according to [fmt].
    @param s Input string to parse.
    @return Scanner consuming [fmt] and [receiver]. *)
val sscanf : string -> ('a, 'b, 'c, 'd) scanner

(** [scanf fmt receiver] scans tokens from [Scanning.stdin] according to [fmt]. *)
val scanf : ('a, 'b, 'c, 'd) scanner

(** [kscanf ib ef fmt receiver] scans from [ib], invoking error handler [ef ib exn] if scanning
    raises [Scan_failure], [Failure], [End_of_file], or [Invalid_argument].
    @param ib Source scanning buffer.
    @param ef Error recovery continuation.
    @return Scanner consuming [fmt] and [receiver]. *)
val kscanf :
  Scanning.in_channel ->
  (Scanning.in_channel -> exn -> 'd) ->
  ('a, 'b, 'c, 'd) scanner

(** [ksscanf s ef fmt receiver] scans string [s] with error handler [ef].
    @param s Source input string.
    @param ef Error recovery continuation.
    @return Scanner consuming [fmt] and [receiver]. *)
val ksscanf :
  string ->
  (Scanning.in_channel -> exn -> 'd) ->
  ('a, 'b, 'c, 'd) scanner

(** [bscanf_opt ib fmt receiver] scans [ib], returning [Some v] on success or [None] on scan failure. *)
val bscanf_opt : Scanning.in_channel -> ('a, 'b, 'c, 'd option) scanner_opt

(** [sscanf_opt s fmt receiver] scans string [s], returning [Some v] or [None]. *)
val sscanf_opt : string -> ('a, 'b, 'c, 'd option) scanner_opt

(** [scanf_opt fmt receiver] scans [Scanning.stdin], returning [Some v] or [None]. *)
val scanf_opt : ('a, 'b, 'c, 'd option) scanner_opt

(** [unescaped s] decodes OCaml backslash escape sequences (`LF`, `CR`, `TAB`, `BS`, backslash,
    quotes, decimal `ddd`, hex `xhh`, and octal `oNNN`) inside [s].
    @param s Escaped string content.
    @return Decoded string.
    @raise Scan_failure if [s] contains a malformed escape sequence. *)
val unescaped : string -> string
