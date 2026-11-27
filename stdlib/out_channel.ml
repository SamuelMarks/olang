(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Out_channel] — buffered output channel
    operations backed by [olang-rt] descriptor I/O primitives. *)

(** Buffered output channel handle. *)
type t = Stdlib.out_channel

(** File-opening mode flags re-exported from [Stdlib.open_flag]. *)
type open_flag = Stdlib.open_flag =
  | Open_rdonly
  | Open_wronly
  | Open_append
  | Open_creat
  | Open_trunc
  | Open_excl
  | Open_binary
  | Open_text
  | Open_nonblock

(** Opens OS file descriptor. *)
external sys_open : string -> open_flag list -> int -> int = "caml_sys_open"

(** Wraps OS file descriptor into a buffered [out_channel]. *)
external open_fd_out : int -> t = "caml_ml_open_descriptor_out"

(** Flushes buffered [out_channel]. *)
external flush : t -> unit = "caml_ml_flush"

(** Closes [out_channel] descriptor. *)
external raw_close : t -> unit = "caml_ml_close_channel"

(** Lists all open [out_channel] instances tracked by [olang-rt]. *)
external out_channels_list : unit -> t list = "caml_ml_out_channels_list"

(** Seeks [out_channel] to 64-bit position. *)
external seek : t -> int64 -> unit = "caml_ml_seek_out_64"

(** Queries 64-bit write offset of [out_channel]. *)
external pos : t -> int64 = "caml_ml_pos_out_64"

(** Queries 64-bit byte size of [out_channel]. *)
external length : t -> int64 = "caml_ml_channel_size_64"

(** Writes single character to [out_channel]. *)
external output_char : t -> char -> unit = "caml_ml_output_char"

(** Writes validated [bytes] slice to [out_channel]. *)
external raw_output_bytes : t -> bytes -> int -> int -> unit = "caml_ml_output_bytes"

(** Writes validated [string] slice to [out_channel]. *)
external raw_output_string : t -> string -> int -> int -> unit = "caml_ml_output"

(** Sets binary/text translation mode on [oc]. *)
external set_binary_mode : t -> bool -> unit = "caml_ml_set_binary_mode"

(** Queries binary/text translation mode on [oc]. *)
external is_binary_mode : t -> bool = "caml_ml_is_binary_mode"

(** Sets buffering flag on [oc]. *)
external raw_set_buffered : t -> bool -> unit = "caml_ml_set_buffered"

(** Queries buffering flag on [oc]. *)
external is_buffered : t -> bool = "caml_ml_is_buffered"

(** Tests whether [oc] is connected to a terminal (`isatty`). *)
external isatty : t -> bool = "caml_ml_isatty"

(** Standard output channel (`fd = 1`). *)
let stdout : t = open_fd_out 1

(** Standard error channel (`fd = 2`). *)
let stderr : t = open_fd_out 2

(** [open_gen flags perm path] opens [path] and wraps the descriptor in a buffered [t]. *)
let open_gen (flags : open_flag list) (perm : int) (path : string) : t =
  open_fd_out (sys_open path flags perm)

(** [open_bin path] opens/creates/truncates [path] in binary write mode (`0o666`). *)
let open_bin (path : string) : t =
  open_gen [ Open_wronly; Open_creat; Open_trunc; Open_binary ] 0o666 path

(** [open_text path] opens/creates/truncates [path] in text write mode (`0o666`). *)
let open_text (path : string) : t =
  open_gen [ Open_wronly; Open_creat; Open_trunc; Open_text ] 0o666 path

(** [close oc] flushes [oc] and closes its descriptor (ensuring descriptor close even if flush fails). *)
let close (oc : t) : unit =
  match flush oc with
  | () -> raw_close oc
  | exception exn_val ->
      (try raw_close oc with _ -> ());
      raise exn_val

(** [close_noerr oc] attempts to flush and close [oc] without raising. *)
let close_noerr (oc : t) : unit =
  (try flush oc with _ -> ());
  try raw_close oc with _ -> ()

(** Scoped helper closing [oc] on normal return or exception. *)
let with_channel (oc : t) (fn : t -> 'a) : 'a =
  match fn oc with
  | v ->
      close oc;
      v
  | exception exn_val ->
      close_noerr oc;
      raise exn_val

(** [with_open_bin path fn] runs [fn] on binary output channel for [path]. *)
let with_open_bin (path : string) (fn : t -> 'a) : 'a = with_channel (open_bin path) fn

(** [with_open_text path fn] runs [fn] on text output channel for [path]. *)
let with_open_text (path : string) (fn : t -> 'a) : 'a = with_channel (open_text path) fn

(** [with_open_gen flags perm path fn] runs [fn] on custom-opened output channel for [path]. *)
let with_open_gen (flags : open_flag list) (perm : int) (path : string) (fn : t -> 'a) : 'a =
  with_channel (open_gen flags perm path) fn

(** [flush_all ()] flushes every open output channel, ignoring individual channel errors. *)
let flush_all () : unit =
  List.iter (fun oc -> try flush oc with _ -> ()) (out_channels_list ())

(** [output_byte oc b] writes low byte `b land 0xFF` to [oc]. *)
let output_byte (oc : t) (b : int) : unit =
  output_char oc (Char.chr (b land 0xFF))

(** [output oc buf pos len] bounds-checks [buf] and writes [len] bytes. *)
let output (oc : t) (buf : bytes) (pos_ofs : int) (len : int) : unit =
  let blen = Bytes.length buf in
  if pos_ofs < 0 || len < 0 || pos_ofs > blen - len then
    invalid_arg "Out_channel.output";
  if len > 0 then raw_output_bytes oc buf pos_ofs len

(** [output_substring oc s pos len] bounds-checks [s] and writes [len] bytes. *)
let output_substring (oc : t) (s : string) (pos_ofs : int) (len : int) : unit =
  let slen = String.length s in
  if pos_ofs < 0 || len < 0 || pos_ofs > slen - len then
    invalid_arg "Out_channel.output_substring";
  if len > 0 then raw_output_string oc s pos_ofs len

(** [output_string oc s] writes all of [s] to [oc]. *)
let output_string (oc : t) (s : string) : unit =
  let slen = String.length s in
  if slen > 0 then raw_output_string oc s 0 slen

(** [output_bytes oc b] writes all of [b] to [oc]. *)
let output_bytes (oc : t) (b : bytes) : unit =
  let blen = Bytes.length b in
  if blen > 0 then raw_output_bytes oc b 0 blen

(** [set_buffered oc buf_mode] flushes [oc] when disabling buffering, then updates mode. *)
let set_buffered (oc : t) (buf_mode : bool) : unit =
  if not buf_mode then flush oc;
  raw_set_buffered oc buf_mode
