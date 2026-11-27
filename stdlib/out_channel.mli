(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Out_channel] — buffered output channels,
    scoped resource helpers (`with_open_*`), and buffering controls. *)

(** Buffered output channel synonymous with [Stdlib.out_channel]. *)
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

(** Standard output channel (`fd = 1`). *)
val stdout : t

(** Standard error channel (`fd = 2`). *)
val stderr : t

(** [open_bin path] opens or creates/truncates [path] for writing in binary mode (`0o666`). *)
val open_bin : string -> t

(** [open_text path] opens or creates/truncates [path] for writing in text mode (`0o666`). *)
val open_text : string -> t

(** [open_gen flags perm path] opens [path] for writing with explicit [flags] and [perm]. *)
val open_gen : open_flag list -> int -> string -> t

(** [with_open_bin path fn] opens [path] in binary mode, runs [fn oc], and flushes/closes [oc]. *)
val with_open_bin : string -> (t -> 'a) -> 'a

(** [with_open_text path fn] opens [path] in text mode, runs [fn oc], and flushes/closes [oc]. *)
val with_open_text : string -> (t -> 'a) -> 'a

(** [with_open_gen flags perm path fn] opens [path] with [flags]/[perm], runs [fn oc], and closes [oc]. *)
val with_open_gen : open_flag list -> int -> string -> (t -> 'a) -> 'a

(** [seek oc pos] repositions [oc] to 64-bit byte offset [pos]. *)
val seek : t -> int64 -> unit

(** [pos oc] returns the current 64-bit write offset of [oc]. *)
val pos : t -> int64

(** [length oc] returns the 64-bit byte length of the file underlying [oc]. *)
val length : t -> int64

(** [close oc] flushes and closes [oc]. *)
val close : t -> unit

(** [close_noerr oc] attempts to flush and close [oc] while ignoring any I/O errors. *)
val close_noerr : t -> unit

(** [flush oc] writes any buffered data in [oc] to the underlying OS descriptor. *)
val flush : t -> unit

(** [flush_all ()] flushes all currently open output channels. *)
val flush_all : unit -> unit

(** [output_char oc c] writes character [c] to [oc]. *)
val output_char : t -> char -> unit

(** [output_byte oc b] writes the low 8 bits (`b land 0xFF`) of [b] to [oc]. *)
val output_byte : t -> int -> unit

(** [output_string oc s] writes the entire string [s] to [oc]. *)
val output_string : t -> string -> unit

(** [output_bytes oc b] writes the entire byte sequence [b] to [oc]. *)
val output_bytes : t -> bytes -> unit

(** [output oc buf pos len] writes `buf[pos .. pos + len - 1]` to [oc]. *)
val output : t -> bytes -> int -> int -> unit

(** [output_substring oc s pos len] writes `s[pos .. pos + len - 1]` to [oc]. *)
val output_substring : t -> string -> int -> int -> unit

(** [set_binary_mode oc bin] switches [oc] between binary (`true`) and text (`false`) mode. *)
val set_binary_mode : t -> bool -> unit

(** [is_binary_mode oc] reports whether [oc] is currently in binary mode. *)
val is_binary_mode : t -> bool

(** [set_buffered oc buf_mode] enables (`true`) or disables (`false`, flushing first) buffering on [oc]. *)
val set_buffered : t -> bool -> unit

(** [is_buffered oc] reports whether [oc] buffers output before OS writes. *)
val is_buffered : t -> bool

(** [isatty oc] reports whether [oc] refers to an interactive terminal device. *)
val isatty : t -> bool
