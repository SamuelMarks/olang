(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [In_channel] — buffered input channels,
    scoped resource helpers (`with_open_*`), and EOF-total option readers. *)

(** Buffered input channel synonymous with [Stdlib.in_channel]. *)
type t = Stdlib.in_channel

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

(** Standard input channel (`fd = 0`). *)
val stdin : t

(** [open_bin path] opens [path] for reading in binary mode.
    @param path Input file path.
    @return Newly opened input channel. *)
val open_bin : string -> t

(** [open_text path] opens [path] for reading in text mode.
    @param path Input file path.
    @return Newly opened input channel. *)
val open_text : string -> t

(** [open_gen flags perm path] opens [path] for reading with explicit [flags] and [perm].
    @param flags Channel open flags.
    @param perm POSIX file creation permissions if [Open_creat] is given.
    @param path Input file path.
    @return Newly opened input channel. *)
val open_gen : open_flag list -> int -> string -> t

(** [with_open_bin path fn] opens [path] in binary mode, applies [fn ic], and closes [ic] on exit. *)
val with_open_bin : string -> (t -> 'a) -> 'a

(** [with_open_text path fn] opens [path] in text mode, applies [fn ic], and closes [ic] on exit. *)
val with_open_text : string -> (t -> 'a) -> 'a

(** [with_open_gen flags perm path fn] opens [path] with [flags]/[perm], runs [fn ic], and closes [ic]. *)
val with_open_gen : open_flag list -> int -> string -> (t -> 'a) -> 'a

(** [seek ic pos] repositions [ic] to 64-bit byte offset [pos]. *)
val seek : t -> int64 -> unit

(** [pos ic] returns the current 64-bit byte read offset of [ic]. *)
val pos : t -> int64

(** [length ic] returns the total 64-bit byte size of the file underlying [ic]. *)
val length : t -> int64

(** [close ic] closes [ic] (idempotent if already closed). *)
val close : t -> unit

(** [close_noerr ic] closes [ic] while suppressing any I/O error exceptions. *)
val close_noerr : t -> unit

(** [input_char ic] reads one character or returns [None] at end-of-file. *)
val input_char : t -> char option

(** [input_byte ic] reads one unsigned byte (`0..255`) or returns [None] at end-of-file. *)
val input_byte : t -> int option

(** [input_line ic] reads one line stripping `LF` (and preceding `CR`), or [None] at EOF. *)
val input_line : t -> string option

(** [input ic buf pos len] reads up to [len] bytes into `buf[pos .. pos + len - 1]`, returning `0` at EOF. *)
val input : t -> bytes -> int -> int -> int

(** [really_input ic buf pos len] reads exactly [len] bytes into [buf], or returns [None] on early EOF. *)
val really_input : t -> bytes -> int -> int -> unit option

(** [really_input_string ic len] reads an exact [len]-byte string from [ic], or [None] on early EOF. *)
val really_input_string : t -> int -> string option

(** [input_all ic] reads all remaining bytes from [ic] until EOF as a single [string]. *)
val input_all : t -> string

(** [input_lines ic] reads all remaining lines from [ic] in order until EOF. *)
val input_lines : t -> string list

(** [fold_lines fn init ic] folds [fn acc line] across all remaining lines of [ic]. *)
val fold_lines : ('acc -> string -> 'acc) -> 'acc -> t -> 'acc

(** [set_binary_mode ic bin] switches [ic] between binary (`true`) and text (`false`) mode. *)
val set_binary_mode : t -> bool -> unit

(** [is_binary_mode ic] reports whether [ic] is currently in binary mode. *)
val is_binary_mode : t -> bool

(** [isatty ic] reports whether [ic] is connected to an interactive terminal device. *)
val isatty : t -> bool
