(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [In_channel] — buffered input channel
    operations backed by [olang-rt] descriptor I/O primitives. *)

(** Buffered input channel handle. *)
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

(** ASCII line-feed (`0x0A`). *)
let ch_lf : char = Char.chr 10

(** ASCII carriage-return (`0x0D`). *)
let ch_cr : char = Char.chr 13

(** Opens OS file descriptor. *)
external sys_open : string -> open_flag list -> int -> int = "caml_sys_open"

(** Wraps OS file descriptor into a buffered [in_channel]. *)
external open_fd_in : int -> t = "caml_ml_open_descriptor_in"

(** Closes [in_channel]. *)
external close : t -> unit = "caml_ml_close_channel"

(** Seeks [in_channel] to 64-bit position. *)
external seek : t -> int64 -> unit = "caml_ml_seek_in_64"

(** Returns current 64-bit offset of [in_channel]. *)
external pos : t -> int64 = "caml_ml_pos_in_64"

(** Returns 64-bit byte length of [in_channel]. *)
external length : t -> int64 = "caml_ml_channel_size_64"

(** Reads one byte (`0..255`) or raises [End_of_file]. *)
external raw_input_char : t -> char = "caml_ml_input_char"

(** Reads up to [len] bytes into validated slice `buf[pos .. pos + len - 1]`. *)
external raw_input : t -> bytes -> int -> int -> int = "caml_ml_input"

(** Sets binary/text translation mode on [ic]. *)
external set_binary_mode : t -> bool -> unit = "caml_ml_set_binary_mode"

(** Queries binary/text translation mode on [ic]. *)
external is_binary_mode : t -> bool = "caml_ml_is_binary_mode"

(** Tests whether [ic]'s descriptor is a terminal (`isatty`). *)
external isatty : t -> bool = "caml_ml_isatty"

(** Standard input channel (`fd = 0`). *)
let stdin : t = open_fd_in 0

(** [open_gen flags perm path] opens [path] and wraps the descriptor in a buffered [t]. *)
let open_gen (flags : open_flag list) (perm : int) (path : string) : t =
  open_fd_in (sys_open path flags perm)

(** [open_bin path] opens [path] read-only in binary mode. *)
let open_bin (path : string) : t = open_gen [ Open_rdonly; Open_binary ] 0 path

(** [open_text path] opens [path] read-only in text mode. *)
let open_text (path : string) : t = open_gen [ Open_rdonly; Open_text ] 0 path

(** [close_noerr ic] closes [ic] ignoring any exception. *)
let close_noerr (ic : t) : unit =
  try close ic with _ -> ()

(** Helper guaranteeing `close_noerr ic` on exception and `close ic` on normal return. *)
let with_channel (ic : t) (fn : t -> 'a) : 'a =
  match fn ic with
  | v ->
      close ic;
      v
  | exception exn_val ->
      close_noerr ic;
      raise exn_val

(** [with_open_bin path fn] runs [fn] on binary channel for [path]. *)
let with_open_bin (path : string) (fn : t -> 'a) : 'a = with_channel (open_bin path) fn

(** [with_open_text path fn] runs [fn] on text channel for [path]. *)
let with_open_text (path : string) (fn : t -> 'a) : 'a = with_channel (open_text path) fn

(** [with_open_gen flags perm path fn] runs [fn] on custom-opened channel for [path]. *)
let with_open_gen (flags : open_flag list) (perm : int) (path : string) (fn : t -> 'a) : 'a =
  with_channel (open_gen flags perm path) fn

(** [input_char ic] returns [Some c] or [None] at EOF. *)
let input_char (ic : t) : char option =
  try Some (raw_input_char ic) with End_of_file -> None

(** [input_byte ic] returns [Some (Char.code c)] or [None] at EOF. *)
let input_byte (ic : t) : int option =
  match input_char ic with
  | Some c -> Some (Char.code c)
  | None -> None

(** [input ic buf pos len] bounds-checks [buf] and reads up to [len] bytes. *)
let input (ic : t) (buf : bytes) (pos_ofs : int) (len : int) : int =
  let blen = Bytes.length buf in
  if pos_ofs < 0 || len < 0 || pos_ofs > blen - len then
    invalid_arg "In_channel.input";
  if len = 0 then 0 else raw_input ic buf pos_ofs len

(** [really_input ic buf pos len] loops until [len] bytes are read or returns [None] on early EOF. *)
let really_input (ic : t) (buf : bytes) (pos_ofs : int) (len : int) : unit option =
  let blen = Bytes.length buf in
  if pos_ofs < 0 || len < 0 || pos_ofs > blen - len then
    invalid_arg "In_channel.really_input";
  let rec loop ofs rem =
    if rem = 0 then
      Some ()
    else
      let n = raw_input ic buf ofs rem in
      if n = 0 then None else loop (ofs + n) (rem - n)
  in
  loop pos_ofs len

(** [really_input_string ic len] allocates [len] bytes and fills them via [really_input]. *)
let really_input_string (ic : t) (len : int) : string option =
  if len < 0 then invalid_arg "In_channel.really_input_string";
  if len = 0 then
    Some ""
  else (
    let buf = Bytes.create len in
    match really_input ic buf 0 len with
    | Some () -> Some (Bytes.unsafe_to_string buf)
    | None -> None)

(** [input_line ic] accumulates characters up to `LF` (stripping optional trailing `CR`), or [None] at EOF. *)
let input_line (ic : t) : string option =
  match input_char ic with
  | None -> None
  | Some first_c ->
      if first_c = ch_lf then
        Some ""
      else (
        let b = Buffer.create 80 in
        Buffer.add_char b first_c;
        let rec loop () =
          match input_char ic with
          | None -> Buffer.contents b
          | Some c when c = ch_lf ->
              let s = Buffer.contents b in
              let slen = String.length s in
              if slen > 0 && s.[slen - 1] = ch_cr then
                String.sub s 0 (slen - 1)
              else
                s
          | Some c ->
              Buffer.add_char b c;
              loop ()
        in
        Some (loop ()))

(** [input_all ic] reads 64 KiB chunks into a [Buffer.t] until EOF. *)
let input_all (ic : t) : string =
  let chunk = Bytes.create 65536 in
  let acc = Buffer.create 4096 in
  let rec loop () =
    let n = raw_input ic chunk 0 65536 in
    if n > 0 then (
      Buffer.add_subbytes acc chunk 0 n;
      loop ())
  in
  loop ();
  Buffer.contents acc

(** [fold_lines fn init ic] folds [fn] over every remaining line of [ic]. *)
let rec fold_lines (fn : 'acc -> string -> 'acc) (acc : 'acc) (ic : t) : 'acc =
  match input_line ic with
  | None -> acc
  | Some line -> fold_lines fn (fn acc line) ic

(** [input_lines ic] collects all remaining lines of [ic] in forward order. *)
let input_lines (ic : t) : string list =
  List.rev (fold_lines (fun acc line -> line :: acc) [] ic)
