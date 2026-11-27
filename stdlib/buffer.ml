(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Buffer] — amortized-doubling
    extensible byte buffers with UTF-8/UTF-16 encoders and binary integer writers. *)

open Stdlib

(** Internal mutable record implementation for {!Buffer}. *)
module Impl = struct

(** Allocates an uninitialized/zeroed mutable [bytes] block of length [n]. *)
external create_bytes : int -> bytes = "caml_create_bytes"

(** Returns the byte length of [b]. *)
external bytes_length : bytes -> int = "caml_ml_bytes_length" [@@noalloc]

(** Unchecked byte read at [i] in [b]. *)
external bytes_unsafe_get : bytes -> int -> char = "%bytes_unsafe_get"

(** Unchecked byte write at [i] in [b]. *)
external bytes_unsafe_set : bytes -> int -> char -> unit = "%bytes_unsafe_set"

(** Copies [len] bytes from [src] at [srcoff] to [dst] at [dstoff]. *)
external blit_bytes : bytes -> int -> bytes -> int -> int -> unit = "caml_blit_bytes" [@@noalloc]

(** Copies [len] bytes from immutable [string] [src] at [srcoff] to [dst] at [dstoff]. *)
external blit_string : string -> int -> bytes -> int -> int -> unit = "caml_blit_string" [@@noalloc]

(** Freezes a freshly allocated private [bytes] slice into an immutable [string]. *)
external unsafe_to_string : bytes -> string = "caml_string_of_bytes"

(** Converts a byte integer in [0 .. 255] into a [char]. *)
external unsafe_chr : int -> char = "%identity"

(** Queries whether the target host uses big-endian byte order. *)
external host_big_endian : unit -> bool = "caml_sys_const_big_endian" [@@noalloc]

(** Reads up to [len] bytes from [ic] into [dst] at [ofs], returning byte count read. *)
external ml_input : in_channel -> bytes -> int -> int -> int = "caml_ml_input"

(** Writes [len] bytes from [src] at [ofs] to output channel [oc]. *)
external ml_output_bytes : out_channel -> bytes -> int -> int -> unit = "caml_ml_output_bytes"

(** Shifts a 32-bit integer logically right by [k] bits. *)
external int32_lsr : int32 -> int -> int32 = "%int32_lsr"

(** Truncates a 32-bit integer to native [int]. *)
external int32_to_int : int32 -> int = "%int32_to_int"

(** Shifts a 64-bit integer logically right by [k] bits. *)
external int64_lsr : int64 -> int -> int64 = "%int64_lsr"

(** Truncates a 64-bit integer to native [int]. *)
external int64_to_int : int64 -> int = "%int64_to_int"

(** Mutable extensible byte buffer record. *)
type t = {
  mutable buffer : bytes;
  mutable position : int;
  mutable length : int;
  initial_buffer : bytes;
}

(** Allocates an empty extensible buffer with initial capacity [max 1 n].
    @param n Requested initial capacity.
    @return Fresh buffer. *)
let create (n : int) : t =
  let cap = if n < 1 then 1 else n in
  let buf = create_bytes cap in
  { buffer = buf; position = 0; length = cap; initial_buffer = buf }

(** Copies accumulated bytes [0 .. position - 1] into a fresh [string].
    @param b Source buffer.
    @return Fresh string contents. *)
let contents (b : t) : string =
  let out = create_bytes b.position in
  blit_bytes b.buffer 0 out 0 b.position;
  unsafe_to_string out

(** Copies accumulated bytes [0 .. position - 1] into a fresh [bytes].
    @param b Source buffer.
    @return Fresh byte sequence. *)
let to_bytes (b : t) : bytes =
  let out = create_bytes b.position in
  blit_bytes b.buffer 0 out 0 b.position;
  out

(** Extracts substring [b.(ofs .. ofs + len - 1)] as a fresh [string].
    @param b Source buffer.
    @param ofs Byte offset.
    @param len Byte count.
    @return Extracted string. *)
let sub (b : t) (ofs : int) (len : int) : string =
  if ofs < 0 || len < 0 || ofs > b.position - len then
    invalid_arg "Buffer.sub"
  else begin
    let out = create_bytes len in
    blit_bytes b.buffer ofs out 0 len;
    unsafe_to_string out
  end

(** Copies [len] bytes from [src] at [srcoff] into [dst] at [dstoff].
    @param src Source buffer.
    @param srcoff Source byte offset.
    @param dst Destination [bytes].
    @param dstoff Destination byte offset.
    @param len Byte count. *)
let blit (src : t) (srcoff : int) (dst : bytes) (dstoff : int) (len : int) : unit =
  if len < 0
     || srcoff < 0
     || srcoff > src.position - len
     || dstoff < 0
     || dstoff > bytes_length dst - len
  then
    invalid_arg "Buffer.blit"
  else
    blit_bytes src.buffer srcoff dst dstoff len

(** Returns byte [ofs] of [b].
    @param b Source buffer.
    @param ofs Zero-based byte offset.
    @return Character at [ofs]. *)
let nth (b : t) (ofs : int) : char =
  if ofs < 0 || ofs >= b.position then
    invalid_arg "Buffer.nth"
  else
    bytes_unsafe_get b.buffer ofs

(** Returns current accumulated byte count.
    @param b Source buffer.
    @return Current byte length. *)
let length (b : t) : int =
  b.position

(** Resets [b.position] to [0] while retaining [b.buffer].
    @param b Target buffer. *)
let clear (b : t) : unit =
  b.position <- 0

(** Resets [b] to empty and restores [b.initial_buffer].
    @param b Target buffer. *)
let reset (b : t) : unit =
  b.position <- 0;
  b.buffer <- b.initial_buffer;
  b.length <- bytes_length b.initial_buffer

(** Doubles [b.buffer] until [b.length >= b.position + more].
    @param b Target buffer.
    @param more Additional bytes needed (> 0). *)
let resize (b : t) (more : int) : unit =
  let needed = b.position + more in
  if needed < b.position then
    invalid_arg "Buffer.resize: buffer overflow";
  let rec compute_len (cur : int) : int =
    if cur >= needed then
      cur
    else begin
      let next = cur lsl 1 in
      if next <= cur then needed else compute_len next
    end
  in
  let new_len = compute_len b.length in
  let new_buf = create_bytes new_len in
  blit_bytes b.buffer 0 new_buf 0 b.position;
  b.buffer <- new_buf;
  b.length <- new_len

(** Appends character [c] in amortized [O(1)] time.
    @param b Target buffer.
    @param c Character to append. *)
let add_char (b : t) (c : char) : unit =
  let pos = b.position in
  if pos >= b.length then resize b 1;
  bytes_unsafe_set b.buffer pos c;
  b.position <- pos + 1

(** Appends raw byte [x land 0xFF] to [b].
    @param b Target buffer.
    @param x Integer whose low 8 bits are written. *)
let add_uint8 (b : t) (x : int) : unit =
  add_char b (unsafe_chr (x land 0xFF))

(** Appends signed 8-bit integer [x] to [b].
    @param b Target buffer.
    @param x Signed byte integer. *)
let add_int8 (b : t) (x : int) : unit =
  add_uint8 b x

(** Appends the UTF-8 encoding (1..4 bytes) of Unicode scalar [u] to [b].
    @param b Target buffer.
    @param u Unicode scalar value. *)
let add_utf_8_uchar (b : t) (u : Uchar.t) : unit =
  let cp = Uchar.to_int u in
  if cp <= 0x7F then
    add_uint8 b cp
  else if cp <= 0x7FF then begin
    if b.position + 2 > b.length then resize b 2;
    let p = b.position in
    bytes_unsafe_set b.buffer p (unsafe_chr (0xC0 lor (cp lsr 6)));
    bytes_unsafe_set b.buffer (p + 1) (unsafe_chr (0x80 lor (cp land 0x3F)));
    b.position <- p + 2
  end else if cp <= 0xFFFF then begin
    if b.position + 3 > b.length then resize b 3;
    let p = b.position in
    bytes_unsafe_set b.buffer p (unsafe_chr (0xE0 lor (cp lsr 12)));
    bytes_unsafe_set b.buffer (p + 1) (unsafe_chr (0x80 lor ((cp lsr 6) land 0x3F)));
    bytes_unsafe_set b.buffer (p + 2) (unsafe_chr (0x80 lor (cp land 0x3F)));
    b.position <- p + 3
  end else begin
    if b.position + 4 > b.length then resize b 4;
    let p = b.position in
    bytes_unsafe_set b.buffer p (unsafe_chr (0xF0 lor (cp lsr 18)));
    bytes_unsafe_set b.buffer (p + 1) (unsafe_chr (0x80 lor ((cp lsr 12) land 0x3F)));
    bytes_unsafe_set b.buffer (p + 2) (unsafe_chr (0x80 lor ((cp lsr 6) land 0x3F)));
    bytes_unsafe_set b.buffer (p + 3) (unsafe_chr (0x80 lor (cp land 0x3F)));
    b.position <- p + 4
  end

(** Appends the low 16 bits of [x] in little-endian byte order.
    @param b Target buffer.
    @param x 16-bit integer. *)
let add_uint16_le (b : t) (x : int) : unit =
  if b.position + 2 > b.length then resize b 2;
  let p = b.position in
  bytes_unsafe_set b.buffer p (unsafe_chr (x land 0xFF));
  bytes_unsafe_set b.buffer (p + 1) (unsafe_chr ((x lsr 8) land 0xFF));
  b.position <- p + 2

(** Appends the low 16 bits of [x] in big-endian byte order.
    @param b Target buffer.
    @param x 16-bit integer. *)
let add_uint16_be (b : t) (x : int) : unit =
  if b.position + 2 > b.length then resize b 2;
  let p = b.position in
  bytes_unsafe_set b.buffer p (unsafe_chr ((x lsr 8) land 0xFF));
  bytes_unsafe_set b.buffer (p + 1) (unsafe_chr (x land 0xFF));
  b.position <- p + 2

(** Appends the low 16 bits of [x] in native-endian byte order.
    @param b Target buffer.
    @param x 16-bit integer. *)
let add_uint16_ne (b : t) (x : int) : unit =
  if host_big_endian () then add_uint16_be b x else add_uint16_le b x

(** Appends signed 16-bit [x] in native-endian byte order. *)
let add_int16_ne : t -> int -> unit = add_uint16_ne

(** Appends signed 16-bit [x] in big-endian byte order. *)
let add_int16_be : t -> int -> unit = add_uint16_be

(** Appends signed 16-bit [x] in little-endian byte order. *)
let add_int16_le : t -> int -> unit = add_uint16_le

(** Appends the UTF-16LE encoding (2 or 4 bytes) of Unicode scalar [u] to [b].
    @param b Target buffer.
    @param u Unicode scalar value. *)
let add_utf_16le_uchar (b : t) (u : Uchar.t) : unit =
  let cp = Uchar.to_int u in
  if cp <= 0xFFFF then
    add_uint16_le b cp
  else begin
    let adj = cp - 0x10000 in
    add_uint16_le b (0xD800 lor (adj lsr 10));
    add_uint16_le b (0xDC00 lor (adj land 0x3FF))
  end

(** Appends the UTF-16BE encoding (2 or 4 bytes) of Unicode scalar [u] to [b].
    @param b Target buffer.
    @param u Unicode scalar value. *)
let add_utf_16be_uchar (b : t) (u : Uchar.t) : unit =
  let cp = Uchar.to_int u in
  if cp <= 0xFFFF then
    add_uint16_be b cp
  else begin
    let adj = cp - 0x10000 in
    add_uint16_be b (0xD800 lor (adj lsr 10));
    add_uint16_be b (0xDC00 lor (adj land 0x3FF))
  end

(** Appends 32-bit [x] in little-endian byte order.
    @param b Target buffer.
    @param x 32-bit integer. *)
let add_int32_le (b : t) (x : int32) : unit =
  if b.position + 4 > b.length then resize b 4;
  let p = b.position in
  bytes_unsafe_set b.buffer p (unsafe_chr (int32_to_int x land 0xFF));
  bytes_unsafe_set b.buffer (p + 1) (unsafe_chr (int32_to_int (int32_lsr x 8) land 0xFF));
  bytes_unsafe_set b.buffer (p + 2) (unsafe_chr (int32_to_int (int32_lsr x 16) land 0xFF));
  bytes_unsafe_set b.buffer (p + 3) (unsafe_chr (int32_to_int (int32_lsr x 24) land 0xFF));
  b.position <- p + 4

(** Appends 32-bit [x] in big-endian byte order.
    @param b Target buffer.
    @param x 32-bit integer. *)
let add_int32_be (b : t) (x : int32) : unit =
  if b.position + 4 > b.length then resize b 4;
  let p = b.position in
  bytes_unsafe_set b.buffer p (unsafe_chr (int32_to_int (int32_lsr x 24) land 0xFF));
  bytes_unsafe_set b.buffer (p + 1) (unsafe_chr (int32_to_int (int32_lsr x 16) land 0xFF));
  bytes_unsafe_set b.buffer (p + 2) (unsafe_chr (int32_to_int (int32_lsr x 8) land 0xFF));
  bytes_unsafe_set b.buffer (p + 3) (unsafe_chr (int32_to_int x land 0xFF));
  b.position <- p + 4

(** Appends 32-bit [x] in native-endian byte order.
    @param b Target buffer.
    @param x 32-bit integer. *)
let add_int32_ne (b : t) (x : int32) : unit =
  if host_big_endian () then add_int32_be b x else add_int32_le b x

(** Appends 64-bit [x] in little-endian byte order.
    @param b Target buffer.
    @param x 64-bit integer. *)
let add_int64_le (b : t) (x : int64) : unit =
  if b.position + 8 > b.length then resize b 8;
  let p = b.position in
  for k = 0 to 7 do
    let byte = int64_to_int (int64_lsr x (k lsl 3)) land 0xFF in
    bytes_unsafe_set b.buffer (p + k) (unsafe_chr byte)
  done;
  b.position <- p + 8

(** Appends 64-bit [x] in big-endian byte order.
    @param b Target buffer.
    @param x 64-bit integer. *)
let add_int64_be (b : t) (x : int64) : unit =
  if b.position + 8 > b.length then resize b 8;
  let p = b.position in
  for k = 0 to 7 do
    let byte = int64_to_int (int64_lsr x ((7 - k) lsl 3)) land 0xFF in
    bytes_unsafe_set b.buffer (p + k) (unsafe_chr byte)
  done;
  b.position <- p + 8

(** Appends 64-bit [x] in native-endian byte order.
    @param b Target buffer.
    @param x 64-bit integer. *)
let add_int64_ne (b : t) (x : int64) : unit =
  if host_big_endian () then add_int64_be b x else add_int64_le b x

(** Appends [len] bytes of [s] starting at [ofs] onto [b].
    @param b Target buffer.
    @param s Source string.
    @param ofs Start offset.
    @param len Byte count. *)
let add_substring (b : t) (s : string) (ofs : int) (len : int) : unit =
  if ofs < 0 || len < 0 || ofs > String.length s - len then
    invalid_arg "Buffer.add_substring"
  else if len > 0 then begin
    let new_pos = b.position + len in
    if new_pos > b.length then resize b len;
    blit_string s ofs b.buffer b.position len;
    b.position <- new_pos
  end

(** Appends [len] bytes of [s] starting at [ofs] onto [b].
    @param b Target buffer.
    @param s Source [bytes].
    @param ofs Start offset.
    @param len Byte count. *)
let add_subbytes (b : t) (s : bytes) (ofs : int) (len : int) : unit =
  if ofs < 0 || len < 0 || ofs > bytes_length s - len then
    invalid_arg "Buffer.add_subbytes"
  else if len > 0 then begin
    let new_pos = b.position + len in
    if new_pos > b.length then resize b len;
    blit_bytes s ofs b.buffer b.position len;
    b.position <- new_pos
  end

(** Appends [s] onto [b].
    @param b Target buffer.
    @param s Source string. *)
let add_string (b : t) (s : string) : unit =
  add_substring b s 0 (String.length s)

(** Appends [s] onto [b].
    @param b Target buffer.
    @param s Source [bytes]. *)
let add_bytes (b : t) (s : bytes) : unit =
  add_subbytes b s 0 (bytes_length s)

(** Appends current contents of [b2] onto [b1] (safe even when [b1 == b2]).
    @param b1 Destination buffer.
    @param b2 Source buffer. *)
let add_buffer (b1 : t) (b2 : t) : unit =
  if b1 == b2 then begin
    let snap = to_bytes b2 in
    add_subbytes b1 snap 0 (bytes_length snap)
  end else
    add_subbytes b1 b2.buffer 0 b2.position

(** Tests whether [c] is an ASCII identifier constituent for {!add_substitute}. *)
let is_ident_char (c : char) : bool =
  (c >= 'A' && c <= 'Z')
  || (c >= 'a' && c <= 'z')
  || (c >= '0' && c <= '9')
  || c = '_'

(** Scans until [closing] delimiter in [s], returning [(ident_str, index_after_closing)]. *)
let find_closing (closing : char) (s : string) (start : int) : string * int =
  let lim = String.length s in
  let rec scan (i : int) : int =
    if i >= lim then
      raise Not_found
    else if s.[i] = closing then
      i
    else
      scan (i + 1)
  in
  let stop = scan start in
  let len = stop - start in
  let out = create_bytes len in
  blit_string s start out 0 len;
  (unsafe_to_string out, stop + 1)

(** Scans a bare identifier run starting at [start - 1] in [s]. *)
let scan_ident (s : string) (first_idx : int) : string * int =
  let lim = String.length s in
  let rec scan (i : int) : int =
    if i >= lim || not (is_ident_char s.[i]) then i else scan (i + 1)
  in
  let stop = scan (first_idx + 1) in
  let len = stop - first_idx in
  let out = create_bytes len in
  blit_string s first_idx out 0 len;
  (unsafe_to_string out, stop)

(** Appends template [s] to [b], expanding [$var], [$(var)], and [${var}] via [f].
    @param b Target buffer.
    @param f Variable resolver.
    @param s Template string. *)
let add_substitute (b : t) (f : string -> string) (s : string) : unit =
  let lim = String.length s in
  let rec subst (i : int) : unit =
    if i < lim then begin
      let c = s.[i] in
      if c = '$' then begin
        if i + 1 >= lim then
          raise Not_found
        else begin
          let next_c = s.[i + 1] in
          if next_c = '(' then begin
            let (ident, next_i) = find_closing ')' s (i + 2) in
            add_string b (f ident);
            subst next_i
          end else if next_c = '{' then begin
            let (ident, next_i) = find_closing '}' s (i + 2) in
            add_string b (f ident);
            subst next_i
          end else if is_ident_char next_c then begin
            let (ident, next_i) = scan_ident s (i + 1) in
            add_string b (f ident);
            subst next_i
          end else begin
            add_char b c;
            add_char b next_c;
            subst (i + 2)
          end
        end
      end else if c = '\092' && i + 1 < lim then begin
        add_char b s.[i + 1];
        subst (i + 2)
      end else begin
        add_char b c;
        subst (i + 1)
      end
    end
  in
  subst 0

(** Reads exactly [len] bytes from [ic] into [b], raising [End_of_file] on short read.
    @param b Target buffer.
    @param ic Input channel.
    @param len Exact byte count (>= 0). *)
let add_channel (b : t) (ic : in_channel) (len : int) : unit =
  if len < 0 then
    invalid_arg "Buffer.add_channel"
  else if len > 0 then begin
    if b.position + len > b.length then resize b len;
    let rec loop (rem : int) : unit =
      if rem > 0 then begin
        let got = ml_input ic b.buffer b.position rem in
        if got <= 0 then raise End_of_file;
        b.position <- b.position + got;
        loop (rem - got)
      end
    in
    loop len
  end

(** Writes accumulated contents of [b] to [oc].
    @param oc Output channel.
    @param b Source buffer. *)
let output_buffer (oc : out_channel) (b : t) : unit =
  if b.position > 0 then
    ml_output_bytes oc b.buffer 0 b.position

(** Truncates [b] to [len] bytes.
    @param b Target buffer.
    @param len New length in [0 .. b.position]. *)
let truncate (b : t) (len : int) : unit =
  if len < 0 || len > b.position then
    invalid_arg "Buffer.truncate"
  else
    b.position <- len

(** Returns a lazy sequence of characters in [b].
    @param b Source buffer.
    @return Lazy character sequence. *)
let to_seq (b : t) : char Seq.t =
  Seq.unfold
    (fun i ->
      if i >= b.position then None else Some (bytes_unsafe_get b.buffer i, i + 1))
    0

(** Returns an indexed lazy sequence of characters in [b].
    @param b Source buffer.
    @return Indexed lazy sequence. *)
let to_seqi (b : t) : (int * char) Seq.t =
  Seq.unfold
    (fun i ->
      if i >= b.position then None else Some ((i, bytes_unsafe_get b.buffer i), i + 1))
    0

(** Appends characters from [s] onto [b].
    @param b Target buffer.
    @param s Source character sequence. *)
let add_seq (b : t) (s : char Seq.t) : unit =
  Seq.iter (fun c -> add_char b c) s

(** Builds a fresh buffer from character sequence [s].
    @param s Source character sequence.
    @return Fresh buffer. *)
let of_seq (s : char Seq.t) : t =
  let b = create 32 in
  add_seq b s;
  b

end

(** Mutable extensible byte buffer handle matching [buffer.mli]. *)
type t = [ `Buffer_handle of bytes ]

(** Zero-cost projection from internal buffer constructor to exported {!t}. *)
external lift_ret : ('a -> Impl.t) -> ('a -> t) = "%identity"

(** Zero-cost projection from internal unary/curried buffer operation to exported {!t}. *)
external lift_arg : (Impl.t -> 'r) -> (t -> 'r) = "%identity"

(** Zero-cost projection from binary buffer-to-buffer operation to exported {!t}. *)
external lift_bin : (Impl.t -> Impl.t -> unit) -> (t -> t -> unit) = "%identity"

(** Zero-cost projection from channel-and-buffer writer to exported {!t}. *)
external lift_out : (out_channel -> Impl.t -> unit) -> (out_channel -> t -> unit) = "%identity"

(** Allocates an empty extensible buffer with initial internal capacity [n]. *)
let create : int -> t = lift_ret Impl.create

(** Returns a fresh immutable [string] copy of accumulated bytes. *)
let contents : t -> string = lift_arg Impl.contents

(** Returns a fresh mutable [bytes] copy of accumulated bytes. *)
let to_bytes : t -> bytes = lift_arg Impl.to_bytes

(** Extracts substring [b.(ofs .. ofs + len - 1)]. *)
let sub : t -> int -> int -> string = lift_arg Impl.sub

(** Copies [len] bytes from [src] into [dst]. *)
let blit : t -> int -> bytes -> int -> int -> unit = lift_arg Impl.blit

(** Returns byte [n] of buffer [b]. *)
let nth : t -> int -> char = lift_arg Impl.nth

(** Returns current accumulated byte length. *)
let length : t -> int = lift_arg Impl.length

(** Empties [b] while keeping internal storage. *)
let clear : t -> unit = lift_arg Impl.clear

(** Empties [b] and restores initial storage. *)
let reset : t -> unit = lift_arg Impl.reset

(** Appends character [c] to [b]. *)
let add_char : t -> char -> unit = lift_arg Impl.add_char

(** Appends UTF-8 encoding of Unicode scalar [u] to [b]. *)
let add_utf_8_uchar : t -> int -> unit = lift_arg Impl.add_utf_8_uchar

(** Appends UTF-16LE encoding of Unicode scalar [u] to [b]. *)
let add_utf_16le_uchar : t -> int -> unit = lift_arg Impl.add_utf_16le_uchar

(** Appends UTF-16BE encoding of Unicode scalar [u] to [b]. *)
let add_utf_16be_uchar : t -> int -> unit = lift_arg Impl.add_utf_16be_uchar

(** Appends [s] to [b]. *)
let add_string : t -> string -> unit = lift_arg Impl.add_string

(** Appends [s] to [b]. *)
let add_bytes : t -> bytes -> unit = lift_arg Impl.add_bytes

(** Appends substring slice to [b]. *)
let add_substring : t -> string -> int -> int -> unit = lift_arg Impl.add_substring

(** Appends subbytes slice to [b]. *)
let add_subbytes : t -> bytes -> int -> int -> unit = lift_arg Impl.add_subbytes

(** Appends variable-substituted template [s] to [b]. *)
let add_substitute : t -> (string -> string) -> string -> unit = lift_arg Impl.add_substitute

(** Appends contents of [b2] onto [b1]. *)
let add_buffer : t -> t -> unit = lift_bin Impl.add_buffer

(** Reads [len] bytes from [ic] into [b]. *)
let add_channel : t -> in_channel -> int -> unit = lift_arg Impl.add_channel

(** Writes contents of [b] to [oc]. *)
let output_buffer : out_channel -> t -> unit = lift_out Impl.output_buffer

(** Truncates [b] to length [n]. *)
let truncate : t -> int -> unit = lift_arg Impl.truncate

(** Returns lazy character sequence over [b]. *)
let to_seq : t -> unit -> unit -> char option = lift_arg Impl.to_seq

(** Returns indexed lazy character sequence over [b]. *)
let to_seqi : t -> unit -> unit -> (int * char) option = lift_arg Impl.to_seqi

(** Appends characters of [s] onto [b]. *)
let add_seq : t -> (unit -> unit -> char option) -> unit = lift_arg Impl.add_seq

(** Builds fresh buffer from sequence [s]. *)
let of_seq : (unit -> unit -> char option) -> t = lift_ret Impl.of_seq

(** Appends unsigned 8-bit integer to [b]. *)
let add_uint8 : t -> int -> unit = lift_arg Impl.add_uint8

(** Appends signed 8-bit integer to [b]. *)
let add_int8 : t -> int -> unit = lift_arg Impl.add_int8

(** Appends native-endian unsigned 16-bit integer to [b]. *)
let add_uint16_ne : t -> int -> unit = lift_arg Impl.add_uint16_ne

(** Appends big-endian unsigned 16-bit integer to [b]. *)
let add_uint16_be : t -> int -> unit = lift_arg Impl.add_uint16_be

(** Appends little-endian unsigned 16-bit integer to [b]. *)
let add_uint16_le : t -> int -> unit = lift_arg Impl.add_uint16_le

(** Appends native-endian signed 16-bit integer to [b]. *)
let add_int16_ne : t -> int -> unit = lift_arg Impl.add_int16_ne

(** Appends big-endian signed 16-bit integer to [b]. *)
let add_int16_be : t -> int -> unit = lift_arg Impl.add_int16_be

(** Appends little-endian signed 16-bit integer to [b]. *)
let add_int16_le : t -> int -> unit = lift_arg Impl.add_int16_le

(** Appends native-endian 32-bit integer to [b]. *)
let add_int32_ne : t -> int32 -> unit = lift_arg Impl.add_int32_ne

(** Appends big-endian 32-bit integer to [b]. *)
let add_int32_be : t -> int32 -> unit = lift_arg Impl.add_int32_be

(** Appends little-endian 32-bit integer to [b]. *)
let add_int32_le : t -> int32 -> unit = lift_arg Impl.add_int32_le

(** Appends native-endian 64-bit integer to [b]. *)
let add_int64_ne : t -> int64 -> unit = lift_arg Impl.add_int64_ne

(** Appends big-endian 64-bit integer to [b]. *)
let add_int64_be : t -> int64 -> unit = lift_arg Impl.add_int64_be

(** Appends little-endian 64-bit integer to [b]. *)
let add_int64_le : t -> int64 -> unit = lift_arg Impl.add_int64_le
