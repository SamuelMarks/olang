(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [BytesLabels] — labeled forwarding wrappers
    around {!Bytes}. *)

(** Mutable byte sequence type alias. *)
type t = bytes

(** Returns the number of bytes in [b]. *)
let length (b : bytes) : int = Bytes.length b

(** Bounds-checked byte read at [i]. *)
let get (b : bytes) (i : int) : char = Bytes.get b i

(** Bounds-checked byte write at [i]. *)
let set (b : bytes) (i : int) (c : char) : unit = Bytes.set b i c

(** Allocates an uninitialized byte buffer of length [n]. *)
let create (n : int) : bytes = Bytes.create n

(** Allocates [n] bytes filled with [c]. *)
let make (n : int) (c : char) : bytes = Bytes.make n c

(** Allocates [n] bytes initialized with `f i`. *)
let init (n : int) ~(f : int -> char) : bytes = Bytes.init n f

(** Zero-length byte buffer. *)
let empty : bytes = Bytes.empty

(** Shallow copy of [b]. *)
let copy (b : bytes) : bytes = Bytes.copy b

(** Copies immutable [string] into a fresh [bytes] buffer. *)
let of_string (s : string) : bytes = Bytes.of_string s

(** Copies [bytes] into a fresh immutable [string]. *)
let to_string (b : bytes) : string = Bytes.to_string b

(** Extracts `[pos .. pos + len)` into a fresh [bytes] buffer. *)
let sub (b : bytes) ~(pos : int) ~(len : int) : bytes = Bytes.sub b pos len

(** Extracts `[pos .. pos + len)` into a fresh [string]. *)
let sub_string (b : bytes) ~(pos : int) ~(len : int) : string = Bytes.sub_string b pos len

(** Extends or trims [b] on both ends. *)
let extend (b : bytes) ~(left : int) ~(right : int) : bytes = Bytes.extend b left right

(** Fills `[pos .. pos + len)` with [c]. *)
let fill (b : bytes) ~(pos : int) ~(len : int) (c : char) : unit = Bytes.fill b pos len c

(** Overlap-safe copy between [bytes] buffers. *)
let blit ~(src : bytes) ~(src_pos : int) ~(dst : bytes) ~(dst_pos : int) ~(len : int) : unit =
  Bytes.blit src src_pos dst dst_pos len

(** Copies [len] bytes from immutable [src] into [dst]. *)
let blit_string ~(src : string) ~(src_pos : int) ~(dst : bytes) ~(dst_pos : int) ~(len : int) :
    unit =
  Bytes.blit_string src src_pos dst dst_pos len

(** Joins [xs] separated by [sep]. *)
let concat ~(sep : bytes) (xs : bytes list) : bytes = Bytes.concat sep xs

(** Concatenates two byte buffers. *)
let cat (b1 : bytes) (b2 : bytes) : bytes = Bytes.cat b1 b2

(** Applies [f] to each byte of [b]. *)
let iter ~(f : char -> unit) (b : bytes) : unit = Bytes.iter f b

(** Applies `f i c` to each indexed byte of [b]. *)
let iteri ~(f : int -> char -> unit) (b : bytes) : unit = Bytes.iteri f b

(** Maps [f] over [b] into a fresh buffer. *)
let map ~(f : char -> char) (b : bytes) : bytes = Bytes.map f b

(** Maps `f i c` over [b] into a fresh buffer. *)
let mapi ~(f : int -> char -> char) (b : bytes) : bytes = Bytes.mapi f b

(** Left fold over [b]. *)
let fold_left ~(f : 'acc -> char -> 'acc) ~(init : 'acc) (b : bytes) : 'acc =
  Bytes.fold_left f init b

(** Right fold over [b]. *)
let fold_right ~(f : char -> 'acc -> 'acc) (b : bytes) ~(init : 'acc) : 'acc =
  Bytes.fold_right f b init

(** Universal quantifier over [b]. *)
let for_all ~(f : char -> bool) (b : bytes) : bool = Bytes.for_all f b

(** Existential quantifier over [b]. *)
let exists ~(f : char -> bool) (b : bytes) : bool = Bytes.exists f b

(** Strips leading and trailing ASCII whitespace. *)
let trim (b : bytes) : bytes = Bytes.trim b

(** Escapes special and non-printable bytes. *)
let escaped (b : bytes) : bytes = Bytes.escaped b

(** Lexicographical unsigned-byte comparison. *)
let compare (b1 : t) (b2 : t) : int = Bytes.compare b1 b2

(** Byte equality. *)
let equal (b1 : t) (b2 : t) : bool = Bytes.equal b1 b2

(** Prefix test. *)
let starts_with ~(prefix : bytes) (b : bytes) : bool = Bytes.starts_with ~prefix b

(** Suffix test. *)
let ends_with ~(suffix : bytes) (b : bytes) : bool = Bytes.ends_with ~suffix b

(** Returns a lazy sequence reading live bytes of [b]. *)
let to_seq (b : bytes) : char Stdlib.Seq_base.t = Bytes.to_seq b

(** Returns an indexed lazy sequence reading live bytes of [b]. *)
let to_seqi (b : bytes) : (int * char) Stdlib.Seq_base.t = Bytes.to_seqi b

(** Materializes character sequence [s] into a fresh [bytes] buffer. *)
let of_seq (s : char Stdlib.Seq_base.t) : bytes = Bytes.of_seq s
