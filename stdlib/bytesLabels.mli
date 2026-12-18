(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [BytesLabels] — labeled-argument interface
    to {!Bytes} mutable byte sequences. *)

(** Mutable byte sequence type alias. *)
type t = bytes

(** Returns the number of bytes in [b]. *)
val length : bytes -> int

(** Bounds-checked byte read at [i]. *)
val get : bytes -> int -> char

(** Bounds-checked byte write at [i]. *)
val set : bytes -> int -> char -> unit

(** Allocates an uninitialized byte buffer of length [n]. *)
val create : int -> bytes

(** Allocates [n] bytes filled with [c]. *)
val make : int -> char -> bytes

(** Allocates [n] bytes initialized with `f i`. *)
val init : int -> f:(int -> char) -> bytes

(** Zero-length byte buffer. *)
val empty : bytes

(** Shallow copy of [b]. *)
val copy : bytes -> bytes

(** Copies immutable [string] into a fresh [bytes] buffer. *)
val of_string : string -> bytes

(** Copies [bytes] into a fresh immutable [string]. *)
val to_string : bytes -> string

(** Extracts `[pos .. pos + len)` into a fresh [bytes] buffer. *)
val sub : bytes -> pos:int -> len:int -> bytes

(** Extracts `[pos .. pos + len)` into a fresh [string]. *)
val sub_string : bytes -> pos:int -> len:int -> string

(** Extends or trims [b] by [left] and [right] bytes. *)
val extend : bytes -> left:int -> right:int -> bytes

(** Fills `[pos .. pos + len)` with [c]. *)
val fill : bytes -> pos:int -> len:int -> char -> unit

(** Overlap-safe copy of [len] bytes from [src] at [src_pos] into [dst] at [dst_pos]. *)
val blit : src:bytes -> src_pos:int -> dst:bytes -> dst_pos:int -> len:int -> unit

(** Copies [len] bytes from immutable [src] at [src_pos] into [dst] at [dst_pos]. *)
val blit_string : src:string -> src_pos:int -> dst:bytes -> dst_pos:int -> len:int -> unit

(** Joins [xs] separated by [sep]. *)
val concat : sep:bytes -> bytes list -> bytes

(** Concatenates two byte buffers. *)
val cat : bytes -> bytes -> bytes

(** Applies [f] to each byte of [b]. *)
val iter : f:(char -> unit) -> bytes -> unit

(** Applies `f i c` to each indexed byte of [b]. *)
val iteri : f:(int -> char -> unit) -> bytes -> unit

(** Maps [f] over [b] into a fresh buffer. *)
val map : f:(char -> char) -> bytes -> bytes

(** Maps `f i c` over [b] into a fresh buffer. *)
val mapi : f:(int -> char -> char) -> bytes -> bytes

(** Left fold of [f] from [init] over [b]. *)
val fold_left : f:('acc -> char -> 'acc) -> init:'acc -> bytes -> 'acc

(** Right fold of [f] over [b] ending at [init]. *)
val fold_right : f:(char -> 'acc -> 'acc) -> bytes -> init:'acc -> 'acc

(** Universal quantifier testing [f] over [b]. *)
val for_all : f:(char -> bool) -> bytes -> bool

(** Existential quantifier testing [f] over [b]. *)
val exists : f:(char -> bool) -> bytes -> bool

(** Strips leading and trailing ASCII whitespace. *)
val trim : bytes -> bytes

(** Escapes special and non-printable bytes. *)
val escaped : bytes -> bytes

(** Lexicographical unsigned-byte comparison. *)
val compare : t -> t -> int

(** Byte equality. *)
val equal : t -> t -> bool

(** Tests whether the buffer begins with [prefix]. *)
val starts_with : prefix:bytes -> bytes -> bool

(** Tests whether the buffer ends with [suffix]. *)
val ends_with : suffix:bytes -> bytes -> bool

(** Returns a lazy sequence reading live bytes of [b]. *)
val to_seq : bytes -> char Stdlib.Seq_base.t

(** Returns an indexed lazy sequence reading live bytes of [b]. *)
val to_seqi : bytes -> (int * char) Stdlib.Seq_base.t

(** Materializes character sequence [s] into a fresh [bytes] buffer. *)
val of_seq : char Stdlib.Seq_base.t -> bytes
