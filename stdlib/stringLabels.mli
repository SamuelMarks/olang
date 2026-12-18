(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [StringLabels] — labeled-argument interface
    to {!String}, including OCaml 5.5 Two-Way substring search, replacement, splitting, and affixes. *)

(** Immutable string type alias. *)
type t = string

(** Returns the byte length of [s]. *)
val length : string -> int

(** Bounds-checked character read at [i]. *)
val get : string -> int -> char

(** Allocates [n] copies of [c]. *)
val make : int -> char -> string

(** Allocates [n] characters initialized with `f i`. *)
val init : int -> f:(int -> char) -> string

(** Empty string `""`. *)
val empty : string

(** Returns [true] iff `length s = 0` (OCaml 5.5). *)
val is_empty : string -> bool

(** Returns a 1-byte string containing [c] (OCaml 5.5). *)
val of_char : char -> string

(** Extracts `[pos .. pos + len)` into a fresh string. *)
val sub : string -> pos:int -> len:int -> string

(** Copies [len] bytes from [src] at [src_pos] into mutable [dst] at [dst_pos]. *)
val blit : src:string -> src_pos:int -> dst:bytes -> dst_pos:int -> len:int -> unit

(** Joins [xs] separated by [sep]. *)
val concat : sep:string -> string list -> string

(** Concatenates two strings. *)
val cat : string -> string -> string

(** Applies [f] to each character of [s]. *)
val iter : f:(char -> unit) -> string -> unit

(** Applies `f i c` to each indexed character of [s]. *)
val iteri : f:(int -> char -> unit) -> string -> unit

(** Maps [f] over [s]. *)
val map : f:(char -> char) -> string -> string

(** Maps `f i c` over [s]. *)
val mapi : f:(int -> char -> char) -> string -> string

(** Left fold of [f] from [init] over [s]. *)
val fold_left : f:('acc -> char -> 'acc) -> init:'acc -> string -> 'acc

(** Right fold of [f] over [s] ending at [init]. *)
val fold_right : f:(char -> 'acc -> 'acc) -> string -> init:'acc -> 'acc

(** Universal quantifier testing [f] over [s]. *)
val for_all : f:(char -> bool) -> string -> bool

(** Existential quantifier testing [f] over [s]. *)
val exists : f:(char -> bool) -> string -> bool

(** Strips leading and trailing ASCII whitespace. *)
val trim : string -> string

(** Escapes special and non-printable bytes. *)
val escaped : string -> string

(** Uppercases ASCII letters. *)
val uppercase_ascii : string -> string

(** Lowercases ASCII letters. *)
val lowercase_ascii : string -> string

(** Tests whether the string starts with [prefix]. *)
val starts_with : prefix:string -> string -> bool

(** Tests whether the string ends with [suffix]. *)
val ends_with : suffix:string -> string -> bool

(** Substring membership of [affix] via Two-Way search (OCaml 5.5). *)
val includes : affix:string -> string -> bool

(** Strips [prefix] when present (OCaml 5.5). *)
val drop_prefix : prefix:string -> string -> string option

(** Strips [suffix] when present (OCaml 5.5). *)
val drop_suffix : suffix:string -> string -> string option

(** Strips both [prefix] and [suffix] when present (OCaml 5.5). *)
val cut_affix : prefix:string -> suffix:string -> string -> string option

(** Takes at most the first [n] bytes of [s] (OCaml 5.5). *)
val take_first : int -> string -> string

(** Takes at most the last [n] bytes of [s] (OCaml 5.5). *)
val take_last : int -> string -> string

(** Drops at most the first [n] bytes of [s] (OCaml 5.5). *)
val drop_first : int -> string -> string

(** Drops at most the last [n] bytes of [s] (OCaml 5.5). *)
val drop_last : int -> string -> string

(** Splits [s] into `(take_first n s, drop_first n s)` (OCaml 5.5). *)
val cut_first : int -> string -> string * string

(** Splits [s] into `(drop_last n s, take_last n s)` (OCaml 5.5). *)
val cut_last : int -> string -> string * string

(** Leftmost match of [sub] at or after [start] via Two-Way search (OCaml 5.5). *)
val find_first : ?start:int -> sub:string -> string -> int option

(** Rightmost match of [sub] at or before [start] via reverse Two-Way search (OCaml 5.5). *)
val find_last : ?start:int -> sub:string -> string -> int option

(** Folds [f] from [init] across all matches of [sub] starting at [start] with optional [overlap] (OCaml 5.5). *)
val find_all :
  ?overlap:bool -> ?start:int -> sub:string -> f:(int -> 'acc -> 'acc) -> string -> init:'acc -> 'acc

(** Replaces leftmost occurrence of [sub] at or after [start] with [by] (OCaml 5.5). *)
val replace_first : ?start:int -> sub:string -> by:string -> string -> string

(** Replaces rightmost occurrence of [sub] at or before [start] with [by] (OCaml 5.5). *)
val replace_last : ?start:int -> sub:string -> by:string -> string -> string

(** Replaces all non-overlapping occurrences of [sub] from [start] with [by] (OCaml 5.5). *)
val replace_all : ?start:int -> sub:string -> by:string -> string -> string

(** Splits around first occurrence of [sep] (OCaml 5.5). *)
val split_first : sep:string -> string -> (string * string) option

(** Splits around last occurrence of [sep] (OCaml 5.5). *)
val split_last : sep:string -> string -> (string * string) option

(** Splits on all non-overlapping occurrences of [sep], trimming empty segments matching [drop] (OCaml 5.5). *)
val split_all : ?drop:(string -> bool) -> sep:string -> string -> string list

(** Splits on single-character delimiter [sep]. *)
val split_on_char : sep:char -> string -> string list

(** Lexicographical unsigned-byte comparison. *)
val compare : t -> t -> int

(** Byte equality. *)
val equal : t -> t -> bool

(** Seeded 30-bit string hash. *)
val seeded_hash : int -> t -> int

(** Unseeded 30-bit string hash. *)
val hash : t -> int

(** Returns a lazy sequence of characters in [s]. *)
val to_seq : string -> char Stdlib.Seq_base.t

(** Returns an indexed lazy sequence of characters in [s]. *)
val to_seqi : string -> (int * char) Stdlib.Seq_base.t

(** Materializes character sequence [seq] into a fresh immutable [string]. *)
val of_seq : char Stdlib.Seq_base.t -> string

(** UTF-8 Damerau-Levenshtein edit distance capped at [limit] (OCaml 5.4/5.5). *)
val edit_distance : ?limit:int -> string -> string -> int

(** Spellchecker selecting closest words from [iter_dict] within `max_dist s` (OCaml 5.4/5.5). *)
val spellcheck :
  ?max_dist:(string -> int) -> ((string -> unit) -> unit) -> string -> string list
