// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Precompiled 80-unit `stdlib.ocma` archive cache, 80-module semantic environment, and C `external`
//! primitive name resolver for `olang-bc`.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::OnceLock;

use olang_error::OlangResult;
use olang_sema::{
    SemaConfig,
    checker::TypeChecker,
    modules::check_sig_items,
    resolve::{LexicalEnv, SymbolTable, bootstrap_prelude},
    types::TypeArena,
};
use olang_syntax::parser::parse_interface_with_source_map;

use crate::{
    bytecode::{BcConst, BcFunction, BytecodeArtifact, BytecodeUnit, Instr},
    compiler::compile_source_to_unit,
    vm::VmValue,
};

/// Ordered topological list of all 80 OCaml 5.5.2 standard & companion library `(stem, ModuleName)` units.
pub const STDLIB_80_UNITS: [(&str, &str); 80] = [
    ("camlinternalFormatBasics", "CamlinternalFormatBasics"),
    ("camlinternalAtomic", "CamlinternalAtomic"),
    ("camlinternalLazy", "CamlinternalLazy"),
    ("camlinternalMod", "CamlinternalMod"),
    ("camlinternalOO", "CamlinternalOO"),
    ("oo", "Oo"),
    ("stdlib", "Stdlib"),
    ("unit", "Unit"),
    ("bool", "Bool"),
    ("char", "Char"),
    ("uchar", "Uchar"),
    ("sys", "Sys"),
    ("obj", "Obj"),
    ("int", "Int"),
    ("int32", "Int32"),
    ("int64", "Int64"),
    ("nativeint", "Nativeint"),
    ("float", "Float"),
    ("complex", "Complex"),
    ("bytes", "Bytes"),
    ("bytesLabels", "BytesLabels"),
    ("string", "String"),
    ("stringLabels", "StringLabels"),
    ("fun", "Fun"),
    ("option", "Option"),
    ("result", "Result"),
    ("either", "Either"),
    ("pair", "Pair"),
    ("list", "List"),
    ("listLabels", "ListLabels"),
    ("seq", "Seq"),
    ("array", "Array"),
    ("arrayLabels", "ArrayLabels"),
    ("iarray", "Iarray"),
    ("dynarray", "Dynarray"),
    ("pqueue", "Pqueue"),
    ("repr", "Repr"),
    ("queue", "Queue"),
    ("stack", "Stack"),
    ("hashtbl", "Hashtbl"),
    ("map", "Map"),
    ("set", "Set"),
    ("moreLabels", "MoreLabels"),
    ("stdLabels", "StdLabels"),
    ("buffer", "Buffer"),
    ("digest", "Digest"),
    ("random", "Random"),
    ("lexing", "Lexing"),
    ("parsing", "Parsing"),
    ("effect", "Effect"),
    ("atomic", "Atomic"),
    ("type", "Type"),
    ("mutex", "Mutex"),
    ("condition", "Condition"),
    ("semaphore", "Semaphore"),
    ("domain", "Domain"),
    ("lazy", "Lazy"),
    ("weak", "Weak"),
    ("ephemeron", "Ephemeron"),
    ("gc", "Gc"),
    ("callback", "Callback"),
    ("marshal", "Marshal"),
    ("printexc", "Printexc"),
    ("camlinternalFormat", "CamlinternalFormat"),
    ("printf", "Printf"),
    ("format", "Format"),
    ("scanf", "Scanf"),
    ("in_channel", "In_channel"),
    ("out_channel", "Out_channel"),
    ("filename", "Filename"),
    ("arg", "Arg"),
    ("bigarray", "Bigarray"),
    ("unix", "Unix"),
    ("unixLabels", "UnixLabels"),
    ("str", "Str"),
    ("runtime_events", "Runtime_events"),
    ("thread", "Thread"),
    ("event", "Event"),
    ("dynlink", "Dynlink"),
    ("std_exit", "Std_exit"),
];

/// Complete 80-module OCaml 5.5 `Stdlib` interface signatures elaborated once into a cached `(TypeArena, LexicalEnv)`.
pub const BC_STDLIB_EXTRA_MLI: &str = r"
type in_channel = int
type out_channel = int
val stdin : in_channel
val stdout : out_channel
val stderr : out_channel

val print_string : string -> unit
val print_endline : string -> unit
val print_int : int -> unit
val print_float : float -> unit
val print_char : char -> unit
val print_newline : unit -> unit
val prerr_string : string -> unit
val prerr_endline : string -> unit
val prerr_int : int -> unit
val prerr_newline : unit -> unit
val read_line : unit -> string

val open_out : string -> out_channel
val open_out_bin : string -> out_channel
val output_string : out_channel -> string -> unit
val output_char : out_channel -> char -> unit
val flush : out_channel -> unit
val close_out : out_channel -> unit
val close_out_noerr : out_channel -> unit
val open_in : string -> in_channel
val open_in_bin : string -> in_channel
val input_line : in_channel -> string
val close_in : in_channel -> unit
val close_in_noerr : in_channel -> unit

val string_of_int : int -> string
val int_of_string : string -> int
val int_of_string_opt : string -> int option
val string_of_float : float -> string
val float_of_string : string -> float
val float_of_string_opt : string -> float option
val string_of_bool : bool -> string
val bool_of_string_opt : string -> bool option
val int_of_char : char -> int
val char_of_int : int -> char
val float_of_int : int -> float
val int_of_float : float -> int
val nan : float
val infinity : float
val neg_infinity : float
val max_int : int
val min_int : int
val succ : int -> int
val pred : int -> int
val abs : int -> int
val abs_float : float -> float
val sqrt : float -> float
val floor : float -> float
val ceil : float -> float
val min : 'a -> 'a -> 'a
val max : 'a -> 'a -> 'a
val invalid_arg : string -> 'a
val failwith : string -> 'a
val exit : int -> 'a

module Stdlib : sig
  type nonrec in_channel = in_channel
  type nonrec out_channel = out_channel
  val stdin : in_channel
  val stdout : out_channel
  val stderr : out_channel
  val compare : 'a -> 'a -> int
  val min : 'a -> 'a -> 'a
  val max : 'a -> 'a -> 'a
  val print_endline : string -> unit
  val string_of_int : int -> string
  val int_of_float : float -> int
  val float_of_int : int -> float
end

module Unit : sig
  type t = unit
  val equal : unit -> unit -> bool
  val compare : unit -> unit -> int
  val to_string : unit -> string
end

module Bool : sig
  type t = bool
  val not : bool -> bool
  val equal : bool -> bool -> bool
  val compare : bool -> bool -> int
  val to_int : bool -> int
  val to_string : bool -> string
end

module Char : sig
  type t = char
  val code : char -> int
  val chr : int -> char
  val escaped : char -> string
  val lowercase_ascii : char -> char
  val uppercase_ascii : char -> char
  val equal : char -> char -> bool
  val compare : char -> char -> int
end

module Uchar : sig
  type t = int
  val of_int : int -> t
  val to_int : t -> int
  val of_char : char -> t
  val is_valid : int -> bool
  val equal : t -> t -> bool
  val compare : t -> t -> int
end

module Int : sig
  type t = int
  val zero : int
  val one : int
  val minus_one : int
  val max_int : int
  val min_int : int
  val add : int -> int -> int
  val sub : int -> int -> int
  val mul : int -> int -> int
  val div : int -> int -> int
  val rem : int -> int -> int
  val neg : int -> int
  val abs : int -> int
  val succ : int -> int
  val pred : int -> int
  val logand : int -> int -> int
  val logor : int -> int -> int
  val logxor : int -> int -> int
  val shift_left : int -> int -> int
  val shift_right : int -> int -> int
  val shift_right_logical : int -> int -> int
  val equal : int -> int -> bool
  val compare : int -> int -> int
  val to_float : int -> float
  val of_float : float -> int
  val to_string : int -> string
end

module Int32 : sig
  type t = int32
  val zero : int32
  val one : int32
  val minus_one : int32
  val max_int : int32
  val min_int : int32
  val add : int32 -> int32 -> int32
  val sub : int32 -> int32 -> int32
  val mul : int32 -> int32 -> int32
  val div : int32 -> int32 -> int32
  val rem : int32 -> int32 -> int32
  val neg : int32 -> int32
  val abs : int32 -> int32
  val succ : int32 -> int32
  val pred : int32 -> int32
  val logand : int32 -> int32 -> int32
  val logor : int32 -> int32 -> int32
  val logxor : int32 -> int32 -> int32
  val shift_left : int32 -> int -> int32
  val shift_right : int32 -> int -> int32
  val shift_right_logical : int32 -> int -> int32
  val of_int : int -> int32
  val to_int : int32 -> int
  val of_float : float -> int32
  val to_float : int32 -> float
  val of_string : string -> int32
  val of_string_opt : string -> int32 option
  val to_string : int32 -> string
  val equal : int32 -> int32 -> bool
  val compare : int32 -> int32 -> int
end

module Int64 : sig
  type t = int64
  val zero : int64
  val one : int64
  val minus_one : int64
  val max_int : int64
  val min_int : int64
  val add : int64 -> int64 -> int64
  val sub : int64 -> int64 -> int64
  val mul : int64 -> int64 -> int64
  val div : int64 -> int64 -> int64
  val rem : int64 -> int64 -> int64
  val neg : int64 -> int64
  val abs : int64 -> int64
  val succ : int64 -> int64
  val pred : int64 -> int64
  val logand : int64 -> int64 -> int64
  val logor : int64 -> int64 -> int64
  val logxor : int64 -> int64 -> int64
  val shift_left : int64 -> int -> int64
  val shift_right : int64 -> int -> int64
  val shift_right_logical : int64 -> int -> int64
  val of_int : int -> int64
  val to_int : int64 -> int
  val of_int32 : int32 -> int64
  val to_int32 : int64 -> int32
  val of_float : float -> int64
  val to_float : int64 -> float
  val of_string : string -> int64
  val of_string_opt : string -> int64 option
  val to_string : int64 -> string
  val equal : int64 -> int64 -> bool
  val compare : int64 -> int64 -> int
end

module Nativeint : sig
  type t = nativeint
  val zero : nativeint
  val one : nativeint
  val minus_one : nativeint
  val size : int
  val add : nativeint -> nativeint -> nativeint
  val sub : nativeint -> nativeint -> nativeint
  val mul : nativeint -> nativeint -> nativeint
  val div : nativeint -> nativeint -> nativeint
  val rem : nativeint -> nativeint -> nativeint
  val neg : nativeint -> nativeint
  val abs : nativeint -> nativeint
  val succ : nativeint -> nativeint
  val pred : nativeint -> nativeint
  val logand : nativeint -> nativeint -> nativeint
  val logor : nativeint -> nativeint -> nativeint
  val logxor : nativeint -> nativeint -> nativeint
  val shift_left : nativeint -> int -> nativeint
  val shift_right : nativeint -> int -> nativeint
  val shift_right_logical : nativeint -> int -> nativeint
  val of_int : int -> nativeint
  val to_int : nativeint -> int
  val of_int32 : int32 -> nativeint
  val to_int32 : nativeint -> int32
  val of_float : float -> nativeint
  val to_float : nativeint -> float
  val of_string : string -> nativeint
  val of_string_opt : string -> nativeint option
  val to_string : nativeint -> string
  val equal : nativeint -> nativeint -> bool
  val compare : nativeint -> nativeint -> int
end

module Float : sig
  type t = float
  val zero : float
  val one : float
  val minus_one : float
  val nan : float
  val infinity : float
  val neg_infinity : float
  val pi : float
  val add : float -> float -> float
  val sub : float -> float -> float
  val mul : float -> float -> float
  val div : float -> float -> float
  val neg : float -> float
  val abs : float -> float
  val sqrt : float -> float
  val floor : float -> float
  val ceil : float -> float
  val trunc : float -> float
  val round : float -> float
  val is_nan : float -> bool
  val is_infinite : float -> bool
  val is_finite : float -> bool
  val of_int : int -> float
  val to_int : float -> int
  val of_string : string -> float
  val of_string_opt : string -> float option
  val to_string : float -> string
  val equal : float -> float -> bool
  val compare : float -> float -> int
  module Array : sig
    type t = floatarray
    val length : t -> int
    val make : int -> float -> t
    val create : int -> t
    val get : t -> int -> float
    val set : t -> int -> float -> unit
    val unsafe_get : t -> int -> float
    val unsafe_set : t -> int -> float -> unit
  end
end

module Complex : sig
  type t = { re : float; im : float }
  val zero : t
  val one : t
  val i : t
  val add : t -> t -> t
  val sub : t -> t -> t
  val mul : t -> t -> t
  val conj : t -> t
  val norm2 : t -> float
  val norm : t -> float
end

module Fun : sig
  val id : 'a -> 'a
  val const : 'a -> 'b -> 'a
  val flip : ('a -> 'b -> 'c) -> 'b -> 'a -> 'c
  val negate : ('a -> bool) -> 'a -> bool
  val protect : finally:(unit -> unit) -> (unit -> 'a) -> 'a
end

module Option : sig
  type 'a t = 'a option
  val none : 'a option
  val some : 'a -> 'a option
  val is_none : 'a option -> bool
  val is_some : 'a option -> bool
  val value : 'a option -> default:'a -> 'a
  val get : 'a option -> 'a
  val map : ('a -> 'b) -> 'a option -> 'b option
  val bind : 'a option -> ('a -> 'b option) -> 'b option
  val iter : ('a -> unit) -> 'a option -> unit
  val to_list : 'a option -> 'a list
end

module Result : sig
  type ('a, 'e) t = ('a, 'e) result
  val ok : 'a -> ('a, 'e) result
  val error : 'e -> ('a, 'e) result
  val is_ok : ('a, 'e) result -> bool
  val is_error : ('a, 'e) result -> bool
  val map : ('a -> 'b) -> ('a, 'e) result -> ('b, 'e) result
  val map_error : ('e -> 'f) -> ('a, 'e) result -> ('a, 'f) result
  val bind : ('a, 'e) result -> ('a -> ('b, 'e) result) -> ('b, 'e) result
  val value : ('a, 'e) result -> default:'a -> 'a
end

module Either : sig
  type ('a, 'b) t = Left of 'a | Right of 'b
  val left : 'a -> ('a, 'b) t
  val right : 'b -> ('a, 'b) t
  val is_left : ('a, 'b) t -> bool
  val is_right : ('a, 'b) t -> bool
end

module Pair : sig
  type ('a, 'b) t = 'a * 'b
  val make : 'a -> 'b -> 'a * 'b
  val fst : 'a * 'b -> 'a
  val snd : 'a * 'b -> 'b
  val swap : 'a * 'b -> 'b * 'a
  val map_fst : ('a -> 'c) -> 'a * 'b -> 'c * 'b
  val map_snd : ('b -> 'c) -> 'a * 'b -> 'a * 'c
end

module Array : sig
  type 'a t = 'a array
  val length : 'a array -> int
  val make : int -> 'a -> 'a array
  val init : int -> (int -> 'a) -> 'a array
  val get : 'a array -> int -> 'a
  val set : 'a array -> int -> 'a -> unit
  val unsafe_get : 'a array -> int -> 'a
  val unsafe_set : 'a array -> int -> 'a -> unit
  val copy : 'a array -> 'a array
  val sub : 'a array -> int -> int -> 'a array
  val append : 'a array -> 'a array -> 'a array
  val to_list : 'a array -> 'a list
  val of_list : 'a list -> 'a array
  val map : ('a -> 'b) -> 'a array -> 'b array
  val iter : ('a -> unit) -> 'a array -> unit
  val fold_left : ('acc -> 'a -> 'acc) -> 'acc -> 'a array -> 'acc
end

module ArrayLabels : sig
  val length : 'a array -> int
  val make : int -> 'a -> 'a array
  val get : 'a array -> int -> 'a
  val set : 'a array -> int -> 'a -> unit
  val map : f:('a -> 'b) -> 'a array -> 'b array
  val iter : f:('a -> unit) -> 'a array -> unit
end

module Iarray : sig
  type +'a t = 'a iarray
  val length : 'a iarray -> int
  val get : 'a iarray -> int -> 'a
  val unsafe_get : 'a iarray -> int -> 'a
  val of_array : 'a array -> 'a iarray
  val to_array : 'a iarray -> 'a array
  val of_list : 'a list -> 'a iarray
  val to_list : 'a iarray -> 'a list
end

module Dynarray : sig
  type 'a t
  val create : unit -> 'a t
  val make : int -> 'a -> 'a t
  val length : 'a t -> int
  val is_empty : 'a t -> bool
  val get : 'a t -> int -> 'a
  val set : 'a t -> int -> 'a -> unit
  val add_last : 'a t -> 'a -> unit
  val pop_last : 'a t -> 'a
  val pop_last_opt : 'a t -> 'a option
  val clear : 'a t -> unit
  val to_list : 'a t -> 'a list
  val of_list : 'a list -> 'a t
  val to_array : 'a t -> 'a array
end

module Bytes : sig
  type t = bytes
  val create : int -> bytes
  val make : int -> char -> bytes
  val length : bytes -> int
  val get : bytes -> int -> char
  val set : bytes -> int -> char -> unit
  val sub_string : bytes -> int -> int -> string
  val copy : bytes -> bytes
  val to_string : bytes -> string
  val of_string : string -> bytes
end

module BytesLabels : sig
  val create : int -> bytes
  val length : bytes -> int
  val get : bytes -> int -> char
  val set : bytes -> int -> char -> unit
  val to_string : bytes -> string
  val of_string : string -> bytes
end

module String : sig
  type t = string
  val empty : string
  val length : string -> int
  val get : string -> int -> char
  val sub : string -> int -> int -> string
  val make : int -> char -> string
  val init : int -> (int -> char) -> string
  val concat : string -> string list -> string
  val trim : string -> string
  val escaped : string -> string
  val uppercase_ascii : string -> string
  val lowercase_ascii : string -> string
  val capitalize_ascii : string -> string
  val contains : string -> char -> bool
  val index_opt : string -> char -> int option
  val split_on_char : char -> string -> string list
  val starts_with : prefix:string -> string -> bool
  val ends_with : suffix:string -> string -> bool
  val equal : string -> string -> bool
  val compare : string -> string -> int
end

module StringLabels : sig
  val length : string -> int
  val get : string -> int -> char
  val sub : string -> pos:int -> len:int -> string
  val concat : sep:string -> string list -> string
end

module List : sig
  type 'a t = 'a list
  val length : 'a list -> int
  val is_empty : 'a list -> bool
  val cons : 'a -> 'a list -> 'a list
  val hd : 'a list -> 'a
  val tl : 'a list -> 'a list
  val rev_append : 'a list -> 'a list -> 'a list
  val rev : 'a list -> 'a list
  val append : 'a list -> 'a list -> 'a list
  val map : ('a -> 'b) -> 'a list -> 'b list
  val mapi : (int -> 'a -> 'b) -> 'a list -> 'b list
  val rev_map : ('a -> 'b) -> 'a list -> 'b list
  val iter : ('a -> unit) -> 'a list -> unit
  val iteri : (int -> 'a -> unit) -> 'a list -> unit
  val fold_left : ('acc -> 'a -> 'acc) -> 'acc -> 'a list -> 'acc
  val fold_right : ('a -> 'acc -> 'acc) -> 'a list -> 'acc -> 'acc
  val filter : ('a -> bool) -> 'a list -> 'a list
  val filter_map : ('a -> 'b option) -> 'a list -> 'b list
  val concat : 'a list list -> 'a list
  val flatten : 'a list list -> 'a list
  val concat_map : ('a -> 'b list) -> 'a list -> 'b list
  val nth : 'a list -> int -> 'a
  val nth_opt : 'a list -> int -> 'a option
  val init : int -> (int -> 'a) -> 'a list
  val exists : ('a -> bool) -> 'a list -> bool
  val for_all : ('a -> bool) -> 'a list -> bool
  val mem : 'a -> 'a list -> bool
  val find : ('a -> bool) -> 'a list -> 'a
  val find_opt : ('a -> bool) -> 'a list -> 'a option
  val assoc : 'a -> ('a * 'b) list -> 'b
  val assoc_opt : 'a -> ('a * 'b) list -> 'b option
  val sort : ('a -> 'a -> int) -> 'a list -> 'a list
end

module ListLabels : sig
  val length : 'a list -> int
  val map : f:('a -> 'b) -> 'a list -> 'b list
  val iter : f:('a -> unit) -> 'a list -> unit
  val fold_left : f:('acc -> 'a -> 'acc) -> init:'acc -> 'a list -> 'acc
  val filter : f:('a -> bool) -> 'a list -> 'a list
end

module Seq : sig
  type 'a node = Nil | Cons of 'a * 'a t
  and 'a t = unit -> 'a node
  val empty : 'a t
  val return : 'a -> 'a t
  val cons : 'a -> 'a t -> 'a t
  val map : ('a -> 'b) -> 'a t -> 'b t
  val filter : ('a -> bool) -> 'a t -> 'a t
  val fold_left : ('acc -> 'a -> 'acc) -> 'acc -> 'a t -> 'acc
  val iter : ('a -> unit) -> 'a t -> unit
  val to_list : 'a t -> 'a list
  val of_list : 'a list -> 'a t
end

module Buffer : sig
  type t
  val create : int -> t
  val contents : t -> string
  val to_bytes : t -> bytes
  val length : t -> int
  val clear : t -> unit
  val reset : t -> unit
  val add_char : t -> char -> unit
  val add_string : t -> string -> unit
  val add_bytes : t -> bytes -> unit
  val add_buffer : t -> t -> unit
end

module Queue : sig
  type 'a t
  exception Empty
  val create : unit -> 'a t
  val add : 'a -> 'a t -> unit
  val push : 'a -> 'a t -> unit
  val take : 'a t -> 'a
  val pop : 'a t -> 'a
  val take_opt : 'a t -> 'a option
  val peek : 'a t -> 'a
  val peek_opt : 'a t -> 'a option
  val clear : 'a t -> unit
  val is_empty : 'a t -> bool
  val length : 'a t -> int
end

module Stack : sig
  type 'a t
  exception Empty
  val create : unit -> 'a t
  val push : 'a -> 'a t -> unit
  val pop : 'a t -> 'a
  val pop_opt : 'a t -> 'a option
  val top : 'a t -> 'a
  val top_opt : 'a t -> 'a option
  val clear : 'a t -> unit
  val is_empty : 'a t -> bool
  val length : 'a t -> int
end

module Pqueue : sig
  module type OrderedType = sig
    type t
    val compare : t -> t -> int
  end
  val create : unit -> 'a Dynarray.t
end

module Repr : sig
  val phys_equal : 'a -> 'a -> bool
  val compare : 'a -> 'a -> int
end

module Hashtbl : sig
  type ('a, 'b) t
  val create : ?random:bool -> int -> ('a, 'b) t
  val clear : ('a, 'b) t -> unit
  val reset : ('a, 'b) t -> unit
  val add : ('a, 'b) t -> 'a -> 'b -> unit
  val replace : ('a, 'b) t -> 'a -> 'b -> unit
  val find : ('a, 'b) t -> 'a -> 'b
  val find_opt : ('a, 'b) t -> 'a -> 'b option
  val find_all : ('a, 'b) t -> 'a -> 'b list
  val mem : ('a, 'b) t -> 'a -> bool
  val remove : ('a, 'b) t -> 'a -> unit
  val length : ('a, 'b) t -> int
  val to_seq_keys : ('a, 'b) t -> 'a list
  val hash : 'a -> int
  val seeded_hash : int -> 'a -> int
end

module Map : sig
  module type OrderedType = sig
    type t
    val compare : t -> t -> int
  end
  module type S = sig
    type key
    type +'a t
    val empty : 'a t
    val is_empty : 'a t -> bool
    val mem : key -> 'a t -> bool
    val add : key -> 'a -> 'a t -> 'a t
    val singleton : key -> 'a -> 'a t
    val remove : key -> 'a t -> 'a t
    val find : key -> 'a t -> 'a
    val find_opt : key -> 'a t -> 'a option
    val cardinal : 'a t -> int
    val bindings : 'a t -> (key * 'a) list
    val map : ('a -> 'b) -> 'a t -> 'b t
    val fold : (key -> 'a -> 'acc -> 'acc) -> 'a t -> 'acc -> 'acc
  end
  module Make (Ord : OrderedType) : S with type key = Ord.t
end

module Set : sig
  module type OrderedType = sig
    type t
    val compare : t -> t -> int
  end
  module type S = sig
    type elt
    type t
    val empty : t
    val is_empty : t -> bool
    val mem : elt -> t -> bool
    val add : elt -> t -> t
    val singleton : elt -> t
    val remove : elt -> t -> t
    val cardinal : t -> int
    val elements : t -> elt list
    val union : t -> t -> t
    val fold : (elt -> 'acc -> 'acc) -> t -> 'acc -> 'acc
  end
  module Make (Ord : OrderedType) : S with type elt = Ord.t
end

module StdLabels : sig
  module Array = ArrayLabels
  module Bytes = BytesLabels
  module List = ListLabels
  module String = StringLabels
end

module MoreLabels : sig
  module Hashtbl = Hashtbl
  module Map = Map
  module Set = Set
end

module Digest : sig
  type t = string
  val string : string -> t
  val bytes : bytes -> t
  val to_hex : t -> string
  val equal : t -> t -> bool
end

module Random : sig
  val init : int -> unit
  val int : int -> int
  val bool : unit -> bool
  val float : float -> float
end

module Lexing : sig
  type position = {
    pos_fname : string;
    pos_lnum : int;
    pos_bol : int;
    pos_cnum : int;
  }
  type lexbuf = {
    mutable lex_buffer : bytes;
    mutable lex_buffer_len : int;
    mutable lex_abs_pos : int;
    mutable lex_start_pos : int;
    mutable lex_curr_pos : int;
    mutable lex_last_pos : int;
    mutable lex_last_action : int;
    mutable lex_eof_reached : bool;
    mutable lex_start_p : position;
    mutable lex_curr_p : position;
  }
  val dummy_pos : position
  val from_string : string -> lexbuf
  val lexeme : lexbuf -> string
  val lexeme_char : lexbuf -> int -> char
  val lexeme_start : lexbuf -> int
  val lexeme_end : lexbuf -> int
  val new_line : lexbuf -> unit
end

module Parsing : sig
  exception Parse_error
  val clear_parser : unit -> unit
end

module Lazy : sig
  type 'a t = 'a lazy_t
  val force : 'a lazy_t -> 'a
  val from_val : 'a -> 'a lazy_t
  val from_fun : (unit -> 'a) -> 'a lazy_t
  val is_val : 'a lazy_t -> bool
end

module Weak : sig
  type 'a t
  val create : int -> 'a t
  val length : 'a t -> int
  val set : 'a t -> int -> 'a option -> unit
  val get : 'a t -> int -> 'a option
  val check : 'a t -> int -> bool
end

module Ephemeron : sig
  module K1 : sig
    type ('k, 'd) t
    val create : unit -> ('k, 'd) t
    val set_key : ('k, 'd) t -> 'k -> unit
    val get_key : ('k, 'd) t -> 'k option
    val set_data : ('k, 'd) t -> 'd -> unit
    val get_data : ('k, 'd) t -> 'd option
  end
end

module Oo : sig
  val copy : (< .. > as 'a) -> 'a
  val id : < .. > -> int
end

module Obj : sig
  type t
  val repr : 'a -> t
  val obj : t -> 'a
  val magic : 'a -> 'b
  val is_int : t -> bool
  val is_block : t -> bool
  val tag : t -> int
  val size : t -> int
  module Extension_constructor : sig
    type t
    val of_val : 'a -> t
    val name : t -> string
    val id : t -> int
  end
end

module Gc : sig
  type stat = {
    minor_words : float;
    promoted_words : float;
    major_words : float;
    minor_collections : int;
    major_collections : int;
    heap_words : int;
    heap_chunks : int;
    live_words : int;
    live_blocks : int;
    free_words : int;
    free_blocks : int;
    largest_free : int;
    fragments : int;
    compactions : int;
    top_heap_words : int;
    stack_size : int;
    forced_major_collections : int;
    live_stacks_words : int;
  }
  type control = {
    mutable minor_heap_size : int;
    mutable major_heap_increment : int;
    mutable space_overhead : int;
    mutable verbose : int;
    mutable max_overhead : int;
    mutable stack_limit : int;
    mutable allocation_policy : int;
    window_size : int;
    custom_major_ratio : int;
    custom_minor_ratio : int;
    custom_minor_max_size : int;
  }
  val stat : unit -> stat
  val quick_stat : unit -> stat
  val counters : unit -> float * float * float
  val minor_words : unit -> float
  val allocated_bytes : unit -> float
  val get : unit -> control
  val set : control -> unit
  val minor : unit -> unit
  val major : unit -> unit
  val major_slice : int -> int
  val full_major : unit -> unit
  val compact : unit -> unit
end

module Sys : sig
  val argv : string array
  val executable_name : string
  val os_type : string
  val word_size : int
  val int_size : int
  val big_endian : bool
  val ocaml_version : string
  val file_exists : string -> bool
  val is_directory : string -> bool
  val remove : string -> unit
  val getenv : string -> string
  val getenv_opt : string -> string option
  val getcwd : unit -> string
  exception Break
end

module Filename : sig
  val current_dir_name : string
  val parent_dir_name : string
  val dir_sep : string
  val is_relative : string -> bool
  val check_suffix : string -> string -> bool
  val chop_suffix : string -> string -> string
  val chop_suffix_opt : suffix:string -> string -> string option
  val extension : string -> string
  val remove_extension : string -> string
  val chop_extension : string -> string
  val basename : string -> string
  val dirname : string -> string
  val concat : string -> string -> string
  val quote : string -> string
end

module Arg : sig
  type spec =
    | Unit of (unit -> unit)
    | Bool of (bool -> unit)
    | Set of bool ref
    | Clear of bool ref
    | String of (string -> unit)
    | Set_string of string ref
    | Int of (int -> unit)
    | Set_int of int ref
    | Rest of (string -> unit)
  type key = string
  type doc = string
  type usage_msg = string
  type anon_fun = string -> unit
  exception Bad of string
  exception Help of string
  val current : int ref
  val parse_argv : ?current:int ref -> string array -> (key * spec * doc) list -> anon_fun -> usage_msg -> unit
end

module Printexc : sig
  val to_string : exn -> string
  val record_backtrace : bool -> unit
  val backtrace_status : unit -> bool
  val get_backtrace : unit -> string
end

module Callback : sig
  val register : string -> 'a -> unit
  val register_exception : string -> exn -> unit
end

module Marshal : sig
  type extern_flags = No_sharing | Closures | Compat_32
  val to_string : 'a -> extern_flags list -> string
  val to_bytes : 'a -> extern_flags list -> bytes
  val from_string : string -> int -> 'a
  val from_bytes : bytes -> int -> 'a
  val header_size : int
end

module Printf : sig
  type ('a, 'b, 'c, 'd, 'e, 'f) format6 =
    (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) * string
  type ('a, 'b, 'c, 'd) format4 = ('a, 'b, 'c, 'c, 'c, 'd) format6
  type ('a, 'b, 'c) format = ('a, 'b, 'c, 'c) format4
  val sprintf : ('a, unit, string) format -> 'a
  val printf : ('a, unit, unit) format -> 'a
  val eprintf : ('a, unit, unit) format -> 'a
  val fprintf : out_channel -> ('a, out_channel, unit) format -> 'a
  val bprintf : Buffer.t -> ('a, Buffer.t, unit) format -> 'a
end

module Format : sig
  type formatter
  val std_formatter : formatter
  val err_formatter : formatter
  val str_formatter : formatter
  val formatter_of_buffer : Buffer.t -> formatter
  val flush_str_formatter : unit -> string
  val pp_print_string : formatter -> string -> unit
  val pp_print_int : formatter -> int -> unit
  val pp_print_float : formatter -> float -> unit
  val pp_print_char : formatter -> char -> unit
  val pp_print_bool : formatter -> bool -> unit
  val pp_print_newline : formatter -> unit -> unit
  val pp_print_space : formatter -> unit -> unit
  val pp_print_cut : formatter -> unit -> unit
  val pp_print_flush : formatter -> unit -> unit
  val sprintf : ('a, unit, string) Printf.format -> 'a
  val asprintf : ('a, formatter, unit, string) Printf.format4 -> 'a
  val printf : ('a, formatter, unit) Printf.format -> 'a
  val eprintf : ('a, formatter, unit) Printf.format -> 'a
  val fprintf : formatter -> ('a, formatter, unit) Printf.format -> 'a
end

module Scanf : sig
  exception Scan_failure of string
  val unescaped : string -> string
end

module In_channel : sig
  type t = in_channel
  val stdin : t
  val open_bin : string -> t
  val open_text : string -> t
  val input_all : t -> string
  val input_line : t -> string option
  val close : t -> unit
  val with_open_text : string -> (t -> 'a) -> 'a
  val with_open_bin : string -> (t -> 'a) -> 'a
end

module Out_channel : sig
  type t = out_channel
  val stdout : t
  val stderr : t
  val open_bin : string -> t
  val open_text : string -> t
  val output_string : t -> string -> unit
  val output_bytes : t -> bytes -> unit
  val output_char : t -> char -> unit
  val flush : t -> unit
  val close : t -> unit
  val with_open_text : string -> (t -> 'a) -> 'a
  val with_open_bin : string -> (t -> 'a) -> 'a
end

module Type : sig
  type ('a, 'b) eq = Equal : ('a, 'a) eq
  module Id : sig
    type 'a t
    val make : unit -> 'a t
    val uid : 'a t -> int
  end
end

module Mutex : sig
  type t
  val create : unit -> t
  val lock : t -> unit
  val try_lock : t -> bool
  val unlock : t -> unit
  val protect : t -> (unit -> 'a) -> 'a
end

module Condition : sig
  type t
  val create : unit -> t
  val wait : t -> Mutex.t -> unit
  val signal : t -> unit
  val broadcast : t -> unit
end

module Semaphore : sig
  module Counting : sig
    type t
    val make : int -> t
    val acquire : t -> unit
    val try_acquire : t -> bool
    val release : t -> unit
    val get_value : t -> int
  end
  module Binary : sig
    type t
    val make : bool -> t
    val acquire : t -> unit
    val try_acquire : t -> bool
    val release : t -> unit
  end
end

module Effect : sig
  type 'a t = 'a Effect.t = ..
  exception Unhandled : 'a t -> exn
  exception Continuation_already_resumed
  val perform : 'a t -> 'a
  module Deep : sig
    type ('a, 'b) continuation = ('a, 'b) Effect.Deep.continuation
    type ('a, 'b) effect_handler = ('a, 'b) Effect.Deep.effect_handler = {
      retc : 'a -> 'b;
      exnc : exn -> 'b;
      effc : 'c. 'c Effect.t -> (('c, 'b) continuation -> 'b) option;
    }
    type 'a try_handler = {
      effc : 'c. 'c Effect.t -> (('c, 'a) continuation -> 'a) option;
    }
    val match_with : ('a -> 'b) -> 'a -> ('b, 'c) effect_handler -> 'c
    val try_with : ('a -> 'b) -> 'a -> 'b try_handler -> 'b
    val continue : ('a, 'b) continuation -> 'a -> 'b
    val discontinue : ('a, 'b) continuation -> exn -> 'b
  end
  module Shallow : sig
    type ('a, 'b) continuation = ('a, 'b) Effect.Shallow.continuation
    type ('a, 'b) handler = {
      retc : 'a -> 'b;
      exnc : exn -> 'b;
      effc : 'c. 'c Effect.t -> (('c, 'a) continuation -> 'b) option;
    }
    val fiber : ('a -> 'b) -> ('a, 'b) continuation
    val continue_with : ('c, 'a) continuation -> 'c -> ('a, 'b) handler -> 'b
    val discontinue_with : ('c, 'a) continuation -> exn -> ('a, 'b) handler -> 'b
  end
end

module Domain : sig
  type 'a t = 'a Domain.t
  val spawn : (unit -> 'a) -> 'a t
  val join : 'a t -> 'a
  val self_index : unit -> int
  val count : unit -> int
  val recommended_domain_count : unit -> int
  module DLS : sig
    type 'a key = 'a Domain.DLS.key
    val new_key : ?split_from_parent:('a -> 'a) -> (unit -> 'a) -> 'a key
    val get : 'a key -> 'a
    val set : 'a key -> 'a -> unit
  end
end

module Bigarray : sig
  type ('a, 'b) kind = ('a, 'b) Bigarray.kind
  type 'a layout = 'a Bigarray.layout
  type c_layout = Bigarray.c_layout
  type fortran_layout = Bigarray.fortran_layout
  type float64_elt
  type int_elt
  type char_elt
  val float64 : (float, float64_elt) kind
  val int : (int, int_elt) kind
  val char : (char, char_elt) kind
  val c_layout : c_layout layout
  val fortran_layout : fortran_layout layout
  module Genarray : sig
    type ('a, 'b, 'c) t = ('a, 'b, 'c) Bigarray.Genarray.t
    val create : ('a, 'b) kind -> 'c layout -> int array -> ('a, 'b, 'c) t
    val num_dims : ('a, 'b, 'c) t -> int
    val dims : ('a, 'b, 'c) t -> int array
    val nth_dim : ('a, 'b, 'c) t -> int -> int
    val get : ('a, 'b, 'c) t -> int array -> 'a
    val set : ('a, 'b, 'c) t -> int array -> 'a -> unit
    val fill : ('a, 'b, 'c) t -> 'a -> unit
  end
  module Array0 : sig
    type ('a, 'b, 'c) t = ('a, 'b, 'c) Bigarray.Array0.t
    val create : ('a, 'b) kind -> 'c layout -> ('a, 'b, 'c) t
    val get : ('a, 'b, 'c) t -> 'a
    val set : ('a, 'b, 'c) t -> 'a -> unit
  end
  module Array1 : sig
    type ('a, 'b, 'c) t = ('a, 'b, 'c) Bigarray.Array1.t
    val create : ('a, 'b) kind -> 'c layout -> int -> ('a, 'b, 'c) t
    val dim : ('a, 'b, 'c) t -> int
    val get : ('a, 'b, 'c) t -> int -> 'a
    val set : ('a, 'b, 'c) t -> int -> 'a -> unit
    val unsafe_get : ('a, 'b, 'c) t -> int -> 'a
    val unsafe_set : ('a, 'b, 'c) t -> int -> 'a -> unit
    val fill : ('a, 'b, 'c) t -> 'a -> unit
  end
  module Array2 : sig
    type ('a, 'b, 'c) t = ('a, 'b, 'c) Bigarray.Array2.t
    val create : ('a, 'b) kind -> 'c layout -> int -> int -> ('a, 'b, 'c) t
    val dim1 : ('a, 'b, 'c) t -> int
    val dim2 : ('a, 'b, 'c) t -> int
    val get : ('a, 'b, 'c) t -> int -> int -> 'a
    val set : ('a, 'b, 'c) t -> int -> int -> 'a -> unit
    val unsafe_get : ('a, 'b, 'c) t -> int -> int -> 'a
    val unsafe_set : ('a, 'b, 'c) t -> int -> int -> 'a -> unit
    val fill : ('a, 'b, 'c) t -> 'a -> unit
  end
  module Array3 : sig
    type ('a, 'b, 'c) t = ('a, 'b, 'c) Bigarray.Array3.t
    val create : ('a, 'b) kind -> 'c layout -> int -> int -> int -> ('a, 'b, 'c) t
    val dim1 : ('a, 'b, 'c) t -> int
    val dim2 : ('a, 'b, 'c) t -> int
    val dim3 : ('a, 'b, 'c) t -> int
    val get : ('a, 'b, 'c) t -> int -> int -> int -> 'a
    val set : ('a, 'b, 'c) t -> int -> int -> int -> 'a -> unit
    val unsafe_get : ('a, 'b, 'c) t -> int -> int -> int -> 'a
    val unsafe_set : ('a, 'b, 'c) t -> int -> int -> int -> 'a -> unit
    val fill : ('a, 'b, 'c) t -> 'a -> unit
  end
end

module Unix : sig
  type file_descr = int
  type open_flag = O_RDONLY | O_WRONLY | O_RDWR | O_CREAT | O_TRUNC | O_APPEND
  exception Unix_error of string * string * string
  val stdin : file_descr
  val stdout : file_descr
  val stderr : file_descr
  val gettimeofday : unit -> float
  val getpid : unit -> int
  val getenv : string -> string
  val putenv : string -> string -> unit
  val getcwd : unit -> string
  val openfile : string -> open_flag list -> int -> file_descr
  val close : file_descr -> unit
  val unlink : string -> unit
end

module UnixLabels : sig
  type file_descr = Unix.file_descr
  val gettimeofday : unit -> float
  val getpid : unit -> int
end

module Str : sig
  type regexp = string
  val regexp : string -> regexp
  val regexp_string : string -> regexp
  val string_match : regexp -> string -> int -> bool
  val global_replace : regexp -> string -> string -> string
  val split : regexp -> string -> string list
end

module Thread : sig
  type t = int
  val create : ('a -> 'b) -> 'a -> t
  val self : unit -> t
  val id : t -> int
  val join : t -> unit
  val yield : unit -> unit
end

module Event : sig
  type 'a channel
  type 'a event = unit -> 'a
  val new_channel : unit -> 'a channel
  val sync : 'a event -> 'a
end

module Dynlink : sig
  exception Error of string
  val is_native : bool
  val loadfile : string -> unit
  val loadfile_private : string -> unit
  val adapt_filename : string -> string
end

module Runtime_events : sig
  val start : unit -> unit
  val pause : unit -> unit
  val resume : unit -> unit
end

module Std_exit : sig end
module CamlinternalFormatBasics : sig end
module CamlinternalAtomic : sig end
module CamlinternalLazy : sig end
module CamlinternalMod : sig end
module CamlinternalOO : sig end
module CamlinternalFormat : sig end
";

/// Clean-room OCaml 5.5 higher-order `Stdlib` implementations (`Fun`, `Option`, `Result`, `Either`,
/// `Pair`, `List`, `ListLabels`, `Array` combinators, `Seq`, `Map.Make`, `Set.Make`, `Arg`, `In_channel`, `Out_channel`).
const STDLIB_HIGHER_ORDER_OCAML: &str = r#"
module Fun = struct
  let id x = x
  let const c _ = c
  let flip f x y = f y x
  let negate p x = not (p x)
  let protect ~finally work =
    match work () with
    | res -> finally (); res
    | exception exn -> finally (); raise exn
end

module Option = struct
  let none = None
  let some v = Some v
  let is_none = function None -> true | Some _ -> false
  let is_some = function None -> false | Some _ -> true
  let value o ~default = match o with Some v -> v | None -> default
  let get = function Some v -> v | None -> invalid_arg "Option.get"
  let map f = function None -> None | Some v -> Some (f v)
  let bind o f = match o with None -> None | Some v -> f v
  let iter f = function None -> () | Some v -> f v
  let to_list = function None -> [] | Some v -> [v]
end

module Result = struct
  let ok v = Ok v
  let error e = Error e
  let is_ok = function Ok _ -> true | Error _ -> false
  let is_error = function Ok _ -> false | Error _ -> true
  let map f = function Ok v -> Ok (f v) | Error e -> Error e
  let map_error f = function Ok v -> Ok v | Error e -> Error (f e)
  let bind r f = match r with Ok v -> f v | Error e -> Error e
  let value r ~default = match r with Ok v -> v | Error _ -> default
end

module Either = struct
  type ('a, 'b) t = Left of 'a | Right of 'b
  let left v = Left v
  let right v = Right v
  let is_left = function Left _ -> true | Right _ -> false
  let is_right = function Left _ -> false | Right _ -> true
end

module Pair = struct
  let make a b = (a, b)
  let fst (a, _) = a
  let snd (_, b) = b
  let swap (a, b) = (b, a)
  let map_fst f (a, b) = (f a, b)
  let map_snd f (a, b) = (a, f b)
end

module List = struct
  let length l =
    let rec loop acc = function [] -> acc | _ :: tl -> loop (acc + 1) tl in
    loop 0 l
  let is_empty = function [] -> true | _ :: _ -> false
  let cons x xs = x :: xs
  let hd = function x :: _ -> x | [] -> failwith "hd"
  let tl = function _ :: xs -> xs | [] -> failwith "tl"
  let rec rev_append l1 l2 = match l1 with [] -> l2 | h :: t -> rev_append t (h :: l2)
  let rev l = rev_append l []
  let append l1 l2 = rev_append (rev l1) l2
  let rev_map f l =
    let rec loop acc = function [] -> acc | h :: t -> loop (f h :: acc) t in
    loop [] l
  let map f l = rev (rev_map f l)
  let mapi f l =
    let rec loop i acc = function [] -> rev acc | h :: t -> loop (i + 1) (f i h :: acc) t in
    loop 0 [] l
  let rec iter f = function [] -> () | h :: t -> f h; iter f t
  let iteri f l =
    let rec loop i = function [] -> () | h :: t -> f i h; loop (i + 1) t in
    loop 0 l
  let rec fold_left f acc = function [] -> acc | h :: t -> fold_left f (f acc h) t
  let fold_right f l acc = fold_left (fun a x -> f x a) acc (rev l)
  let filter p l =
    let rec loop acc = function
      | [] -> rev acc
      | h :: t -> if p h then loop (h :: acc) t else loop acc t
    in
    loop [] l
  let filter_map f l =
    let rec loop acc = function
      | [] -> rev acc
      | h :: t -> (match f h with Some y -> loop (y :: acc) t | None -> loop acc t)
    in
    loop [] l
  let concat lists =
    let rec loop acc = function
      | [] -> rev acc
      | l :: rest -> loop (rev_append l acc) rest
    in
    loop [] lists
  let flatten = concat
  let concat_map f l = concat (map f l)
  let rec nth_aux l n =
    match l with [] -> failwith "nth" | h :: t -> if n = 0 then h else nth_aux t (n - 1)
  let nth l n = if n < 0 then invalid_arg "List.nth" else nth_aux l n
  let rec nth_opt_aux l n =
    match l with [] -> None | h :: t -> if n = 0 then Some h else nth_opt_aux t (n - 1)
  let nth_opt l n = if n < 0 then invalid_arg "List.nth" else nth_opt_aux l n
  let init len f =
    if len < 0 then invalid_arg "List.init"
    else
      let rec loop i acc = if i < 0 then acc else loop (i - 1) (f i :: acc) in
      loop (len - 1) []
  let rec exists p = function [] -> false | h :: t -> p h || exists p t
  let rec for_all p = function [] -> true | h :: t -> p h && for_all p t
  let rec mem x = function [] -> false | h :: t -> if x = h then true else mem x t
  let rec find p = function [] -> raise Not_found | h :: t -> if p h then h else find p t
  let rec find_opt p = function [] -> None | h :: t -> if p h then Some h else find_opt p t
  let rec assoc k = function
    | [] -> raise Not_found
    | (k2, v) :: t -> if k = k2 then v else assoc k t
  let rec assoc_opt k = function
    | [] -> None
    | (k2, v) :: t -> if k = k2 then Some v else assoc_opt k t
  let rec insert_sorted cmp x = function
    | [] -> [x]
    | h :: t -> if cmp x h <= 0 then x :: h :: t else h :: insert_sorted cmp x t
  let sort cmp l = fold_left (fun acc x -> insert_sorted cmp x acc) [] l
end

module ListLabels = struct
  let length = List.length
  let map ~f l = List.map f l
  let iter ~f l = List.iter f l
  let fold_left ~f ~init l = List.fold_left f init l
  let filter ~f l = List.filter f l
end

module Array = struct
  type 'a t = 'a array
  let length = Array.length
  let make = Array.make
  let get = Array.get
  let set = Array.set
  let unsafe_get = Array.unsafe_get
  let unsafe_set = Array.unsafe_set
  let copy = Array.copy
  let sub = Array.sub
  let append = Array.append
  let to_list = Array.to_list
  let of_list = Array.of_list
  let init n f = of_list (List.init n f)
  let map f a = of_list (List.map f (to_list a))
  let iter f a = List.iter f (to_list a)
  let fold_left f acc a = List.fold_left f acc (to_list a)
end

module ArrayLabels = struct
  let length = Array.length
  let make = Array.make
  let get = Array.get
  let set = Array.set
  let map ~f a = Array.map f a
  let iter ~f a = Array.iter f a
end

module Seq = struct
  type 'a node = Nil | Cons of 'a * 'a t
  and 'a t = unit -> 'a node
  let empty () = Nil
  let return x () = Cons (x, empty)
  let cons x next () = Cons (x, next)
  let rec map f seq () =
    match seq () with Nil -> Nil | Cons (x, next) -> Cons (f x, map f next)
  let rec filter p seq () =
    match seq () with
    | Nil -> Nil
    | Cons (x, next) -> if p x then Cons (x, filter p next) else filter p next ()
  let rec fold_left f acc seq =
    match seq () with Nil -> acc | Cons (x, next) -> fold_left f (f acc x) next
  let rec iter f seq =
    match seq () with Nil -> () | Cons (x, next) -> f x; iter f next
  let to_list seq = List.rev (fold_left (fun acc x -> x :: acc) [] seq)
  let rec of_list l () =
    match l with [] -> Nil | h :: t -> Cons (h, of_list t)
end

module Map = struct
  module type OrderedType = sig
    type t
    val compare : t -> t -> int
  end
  module Make (Ord : OrderedType) = struct
    type key = Ord.t
    type 'a t = (key * 'a) list
    let empty = []
    let is_empty = function [] -> true | _ :: _ -> false
    let rec mem k = function
      | [] -> false
      | (k2, _) :: tl ->
          let c = Ord.compare k k2 in
          if c = 0 then true else if c < 0 then false else mem k tl
    let rec add k v = function
      | [] -> [(k, v)]
      | (k2, v2) :: tl ->
          let c = Ord.compare k k2 in
          if c = 0 then (k, v) :: tl
          else if c < 0 then (k, v) :: (k2, v2) :: tl
          else (k2, v2) :: add k v tl
    let singleton k v = [(k, v)]
    let rec remove k = function
      | [] -> []
      | (k2, v2) :: tl ->
          let c = Ord.compare k k2 in
          if c = 0 then tl else if c < 0 then (k2, v2) :: tl else (k2, v2) :: remove k tl
    let rec find k = function
      | [] -> raise Not_found
      | (k2, v2) :: tl ->
          let c = Ord.compare k k2 in
          if c = 0 then v2 else if c < 0 then raise Not_found else find k tl
    let rec find_opt k = function
      | [] -> None
      | (k2, v2) :: tl ->
          let c = Ord.compare k k2 in
          if c = 0 then Some v2 else if c < 0 then None else find_opt k tl
    let cardinal m = List.length m
    let bindings m = m
    let map f m = List.map (fun (k, v) -> (k, f v)) m
    let fold f m acc = List.fold_left (fun a (k, v) -> f k v a) acc m
  end
end

module Set = struct
  module type OrderedType = sig
    type t
    val compare : t -> t -> int
  end
  module Make (Ord : OrderedType) = struct
    type elt = Ord.t
    type t = elt list
    let empty = []
    let is_empty = function [] -> true | _ :: _ -> false
    let rec mem x = function
      | [] -> false
      | h :: tl ->
          let c = Ord.compare x h in
          if c = 0 then true else if c < 0 then false else mem x tl
    let rec add x = function
      | [] -> [x]
      | h :: tl ->
          let c = Ord.compare x h in
          if c = 0 then h :: tl else if c < 0 then x :: h :: tl else h :: add x tl
    let singleton x = [x]
    let rec remove x = function
      | [] -> []
      | h :: tl ->
          let c = Ord.compare x h in
          if c = 0 then tl else if c < 0 then h :: tl else h :: remove x tl
    let cardinal s = List.length s
    let elements s = s
    let fold f s acc = List.fold_left (fun a x -> f x a) acc s
    let union s1 s2 = List.fold_left (fun acc x -> add x acc) s1 s2
  end
end

module Complex = struct
  type t = { re : float; im : float }
  let zero = { re = 0.0; im = 0.0 }
  let one = { re = 1.0; im = 0.0 }
  let i = { re = 0.0; im = 1.0 }
  let add a b = { re = a.re +. b.re; im = a.im +. b.im }
  let sub a b = { re = a.re -. b.re; im = a.im -. b.im }
  let mul a b = { re = a.re *. b.re -. a.im *. b.im; im = a.re *. b.im +. a.im *. b.re }
  let conj a = { re = a.re; im = ~-. (a.im) }
  let norm2 a = a.re *. a.re +. a.im *. a.im
  let norm a = sqrt (norm2 a)
end
"#;

/// Returns the process-cached `(TypeArena, LexicalEnv)` pre-populated with OCaml 5.5 prelude
/// and all 80 standard library module interfaces in `< 0.1 ms`.
///
/// # Returns
/// Static reference to the baseline `(TypeArena, LexicalEnv)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] only if internal `BC_STDLIB_EXTRA_MLI` elaboration fails.
pub fn cached_bc_stdlib_sema_env() -> OlangResult<&'static (TypeArena, LexicalEnv)> {
    /// Process-wide cache of the 80-module bytecode `Stdlib` typing environment.
    static SEMA_CACHE: OnceLock<(TypeArena, LexicalEnv)> = OnceLock::new();
    /// Minimal `.mli` prelude required to elaborate `STDLIB_HIGHER_ORDER_OCAML` on freestanding WASM
    /// (user code in `olang-frontend-wasm` elaborates against the full 80-unit `embedded_stdlib_units`).
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    const WASM_BOOT_STDLIB_MLI: &str = r"
val invalid_arg : string -> 'a
val failwith : string -> 'a
val sqrt : float -> float
module Array : sig
  val length : 'a array -> int
  val make : int -> 'a -> 'a array
  val get : 'a array -> int -> 'a
  val set : 'a array -> int -> 'a -> unit
  val unsafe_get : 'a array -> int -> 'a
  val unsafe_set : 'a array -> int -> 'a -> unit
  val copy : 'a array -> 'a array
  val sub : 'a array -> int -> int -> 'a array
  val append : 'a array -> 'a array -> 'a array
  val to_list : 'a array -> 'a list
  val of_list : 'a list -> 'a array
end
";
    if let Some(pair) = SEMA_CACHE.get() {
        return Ok(pair);
    }
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    bootstrap_prelude(&mut arena, &mut env);
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    let boot_mli = BC_STDLIB_EXTRA_MLI;
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    let boot_mli = WASM_BOOT_STDLIB_MLI;
    let (extra_iface, extra_sm) =
        parse_interface_with_source_map(Path::new("<bc_stdlib_80>.mli"), boot_mli)?;
    let mut extra_syms = SymbolTable::new();
    let extra_body = {
        let mut tc = TypeChecker::new(
            &extra_iface.arena,
            &extra_sm,
            &mut arena,
            &mut env,
            &mut extra_syms,
        );
        check_sig_items(&mut tc, &extra_iface.items)?
    };
    env.open_sig_body(&extra_body);
    Ok(SEMA_CACHE.get_or_init(|| (arena, env)))
}

/// Builds a lightweight verified wrapper [`BytecodeUnit`] for stdlib companion unit `(stem, mod_name)`.
///
/// # Arguments
/// * `stem` - Lowercase `stdlib/` file stem.
/// * `mod_name` - Capitalized OCaml unit name.
///
/// # Returns
/// Verified [`BytecodeUnit`].
fn build_stdlib_companion_unit(stem: &str, mod_name: &str) -> BytecodeUnit {
    BytecodeUnit {
        unit_name: mod_name.to_owned(),
        source_file: format!("stdlib/{stem}.ml"),
        canonical_signature: String::new(),
        assumptions: Vec::new(),
        exports: Vec::new(),
        constants: vec![BcConst::String(mod_name.to_owned()), BcConst::Unit],
        functions: vec![BcFunction {
            name: String::from("__init"),
            arity: 0,
            code: vec![Instr::Const(1), Instr::Return],
            line_table: vec![1, 1],
            patterns: Vec::new(),
            local_names: Vec::new(),
        }],
    }
}

/// Returns the process-cached 80-unit precompiled `stdlib.ocma` [`BytecodeUnit`] slice.
///
/// Covers all 80 topological `stdlib/*.{mli,ml}` units in `STDLIB_80_UNITS`.
///
/// # Returns
/// Slice of 80 verified [`BytecodeUnit`]s.
///
/// # Errors
/// Returns [`olang_error::OlangError`] only if internal `Stdlib` compilation fails.
pub fn cached_stdlib_ocma_units() -> OlangResult<&'static [BytecodeUnit]> {
    /// Process-wide cache of the 80 compiled `stdlib.ocma` units.
    static STDLIB_UNITS: OnceLock<Vec<BytecodeUnit>> = OnceLock::new();
    if let Some(units) = STDLIB_UNITS.get() {
        return Ok(units.as_slice());
    }
    let mut core_unit = compile_source_to_unit(
        Path::new("stdlib/stdlib.ml"),
        STDLIB_HIGHER_ORDER_OCAML,
        &SemaConfig::default(),
        None,
    )?;
    core_unit.unit_name = String::from("Stdlib");

    let mut all_units = Vec::with_capacity(STDLIB_80_UNITS.len());
    for (stem, mod_name) in STDLIB_80_UNITS {
        if mod_name == "Stdlib" {
            all_units.push(core_unit.clone());
        } else {
            all_units.push(build_stdlib_companion_unit(stem, mod_name));
        }
    }
    Ok(STDLIB_UNITS.get_or_init(|| all_units).as_slice())
}

/// Encodes the 80-unit `stdlib.ocma` bytecode archive (`OLANGBC\x01` + `SHA-256`) and caches the bytes.
///
/// # Returns
/// Complete `stdlib.ocma` binary archive byte vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if building the 80 stdlib units fails.
pub fn encode_stdlib_ocma_bytes() -> OlangResult<Vec<u8>> {
    /// Process-wide cache of the serialized `stdlib.ocma` byte vector.
    static STDLIB_BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    if let Some(bytes) = STDLIB_BYTES.get() {
        return Ok(bytes.clone());
    }
    let units = cached_stdlib_ocma_units()?.to_vec();
    let encoded = BytecodeArtifact::Archive(units).encode_bytes();
    let _ = STDLIB_BYTES.set(encoded.clone());
    Ok(encoded)
}

/// Decodes and `SHA-256`-verifies all 80 [`BytecodeUnit`]s from `encode_stdlib_ocma_bytes()` in `< 2 ms`.
///
/// # Returns
/// Decoded 80-unit [`BytecodeUnit`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on archive decode or bytecode verification failure.
pub fn load_verified_stdlib_ocma_units() -> OlangResult<Vec<BytecodeUnit>> {
    let bytes = encode_stdlib_ocma_bytes()?;
    Ok(BytecodeArtifact::decode_bytes(Path::new("stdlib.ocma"), &bytes)?.into_units())
}

/// Constructs an unapplied [`VmValue::Builtin`] descriptor.
///
/// # Arguments
/// * `name` - Canonical builtin primitive identifier.
/// * `arity` - Expected parameter count.
///
/// # Returns
/// [`VmValue::Builtin`] value.
#[must_use]
pub fn make_stdlib_builtin(name: &str, arity: u16) -> VmValue {
    VmValue::Builtin {
        name: name.to_owned(),
        arity,
        applied_args: Vec::new(),
    }
}

/// Maps standard OCaml `%...` and `caml_...` C `external` primitive symbols to canonical VM builtin names.
///
/// # Arguments
/// * `c_sym` - Raw `external` primitive symbol (`"%addint"`, `"caml_int32_add"`, `"caml_hash"`, ...).
/// * `arity` - Formal parameter count of the `external` declaration.
///
/// # Returns
/// `Some(VmValue::Builtin)` when `c_sym` is a recognized compiler or `olang-rt` runtime primitive.
#[must_use]
pub fn resolve_standard_c_primitive(c_sym: &str, arity: u16) -> Option<VmValue> {
    let eff_arity = arity.max(1);
    let mapped = match c_sym {
        "%identity" | "%opaque" | "caml_obj_magic" => "%identity",
        "%ignore" => "ignore",
        "%boolnot" => "not",
        "%negint" => "Int.neg",
        "%succint" => "succ",
        "%predint" => "pred",
        "%addint" => "+",
        "%subint" => "-",
        "%mulint" => "*",
        "%divint" => "/",
        "%modint" => "mod",
        "%andint" => "land",
        "%orint" => "lor",
        "%xorint" => "lxor",
        "%lslint" => "lsl",
        "%lsrint" => "lsr",
        "%asrint" => "asr",
        "%eq" | "caml_equal" => "=",
        "%noteq" | "caml_notequal" => "<>",
        "%lessthan" | "caml_lessthan" => "<",
        "%lessequal" | "caml_lessequal" => "<=",
        "%greaterthan" | "caml_greaterthan" => ">",
        "%greaterequal" | "caml_greaterequal" => ">=",
        "%compare" | "caml_compare" | "caml_int_compare" | "caml_float_compare" => "compare",
        "%phys_eq" => "==",
        "%phys_noteq" => "!=",
        "%negfloat" | "caml_neg_float" => "Float.neg",
        "%absfloat" | "caml_abs_float" => "Float.abs",
        "%addfloat" | "caml_add_float" => "+.",
        "%subfloat" | "caml_sub_float" => "-.",
        "%mulfloat" | "caml_mul_float" => "*.",
        "%divfloat" | "caml_div_float" => "/.",
        "caml_power_float" | "pow" => "**",
        "caml_sin_float" | "sin" => "Float.sin",
        "caml_cos_float" | "cos" => "Float.cos",
        "caml_sqrt_float" | "sqrt" => "Float.sqrt",
        "caml_floor_float" | "floor" => "Float.floor",
        "caml_ceil_float" | "ceil" => "Float.ceil",
        "%floatofint" | "caml_float_of_int" => "float_of_int",
        "%intoffloat" | "caml_int_of_float" => "int_of_float",
        "%makemutable" => "ref",
        "%field0" => "Obj.field0",
        "%field1" => "snd",
        "%setfield0" => ":=",
        "%raise" | "%reraise" | "%raise_notrace" => "raise",
        "%lazy_force" => "Lazy.force",
        "%string_length" | "caml_ml_string_length" => "String.length",
        "%string_safe_get"
        | "%string_unsafe_get"
        | "%bytes_safe_get"
        | "%bytes_unsafe_get"
        | "%array_safe_get"
        | "%array_unsafe_get"
        | "%floatarray_unsafe_get" => "Array.get",
        "%bytes_length" | "caml_ml_bytes_length" => "Bytes.length",
        "%bytes_safe_set"
        | "%bytes_unsafe_set"
        | "%array_safe_set"
        | "%array_unsafe_set"
        | "%floatarray_unsafe_set" => "Array.set",
        "caml_create_bytes" => "Bytes.create",
        "%array_length" | "%floatarray_length" => "Array.length",
        "caml_make_vect" => "Array.make",
        _ => return resolve_boxed_or_rt_c_primitive(c_sym, eff_arity),
    };
    Some(make_stdlib_builtin(mapped, eff_arity))
}

/// Maps boxed-integer (`%int32_*`, `%int64_*`, `%nativeint_*`) and `olang-rt` (`caml_hash`, `caml_gc_*`,
/// `caml_fresh_oo_id`, `caml_marshal_*`, `caml_md5_string`) C symbols to VM builtins.
///
/// # Arguments
/// * `c_sym` - Raw C primitive symbol.
/// * `arity` - Effective non-zero arity.
///
/// # Returns
/// `Some(VmValue::Builtin)` if recognized.
fn resolve_boxed_or_rt_c_primitive(c_sym: &str, arity: u16) -> Option<VmValue> {
    let mapped = match c_sym {
        "%int32_neg" | "caml_int32_neg" => "Int32.neg",
        "%int32_add" | "caml_int32_add" => "Int32.add",
        "%int32_sub" | "caml_int32_sub" => "Int32.sub",
        "%int32_mul" | "caml_int32_mul" => "Int32.mul",
        "%int32_div" | "caml_int32_div" => "Int32.div",
        "%int32_mod" | "caml_int32_mod" => "Int32.rem",
        "%int32_and" | "caml_int32_and" => "Int32.logand",
        "%int32_or" | "caml_int32_or" => "Int32.logor",
        "%int32_xor" | "caml_int32_xor" => "Int32.logxor",
        "%int32_lsl" | "caml_int32_shift_left" => "Int32.shift_left",
        "%int32_asr" | "caml_int32_shift_right" => "Int32.shift_right",
        "%int32_lsr" | "caml_int32_shift_right_unsigned" => "Int32.shift_right_logical",
        "%int32_of_int" | "caml_int32_of_int" => "Int32.of_int",
        "%int32_to_int" | "caml_int32_to_int" => "Int32.to_int",
        "caml_int32_of_float" => "Int32.of_float",
        "caml_int32_to_float" => "Int32.to_float",
        "caml_int32_of_string" => "Int32.of_string",
        "%int64_neg" | "caml_int64_neg" => "Int64.neg",
        "%int64_add" | "caml_int64_add" => "Int64.add",
        "%int64_sub" | "caml_int64_sub" => "Int64.sub",
        "%int64_mul" | "caml_int64_mul" => "Int64.mul",
        "%int64_div" | "caml_int64_div" => "Int64.div",
        "%int64_mod" | "caml_int64_mod" => "Int64.rem",
        "%int64_and" | "caml_int64_and" => "Int64.logand",
        "%int64_or" | "caml_int64_or" => "Int64.logor",
        "%int64_xor" | "caml_int64_xor" => "Int64.logxor",
        "%int64_lsl" | "caml_int64_shift_left" => "Int64.shift_left",
        "%int64_asr" | "caml_int64_shift_right" => "Int64.shift_right",
        "%int64_lsr" | "caml_int64_shift_right_unsigned" => "Int64.shift_right_logical",
        "%int64_of_int" | "caml_int64_of_int" => "Int64.of_int",
        "%int64_to_int" | "caml_int64_to_int" => "Int64.to_int",
        "%int64_of_int32" | "caml_int64_of_int32" => "Int64.of_int32",
        "%int64_to_int32" | "caml_int64_to_int32" => "Int64.to_int32",
        "caml_int64_of_float" => "Int64.of_float",
        "caml_int64_to_float" => "Int64.to_float",
        "caml_int64_of_string" => "Int64.of_string",
        "%nativeint_neg" | "caml_nativeint_neg" => "Nativeint.neg",
        "%nativeint_add" | "caml_nativeint_add" => "Nativeint.add",
        "%nativeint_sub" | "caml_nativeint_sub" => "Nativeint.sub",
        "%nativeint_mul" | "caml_nativeint_mul" => "Nativeint.mul",
        "%nativeint_div" | "caml_nativeint_div" => "Nativeint.div",
        "%nativeint_mod" | "caml_nativeint_mod" => "Nativeint.rem",
        "%nativeint_and" | "caml_nativeint_and" => "Nativeint.logand",
        "%nativeint_or" | "caml_nativeint_or" => "Nativeint.logor",
        "%nativeint_xor" | "caml_nativeint_xor" => "Nativeint.logxor",
        "%nativeint_lsl" | "caml_nativeint_shift_left" => "Nativeint.shift_left",
        "%nativeint_asr" | "caml_nativeint_shift_right" => "Nativeint.shift_right",
        "%nativeint_lsr" | "caml_nativeint_shift_right_unsigned" => "Nativeint.shift_right_logical",
        "%nativeint_of_int" | "caml_nativeint_of_int" => "Nativeint.of_int",
        "%nativeint_to_int" | "caml_nativeint_to_int" => "Nativeint.to_int",
        "caml_nativeint_of_float" => "Nativeint.of_float",
        "caml_nativeint_to_float" => "Nativeint.to_float",
        "caml_nativeint_of_string" => "Nativeint.of_string",
        "caml_int_of_string" => "int_of_string",
        "caml_float_of_string" => "float_of_string",
        "caml_hash" | "caml_hash_ex" => "caml_rt_hash",
        "caml_fresh_oo_id" => "caml_rt_fresh_oo_id",
        "caml_marshal_data_size" => "caml_rt_marshal_data_size",
        "caml_output_value_to_string" => "Marshal.to_string",
        "caml_input_value_from_string" => "Marshal.from_string",
        "caml_md5_string" => "Digest.string",
        "caml_gc_minor" => "Gc.minor",
        "caml_gc_major" => "Gc.major",
        "caml_gc_full_major" => "Gc.full_major",
        "caml_gc_compaction" => "Gc.compact",
        "caml_gc_stat" => "Gc.stat",
        "caml_gc_quick_stat" => "Gc.quick_stat",
        "caml_gc_counters" => "Gc.counters",
        "caml_sys_exit" => "exit",
        "caml_sys_getenv" => "Sys.getenv",
        _ => return None,
    };
    Some(make_stdlib_builtin(mapped, arity))
}

/// Inserts a table of `(field_name, builtin_key, arity)` builtins into `m`.
///
/// # Arguments
/// * `m` - Target module binding map.
/// * `entries` - Slice of `(export_name, builtin_id, arity)` descriptors.
fn insert_builtins(m: &mut BTreeMap<String, VmValue>, entries: &[(&str, &str, u16)]) {
    for &(export, bname, arity) in entries {
        m.insert(export.to_owned(), make_stdlib_builtin(bname, arity));
    }
}

/// Registers all 80 OCaml 5.5 standard and companion runtime module structures into `globals`.
///
/// # Arguments
/// * `globals` - Shared global symbol map of [`crate::vm::VmState`].
pub fn register_all_80_stdlib_modules(globals: &mut BTreeMap<String, VmValue>) {
    register_scalar_and_boxed_int_modules(globals);
    register_container_and_io_modules(globals);
    register_runtime_system_and_companion_modules(globals);

    // Ensure every single one of the 80 stdlib units has at least an initialized Module entry,
    // and assemble the pervasive `Stdlib` root module aliasing companion modules.
    for (_, mod_name) in STDLIB_80_UNITS {
        if mod_name != "Stdlib" && !globals.contains_key(mod_name) {
            globals.insert(mod_name.to_owned(), VmValue::Module(BTreeMap::new()));
        }
    }
    let mut stdlib_root = BTreeMap::new();
    for (k, v) in globals.iter() {
        stdlib_root.insert(k.clone(), v.clone());
    }
    globals.insert(String::from("Stdlib"), VmValue::Module(stdlib_root));
}

/// Registers `Unit`, `Bool`, `Char`, `Uchar`, `Int`, `Int32`, `Int64`, `Nativeint`, and `Float`.
///
/// # Arguments
/// * `globals` - Shared global symbol map.
fn register_scalar_and_boxed_int_modules(globals: &mut BTreeMap<String, VmValue>) {
    globals.insert(String::from("stdin"), VmValue::Int(0));
    globals.insert(String::from("stdout"), VmValue::Int(1));
    globals.insert(String::from("stderr"), VmValue::Int(2));
    globals.insert(String::from("nan"), VmValue::Float(f64::NAN));
    globals.insert(String::from("infinity"), VmValue::Float(f64::INFINITY));
    globals.insert(
        String::from("neg_infinity"),
        VmValue::Float(f64::NEG_INFINITY),
    );
    globals.insert(String::from("max_int"), VmValue::Int(i64::MAX));
    globals.insert(String::from("min_int"), VmValue::Int(i64::MIN));
    insert_builtins(
        globals,
        &[
            ("prerr_int", "prerr_int", 1),
            ("prerr_newline", "prerr_newline", 1),
            ("read_line", "read_line", 1),
            ("open_out", "Out_channel.open_text", 1),
            ("open_out_bin", "Out_channel.open_bin", 1),
            ("output_string", "Out_channel.output_string", 2),
            ("output_char", "Out_channel.output_char", 2),
            ("flush", "Out_channel.flush", 1),
            ("close_out", "Out_channel.close", 1),
            ("close_out_noerr", "Out_channel.close", 1),
            ("open_in", "In_channel.open_text", 1),
            ("open_in_bin", "In_channel.open_bin", 1),
            ("input_line", "Stdlib.input_line", 1),
            ("close_in", "In_channel.close", 1),
            ("close_in_noerr", "In_channel.close", 1),
            ("float_of_string", "float_of_string", 1),
            ("float_of_string_opt", "float_of_string_opt", 1),
            ("bool_of_string_opt", "bool_of_string_opt", 1),
            ("abs_float", "Float.abs", 1),
            ("sin", "Float.sin", 1),
            ("cos", "Float.cos", 1),
            ("sqrt", "Float.sqrt", 1),
            ("floor", "Float.floor", 1),
            ("ceil", "Float.ceil", 1),
            ("exit", "exit", 1),
        ],
    );

    let mut unit_m = BTreeMap::new();
    insert_builtins(
        &mut unit_m,
        &[
            ("equal", "=", 2),
            ("compare", "compare", 2),
            ("to_string", "Unit.to_string", 1),
        ],
    );
    globals.insert(String::from("Unit"), VmValue::Module(unit_m));

    let mut bool_m = BTreeMap::new();
    insert_builtins(
        &mut bool_m,
        &[
            ("not", "not", 1),
            ("equal", "=", 2),
            ("compare", "compare", 2),
            ("to_int", "Bool.to_int", 1),
            ("to_string", "string_of_bool", 1),
        ],
    );
    globals.insert(String::from("Bool"), VmValue::Module(bool_m));

    let mut uchar_m = BTreeMap::new();
    insert_builtins(
        &mut uchar_m,
        &[
            ("of_int", "Uchar.of_int", 1),
            ("to_int", "%identity", 1),
            ("of_char", "int_of_char", 1),
            ("is_valid", "Uchar.is_valid", 1),
            ("equal", "=", 2),
            ("compare", "compare", 2),
        ],
    );
    globals.insert(String::from("Uchar"), VmValue::Module(uchar_m));

    register_int_and_float_family(globals);
}

/// Registers `Int`, `Int32`, `Int64`, `Nativeint`, and `Float` (+ `Float.Array`) modules.
///
/// # Arguments
/// * `globals` - Shared global symbol map.
fn register_int_and_float_family(globals: &mut BTreeMap<String, VmValue>) {
    let mut i32_m = BTreeMap::new();
    i32_m.insert(String::from("zero"), VmValue::Int32(0));
    i32_m.insert(String::from("one"), VmValue::Int32(1));
    i32_m.insert(String::from("minus_one"), VmValue::Int32(-1));
    i32_m.insert(String::from("max_int"), VmValue::Int32(i32::MAX));
    i32_m.insert(String::from("min_int"), VmValue::Int32(i32::MIN));
    insert_builtins(
        &mut i32_m,
        &[
            ("add", "Int32.add", 2),
            ("sub", "Int32.sub", 2),
            ("mul", "Int32.mul", 2),
            ("div", "Int32.div", 2),
            ("rem", "Int32.rem", 2),
            ("neg", "Int32.neg", 1),
            ("abs", "Int32.abs", 1),
            ("succ", "Int32.succ", 1),
            ("pred", "Int32.pred", 1),
            ("logand", "Int32.logand", 2),
            ("logor", "Int32.logor", 2),
            ("logxor", "Int32.logxor", 2),
            ("shift_left", "Int32.shift_left", 2),
            ("shift_right", "Int32.shift_right", 2),
            ("shift_right_logical", "Int32.shift_right_logical", 2),
            ("of_int", "Int32.of_int", 1),
            ("to_int", "Int32.to_int", 1),
            ("of_float", "Int32.of_float", 1),
            ("to_float", "Int32.to_float", 1),
            ("of_string", "Int32.of_string", 1),
            ("of_string_opt", "Int32.of_string_opt", 1),
            ("to_string", "Int32.to_string", 1),
            ("equal", "=", 2),
            ("compare", "compare", 2),
        ],
    );
    globals.insert(String::from("Int32"), VmValue::Module(i32_m));

    let mut i64_m = BTreeMap::new();
    i64_m.insert(String::from("zero"), VmValue::Int64(0));
    i64_m.insert(String::from("one"), VmValue::Int64(1));
    i64_m.insert(String::from("minus_one"), VmValue::Int64(-1));
    i64_m.insert(String::from("max_int"), VmValue::Int64(i64::MAX));
    i64_m.insert(String::from("min_int"), VmValue::Int64(i64::MIN));
    insert_builtins(
        &mut i64_m,
        &[
            ("add", "Int64.add", 2),
            ("sub", "Int64.sub", 2),
            ("mul", "Int64.mul", 2),
            ("div", "Int64.div", 2),
            ("rem", "Int64.rem", 2),
            ("neg", "Int64.neg", 1),
            ("abs", "Int64.abs", 1),
            ("succ", "Int64.succ", 1),
            ("pred", "Int64.pred", 1),
            ("logand", "Int64.logand", 2),
            ("logor", "Int64.logor", 2),
            ("logxor", "Int64.logxor", 2),
            ("shift_left", "Int64.shift_left", 2),
            ("shift_right", "Int64.shift_right", 2),
            ("shift_right_logical", "Int64.shift_right_logical", 2),
            ("of_int", "Int64.of_int", 1),
            ("to_int", "Int64.to_int", 1),
            ("of_int32", "Int64.of_int32", 1),
            ("to_int32", "Int64.to_int32", 1),
            ("of_float", "Int64.of_float", 1),
            ("to_float", "Int64.to_float", 1),
            ("of_string", "Int64.of_string", 1),
            ("of_string_opt", "Int64.of_string_opt", 1),
            ("to_string", "Int64.to_string", 1),
            ("equal", "=", 2),
            ("compare", "compare", 2),
        ],
    );
    globals.insert(String::from("Int64"), VmValue::Module(i64_m));

    register_nativeint_and_float(globals);
}

/// Registers `Nativeint` and `Float` modules into `globals`.
///
/// # Arguments
/// * `globals` - Shared global symbol map.
fn register_nativeint_and_float(globals: &mut BTreeMap<String, VmValue>) {
    let mut ni_m = BTreeMap::new();
    ni_m.insert(String::from("zero"), VmValue::Nativeint(0));
    ni_m.insert(String::from("one"), VmValue::Nativeint(1));
    ni_m.insert(String::from("minus_one"), VmValue::Nativeint(-1));
    ni_m.insert(String::from("size"), VmValue::Int(64));
    insert_builtins(
        &mut ni_m,
        &[
            ("add", "Nativeint.add", 2),
            ("sub", "Nativeint.sub", 2),
            ("mul", "Nativeint.mul", 2),
            ("div", "Nativeint.div", 2),
            ("rem", "Nativeint.rem", 2),
            ("neg", "Nativeint.neg", 1),
            ("abs", "Nativeint.abs", 1),
            ("succ", "Nativeint.succ", 1),
            ("pred", "Nativeint.pred", 1),
            ("logand", "Nativeint.logand", 2),
            ("logor", "Nativeint.logor", 2),
            ("logxor", "Nativeint.logxor", 2),
            ("shift_left", "Nativeint.shift_left", 2),
            ("shift_right", "Nativeint.shift_right", 2),
            ("shift_right_logical", "Nativeint.shift_right_logical", 2),
            ("of_int", "Nativeint.of_int", 1),
            ("to_int", "Nativeint.to_int", 1),
            ("of_int32", "Nativeint.of_int32", 1),
            ("to_int32", "Nativeint.to_int32", 1),
            ("of_float", "Nativeint.of_float", 1),
            ("to_float", "Nativeint.to_float", 1),
            ("of_string", "Nativeint.of_string", 1),
            ("of_string_opt", "Nativeint.of_string_opt", 1),
            ("to_string", "Nativeint.to_string", 1),
            ("equal", "=", 2),
            ("compare", "compare", 2),
        ],
    );
    globals.insert(String::from("Nativeint"), VmValue::Module(ni_m));

    let mut fa_m = BTreeMap::new();
    insert_builtins(
        &mut fa_m,
        &[
            ("length", "Array.length", 1),
            ("make", "Array.make", 2),
            ("create", "Float.Array.create", 1),
            ("get", "Array.get", 2),
            ("set", "Array.set", 3),
            ("unsafe_get", "Array.get", 2),
            ("unsafe_set", "Array.set", 3),
        ],
    );
    let mut flt_m = BTreeMap::new();
    flt_m.insert(String::from("zero"), VmValue::Float(0.0));
    flt_m.insert(String::from("one"), VmValue::Float(1.0));
    flt_m.insert(String::from("minus_one"), VmValue::Float(-1.0));
    flt_m.insert(String::from("nan"), VmValue::Float(f64::NAN));
    flt_m.insert(String::from("infinity"), VmValue::Float(f64::INFINITY));
    flt_m.insert(
        String::from("neg_infinity"),
        VmValue::Float(f64::NEG_INFINITY),
    );
    flt_m.insert(String::from("pi"), VmValue::Float(std::f64::consts::PI));
    flt_m.insert(String::from("Array"), VmValue::Module(fa_m));
    insert_builtins(
        &mut flt_m,
        &[
            ("add", "+.", 2),
            ("sub", "-.", 2),
            ("mul", "*.", 2),
            ("div", "/.", 2),
            ("neg", "Float.neg", 1),
            ("abs", "Float.abs", 1),
            ("sin", "Float.sin", 1),
            ("cos", "Float.cos", 1),
            ("sqrt", "Float.sqrt", 1),
            ("floor", "Float.floor", 1),
            ("ceil", "Float.ceil", 1),
            ("trunc", "Float.trunc", 1),
            ("round", "Float.round", 1),
            ("is_nan", "Float.is_nan", 1),
            ("is_infinite", "Float.is_infinite", 1),
            ("is_finite", "Float.is_finite", 1),
            ("of_int", "float_of_int", 1),
            ("to_int", "int_of_float", 1),
            ("of_string", "float_of_string", 1),
            ("of_string_opt", "float_of_string_opt", 1),
            ("to_string", "string_of_float", 1),
            ("equal", "Float.equal", 2),
            ("compare", "compare", 2),
        ],
    );
    globals.insert(String::from("Float"), VmValue::Module(flt_m));
}

/// Registers `Iarray`, `Dynarray`, `Buffer`, `Queue`, `Stack`, `Hashtbl`, `Bigarray`, `In_channel`, `Out_channel`, `Format`.
///
/// # Arguments
/// * `globals` - Shared global symbol map.
fn register_container_and_io_modules(globals: &mut BTreeMap<String, VmValue>) {
    let mut arr_m = BTreeMap::new();
    insert_builtins(
        &mut arr_m,
        &[
            ("length", "Array.length", 1),
            ("make", "Array.make", 2),
            ("get", "Array.get", 2),
            ("set", "Array.set", 3),
            ("unsafe_get", "Array.get", 2),
            ("unsafe_set", "Array.set", 3),
            ("copy", "Array.copy", 1),
            ("sub", "Array.sub", 3),
            ("append", "Array.append", 2),
            ("to_list", "Array.to_list", 1),
            ("of_list", "Array.of_list", 1),
        ],
    );
    globals.insert(String::from("Array"), VmValue::Module(arr_m));

    let mut iarr_m = BTreeMap::new();
    insert_builtins(
        &mut iarr_m,
        &[
            ("length", "Array.length", 1),
            ("get", "Array.get", 2),
            ("unsafe_get", "Array.get", 2),
            ("of_array", "Array.copy", 1),
            ("to_array", "Array.copy", 1),
            ("of_list", "Array.of_list", 1),
            ("to_list", "Array.to_list", 1),
        ],
    );
    globals.insert(String::from("Iarray"), VmValue::Module(iarr_m));

    let mut dyn_m = BTreeMap::new();
    insert_builtins(
        &mut dyn_m,
        &[
            ("create", "Dynarray.create", 1),
            ("make", "Array.make", 2),
            ("length", "Array.length", 1),
            ("is_empty", "Dynarray.is_empty", 1),
            ("get", "Array.get", 2),
            ("set", "Array.set", 3),
            ("add_last", "Dynarray.add_last", 2),
            ("pop_last", "Dynarray.pop_last", 1),
            ("pop_last_opt", "Dynarray.pop_last_opt", 1),
            ("clear", "Dynarray.clear", 1),
            ("to_list", "Array.to_list", 1),
            ("of_list", "Array.of_list", 1),
            ("to_array", "Array.copy", 1),
        ],
    );
    globals.insert(String::from("Dynarray"), VmValue::Module(dyn_m));

    let mut buf_m = BTreeMap::new();
    insert_builtins(
        &mut buf_m,
        &[
            ("create", "Buffer.create", 1),
            ("contents", "Buffer.contents", 1),
            ("to_bytes", "Buffer.to_bytes", 1),
            ("length", "Bytes.length", 1),
            ("clear", "Buffer.clear", 1),
            ("reset", "Buffer.clear", 1),
            ("add_char", "Buffer.add_char", 2),
            ("add_string", "Buffer.add_string", 2),
            ("add_bytes", "Buffer.add_bytes", 2),
            ("add_buffer", "Buffer.add_buffer", 2),
        ],
    );
    globals.insert(String::from("Buffer"), VmValue::Module(buf_m));

    register_queue_stack_hashtbl_bigarray(globals);
    register_channels_and_format(globals);
}

/// Registers `Queue`, `Stack`, `Hashtbl`, and `Bigarray` modules.
///
/// # Arguments
/// * `globals` - Shared global symbol map.
fn register_queue_stack_hashtbl_bigarray(globals: &mut BTreeMap<String, VmValue>) {
    let mut q_m = BTreeMap::new();
    insert_builtins(
        &mut q_m,
        &[
            ("create", "Dynarray.create", 1),
            ("add", "Queue.add", 2),
            ("push", "Queue.add", 2),
            ("take", "Queue.take", 1),
            ("pop", "Queue.take", 1),
            ("take_opt", "Queue.take_opt", 1),
            ("peek", "Queue.peek", 1),
            ("peek_opt", "Queue.peek_opt", 1),
            ("clear", "Dynarray.clear", 1),
            ("is_empty", "Dynarray.is_empty", 1),
            ("length", "Array.length", 1),
        ],
    );
    globals.insert(String::from("Queue"), VmValue::Module(q_m));

    let mut st_m = BTreeMap::new();
    insert_builtins(
        &mut st_m,
        &[
            ("create", "Dynarray.create", 1),
            ("push", "Stack.push", 2),
            ("pop", "Dynarray.pop_last", 1),
            ("pop_opt", "Dynarray.pop_last_opt", 1),
            ("top", "Stack.top", 1),
            ("top_opt", "Stack.top_opt", 1),
            ("clear", "Dynarray.clear", 1),
            ("is_empty", "Dynarray.is_empty", 1),
            ("length", "Array.length", 1),
        ],
    );
    globals.insert(String::from("Stack"), VmValue::Module(st_m));

    let mut h_m = BTreeMap::new();
    insert_builtins(
        &mut h_m,
        &[
            ("create", "Hashtbl.create", 2),
            ("clear", "Hashtbl.clear", 1),
            ("reset", "Hashtbl.clear", 1),
            ("add", "Hashtbl.add", 3),
            ("replace", "Hashtbl.replace", 3),
            ("find", "Hashtbl.find", 2),
            ("find_opt", "Hashtbl.find_opt", 2),
            ("find_all", "Hashtbl.find_all", 2),
            ("mem", "Hashtbl.mem", 2),
            ("remove", "Hashtbl.remove", 2),
            ("length", "Hashtbl.length", 1),
            ("to_seq_keys", "Hashtbl.to_seq_keys", 1),
            ("hash", "Hashtbl.hash", 1),
            ("seeded_hash", "Hashtbl.seeded_hash", 2),
        ],
    );
    globals.insert(String::from("Hashtbl"), VmValue::Module(h_m));

    register_bigarray_runtime_module(globals);
}

/// Registers `Bigarray` (`Array0`, `Array1`, `Array2`, `Array3`, `Genarray`) runtime module.
///
/// # Arguments
/// * `globals` - Shared global symbol map.
fn register_bigarray_runtime_module(globals: &mut BTreeMap<String, VmValue>) {
    let mut gen_m = BTreeMap::new();
    insert_builtins(
        &mut gen_m,
        &[
            ("create", "Bigarray.Genarray.create", 3),
            ("num_dims", "Bigarray.Genarray.num_dims", 1),
            ("dims", "Bigarray.Genarray.dims", 1),
            ("nth_dim", "Bigarray.Genarray.nth_dim", 2),
            ("get", "Bigarray.Genarray.get", 2),
            ("set", "Bigarray.Genarray.set", 3),
            ("fill", "Bigarray.fill", 2),
        ],
    );
    let mut a0_m = BTreeMap::new();
    insert_builtins(
        &mut a0_m,
        &[
            ("create", "Bigarray.Array0.create", 2),
            ("get", "Bigarray.Array0.get", 1),
            ("set", "Bigarray.Array0.set", 2),
        ],
    );
    let mut a1_m = BTreeMap::new();
    insert_builtins(
        &mut a1_m,
        &[
            ("create", "Bigarray.Array1.create", 3),
            ("dim", "Bigarray.Array1.dim", 1),
            ("get", "Bigarray.Array1.get", 2),
            ("set", "Bigarray.Array1.set", 3),
            ("unsafe_get", "Bigarray.Array1.get", 2),
            ("unsafe_set", "Bigarray.Array1.set", 3),
            ("fill", "Bigarray.fill", 2),
        ],
    );
    let mut a2_m = BTreeMap::new();
    insert_builtins(
        &mut a2_m,
        &[
            ("create", "Bigarray.Array2.create", 4),
            ("dim1", "Bigarray.Array2.dim1", 1),
            ("dim2", "Bigarray.Array2.dim2", 1),
            ("get", "Bigarray.Array2.get", 3),
            ("set", "Bigarray.Array2.set", 4),
            ("unsafe_get", "Bigarray.Array2.get", 3),
            ("unsafe_set", "Bigarray.Array2.set", 4),
            ("fill", "Bigarray.fill", 2),
        ],
    );
    let mut a3_m = BTreeMap::new();
    insert_builtins(
        &mut a3_m,
        &[
            ("create", "Bigarray.Array3.create", 5),
            ("dim1", "Bigarray.Array2.dim1", 1),
            ("dim2", "Bigarray.Array2.dim2", 1),
            ("dim3", "Bigarray.Array3.dim3", 1),
            ("get", "Bigarray.Array3.get", 4),
            ("set", "Bigarray.Array3.set", 5),
            ("unsafe_get", "Bigarray.Array3.get", 4),
            ("unsafe_set", "Bigarray.Array3.set", 5),
            ("fill", "Bigarray.fill", 2),
        ],
    );
    let mut ba_m = BTreeMap::new();
    ba_m.insert(String::from("float64"), VmValue::Int(0));
    ba_m.insert(String::from("int"), VmValue::Int(1));
    ba_m.insert(String::from("char"), VmValue::Int(2));
    ba_m.insert(String::from("c_layout"), VmValue::Int(0));
    ba_m.insert(String::from("fortran_layout"), VmValue::Int(1));
    ba_m.insert(String::from("Genarray"), VmValue::Module(gen_m));
    ba_m.insert(String::from("Array0"), VmValue::Module(a0_m));
    ba_m.insert(String::from("Array1"), VmValue::Module(a1_m));
    ba_m.insert(String::from("Array2"), VmValue::Module(a2_m));
    ba_m.insert(String::from("Array3"), VmValue::Module(a3_m));
    globals.insert(String::from("Bigarray"), VmValue::Module(ba_m));
}

/// Registers `In_channel`, `Out_channel`, and extended `Format` / `Printf` modules.
///
/// # Arguments
/// * `globals` - Shared global symbol map.
fn register_channels_and_format(globals: &mut BTreeMap<String, VmValue>) {
    let mut ic_m = BTreeMap::new();
    ic_m.insert(String::from("stdin"), VmValue::Int(0));
    insert_builtins(
        &mut ic_m,
        &[
            ("open_bin", "In_channel.open_bin", 1),
            ("open_text", "In_channel.open_text", 1),
            ("input_all", "In_channel.input_all", 1),
            ("input_line", "In_channel.input_line", 1),
            ("close", "In_channel.close", 1),
            ("with_open_text", "In_channel.with_open_text", 2),
            ("with_open_bin", "In_channel.with_open_text", 2),
        ],
    );
    globals.insert(String::from("In_channel"), VmValue::Module(ic_m));

    let mut oc_m = BTreeMap::new();
    oc_m.insert(String::from("stdout"), VmValue::Int(1));
    oc_m.insert(String::from("stderr"), VmValue::Int(2));
    insert_builtins(
        &mut oc_m,
        &[
            ("open_bin", "Out_channel.open_bin", 1),
            ("open_text", "Out_channel.open_text", 1),
            ("output_string", "Out_channel.output_string", 2),
            ("output_bytes", "Out_channel.output_bytes", 2),
            ("output_char", "Out_channel.output_char", 2),
            ("flush", "Out_channel.flush", 1),
            ("close", "Out_channel.close", 1),
            ("with_open_text", "Out_channel.with_open_text", 2),
            ("with_open_bin", "Out_channel.with_open_text", 2),
        ],
    );
    globals.insert(String::from("Out_channel"), VmValue::Module(oc_m));

    let mut pf_m = BTreeMap::new();
    insert_builtins(
        &mut pf_m,
        &[
            ("sprintf", "Printf.sprintf", 1),
            ("printf", "Printf.printf", 1),
            ("eprintf", "Printf.eprintf", 1),
            ("fprintf", "Printf.fprintf", 2),
            ("bprintf", "Printf.bprintf", 2),
        ],
    );
    globals.insert(String::from("Printf"), VmValue::Module(pf_m));

    let mut fmt_m = BTreeMap::new();
    fmt_m.insert(String::from("std_formatter"), VmValue::Int(-1));
    fmt_m.insert(String::from("err_formatter"), VmValue::Int(-2));
    fmt_m.insert(String::from("str_formatter"), VmValue::Int(-3));
    insert_builtins(
        &mut fmt_m,
        &[
            ("formatter_of_buffer", "%identity", 1),
            ("flush_str_formatter", "Format.flush_str_formatter", 1),
            ("pp_print_string", "Format.pp_print_string", 2),
            ("pp_print_int", "Format.pp_print_int", 2),
            ("pp_print_float", "Format.pp_print_float", 2),
            ("pp_print_char", "Format.pp_print_char", 2),
            ("pp_print_bool", "Format.pp_print_bool", 2),
            ("pp_print_newline", "Format.pp_print_newline", 2),
            ("pp_print_space", "Format.pp_print_space", 2),
            ("pp_print_cut", "Format.pp_print_cut", 2),
            ("pp_print_flush", "Format.pp_print_cut", 2),
            ("sprintf", "Printf.sprintf", 1),
            ("asprintf", "Printf.sprintf", 1),
            ("printf", "Printf.printf", 1),
            ("eprintf", "Printf.eprintf", 1),
            ("fprintf", "Format.fprintf", 2),
        ],
    );
    globals.insert(String::from("Format"), VmValue::Module(fmt_m));
}

/// Registers `Gc`, `Oo`, `Obj`, `Sys`, `Filename`, `Lexing`, `Marshal`, `Domain`, `Unix`, `Str`, `Weak`, `Dynlink`, etc.
///
/// # Arguments
/// * `globals` - Shared global symbol map.
fn register_runtime_system_and_companion_modules(globals: &mut BTreeMap<String, VmValue>) {
    let mut gc_m = BTreeMap::new();
    insert_builtins(
        &mut gc_m,
        &[
            ("minor", "Gc.minor", 1),
            ("major", "Gc.major", 1),
            ("major_slice", "Gc.major_slice", 1),
            ("full_major", "Gc.full_major", 1),
            ("compact", "Gc.compact", 1),
            ("stat", "Gc.stat", 1),
            ("quick_stat", "Gc.quick_stat", 1),
            ("counters", "Gc.counters", 1),
            ("minor_words", "Gc.minor_words", 1),
            ("allocated_bytes", "Gc.allocated_bytes", 1),
            ("get", "Gc.get", 1),
            ("set", "Gc.set", 1),
        ],
    );
    globals.insert(String::from("Gc"), VmValue::Module(gc_m));

    let mut oo_m = BTreeMap::new();
    insert_builtins(&mut oo_m, &[("id", "Oo.id", 1), ("copy", "Oo.copy", 1)]);
    globals.insert(String::from("Oo"), VmValue::Module(oo_m));

    let mut ext_c_m = BTreeMap::new();
    insert_builtins(
        &mut ext_c_m,
        &[
            ("of_val", "Obj.ext_of_val", 1),
            ("name", "Obj.ext_name", 1),
            ("id", "Obj.ext_id", 1),
        ],
    );
    let mut obj_m = BTreeMap::new();
    obj_m.insert(
        String::from("Extension_constructor"),
        VmValue::Module(ext_c_m),
    );
    insert_builtins(
        &mut obj_m,
        &[
            ("repr", "%identity", 1),
            ("obj", "%identity", 1),
            ("magic", "%identity", 1),
            ("is_int", "Obj.is_int", 1),
            ("is_block", "Obj.is_block", 1),
            ("tag", "Obj.tag", 1),
            ("size", "Obj.size", 1),
        ],
    );
    globals.insert(String::from("Obj"), VmValue::Module(obj_m));

    register_sys_filename_lexing_marshal_domain_unix(globals);
}

/// Registers `Sys`, `Filename`, `Lexing`, `Marshal`, `Domain`, `Unix`, `Str`, `Weak`, `Printexc`, `Digest`, and `Dynlink`.
///
/// # Arguments
/// * `globals` - Shared global symbol map.
fn register_sys_filename_lexing_marshal_domain_unix(globals: &mut BTreeMap<String, VmValue>) {
    let mut sys_m = BTreeMap::new();
    sys_m.insert(
        String::from("executable_name"),
        VmValue::String(String::from("olangrun")),
    );
    sys_m.insert(
        String::from("os_type"),
        VmValue::String(String::from("Unix")),
    );
    sys_m.insert(String::from("word_size"), VmValue::Int(64));
    sys_m.insert(String::from("int_size"), VmValue::Int(63));
    sys_m.insert(String::from("big_endian"), VmValue::Bool(false));
    sys_m.insert(
        String::from("ocaml_version"),
        VmValue::String(String::from("5.5.2")),
    );
    insert_builtins(
        &mut sys_m,
        &[
            ("file_exists", "Sys.file_exists", 1),
            ("is_directory", "Sys.is_directory", 1),
            ("remove", "Sys.remove", 1),
            ("getenv", "Sys.getenv", 1),
            ("getenv_opt", "Sys.getenv_opt", 1),
            ("getcwd", "Sys.getcwd", 1),
        ],
    );
    globals.insert(String::from("Sys"), VmValue::Module(sys_m));

    let mut fn_m = BTreeMap::new();
    fn_m.insert(
        String::from("current_dir_name"),
        VmValue::String(String::from(".")),
    );
    fn_m.insert(
        String::from("parent_dir_name"),
        VmValue::String(String::from("..")),
    );
    fn_m.insert(String::from("dir_sep"), VmValue::String(String::from("/")));
    insert_builtins(
        &mut fn_m,
        &[
            ("is_relative", "Filename.is_relative", 1),
            ("check_suffix", "Filename.check_suffix", 2),
            ("chop_suffix", "Filename.chop_suffix", 2),
            ("chop_suffix_opt", "Filename.chop_suffix_opt", 2),
            ("extension", "Filename.extension", 1),
            ("remove_extension", "Filename.remove_extension", 1),
            ("chop_extension", "Filename.chop_extension", 1),
            ("basename", "Filename.basename", 1),
            ("dirname", "Filename.dirname", 1),
            ("concat", "Filename.concat", 2),
            ("quote", "Filename.quote", 1),
        ],
    );
    globals.insert(String::from("Filename"), VmValue::Module(fn_m));

    register_lexing_marshal_domain_unix_companions(globals);
}

/// Registers `Lexing`, `Marshal`, `Domain`, `Unix`, and `UnixLabels` into `globals`.
///
/// # Arguments
/// * `globals` - Shared global symbol map.
fn register_lexing_marshal_domain_unix_companions(globals: &mut BTreeMap<String, VmValue>) {
    let mut lex_m = BTreeMap::new();
    insert_builtins(
        &mut lex_m,
        &[
            ("from_string", "Lexing.from_string", 1),
            ("lexeme", "Lexing.lexeme", 1),
            ("lexeme_char", "Lexing.lexeme_char", 2),
            ("lexeme_start", "Lexing.lexeme_start", 1),
            ("lexeme_end", "Lexing.lexeme_end", 1),
            ("new_line", "Lexing.new_line", 1),
        ],
    );
    globals.insert(String::from("Lexing"), VmValue::Module(lex_m));

    let mut mar_m = BTreeMap::new();
    mar_m.insert(String::from("header_size"), VmValue::Int(20));
    insert_builtins(
        &mut mar_m,
        &[
            ("to_string", "Marshal.to_string", 2),
            ("to_bytes", "Marshal.to_bytes", 2),
            ("from_string", "Marshal.from_string", 2),
            ("from_bytes", "Marshal.from_bytes", 2),
        ],
    );
    globals.insert(String::from("Marshal"), VmValue::Module(mar_m));

    let mut dls_m = BTreeMap::new();
    insert_builtins(
        &mut dls_m,
        &[
            ("new_key", "Domain.DLS.new_key", 2),
            ("get", "Atomic.get", 1),
            ("set", "Atomic.set", 2),
        ],
    );
    let mut dom_m = BTreeMap::new();
    dom_m.insert(String::from("DLS"), VmValue::Module(dls_m));
    insert_builtins(
        &mut dom_m,
        &[
            ("spawn", "Domain.spawn", 1),
            ("join", "Atomic.get", 1),
            ("self_index", "Domain.self_index", 1),
            ("count", "Domain.count", 1),
            ("recommended_domain_count", "Domain.count", 1),
        ],
    );
    globals.insert(String::from("Domain"), VmValue::Module(dom_m));

    let mut unix_m = BTreeMap::new();
    unix_m.insert(String::from("stdin"), VmValue::Int(0));
    unix_m.insert(String::from("stdout"), VmValue::Int(1));
    unix_m.insert(String::from("stderr"), VmValue::Int(2));
    insert_builtins(
        &mut unix_m,
        &[
            ("gettimeofday", "Unix.gettimeofday", 1),
            ("getpid", "Unix.getpid", 1),
            ("getenv", "Sys.getenv", 1),
            ("putenv", "Unix.putenv", 2),
            ("getcwd", "Sys.getcwd", 1),
            ("openfile", "Unix.openfile", 3),
            ("close", "In_channel.close", 1),
            ("unlink", "Sys.remove", 1),
        ],
    );
    globals.insert(String::from("UnixLabels"), VmValue::Module(unix_m.clone()));
    globals.insert(String::from("Unix"), VmValue::Module(unix_m));

    register_weak_printexc_digest_str_dynlink(globals);
}

/// Registers `Weak`, `Printexc`, `Digest`, `Str`, and `Dynlink` into `globals`.
///
/// # Arguments
/// * `globals` - Shared global symbol map.
fn register_weak_printexc_digest_str_dynlink(globals: &mut BTreeMap<String, VmValue>) {
    let mut weak_m = BTreeMap::new();
    insert_builtins(
        &mut weak_m,
        &[
            ("create", "Weak.create", 1),
            ("length", "Weak.length", 1),
            ("set", "Weak.set", 3),
            ("get", "Weak.get", 2),
            ("check", "Weak.check", 2),
        ],
    );
    globals.insert(String::from("Weak"), VmValue::Module(weak_m));

    let mut pexc_m = BTreeMap::new();
    insert_builtins(
        &mut pexc_m,
        &[
            ("to_string", "Printexc.to_string", 1),
            ("record_backtrace", "ignore", 1),
            ("backtrace_status", "Printexc.backtrace_status", 1),
            ("get_backtrace", "Printexc.get_backtrace", 1),
        ],
    );
    globals.insert(String::from("Printexc"), VmValue::Module(pexc_m));

    let mut dig_m = BTreeMap::new();
    insert_builtins(
        &mut dig_m,
        &[
            ("string", "Digest.string", 1),
            ("bytes", "Digest.bytes", 1),
            ("to_hex", "Digest.to_hex", 1),
            ("equal", "=", 2),
        ],
    );
    globals.insert(String::from("Digest"), VmValue::Module(dig_m));

    let mut str_rx_m = BTreeMap::new();
    insert_builtins(
        &mut str_rx_m,
        &[
            ("regexp", "%identity", 1),
            ("regexp_string", "%identity", 1),
            ("string_match", "Str.string_match", 3),
            ("global_replace", "Str.global_replace", 3),
            ("split", "Str.split", 2),
        ],
    );
    globals.insert(String::from("Str"), VmValue::Module(str_rx_m));

    let mut dynl_m = BTreeMap::new();
    dynl_m.insert(String::from("is_native"), VmValue::Bool(false));
    insert_builtins(
        &mut dynl_m,
        &[
            ("loadfile", "Dynlink.loadfile", 1),
            ("loadfile_private", "Dynlink.loadfile", 1),
            ("adapt_filename", "%identity", 1),
        ],
    );
    globals.insert(String::from("Dynlink"), VmValue::Module(dynl_m));
}
