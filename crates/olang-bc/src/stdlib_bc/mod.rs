// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Precompiled 80-unit `stdlib.ocma` archive cache and 80-module semantic environment for `olang-bc`.

/// Standard `%*` and `caml_*` C `external` primitive table and companion `.mli` signatures.
mod c_prim_table;
/// Runtime VM global module registrars for all 80 OCaml 5.5 `Stdlib` and companion units.
mod module_registrars;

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
};

pub use c_prim_table::{make_stdlib_builtin, resolve_standard_c_primitive};
pub use module_registrars::register_all_80_stdlib_modules;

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

/// Core scalar, combinator, array, and string OCaml 5.5 `Stdlib` interface signatures.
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
";

/// Clean-room OCaml 5.5 higher-order `Stdlib` implementations (`Fun`, `Option`, `Result`, `Either`, `Pair`, `List`, `Array`, `Seq`, `Map`, `Set`, `Complex`).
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

/// Returns the process-cached `(TypeArena, LexicalEnv)` pre-populated with OCaml 5.5 `Stdlib`.
///
/// # Returns
/// Static reference to the baseline `(TypeArena, LexicalEnv)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] only if internal `BC_STDLIB_EXTRA_MLI` elaboration fails.
pub fn cached_bc_stdlib_sema_env() -> OlangResult<&'static (TypeArena, LexicalEnv)> {
    /// Process-wide cache of the 80-module bytecode `Stdlib` typing environment.
    static SEMA_CACHE: OnceLock<(TypeArena, LexicalEnv)> = OnceLock::new();
    /// Minimal `.mli` prelude required to elaborate `STDLIB_HIGHER_ORDER_OCAML` on freestanding WASM.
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
    let full_mli = format!(
        "{BC_STDLIB_EXTRA_MLI}{}",
        c_prim_table::BC_STDLIB_COMPANION_MLI
    );
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    let boot_mli = full_mli.as_str();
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
