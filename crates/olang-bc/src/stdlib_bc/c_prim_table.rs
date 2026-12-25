// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Standard `%*` and `caml_*` C `external` primitive table and companion `.mli` signatures.

use crate::vm::VmValue;

/// Container, system, concurrency, effect, I/O, and companion OCaml 5.5 `Stdlib` `.mli` signatures.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub(super) const BC_STDLIB_COMPANION_MLI: &str = r"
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

/// Maps boxed-integer (`%int32_*`, `%int64_*`, `%nativeint_*`) and `olang-rt` C symbols to VM builtins.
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
