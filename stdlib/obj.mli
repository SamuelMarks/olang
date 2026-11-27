(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Obj] — low-level uniform 64-bit runtime
    value representation, heap header tag constants, and block introspection. *)

(** Untyped uniform 64-bit OCaml runtime word (tagged immediate or heap-block pointer). *)
type t = [ `Obj_word of nativeint ]

(** Raw word-width payload read from or written to non-GC-scanned block slots. *)
type raw_data = nativeint

(** [repr x] views typed OCaml value [x] as an untyped runtime word [t] at zero runtime cost.
    @param x Value to erase.
    @return Underlying runtime word [t]. *)
external repr : 'a -> t = "%identity"

(** [obj r] reinterprets untyped runtime word [r] at target type ['a] (unsafe if ill-typed).
    @param r Untyped runtime word.
    @return Value viewed at type ['a]. *)
external obj : t -> 'a = "%identity"

(** [magic x] unsafely reinterprets [x] of type ['a] as type ['b] at zero runtime cost.
    @param x Source value.
    @return Value coerced to ['b]. *)
external magic : 'a -> 'b = "%identity"

(** [is_block r] returns [true] iff [r] is a heap-block pointer (`LSB == 0`).
    @param r Runtime word to test.
    @return [true] for heap blocks, [false] for tagged immediates. *)
val is_block : t -> bool

(** [is_int r] returns [true] iff [r] is a 63-bit tagged immediate (`LSB == 1`).
    @param r Runtime word to test.
    @return [true] for immediates, [false] for heap blocks. *)
external is_int : t -> bool = "%obj_is_int"

(** [tag r] returns the 8-bit header tag (`0..255`) of a heap block, or [int_tag] (`1000`) for
    tagged immediates.
    @param r Runtime word to inspect.
    @return Block tag or synthetic [int_tag]/[out_of_heap_tag]/[unaligned_tag]. *)
external tag : t -> int = "caml_obj_tag" [@@noalloc]

(** [size r] returns the payload word count (`wosize`) of heap block [r].
    @param r Heap block to measure.
    @return Number of 64-bit payload words in [r]. *)
external size : t -> int = "%obj_size"

(** [reachable_words r] traverses the transitive heap graph rooted at [r] and counts unique words.
    @param r Root runtime value.
    @return Total reachable heap words including headers. *)
val reachable_words : t -> int

(** [field r i] reads word slot [i] (`0`-based) from structured heap block [r].
    @param r Structured heap block.
    @param i Zero-based word slot index.
    @return Runtime word stored at field [i]. *)
external field : t -> int -> t = "%obj_field"

(** [set_field r i v] writes [v] into word slot [i] of structured heap block [r] using the
    generational write barrier (`caml_modify`).
    @param r Target structured heap block.
    @param i Zero-based word slot index.
    @param v Runtime word to store. *)
external set_field : t -> int -> t -> unit = "%obj_set_field"

(** [raw_field r i] reads raw non-GC word [i] from [No_scan_tag] block [r].
    @param r Non-scanned heap block.
    @param i Zero-based word index.
    @return Raw [nativeint] word. *)
val raw_field : t -> int -> raw_data

(** [set_raw_field r i w] writes raw non-GC word [w] into slot [i] of [No_scan_tag] block [r].
    @param r Non-scanned heap block.
    @param i Zero-based word index.
    @param w Raw [nativeint] word to store. *)
val set_raw_field : t -> int -> raw_data -> unit

(** [double_field r i] reads unboxed 64-bit IEEE-754 float [i] from a [double_array_tag] block.
    @param r Flat float-array block.
    @param i Zero-based element index.
    @return Unboxed [float] value at [i]. *)
val double_field : t -> int -> float

(** [set_double_field r i d] stores unboxed float [d] into element [i] of a [double_array_tag] block.
    @param r Flat float-array block.
    @param i Zero-based element index.
    @param d Float value to write. *)
val set_double_field : t -> int -> float -> unit

(** [new_block tag_num wosize] allocates a heap block with header tag [tag_num] and [wosize] words.
    @param tag_num Block header tag (`0..255`).
    @param wosize Payload size in 64-bit words.
    @return Newly allocated heap block. *)
val new_block : int -> int -> t

(** [dup r] allocates a shallow copy of heap block [r] (returning [r] unchanged if immediate).
    @param r Runtime value to duplicate.
    @return Shallow duplicate of [r]. *)
external dup : t -> t = "caml_obj_dup"

(** [truncate r new_size] shrinks heap block [r] in place to [new_size] words.
    @param r Mutable heap block.
    @param new_size Positive shrunk word count (`<= size r`). *)
external truncate : t -> int -> unit = "caml_obj_truncate"

(** [add_offset r ofs] advances interior pointer [r] by [ofs] bytes (`Infix_tag` closure helper).
    @param r Base heap block pointer.
    @param ofs Signed byte offset.
    @return Interior block pointer. *)
external add_offset : t -> int32 -> t = "caml_obj_add_offset" [@@noalloc]

(** [with_tag new_tag r] returns a shallow copy of block [r] bearing header tag [new_tag].
    @param new_tag Replacement tag (`0..245`).
    @param r Source structured heap block.
    @return Copied block with tag [new_tag]. *)
external with_tag : int -> t -> t = "caml_obj_with_tag"

(** Lowest structured variant constructor tag (`0`). *)
val first_non_constant_constructor_tag : int

(** Highest ordinary structured variant constructor tag (`243`). *)
val last_non_constant_constructor_tag : int

(** Tag of a [Lazy.t] block currently being evaluated (`244`). *)
val forcing_tag : int

(** Tag of a delimited fiber continuation handle (`245`). *)
val cont_tag : int

(** Tag of an unevaluated [Lazy.t] thunk block (`246`). *)
val lazy_tag : int

(** Tag of a function closure block (`247`). *)
val closure_tag : int

(** Tag of an OCaml object instance block (`248`). *)
val object_tag : int

(** Tag of an interior mutually recursive closure header (`249`). *)
val infix_tag : int

(** Tag of an evaluated [Lazy.t] forwarding pointer block (`250`). *)
val forward_tag : int

(** Lowest header tag not scanned for GC pointers (`251`). *)
val no_scan_tag : int

(** Tag of an opaque abstract non-scanned block (`251`). *)
val abstract_tag : int

(** Tag of an immutable [string] or mutable [bytes] block (`252`). *)
val string_tag : int

(** Tag of a boxed 64-bit IEEE-754 [float] block (`253`). *)
val double_tag : int

(** Tag of a flat unboxed [floatarray] block (`254`). *)
val double_array_tag : int

(** Tag of a C custom-operations block (`Int32`, `Int64`, `Nativeint`, `Bigarray`, `255`). *)
val custom_tag : int

(** Synthetic tag returned by [tag] for 63-bit tagged immediates (`1000`). *)
val int_tag : int

(** Synthetic tag returned by [tag] for pointers outside the managed OCaml heap (`1001`). *)
val out_of_heap_tag : int

(** Synthetic tag returned by [tag] for unaligned non-immediate words (`1002`). *)
val unaligned_tag : int

(** Introspection of compiled function closure headers (`Closure_tag = 247`). *)
module rec Closure : sig
  (** Decoded arity and environment start word index of a closure block. *)
  type info = {
    arity : int;
    start_env : int;
  }

  (** [info clos] decodes the arity and environment offset word of closure block [clos].
      @param clos Runtime block with [tag clos = closure_tag] or [infix_tag].
      @return Decoded [info] descriptor. *)
  val info : t -> info
end

(** Introspection of extensible variant (`type .. +=`) and `exn` extension constructors. *)
module rec Extension_constructor : sig
  (** Generative extension constructor descriptor block (`Object_tag = 248`). *)
  type t

  (** [of_val v] extracts the generative extension constructor descriptor of extensible value [v].
      @param v Extensible variant or exception value.
      @return Extension constructor descriptor.
      @raise Invalid_argument if [v] is not an extensible constructor instance. *)
  val of_val : 'a -> t

  (** [name ext] returns the source qualified name stored in extension descriptor [ext].
      @param ext Extension constructor descriptor.
      @return Constructor name string. *)
  val name : t -> string

  (** [id ext] returns the unique generative integer stamp of extension descriptor [ext].
      @param ext Extension constructor descriptor.
      @return Generative integer stamp (`oid`). *)
  val id : t -> int
end
