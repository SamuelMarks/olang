(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Obj] — uniform 64-bit runtime word
    operations, tag constants (`specs/08-runtime-representation-and-ffi.md`), and closure/extension views. *)

(** Untyped uniform 64-bit OCaml runtime word. *)
type t = [ `Obj_word of nativeint ]

(** Raw word-width payload stored inside non-GC-scanned blocks. *)
type raw_data = nativeint

(** Views ['a] as an untyped runtime word [t].
    @param x Source value.
    @return Runtime word [t]. *)
external repr : 'a -> t = "%identity"

(** Views untyped runtime word [r] at type ['a].
    @param r Runtime word.
    @return Value at type ['a]. *)
external obj : t -> 'a = "%identity"

(** Unsafely reinterprets ['a] as ['b].
    @param x Source value.
    @return Value at type ['b]. *)
external magic : 'a -> 'b = "%identity"

(** Tests whether [r] has `LSB == 1` (tagged immediate).
    @param r Runtime word.
    @return [true] iff [r] is an immediate. *)
external is_int : t -> bool = "%obj_is_int"

(** [is_block r] returns [not (is_int r)].
    @param r Runtime word.
    @return [true] iff [r] is a heap block pointer. *)
let is_block (r : t) : bool = not (is_int r)

(** Returns the 8-bit block header tag or synthetic immediate/out-of-heap tag of [r].
    @param r Runtime word.
    @return Integer tag. *)
external tag : t -> int = "caml_obj_tag" [@@noalloc]

(** Returns the 54-bit word count (`wosize`) of heap block [r].
    @param r Heap block.
    @return Word size of [r]. *)
external size : t -> int = "%obj_size"

(** Counts total unique heap words reachable from [r].
    @param r Root value.
    @return Reachable heap words. *)
external reachable_words : t -> int = "caml_obj_reachable_words"

(** Reads word slot [i] from structured block [r].
    @param r Heap block.
    @param i Slot index.
    @return Field word. *)
external field : t -> int -> t = "%obj_field"

(** Stores [v] into word slot [i] of structured block [r] with write barrier.
    @param r Heap block.
    @param i Slot index.
    @param v Value word. *)
external set_field : t -> int -> t -> unit = "%obj_set_field"

(** Reads raw [nativeint] word [i] from a non-scanned block [r].
    @param r Non-scanned block.
    @param i Word index.
    @return Raw [nativeint] payload. *)
external raw_field : t -> int -> raw_data = "caml_obj_raw_field"

(** Writes raw [nativeint] word [w] into slot [i] of non-scanned block [r].
    @param r Non-scanned block.
    @param i Word index.
    @param w Raw [nativeint] payload. *)
external set_raw_field : t -> int -> raw_data -> unit = "caml_obj_set_raw_field"

(** Reads unboxed float [i] from a [double_array_tag] block [r].
    @param r Flat float array block.
    @param i Element index.
    @return Unboxed [float]. *)
external double_field : t -> int -> float = "caml_floatarray_get"

(** Stores unboxed float [d] into element [i] of [double_array_tag] block [r].
    @param r Flat float array block.
    @param i Element index.
    @param d Float value. *)
external set_double_field : t -> int -> float -> unit = "caml_floatarray_set"

(** Allocates a new heap block with [tag_num] and [wosize] words.
    @param tag_num Block header tag (`0..255`).
    @param wosize Payload size in words (`>= 0`).
    @return Allocated heap block. *)
external raw_new_block : int -> int -> t = "caml_obj_block"

(** [new_block tag_num wosize] validates tag and size bounds before allocating via [raw_new_block].
    @param tag_num Block header tag (`0..255`).
    @param wosize Non-negative word count.
    @return Newly allocated heap block. *)
let new_block (tag_num : int) (wosize : int) : t =
  if tag_num < 0 || tag_num > 255 || wosize < 0 then
    invalid_arg "Obj.new_block";
  raw_new_block tag_num wosize

(** Shallowly duplicates heap block [r].
    @param r Source runtime value.
    @return Shallow duplicate. *)
external dup : t -> t = "caml_obj_dup"

(** Shrinks heap block [r] in place to [new_size] words.
    @param r Target heap block.
    @param new_size Shrunk word size. *)
external truncate : t -> int -> unit = "caml_obj_truncate"

(** Offsets pointer [r] by [ofs] bytes.
    @param r Base block pointer.
    @param ofs Signed byte offset.
    @return Interior pointer. *)
external add_offset : t -> int32 -> t = "caml_obj_add_offset" [@@noalloc]

(** Copies structured block [r] with replacement header tag [new_tag].
    @param new_tag Replacement tag (`0..245`).
    @param r Source block.
    @return Re-tagged block copy. *)
external with_tag : int -> t -> t = "caml_obj_with_tag"

(** Lowest structured variant constructor tag (`0`). *)
let first_non_constant_constructor_tag : int = 0

(** Highest ordinary structured variant constructor tag (`243`). *)
let last_non_constant_constructor_tag : int = 243

(** Tag of a [Lazy.t] block currently being evaluated (`244`). *)
let forcing_tag : int = 244

(** Tag of a delimited fiber continuation handle (`245`). *)
let cont_tag : int = 245

(** Tag of an unevaluated [Lazy.t] thunk block (`246`). *)
let lazy_tag : int = 246

(** Tag of a function closure block (`247`). *)
let closure_tag : int = 247

(** Tag of an OCaml object instance or extension slot block (`248`). *)
let object_tag : int = 248

(** Tag of an interior mutually recursive closure header (`249`). *)
let infix_tag : int = 249

(** Tag of an evaluated [Lazy.t] forwarding pointer block (`250`). *)
let forward_tag : int = 250

(** Lowest header tag not scanned for GC pointers (`251`). *)
let no_scan_tag : int = 251

(** Tag of an opaque abstract non-scanned block (`251`). *)
let abstract_tag : int = 251

(** Tag of an immutable [string] or mutable [bytes] block (`252`). *)
let string_tag : int = 252

(** Tag of a boxed 64-bit IEEE-754 [float] block (`253`). *)
let double_tag : int = 253

(** Tag of a flat unboxed [floatarray] block (`254`). *)
let double_array_tag : int = 254

(** Tag of a C custom-operations block (`255`). *)
let custom_tag : int = 255

(** Synthetic tag returned by [tag] for 63-bit tagged immediates (`1000`). *)
let int_tag : int = 1000

(** Synthetic tag returned by [tag] for pointers outside the managed OCaml heap (`1001`). *)
let out_of_heap_tag : int = 1001

(** Synthetic tag returned by [tag] for unaligned non-immediate words (`1002`). *)
let unaligned_tag : int = 1002

(** Introspection of compiled function closure blocks (`Closure_tag = 247`). *)
module Closure = struct
  (** Decoded arity and environment start word index of a closure block. *)
  type info = {
    arity : int;
    start_env : int;
  }

  (** [info clos] decodes the packed closure info word at field [1] of [clos]
      (`arity` in high byte/bits, `start_env` offset in low bits per OCaml 5 closure ABI).
      @param clos Closure runtime block.
      @return Decoded [info] record. *)
  let info (clos : t) : info =
    let tg = tag clos in
    if tg <> closure_tag && tg <> infix_tag then
      invalid_arg "Obj.Closure.info: expected closure block";
    let info_word : int = obj (field clos 1) in
    let arity = info_word asr (63 - 8) in
    let start_env = (info_word lsl 8) asr 9 in
    { arity; start_env }
end

(** Introspection of extensible variant (`type .. +=`) and `exn` extension constructors. *)
module Extension_constructor = struct
  (** Generative extension constructor descriptor (`Object_tag = 248`, `[name; id]`). *)
  type ext_slot = t

  (** Exported abstract alias for an extension constructor descriptor. *)
  type t = ext_slot

  (** [of_val v] extracts either [v] directly (for nullary extension constructors with
      [object_tag]) or field [0] of [v] (for non-nullary extension instances with tag `0`).
      @param v Extensible variant or exception value.
      @return Extension constructor descriptor. *)
  let of_val (v : 'a) : t =
    let r = repr v in
    if is_int r then invalid_arg "Obj.Extension_constructor.of_val";
    let slot =
      if tag r = object_tag then
        r
      else if tag r = 0 && size r >= 1 && is_block (field r 0) && tag (field r 0) = object_tag then
        field r 0
      else
        invalid_arg "Obj.Extension_constructor.of_val"
    in
    slot

  (** [name ext] reads the constructor name string at field [0] of [ext].
      @param ext Extension constructor descriptor.
      @return Constructor name string. *)
  let name (ext : t) : string = (obj (field ext 0) : string)

  (** [id ext] reads the unique generative integer stamp at field [1] of [ext].
      @param ext Extension constructor descriptor.
      @return Unique integer stamp. *)
  let id (ext : t) : int = (obj (field ext 1) : int)
end
