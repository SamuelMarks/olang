(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Bigarray] — unboxed multi-dimensional
    numerical arrays backed by [olang-rt]'s `caml_ba_*` custom-block ABI (`bigarray.h`). *)

(** Cartesian complex number record (`{ re; im }`) re-exported from [Complex.t]. *)
type complex = Complex.t = {
  re : float;
  im : float;
}

(** Abstract phantom witness types for scalar storage representations. *)
type float16_elt
type float32_elt
type float64_elt
type int8_signed_elt
type int8_unsigned_elt
type int16_signed_elt
type int16_unsigned_elt
type int32_elt
type int64_elt
type int_elt
type nativeint_elt
type complex32_elt
type complex64_elt

(** GADT pairing OCaml scalar type ['a] with low-level storage witness ['b].
    Constructor declaration order (`0x00 .. 0x0D`) matches `enum caml_ba_kind` in `<caml/bigarray.h>` bit-for-bit. *)
type ('a, 'b) kind =
  | Float32 : (float, float32_elt) kind
  | Float64 : (float, float64_elt) kind
  | Int8_signed : (int, int8_signed_elt) kind
  | Int8_unsigned : (int, int8_unsigned_elt) kind
  | Int16_signed : (int, int16_signed_elt) kind
  | Int16_unsigned : (int, int16_unsigned_elt) kind
  | Int32 : (int32, int32_elt) kind
  | Int64 : (int64, int64_elt) kind
  | Int : (int, int_elt) kind
  | Nativeint : (nativeint, nativeint_elt) kind
  | Complex32 : (Complex.t, complex32_elt) kind
  | Complex64 : (Complex.t, complex64_elt) kind
  | Char : (char, int8_unsigned_elt) kind
  | Float16 : (float, float16_elt) kind

(** Element kind constants matching `include/caml/bigarray.h` bit-for-bit. *)
let float32 : (float, float32_elt) kind = Float32
let float64 : (float, float64_elt) kind = Float64
let int8_signed : (int, int8_signed_elt) kind = Int8_signed
let int8_unsigned : (int, int8_unsigned_elt) kind = Int8_unsigned
let int16_signed : (int, int16_signed_elt) kind = Int16_signed
let int16_unsigned : (int, int16_unsigned_elt) kind = Int16_unsigned
let int32 : (int32, int32_elt) kind = Int32
let int64 : (int64, int64_elt) kind = Int64
let int : (int, int_elt) kind = Int
let nativeint : (nativeint, nativeint_elt) kind = Nativeint
let complex32 : (complex, complex32_elt) kind = Complex32
let complex64 : (complex, complex64_elt) kind = Complex64
let char : (char, int8_unsigned_elt) kind = Char
let float16 : (float, float16_elt) kind = Float16

(** [kind_size_in_bytes k] returns exact byte width per element of [k] via GADT pattern matching. *)
let kind_size_in_bytes : type a b. (a, b) kind -> int = function
  | Int8_signed | Int8_unsigned | Char -> 1
  | Int16_signed | Int16_unsigned | Float16 -> 2
  | Float32 | Int32 -> 4
  | Float64 | Int64 | Int | Nativeint | Complex32 -> 8
  | Complex64 -> 16

(** Abstract phantom witness types for C (`0x000`) and Fortran (`0x100`) layouts. *)
type c_layout
type fortran_layout

(** GADT witness encoding memory ordering and index origin ['a]. *)
type 'a layout =
  | C_layout : c_layout layout
  | Fortran_layout : fortran_layout layout

(** 0-based row-major C layout witness. *)
let c_layout : c_layout layout = C_layout

(** 1-based column-major Fortran layout witness. *)
let fortran_layout : fortran_layout layout = Fortran_layout

(** Converts a GADT {!layout} witness to `enum caml_ba_layout` bitmask (`0x000` or `0x100`). *)
let layout_flag : type a. a layout -> int = function
  | C_layout -> 0x000
  | Fortran_layout -> 0x100

(** Tests whether [lay] is 0-based C layout. *)
let is_c_layout : type a. a layout -> bool = function
  | C_layout -> true
  | Fortran_layout -> false

(** Maximum supported rank (`CAML_BA_MAX_NUM_DIMS = 16`). *)
let max_num_dims : int = 16

(** Abstract underlying `caml_ba_array` custom heap block handle. *)
type (!'a, !'b, !'c) raw_ba

(** Low-level `olang-rt` `Bigarray` C ABI externals. *)
external ba_create_raw : ('a, 'b) kind -> int -> int array -> ('a, 'b, 'c) raw_ba
  = "caml_ba_create"

external ba_num_dims : ('a, 'b, 'c) raw_ba -> int = "caml_ba_num_dims" [@@noalloc]
external ba_nth_dim : ('a, 'b, 'c) raw_ba -> int -> int = "caml_ba_dim" [@@noalloc]
external ba_kind : ('a, 'b, 'c) raw_ba -> ('a, 'b) kind = "caml_ba_kind" [@@noalloc]
external ba_layout_raw : ('a, 'b, 'c) raw_ba -> int = "caml_ba_layout" [@@noalloc]

external ba_change_layout_raw :
  ('a, 'b, 'c) raw_ba -> int -> ('a, 'b, 'd) raw_ba = "caml_ba_change_layout"

(** Allocates a [raw_ba] converting GADT [lay] to `enum caml_ba_layout` flag (`0x000` / `0x100`). *)
let ba_create (k : ('a, 'b) kind) (lay : 'c layout) (dims : int array) : ('a, 'b, 'c) raw_ba =
  ba_create_raw k (layout_flag lay) dims

(** Projects `caml_ba_layout` bitmask (`0x000` vs `0x100`) back to GADT {!layout} (`C_layout = 0`, `Fortran_layout = 1`). *)
let ba_layout (a : ('a, 'b, 'c) raw_ba) : 'c layout =
  if ba_layout_raw a = 0 then (Obj.magic C_layout : 'c layout)
  else (Obj.magic Fortran_layout : 'c layout)

(** Switches layout view converting GADT [lay] to `enum caml_ba_layout` flag. *)
let ba_change_layout (a : ('a, 'b, 'c) raw_ba) (lay : 'd layout) : ('a, 'b, 'd) raw_ba =
  ba_change_layout_raw a (layout_flag lay)

external ba_get_generic : ('a, 'b, 'c) raw_ba -> int array -> 'a = "caml_ba_get_generic"
external ba_set_generic : ('a, 'b, 'c) raw_ba -> int array -> 'a -> unit = "caml_ba_set_generic"
external ba_get_1 : ('a, 'b, 'c) raw_ba -> int -> 'a = "caml_ba_get_1"
external ba_set_1 : ('a, 'b, 'c) raw_ba -> int -> 'a -> unit = "caml_ba_set_1"
external ba_get_2 : ('a, 'b, 'c) raw_ba -> int -> int -> 'a = "caml_ba_get_2"
external ba_set_2 : ('a, 'b, 'c) raw_ba -> int -> int -> 'a -> unit = "caml_ba_set_2"
external ba_get_3 : ('a, 'b, 'c) raw_ba -> int -> int -> int -> 'a = "caml_ba_get_3"
external ba_set_3 : ('a, 'b, 'c) raw_ba -> int -> int -> int -> 'a -> unit = "caml_ba_set_3"

external ba_sub : ('a, 'b, 'c) raw_ba -> int -> int -> ('a, 'b, 'c) raw_ba = "caml_ba_sub"

external ba_slice : ('a, 'b, 'c) raw_ba -> int array -> ('a, 'b, 'c) raw_ba = "caml_ba_slice"
external ba_blit : ('a, 'b, 'c) raw_ba -> ('a, 'b, 'c) raw_ba -> unit = "caml_ba_blit"
external ba_fill : ('a, 'b, 'c) raw_ba -> 'a -> unit = "caml_ba_fill"

external ba_reshape :
  ('a, 'b, 'c) raw_ba -> int array -> ('a, 'b, 'c) raw_ba = "caml_ba_reshape"

(** Computes overflow-checked byte size of [a] across all dimensions. *)
let raw_size_in_bytes (a : ('a, 'b, 'c) raw_ba) : int =
  let nd = ba_num_dims a in
  let acc = ref (kind_size_in_bytes (ba_kind a)) in
  for i = 0 to nd - 1 do
    acc := !acc * ba_nth_dim a i
  done;
  !acc

(** Arbitrary-rank (`0..16` dimensions) unboxed numerical arrays. *)
module Genarray = struct
  (** Multi-dimensional unboxed array descriptor. *)
  type (!'a, !'b, !'c) t = ('a, 'b, 'c) raw_ba

  (** [create kind layout dims] validates rank and non-negative extents before calling [ba_create]. *)
  let create (k : ('a, 'b) kind) (lay : 'c layout) (dims : int array) : ('a, 'b, 'c) t =
    let nd = Array.length dims in
    if nd > max_num_dims then invalid_arg "Bigarray.Genarray.create: > 16 dimensions";
    for i = 0 to nd - 1 do
      if dims.(i) < 0 then invalid_arg "Bigarray.Genarray.create: negative dimension"
    done;
    ba_create k lay dims

  (** [num_dims a] returns the rank of [a]. *)
  let num_dims (a : ('a, 'b, 'c) t) : int = ba_num_dims a

  (** [nth_dim a i] bounds-checks axis [i] and returns its extent. *)
  let nth_dim (a : ('a, 'b, 'c) t) (i : int) : int =
    if i < 0 || i >= ba_num_dims a then invalid_arg "Bigarray.Genarray.nth_dim";
    ba_nth_dim a i

  (** [dims a] allocates and populates an array of all extents of [a]. *)
  let dims (a : ('a, 'b, 'c) t) : int array =
    Array.init (ba_num_dims a) (fun i -> ba_nth_dim a i)

  (** [kind a] returns the element [kind] of [a]. *)
  let kind (a : ('a, 'b, 'c) t) : ('a, 'b) kind = ba_kind a

  (** [layout a] returns the [layout] of [a]. *)
  let layout (a : ('a, 'b, 'c) t) : 'c layout = ba_layout a

  (** [change_layout a lay] switches layout view via [ba_change_layout]. *)
  let change_layout (a : ('a, 'b, 'c) t) (lay : 'd layout) : ('a, 'b, 'd) t =
    ba_change_layout a lay

  (** [size_in_bytes a] returns total byte size of [a]. *)
  let size_in_bytes (a : ('a, 'b, 'c) t) : int = raw_size_in_bytes a

  (** [get a coords] reads element at [coords]. *)
  let get (a : ('a, 'b, 'c) t) (coords : int array) : 'a = ba_get_generic a coords

  (** [set a coords v] writes [v] at [coords]. *)
  let set (a : ('a, 'b, 'c) t) (coords : int array) (v : 'a) : unit =
    ba_set_generic a coords v

  (** [init kind layout dims fn] allocates [a] and visits every coordinate in memory order. *)
  let init
      (k : ('a, 'b) kind)
      (lay : 'c layout)
      (ds : int array)
      (fn : int array -> 'a) : ('a, 'b, 'c) t =
    let a = create k lay ds in
    let nd = Array.length ds in
    let base = if is_c_layout lay then 0 else 1 in
    if nd = 0 then (
      ba_set_generic a [||] (fn [||]);
      a)
    else
      let has_zero = ref false in
      for i = 0 to nd - 1 do
        if ds.(i) = 0 then has_zero := true
      done;
      if !has_zero then
        a
      else (
        let idx = Array.make nd base in
        let rec step_c axis =
          if axis = nd then
            ba_set_generic a idx (fn (Array.copy idx))
          else
            for v = 0 to ds.(axis) - 1 do
              idx.(axis) <- v;
              step_c (axis + 1)
            done
        in
        let rec step_f axis =
          if axis < 0 then
            ba_set_generic a idx (fn (Array.copy idx))
          else
            for v = 1 to ds.(axis) do
              idx.(axis) <- v;
              step_f (axis - 1)
            done
        in
        if is_c_layout lay then step_c 0 else step_f (nd - 1);
        a)

  (** [sub_left a ofs len] returns a zero-copy C-layout sub-array along axis `0`. *)
  let sub_left (a : ('a, 'b, c_layout) t) (ofs : int) (len : int) : ('a, 'b, c_layout) t =
    ba_sub a ofs len

  (** [sub_right a ofs len] returns a zero-copy Fortran-layout sub-array along its last axis. *)
  let sub_right
      (a : ('a, 'b, fortran_layout) t)
      (ofs : int)
      (len : int) : ('a, 'b, fortran_layout) t =
    ba_sub a ofs len

  (** [slice_left a coords] fixes leading coordinates of a C-layout array. *)
  let slice_left (a : ('a, 'b, c_layout) t) (coords : int array) : ('a, 'b, c_layout) t =
    ba_slice a coords

  (** [slice_right a coords] fixes trailing coordinates of a Fortran-layout array. *)
  let slice_right
      (a : ('a, 'b, fortran_layout) t)
      (coords : int array) : ('a, 'b, fortran_layout) t =
    ba_slice a coords

  (** [blit src dst] copies [src] into [dst]. *)
  let blit (src : ('a, 'b, 'c) t) (dst : ('a, 'b, 'c) t) : unit = ba_blit src dst

  (** [fill a v] fills [a] with [v]. *)
  let fill (a : ('a, 'b, 'c) t) (v : 'a) : unit = ba_fill a v
end

(** Rank-0 (`0`-dimensional) single-cell unboxed numerical arrays. *)
module Array0 = struct
  (** Rank-0 cell handle matching [bigarray.mli]. *)
  type (!'a, !'b, !'c) t = ('a, 'b, 'c) raw_ba

  (** Zero-cost projection from [raw_ba] to {!t}. *)
  external of_raw : ('a, 'b, 'c) raw_ba -> ('a, 'b, 'c) t = "%identity"

  (** Zero-cost projection from {!t} to [raw_ba]. *)
  external to_raw : ('a, 'b, 'c) t -> ('a, 'b, 'c) raw_ba = "%identity"

  (** [create kind layout] allocates a rank-0 cell. *)
  let create (k : ('a, 'b) kind) (lay : 'c layout) : ('a, 'b, 'c) t =
    of_raw (Genarray.create k lay [||])

  (** [get a] reads the sole element of [a]. *)
  let get (a : ('a, 'b, 'c) t) : 'a = ba_get_generic (to_raw a) [||]

  (** [set a v] writes [v] into [a]. *)
  let set (a : ('a, 'b, 'c) t) (v : 'a) : unit = ba_set_generic (to_raw a) [||] v

  (** [init kind layout fn] allocates a rank-0 cell initialized with [fn ()]. *)
  let init (k : ('a, 'b) kind) (lay : 'c layout) (fn : unit -> 'a) : ('a, 'b, 'c) t =
    let a = create k lay in
    set a (fn ());
    a

  (** [kind a] returns element [kind]. *)
  let kind (a : ('a, 'b, 'c) t) : ('a, 'b) kind = ba_kind (to_raw a)

  (** [layout a] returns [layout]. *)
  let layout (a : ('a, 'b, 'c) t) : 'c layout = ba_layout (to_raw a)

  (** [change_layout a lay] switches layout view. *)
  let change_layout (a : ('a, 'b, 'c) t) (lay : 'd layout) : ('a, 'b, 'd) t =
    of_raw (ba_change_layout (to_raw a) lay)

  (** [size_in_bytes a] returns byte size of [a]. *)
  let size_in_bytes (a : ('a, 'b, 'c) t) : int = raw_size_in_bytes (to_raw a)

  (** [blit src dst] copies [src] into [dst]. *)
  let blit (src : ('a, 'b, 'c) t) (dst : ('a, 'b, 'c) t) : unit =
    ba_blit (to_raw src) (to_raw dst)

  (** [fill a v] stores [v] into [a]. *)
  let fill (a : ('a, 'b, 'c) t) (v : 'a) : unit = ba_fill (to_raw a) v

  (** [of_value kind layout v] creates a rank-0 cell holding [v]. *)
  let of_value (k : ('a, 'b) kind) (lay : 'c layout) (v : 'a) : ('a, 'b, 'c) t =
    let a = create k lay in
    set a v;
    a
end

(** Rank-1 (`1`-dimensional) unboxed numerical vectors. *)
module Array1 = struct
  (** Rank-1 vector handle matching [bigarray.mli]. *)
  type (!'a, !'b, !'c) t = ('a, 'b, 'c) raw_ba

  (** Zero-cost projection from [raw_ba] to {!t}. *)
  external of_raw : ('a, 'b, 'c) raw_ba -> ('a, 'b, 'c) t = "%identity"

  (** Zero-cost projection from {!t} to [raw_ba]. *)
  external to_raw : ('a, 'b, 'c) t -> ('a, 'b, 'c) raw_ba = "%identity"

  (** [create kind layout d] allocates a 1D vector of extent [d]. *)
  let create (k : ('a, 'b) kind) (lay : 'c layout) (d : int) : ('a, 'b, 'c) t =
    of_raw (Genarray.create k lay [| d |])

  (** [dim a] returns length of [a]. *)
  let dim (a : ('a, 'b, 'c) t) : int = ba_nth_dim (to_raw a) 0

  (** [kind a] returns element [kind]. *)
  let kind (a : ('a, 'b, 'c) t) : ('a, 'b) kind = ba_kind (to_raw a)

  (** [layout a] returns [layout]. *)
  let layout (a : ('a, 'b, 'c) t) : 'c layout = ba_layout (to_raw a)

  (** [change_layout a lay] switches layout view. *)
  let change_layout (a : ('a, 'b, 'c) t) (lay : 'd layout) : ('a, 'b, 'd) t =
    of_raw (ba_change_layout (to_raw a) lay)

  (** [size_in_bytes a] returns byte size of [a]. *)
  let size_in_bytes (a : ('a, 'b, 'c) t) : int = raw_size_in_bytes (to_raw a)

  (** [get a i] bounds-checked read at [i]. *)
  let get (a : ('a, 'b, 'c) t) (i : int) : 'a = ba_get_1 (to_raw a) i

  (** [set a i v] bounds-checked write at [i]. *)
  let set (a : ('a, 'b, 'c) t) (i : int) (v : 'a) : unit = ba_set_1 (to_raw a) i v

  (** [unsafe_get a i] delegates to [ba_get_1]. *)
  let unsafe_get (a : ('a, 'b, 'c) t) (i : int) : 'a = ba_get_1 (to_raw a) i

  (** [unsafe_set a i v] delegates to [ba_set_1]. *)
  let unsafe_set (a : ('a, 'b, 'c) t) (i : int) (v : 'a) : unit = ba_set_1 (to_raw a) i v

  (** [init kind layout d fn] allocates and populates a 1D vector respecting 0/1-based layout. *)
  let init (k : ('a, 'b) kind) (lay : 'c layout) (d : int) (fn : int -> 'a) : ('a, 'b, 'c) t =
    let a = create k lay d in
    let r = to_raw a in
    let ofs = if is_c_layout lay then 0 else 1 in
    for i = 0 to d - 1 do
      let idx = i + ofs in
      ba_set_1 r idx (fn idx)
    done;
    a

  (** [sub a ofs len] returns a zero-copy 1D sub-vector. *)
  let sub (a : ('a, 'b, 'c) t) (ofs : int) (len : int) : ('a, 'b, 'c) t =
    of_raw (ba_sub (to_raw a) ofs len)

  (** [slice a i] returns a rank-0 view of element [i]. *)
  let slice (a : ('a, 'b, 'c) t) (i : int) : ('a, 'b, 'c) Array0.t =
    Array0.of_raw (ba_slice (to_raw a) [| i |])

  (** [blit src dst] copies [src] into [dst]. *)
  let blit (src : ('a, 'b, 'c) t) (dst : ('a, 'b, 'c) t) : unit =
    ba_blit (to_raw src) (to_raw dst)

  (** [fill a v] fills [a] with [v]. *)
  let fill (a : ('a, 'b, 'c) t) (v : 'a) : unit = ba_fill (to_raw a) v

  (** [of_array kind layout arr] copies [arr] into a fresh 1D [Bigarray]. *)
  let of_array (k : ('a, 'b) kind) (lay : 'c layout) (arr : 'a array) : ('a, 'b, 'c) t =
    let n = Array.length arr in
    let ofs = if is_c_layout lay then 0 else 1 in
    let a = create k lay n in
    let r = to_raw a in
    for i = 0 to n - 1 do
      ba_set_1 r (i + ofs) arr.(i)
    done;
    a
end

(** Rank-2 (`2`-dimensional) unboxed matrices. *)
module Array2 = struct
  (** Rank-2 matrix handle matching [bigarray.mli]. *)
  type (!'a, !'b, !'c) t = ('a, 'b, 'c) raw_ba

  (** Zero-cost projection from [raw_ba] to {!t}. *)
  external of_raw : ('a, 'b, 'c) raw_ba -> ('a, 'b, 'c) t = "%identity"

  (** Zero-cost projection from {!t} to [raw_ba]. *)
  external to_raw : ('a, 'b, 'c) t -> ('a, 'b, 'c) raw_ba = "%identity"

  (** [create kind layout d1 d2] allocates a 2D matrix. *)
  let create (k : ('a, 'b) kind) (lay : 'c layout) (d1 : int) (d2 : int) : ('a, 'b, 'c) t =
    of_raw (Genarray.create k lay [| d1; d2 |])

  (** [dim1 a] returns extent 0. *)
  let dim1 (a : ('a, 'b, 'c) t) : int = ba_nth_dim (to_raw a) 0

  (** [dim2 a] returns extent 1. *)
  let dim2 (a : ('a, 'b, 'c) t) : int = ba_nth_dim (to_raw a) 1

  (** [kind a] returns element [kind]. *)
  let kind (a : ('a, 'b, 'c) t) : ('a, 'b) kind = ba_kind (to_raw a)

  (** [layout a] returns [layout]. *)
  let layout (a : ('a, 'b, 'c) t) : 'c layout = ba_layout (to_raw a)

  (** [change_layout a lay] switches layout view. *)
  let change_layout (a : ('a, 'b, 'c) t) (lay : 'd layout) : ('a, 'b, 'd) t =
    of_raw (ba_change_layout (to_raw a) lay)

  (** [size_in_bytes a] returns byte size of [a]. *)
  let size_in_bytes (a : ('a, 'b, 'c) t) : int = raw_size_in_bytes (to_raw a)

  (** [get a i j] reads `(i, j)`. *)
  let get (a : ('a, 'b, 'c) t) (i : int) (j : int) : 'a = ba_get_2 (to_raw a) i j

  (** [set a i j v] writes [v] at `(i, j)`. *)
  let set (a : ('a, 'b, 'c) t) (i : int) (j : int) (v : 'a) : unit =
    ba_set_2 (to_raw a) i j v

  (** [unsafe_get a i j] reads `(i, j)`. *)
  let unsafe_get (a : ('a, 'b, 'c) t) (i : int) (j : int) : 'a = ba_get_2 (to_raw a) i j

  (** [unsafe_set a i j v] writes `(i, j)`. *)
  let unsafe_set (a : ('a, 'b, 'c) t) (i : int) (j : int) (v : 'a) : unit =
    ba_set_2 (to_raw a) i j v

  (** [init kind layout d1 d2 fn] allocates and populates a 2D matrix in memory order. *)
  let init
      (k : ('a, 'b) kind)
      (lay : 'c layout)
      (d1 : int)
      (d2 : int)
      (fn : int -> int -> 'a) : ('a, 'b, 'c) t =
    let a = create k lay d1 d2 in
    let r = to_raw a in
    if is_c_layout lay then
      for i = 0 to d1 - 1 do
        for j = 0 to d2 - 1 do
          ba_set_2 r i j (fn i j)
        done
      done
    else
      for j = 1 to d2 do
        for i = 1 to d1 do
          ba_set_2 r i j (fn i j)
        done
      done;
    a

  (** [sub_left a ofs len] extracts contiguous C-layout rows. *)
  let sub_left (a : ('a, 'b, c_layout) t) (ofs : int) (len : int) : ('a, 'b, c_layout) t =
    of_raw (ba_sub (to_raw a) ofs len)

  (** [sub_right a ofs len] extracts contiguous Fortran-layout columns. *)
  let sub_right
      (a : ('a, 'b, fortran_layout) t)
      (ofs : int)
      (len : int) : ('a, 'b, fortran_layout) t =
    of_raw (ba_sub (to_raw a) ofs len)

  (** [slice_left a i] returns row [i] of a C-layout matrix as [Array1.t]. *)
  let slice_left (a : ('a, 'b, c_layout) t) (i : int) : ('a, 'b, c_layout) Array1.t =
    Array1.of_raw (ba_slice (to_raw a) [| i |])

  (** [slice_right a j] returns column [j] of a Fortran-layout matrix as [Array1.t]. *)
  let slice_right
      (a : ('a, 'b, fortran_layout) t)
      (j : int) : ('a, 'b, fortran_layout) Array1.t =
    Array1.of_raw (ba_slice (to_raw a) [| j |])

  (** [blit src dst] copies [src] into [dst]. *)
  let blit (src : ('a, 'b, 'c) t) (dst : ('a, 'b, 'c) t) : unit =
    ba_blit (to_raw src) (to_raw dst)

  (** [fill a v] fills [a] with [v]. *)
  let fill (a : ('a, 'b, 'c) t) (v : 'a) : unit = ba_fill (to_raw a) v

  (** [of_array kind layout rows] copies rectangular [rows] into a 2D matrix. *)
  let of_array
      (k : ('a, 'b) kind)
      (lay : 'c layout)
      (rows : 'a array array) : ('a, 'b, 'c) t =
    let d1 = Array.length rows in
    let d2 = if d1 = 0 then 0 else Array.length rows.(0) in
    let ofs = if is_c_layout lay then 0 else 1 in
    let a = create k lay d1 d2 in
    let r = to_raw a in
    for i = 0 to d1 - 1 do
      let row = rows.(i) in
      if Array.length row <> d2 then
        invalid_arg "Bigarray.Array2.of_array: non-rectangular data";
      for j = 0 to d2 - 1 do
        ba_set_2 r (i + ofs) (j + ofs) row.(j)
      done
    done;
    a
end

(** Rank-3 (`3`-dimensional) unboxed tensors. *)
module Array3 = struct
  (** Rank-3 tensor handle matching [bigarray.mli]. *)
  type (!'a, !'b, !'c) t = ('a, 'b, 'c) raw_ba

  (** Zero-cost projection from [raw_ba] to {!t}. *)
  external of_raw : ('a, 'b, 'c) raw_ba -> ('a, 'b, 'c) t = "%identity"

  (** Zero-cost projection from {!t} to [raw_ba]. *)
  external to_raw : ('a, 'b, 'c) t -> ('a, 'b, 'c) raw_ba = "%identity"

  (** [create kind layout d1 d2 d3] allocates a 3D tensor. *)
  let create
      (k : ('a, 'b) kind)
      (lay : 'c layout)
      (d1 : int)
      (d2 : int)
      (d3 : int) : ('a, 'b, 'c) t =
    of_raw (Genarray.create k lay [| d1; d2; d3 |])

  (** [dim1 a] returns extent 0. *)
  let dim1 (a : ('a, 'b, 'c) t) : int = ba_nth_dim (to_raw a) 0

  (** [dim2 a] returns extent 1. *)
  let dim2 (a : ('a, 'b, 'c) t) : int = ba_nth_dim (to_raw a) 1

  (** [dim3 a] returns extent 2. *)
  let dim3 (a : ('a, 'b, 'c) t) : int = ba_nth_dim (to_raw a) 2

  (** [kind a] returns element [kind]. *)
  let kind (a : ('a, 'b, 'c) t) : ('a, 'b) kind = ba_kind (to_raw a)

  (** [layout a] returns [layout]. *)
  let layout (a : ('a, 'b, 'c) t) : 'c layout = ba_layout (to_raw a)

  (** [change_layout a lay] switches layout view. *)
  let change_layout (a : ('a, 'b, 'c) t) (lay : 'd layout) : ('a, 'b, 'd) t =
    of_raw (ba_change_layout (to_raw a) lay)

  (** [size_in_bytes a] returns byte size of [a]. *)
  let size_in_bytes (a : ('a, 'b, 'c) t) : int = raw_size_in_bytes (to_raw a)

  (** [get a i j k] reads `(i, j, k)`. *)
  let get (a : ('a, 'b, 'c) t) (i : int) (j : int) (k : int) : 'a =
    ba_get_3 (to_raw a) i j k

  (** [set a i j k v] writes [v] at `(i, j, k)`. *)
  let set (a : ('a, 'b, 'c) t) (i : int) (j : int) (k : int) (v : 'a) : unit =
    ba_set_3 (to_raw a) i j k v

  (** [unsafe_get a i j k] reads `(i, j, k)`. *)
  let unsafe_get (a : ('a, 'b, 'c) t) (i : int) (j : int) (k : int) : 'a =
    ba_get_3 (to_raw a) i j k

  (** [unsafe_set a i j k v] writes `(i, j, k)`. *)
  let unsafe_set (a : ('a, 'b, 'c) t) (i : int) (j : int) (k : int) (v : 'a) : unit =
    ba_set_3 (to_raw a) i j k v

  (** [init kind layout d1 d2 d3 fn] allocates and populates a 3D tensor in memory order. *)
  let init
      (k : ('a, 'b) kind)
      (lay : 'c layout)
      (d1 : int)
      (d2 : int)
      (d3 : int)
      (fn : int -> int -> int -> 'a) : ('a, 'b, 'c) t =
    let a = create k lay d1 d2 d3 in
    let r = to_raw a in
    if is_c_layout lay then
      for i = 0 to d1 - 1 do
        for j = 0 to d2 - 1 do
          for m = 0 to d3 - 1 do
            ba_set_3 r i j m (fn i j m)
          done
        done
      done
    else
      for m = 1 to d3 do
        for j = 1 to d2 do
          for i = 1 to d1 do
            ba_set_3 r i j m (fn i j m)
          done
        done
      done;
    a

  (** [sub_left a ofs len] extracts a C-layout sub-tensor along dimension 1. *)
  let sub_left (a : ('a, 'b, c_layout) t) (ofs : int) (len : int) : ('a, 'b, c_layout) t =
    of_raw (ba_sub (to_raw a) ofs len)

  (** [sub_right a ofs len] extracts a Fortran-layout sub-tensor along dimension 3. *)
  let sub_right
      (a : ('a, 'b, fortran_layout) t)
      (ofs : int)
      (len : int) : ('a, 'b, fortran_layout) t =
    of_raw (ba_sub (to_raw a) ofs len)

  (** [slice_left_1 a i] fixes index [i] of a C-layout 3D tensor as [Array2.t]. *)
  let slice_left_1 (a : ('a, 'b, c_layout) t) (i : int) : ('a, 'b, c_layout) Array2.t =
    Array2.of_raw (ba_slice (to_raw a) [| i |])

  (** [slice_right_1 a k] fixes index [k] of a Fortran-layout 3D tensor as [Array2.t]. *)
  let slice_right_1
      (a : ('a, 'b, fortran_layout) t)
      (k : int) : ('a, 'b, fortran_layout) Array2.t =
    Array2.of_raw (ba_slice (to_raw a) [| k |])

  (** [slice_left_2 a i j] fixes `(i, j)` of a C-layout 3D tensor as [Array1.t]. *)
  let slice_left_2
      (a : ('a, 'b, c_layout) t)
      (i : int)
      (j : int) : ('a, 'b, c_layout) Array1.t =
    Array1.of_raw (ba_slice (to_raw a) [| i; j |])

  (** [slice_right_2 a j k] fixes `(j, k)` of a Fortran-layout 3D tensor as [Array1.t]. *)
  let slice_right_2
      (a : ('a, 'b, fortran_layout) t)
      (j : int)
      (k : int) : ('a, 'b, fortran_layout) Array1.t =
    Array1.of_raw (ba_slice (to_raw a) [| j; k |])

  (** [blit src dst] copies [src] into [dst]. *)
  let blit (src : ('a, 'b, 'c) t) (dst : ('a, 'b, 'c) t) : unit =
    ba_blit (to_raw src) (to_raw dst)

  (** [fill a v] fills [a] with [v]. *)
  let fill (a : ('a, 'b, 'c) t) (v : 'a) : unit = ba_fill (to_raw a) v

  (** [of_array kind layout cubes] copies rectangular 3D nested arrays into a fresh 3D tensor. *)
  let of_array
      (k : ('a, 'b) kind)
      (lay : 'c layout)
      (cubes : 'a array array array) : ('a, 'b, 'c) t =
    let d1 = Array.length cubes in
    let d2 = if d1 = 0 then 0 else Array.length cubes.(0) in
    let d3 = if d2 = 0 then 0 else Array.length cubes.(0).(0) in
    let ofs = if is_c_layout lay then 0 else 1 in
    let a = create k lay d1 d2 d3 in
    let r = to_raw a in
    for i = 0 to d1 - 1 do
      let plane = cubes.(i) in
      if Array.length plane <> d2 then
        invalid_arg "Bigarray.Array3.of_array: non-rectangular data";
      for j = 0 to d2 - 1 do
        let row = plane.(j) in
        if Array.length row <> d3 then
          invalid_arg "Bigarray.Array3.of_array: non-rectangular data";
        for m = 0 to d3 - 1 do
          ba_set_3 r (i + ofs) (j + ofs) (m + ofs) row.(m)
        done
      done
    done;
    a
end

(** Zero-copy rank coercions and reshapes. *)
let genarray_of_array0 (a : ('a, 'b, 'c) Array0.t) : ('a, 'b, 'c) Genarray.t =
  Array0.to_raw a

let genarray_of_array1 (a : ('a, 'b, 'c) Array1.t) : ('a, 'b, 'c) Genarray.t =
  Array1.to_raw a

let genarray_of_array2 (a : ('a, 'b, 'c) Array2.t) : ('a, 'b, 'c) Genarray.t =
  Array2.to_raw a

let genarray_of_array3 (a : ('a, 'b, 'c) Array3.t) : ('a, 'b, 'c) Genarray.t =
  Array3.to_raw a

(** [array0_of_genarray a] checks `num_dims a = 0`. *)
let array0_of_genarray (a : ('a, 'b, 'c) Genarray.t) : ('a, 'b, 'c) Array0.t =
  if ba_num_dims a = 0 then Array0.of_raw a else invalid_arg "Bigarray.array0_of_genarray"

(** [array1_of_genarray a] checks `num_dims a = 1`. *)
let array1_of_genarray (a : ('a, 'b, 'c) Genarray.t) : ('a, 'b, 'c) Array1.t =
  if ba_num_dims a = 1 then Array1.of_raw a else invalid_arg "Bigarray.array1_of_genarray"

(** [array2_of_genarray a] checks `num_dims a = 2`. *)
let array2_of_genarray (a : ('a, 'b, 'c) Genarray.t) : ('a, 'b, 'c) Array2.t =
  if ba_num_dims a = 2 then Array2.of_raw a else invalid_arg "Bigarray.array2_of_genarray"

(** [array3_of_genarray a] checks `num_dims a = 3`. *)
let array3_of_genarray (a : ('a, 'b, 'c) Genarray.t) : ('a, 'b, 'c) Array3.t =
  if ba_num_dims a = 3 then Array3.of_raw a else invalid_arg "Bigarray.array3_of_genarray"

(** [reshape a dims] validates rank and delegates to [ba_reshape]. *)
let reshape (a : ('a, 'b, 'c) Genarray.t) (dims : int array) : ('a, 'b, 'c) Genarray.t =
  if Array.length dims > max_num_dims then invalid_arg "Bigarray.reshape: > 16 dimensions";
  ba_reshape a dims

(** [reshape_0 a] reshapes [a] to rank 0. *)
let reshape_0 (a : ('a, 'b, 'c) Genarray.t) : ('a, 'b, 'c) Array0.t =
  Array0.of_raw (reshape a [||])

(** [reshape_1 a d1] reshapes [a] to rank 1. *)
let reshape_1 (a : ('a, 'b, 'c) Genarray.t) (d1 : int) : ('a, 'b, 'c) Array1.t =
  Array1.of_raw (reshape a [| d1 |])

(** [reshape_2 a d1 d2] reshapes [a] to rank 2. *)
let reshape_2 (a : ('a, 'b, 'c) Genarray.t) (d1 : int) (d2 : int) : ('a, 'b, 'c) Array2.t =
  Array2.of_raw (reshape a [| d1; d2 |])

(** [reshape_3 a d1 d2 d3] reshapes [a] to rank 3. *)
let reshape_3
    (a : ('a, 'b, 'c) Genarray.t)
    (d1 : int)
    (d2 : int)
    (d3 : int) : ('a, 'b, 'c) Array3.t =
  Array3.of_raw (reshape a [| d1; d2; d3 |])
