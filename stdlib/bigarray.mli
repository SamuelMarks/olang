(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Bigarray] — unboxed multi-dimensional
    numerical arrays with 0-based row-major C and 1-based column-major Fortran layouts. *)

(** Cartesian complex number record (`{ re; im }`) re-exported from [Complex.t]. *)
type complex = Complex.t = {
  re : float;
  im : float;
}

(** Witness type for 16-bit IEEE-754 half-precision floating-point storage (`CAML_BA_FLOAT16`). *)
type float16_elt

(** Witness type for 32-bit IEEE-754 single-precision floating-point storage (`CAML_BA_FLOAT32`). *)
type float32_elt

(** Witness type for 64-bit IEEE-754 double-precision floating-point storage (`CAML_BA_FLOAT64`). *)
type float64_elt

(** Witness type for signed 8-bit integer storage (`CAML_BA_SINT8`). *)
type int8_signed_elt

(** Witness type for unsigned 8-bit integer / char storage (`CAML_BA_UINT8` / `CAML_BA_CHAR`). *)
type int8_unsigned_elt

(** Witness type for signed 16-bit integer storage (`CAML_BA_SINT16`). *)
type int16_signed_elt

(** Witness type for unsigned 16-bit integer storage (`CAML_BA_UINT16`). *)
type int16_unsigned_elt

(** Witness type for signed 32-bit integer storage (`CAML_BA_INT32`). *)
type int32_elt

(** Witness type for signed 64-bit integer storage (`CAML_BA_INT64`). *)
type int64_elt

(** Witness type for tagged 63-bit OCaml [int] storage (`CAML_BA_CAML_INT`). *)
type int_elt

(** Witness type for word-sized [nativeint] storage (`CAML_BA_NATIVE_INT`). *)
type nativeint_elt

(** Witness type for paired 32-bit complex float storage (`CAML_BA_COMPLEX32`). *)
type complex32_elt

(** Witness type for paired 64-bit complex double storage (`CAML_BA_COMPLEX64`). *)
type complex64_elt

(** GADT pairing OCaml scalar type ['a] with low-level unboxed storage witness ['b]. *)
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

(** 16-bit float element kind (`2` bytes/element). *)
val float16 : (float, float16_elt) kind

(** 32-bit float element kind (`4` bytes/element). *)
val float32 : (float, float32_elt) kind

(** 64-bit float element kind (`8` bytes/element). *)
val float64 : (float, float64_elt) kind

(** Signed 8-bit integer element kind (`1` byte/element). *)
val int8_signed : (int, int8_signed_elt) kind

(** Unsigned 8-bit integer element kind (`1` byte/element). *)
val int8_unsigned : (int, int8_unsigned_elt) kind

(** Signed 16-bit integer element kind (`2` bytes/element). *)
val int16_signed : (int, int16_signed_elt) kind

(** Unsigned 16-bit integer element kind (`2` bytes/element). *)
val int16_unsigned : (int, int16_unsigned_elt) kind

(** Signed 32-bit integer element kind (`4` bytes/element). *)
val int32 : (int32, int32_elt) kind

(** Signed 64-bit integer element kind (`8` bytes/element). *)
val int64 : (int64, int64_elt) kind

(** Tagged 63-bit OCaml [int] element kind (`8` bytes/element). *)
val int : (int, int_elt) kind

(** Word-sized [nativeint] element kind (`8` bytes/element). *)
val nativeint : (nativeint, nativeint_elt) kind

(** Unsigned 8-bit [char] element kind (`1` byte/element). *)
val char : (char, int8_unsigned_elt) kind

(** Paired 32-bit complex float element kind (`8` bytes/element). *)
val complex32 : (complex, complex32_elt) kind

(** Paired 64-bit complex double element kind (`16` bytes/element). *)
val complex64 : (complex, complex64_elt) kind

(** [kind_size_in_bytes k] returns the exact byte width of one scalar element of kind [k].
    @param k Element kind descriptor.
    @return Positive byte size per element (`1`, `2`, `4`, `8`, or `16`). *)
val kind_size_in_bytes : ('a, 'b) kind -> int

(** Witness type for 0-based row-major C memory layout (`CAML_BA_C_LAYOUT`). *)
type c_layout

(** Witness type for 1-based column-major Fortran memory layout (`CAML_BA_FORTRAN_LAYOUT`). *)
type fortran_layout

(** GADT witness identifying memory ordering and index origin ['a]. *)
type 'a layout =
  | C_layout : c_layout layout
  | Fortran_layout : fortran_layout layout

(** 0-based row-major C layout witness. *)
val c_layout : c_layout layout

(** 1-based column-major Fortran layout witness. *)
val fortran_layout : fortran_layout layout

(** Arbitrary-rank (`0..16` dimensions) unboxed numerical arrays. *)
module Genarray : sig
  (** Multi-dimensional unboxed array with OCaml scalar ['a], storage ['b], and layout ['c]. *)
  type (!'a, !'b, !'c) t

  (** [create kind layout dims] allocates an uninitialized [Genarray.t] of shape [dims].
      @param kind Scalar element kind.
      @param layout Memory layout (`c_layout` or `fortran_layout`).
      @param dims Dimension extents (`0 <= Array.length dims <= 16`, each `>= 0`).
      @return Newly allocated [Genarray.t]. *)
  val create : ('a, 'b) kind -> 'c layout -> int array -> ('a, 'b, 'c) t

  (** [init kind layout dims fn] allocates a [Genarray.t] and populates every coordinate `idx` with [fn idx]. *)
  val init : ('a, 'b) kind -> 'c layout -> int array -> (int array -> 'a) -> ('a, 'b, 'c) t

  (** [num_dims a] returns the rank (`0..16`) of [a]. *)
  val num_dims : ('a, 'b, 'c) t -> int

  (** [dims a] returns a fresh array of all dimension extents of [a]. *)
  val dims : ('a, 'b, 'c) t -> int array

  (** [nth_dim a i] returns extent [i] (`0`-based dimension axis) of [a]. *)
  val nth_dim : ('a, 'b, 'c) t -> int -> int

  (** [kind a] returns the element [kind] of [a]. *)
  val kind : ('a, 'b, 'c) t -> ('a, 'b) kind

  (** [layout a] returns the memory [layout] of [a]. *)
  val layout : ('a, 'b, 'c) t -> 'c layout

  (** [change_layout a layout] returns a zero-copy view of [a] with reversed dimensions when switching layouts. *)
  val change_layout : ('a, 'b, 'c) t -> 'd layout -> ('a, 'b, 'd) t

  (** [size_in_bytes a] returns total payload byte size of [a]. *)
  val size_in_bytes : ('a, 'b, 'c) t -> int

  (** [get a coords] reads the scalar element at multi-index [coords]. *)
  val get : ('a, 'b, 'c) t -> int array -> 'a

  (** [set a coords v] stores [v] at multi-index [coords]. *)
  val set : ('a, 'b, 'c) t -> int array -> 'a -> unit

  (** [sub_left a ofs len] returns a zero-copy contiguous C-layout sub-array along axis `0`. *)
  val sub_left : ('a, 'b, c_layout) t -> int -> int -> ('a, 'b, c_layout) t

  (** [sub_right a ofs len] returns a zero-copy contiguous Fortran-layout sub-array along its last axis. *)
  val sub_right : ('a, 'b, fortran_layout) t -> int -> int -> ('a, 'b, fortran_layout) t

  (** [slice_left a coords] fixes leading coordinates [coords] of a C-layout array as a zero-copy view. *)
  val slice_left : ('a, 'b, c_layout) t -> int array -> ('a, 'b, c_layout) t

  (** [slice_right a coords] fixes trailing coordinates [coords] of a Fortran-layout array as a zero-copy view. *)
  val slice_right : ('a, 'b, fortran_layout) t -> int array -> ('a, 'b, fortran_layout) t

  (** [blit src dst] copies elements of [src] into identically shaped [dst]. *)
  val blit : ('a, 'b, 'c) t -> ('a, 'b, 'c) t -> unit

  (** [fill a v] sets every element of [a] to [v]. *)
  val fill : ('a, 'b, 'c) t -> 'a -> unit
end

(** Rank-0 (`0`-dimensional) single-cell unboxed numerical arrays. *)
module Array0 : sig
  (** Rank-0 unboxed scalar cell. *)
  type (!'a, !'b, !'c) t

  (** [create kind layout] allocates a 0-dimensional cell. *)
  val create : ('a, 'b) kind -> 'c layout -> ('a, 'b, 'c) t

  (** [init kind layout fn] allocates a 0-dimensional cell initialized to [fn ()]. *)
  val init : ('a, 'b) kind -> 'c layout -> (unit -> 'a) -> ('a, 'b, 'c) t

  (** [kind a] returns the element [kind] of [a]. *)
  val kind : ('a, 'b, 'c) t -> ('a, 'b) kind

  (** [layout a] returns the [layout] of [a]. *)
  val layout : ('a, 'b, 'c) t -> 'c layout

  (** [change_layout a layout] returns a zero-copy view with [layout]. *)
  val change_layout : ('a, 'b, 'c) t -> 'd layout -> ('a, 'b, 'd) t

  (** [size_in_bytes a] returns the byte size of [a]. *)
  val size_in_bytes : ('a, 'b, 'c) t -> int

  (** [get a] reads the sole element of [a]. *)
  val get : ('a, 'b, 'c) t -> 'a

  (** [set a v] writes [v] into [a]. *)
  val set : ('a, 'b, 'c) t -> 'a -> unit

  (** [blit src dst] copies [src] into [dst]. *)
  val blit : ('a, 'b, 'c) t -> ('a, 'b, 'c) t -> unit

  (** [fill a v] stores [v] into [a]. *)
  val fill : ('a, 'b, 'c) t -> 'a -> unit

  (** [of_value kind layout v] allocates a rank-0 cell initialized to [v]. *)
  val of_value : ('a, 'b) kind -> 'c layout -> 'a -> ('a, 'b, 'c) t
end

(** Rank-1 (`1`-dimensional) unboxed numerical vectors supporting `a.{i}` indexing. *)
module Array1 : sig
  (** Rank-1 unboxed vector. *)
  type (!'a, !'b, !'c) t

  (** [create kind layout dim] allocates a 1D vector of length [dim]. *)
  val create : ('a, 'b) kind -> 'c layout -> int -> ('a, 'b, 'c) t

  (** [init kind layout dim fn] allocates and populates a 1D vector (`fn 0 .. dim-1` for C, `fn 1 .. dim` for Fortran). *)
  val init : ('a, 'b) kind -> 'c layout -> int -> (int -> 'a) -> ('a, 'b, 'c) t

  (** [dim a] returns the length of [a]. *)
  val dim : ('a, 'b, 'c) t -> int

  (** [kind a] returns the element [kind] of [a]. *)
  val kind : ('a, 'b, 'c) t -> ('a, 'b) kind

  (** [layout a] returns the [layout] of [a]. *)
  val layout : ('a, 'b, 'c) t -> 'c layout

  (** [change_layout a layout] switches layout view in zero copy. *)
  val change_layout : ('a, 'b, 'c) t -> 'd layout -> ('a, 'b, 'd) t

  (** [size_in_bytes a] returns total byte size of [a]. *)
  val size_in_bytes : ('a, 'b, 'c) t -> int

  (** [get a i] reads element [i] (`0`-based for C, `1`-based for Fortran). *)
  val get : ('a, 'b, 'c) t -> int -> 'a

  (** [set a i v] stores [v] at index [i]. *)
  val set : ('a, 'b, 'c) t -> int -> 'a -> unit

  (** [unsafe_get a i] reads element [i] without bounds checks. *)
  val unsafe_get : ('a, 'b, 'c) t -> int -> 'a

  (** [unsafe_set a i v] writes [v] at [i] without bounds checks. *)
  val unsafe_set : ('a, 'b, 'c) t -> int -> 'a -> unit

  (** [sub a ofs len] returns a zero-copy sub-vector of length [len] starting at [ofs]. *)
  val sub : ('a, 'b, 'c) t -> int -> int -> ('a, 'b, 'c) t

  (** [slice a i] returns a rank-0 view of element [i]. *)
  val slice : ('a, 'b, 'c) t -> int -> ('a, 'b, 'c) Array0.t

  (** [blit src dst] copies [src] into [dst]. *)
  val blit : ('a, 'b, 'c) t -> ('a, 'b, 'c) t -> unit

  (** [fill a v] fills every slot of [a] with [v]. *)
  val fill : ('a, 'b, 'c) t -> 'a -> unit

  (** [of_array kind layout arr] copies OCaml array [arr] into a fresh 1D [Bigarray]. *)
  val of_array : ('a, 'b) kind -> 'c layout -> 'a array -> ('a, 'b, 'c) t
end

(** Rank-2 (`2`-dimensional) unboxed matrices supporting `m.{i, j}` indexing. *)
module Array2 : sig
  (** Rank-2 unboxed matrix. *)
  type (!'a, !'b, !'c) t

  (** [create kind layout dim1 dim2] allocates a 2D matrix of shape `(dim1, dim2)`. *)
  val create : ('a, 'b) kind -> 'c layout -> int -> int -> ('a, 'b, 'c) t

  (** [init kind layout dim1 dim2 fn] allocates and populates a 2D matrix via `fn i j`. *)
  val init : ('a, 'b) kind -> 'c layout -> int -> int -> (int -> int -> 'a) -> ('a, 'b, 'c) t

  (** [dim1 a] returns the first dimension extent of [a]. *)
  val dim1 : ('a, 'b, 'c) t -> int

  (** [dim2 a] returns the second dimension extent of [a]. *)
  val dim2 : ('a, 'b, 'c) t -> int

  (** [kind a] returns the element [kind] of [a]. *)
  val kind : ('a, 'b, 'c) t -> ('a, 'b) kind

  (** [layout a] returns the [layout] of [a]. *)
  val layout : ('a, 'b, 'c) t -> 'c layout

  (** [change_layout a layout] returns a zero-copy transposed-dimension view with [layout]. *)
  val change_layout : ('a, 'b, 'c) t -> 'd layout -> ('a, 'b, 'd) t

  (** [size_in_bytes a] returns total byte size of [a]. *)
  val size_in_bytes : ('a, 'b, 'c) t -> int

  (** [get a i j] reads element `(i, j)`. *)
  val get : ('a, 'b, 'c) t -> int -> int -> 'a

  (** [set a i j v] writes [v] at `(i, j)`. *)
  val set : ('a, 'b, 'c) t -> int -> int -> 'a -> unit

  (** [unsafe_get a i j] reads `(i, j)` without bounds checks. *)
  val unsafe_get : ('a, 'b, 'c) t -> int -> int -> 'a

  (** [unsafe_set a i j v] writes `(i, j)` without bounds checks. *)
  val unsafe_set : ('a, 'b, 'c) t -> int -> int -> 'a -> unit

  (** [sub_left a ofs len] extracts [len] contiguous rows starting at row [ofs] (`c_layout`). *)
  val sub_left : ('a, 'b, c_layout) t -> int -> int -> ('a, 'b, c_layout) t

  (** [sub_right a ofs len] extracts [len] contiguous columns starting at column [ofs] (`fortran_layout`). *)
  val sub_right : ('a, 'b, fortran_layout) t -> int -> int -> ('a, 'b, fortran_layout) t

  (** [slice_left a i] returns row [i] of a C-layout matrix as a zero-copy [Array1.t]. *)
  val slice_left : ('a, 'b, c_layout) t -> int -> ('a, 'b, c_layout) Array1.t

  (** [slice_right a j] returns column [j] of a Fortran-layout matrix as a zero-copy [Array1.t]. *)
  val slice_right : ('a, 'b, fortran_layout) t -> int -> ('a, 'b, fortran_layout) Array1.t

  (** [blit src dst] copies [src] into [dst]. *)
  val blit : ('a, 'b, 'c) t -> ('a, 'b, 'c) t -> unit

  (** [fill a v] fills [a] with [v]. *)
  val fill : ('a, 'b, 'c) t -> 'a -> unit

  (** [of_array kind layout rows] copies nested OCaml arrays into a fresh 2D matrix. *)
  val of_array : ('a, 'b) kind -> 'c layout -> 'a array array -> ('a, 'b, 'c) t
end

(** Rank-3 (`3`-dimensional) unboxed tensors supporting `t.{i, j, k}` indexing. *)
module Array3 : sig
  (** Rank-3 unboxed tensor. *)
  type (!'a, !'b, !'c) t

  (** [create kind layout d1 d2 d3] allocates a 3D tensor of shape `(d1, d2, d3)`. *)
  val create : ('a, 'b) kind -> 'c layout -> int -> int -> int -> ('a, 'b, 'c) t

  (** [init kind layout d1 d2 d3 fn] allocates and populates a 3D tensor via `fn i j k`. *)
  val init :
    ('a, 'b) kind -> 'c layout -> int -> int -> int -> (int -> int -> int -> 'a) -> ('a, 'b, 'c) t

  (** [dim1 a] returns extent 1 of [a]. *)
  val dim1 : ('a, 'b, 'c) t -> int

  (** [dim2 a] returns extent 2 of [a]. *)
  val dim2 : ('a, 'b, 'c) t -> int

  (** [dim3 a] returns extent 3 of [a]. *)
  val dim3 : ('a, 'b, 'c) t -> int

  (** [kind a] returns the element [kind] of [a]. *)
  val kind : ('a, 'b, 'c) t -> ('a, 'b) kind

  (** [layout a] returns the [layout] of [a]. *)
  val layout : ('a, 'b, 'c) t -> 'c layout

  (** [change_layout a layout] switches layout view in zero copy. *)
  val change_layout : ('a, 'b, 'c) t -> 'd layout -> ('a, 'b, 'd) t

  (** [size_in_bytes a] returns total byte size of [a]. *)
  val size_in_bytes : ('a, 'b, 'c) t -> int

  (** [get a i j k] reads element `(i, j, k)`. *)
  val get : ('a, 'b, 'c) t -> int -> int -> int -> 'a

  (** [set a i j k v] stores [v] at `(i, j, k)`. *)
  val set : ('a, 'b, 'c) t -> int -> int -> int -> 'a -> unit

  (** [unsafe_get a i j k] reads `(i, j, k)` without bounds checks. *)
  val unsafe_get : ('a, 'b, 'c) t -> int -> int -> int -> 'a

  (** [unsafe_set a i j k v] writes `(i, j, k)` without bounds checks. *)
  val unsafe_set : ('a, 'b, 'c) t -> int -> int -> int -> 'a -> unit

  (** [sub_left a ofs len] extracts a C-layout sub-tensor along dimension 1. *)
  val sub_left : ('a, 'b, c_layout) t -> int -> int -> ('a, 'b, c_layout) t

  (** [sub_right a ofs len] extracts a Fortran-layout sub-tensor along dimension 3. *)
  val sub_right : ('a, 'b, fortran_layout) t -> int -> int -> ('a, 'b, fortran_layout) t

  (** [slice_left_1 a i] fixes index [i] of a C-layout 3D tensor as a [Array2.t] view. *)
  val slice_left_1 : ('a, 'b, c_layout) t -> int -> ('a, 'b, c_layout) Array2.t

  (** [slice_right_1 a k] fixes index [k] of a Fortran-layout 3D tensor as a [Array2.t] view. *)
  val slice_right_1 : ('a, 'b, fortran_layout) t -> int -> ('a, 'b, fortran_layout) Array2.t

  (** [slice_left_2 a i j] fixes `(i, j)` of a C-layout 3D tensor as a [Array1.t] view. *)
  val slice_left_2 : ('a, 'b, c_layout) t -> int -> int -> ('a, 'b, c_layout) Array1.t

  (** [slice_right_2 a j k] fixes `(j, k)` of a Fortran-layout 3D tensor as a [Array1.t] view. *)
  val slice_right_2 :
    ('a, 'b, fortran_layout) t -> int -> int -> ('a, 'b, fortran_layout) Array1.t

  (** [blit src dst] copies [src] into [dst]. *)
  val blit : ('a, 'b, 'c) t -> ('a, 'b, 'c) t -> unit

  (** [fill a v] fills [a] with [v]. *)
  val fill : ('a, 'b, 'c) t -> 'a -> unit

  (** [of_array kind layout cubes] copies nested 3D OCaml arrays into a fresh 3D tensor. *)
  val of_array : ('a, 'b) kind -> 'c layout -> 'a array array array -> ('a, 'b, 'c) t
end

(** [genarray_of_array0 a] views rank-0 [a] as a [Genarray.t] without copying. *)
val genarray_of_array0 : ('a, 'b, 'c) Array0.t -> ('a, 'b, 'c) Genarray.t

(** [genarray_of_array1 a] views rank-1 [a] as a [Genarray.t] without copying. *)
val genarray_of_array1 : ('a, 'b, 'c) Array1.t -> ('a, 'b, 'c) Genarray.t

(** [genarray_of_array2 a] views rank-2 [a] as a [Genarray.t] without copying. *)
val genarray_of_array2 : ('a, 'b, 'c) Array2.t -> ('a, 'b, 'c) Genarray.t

(** [genarray_of_array3 a] views rank-3 [a] as a [Genarray.t] without copying. *)
val genarray_of_array3 : ('a, 'b, 'c) Array3.t -> ('a, 'b, 'c) Genarray.t

(** [array0_of_genarray a] views [a] as [Array0.t] if `Genarray.num_dims a = 0`. *)
val array0_of_genarray : ('a, 'b, 'c) Genarray.t -> ('a, 'b, 'c) Array0.t

(** [array1_of_genarray a] views [a] as [Array1.t] if `Genarray.num_dims a = 1`. *)
val array1_of_genarray : ('a, 'b, 'c) Genarray.t -> ('a, 'b, 'c) Array1.t

(** [array2_of_genarray a] views [a] as [Array2.t] if `Genarray.num_dims a = 2`. *)
val array2_of_genarray : ('a, 'b, 'c) Genarray.t -> ('a, 'b, 'c) Array2.t

(** [array3_of_genarray a] views [a] as [Array3.t] if `Genarray.num_dims a = 3`. *)
val array3_of_genarray : ('a, 'b, 'c) Genarray.t -> ('a, 'b, 'c) Array3.t

(** [reshape a dims] returns a zero-copy view of [a] with new shape [dims] preserving element count. *)
val reshape : ('a, 'b, 'c) Genarray.t -> int array -> ('a, 'b, 'c) Genarray.t

(** [reshape_0 a] reshapes single-element [a] into an [Array0.t] view. *)
val reshape_0 : ('a, 'b, 'c) Genarray.t -> ('a, 'b, 'c) Array0.t

(** [reshape_1 a d1] reshapes [a] into a 1D [Array1.t] view of length [d1]. *)
val reshape_1 : ('a, 'b, 'c) Genarray.t -> int -> ('a, 'b, 'c) Array1.t

(** [reshape_2 a d1 d2] reshapes [a] into a 2D [Array2.t] view of shape `(d1, d2)`. *)
val reshape_2 : ('a, 'b, 'c) Genarray.t -> int -> int -> ('a, 'b, 'c) Array2.t

(** [reshape_3 a d1 d2 d3] reshapes [a] into a 3D [Array3.t] view of shape `(d1, d2, d3)`. *)
val reshape_3 : ('a, 'b, 'c) Genarray.t -> int -> int -> int -> ('a, 'b, 'c) Array3.t
