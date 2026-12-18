(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Float] — IEEE-754 double-precision math,
    fused multiply-add, total ordering, hex formatting, and flat [Float.Array] / [Float.ArrayLabels]. *)

(** IEEE-754 64-bit double-precision floating-point type alias. *)
type t = float

(** Flat unboxed IEEE-754 float array type alias ([Double_array_tag = 254]). *)
type floatarray = float array

(** Unary float negation primitive. *)
external neg : float -> float = "%negfloat"

(** Float addition primitive. *)
external add : float -> float -> float = "%addfloat"

(** Float subtraction primitive. *)
external sub : float -> float -> float = "%subfloat"

(** Float multiplication primitive. *)
external mul : float -> float -> float = "%mulfloat"

(** Float division primitive. *)
external div : float -> float -> float = "%divfloat"

(** Fused multiply-add `(x * y) + z` primitive. *)
external fma : float -> float -> float -> float = "caml_fma_float"

(** Floating-point remainder `fmod` primitive. *)
external rem : float -> float -> float = "caml_fmod_float"

(** IEEE-754 `nextafter` primitive. *)
external next_after : float -> float -> float = "caml_nextafter_float"

(** Floating-point absolute value primitive. *)
external abs : float -> float = "%absfloat"

(** Int-to-float conversion primitive. *)
external of_int : int -> float = "%floatofint"

(** Float-to-int truncation primitive. *)
external to_int : float -> int = "%intoffloat"

(** Runtime float parsing primitive. *)
external of_string : string -> float = "caml_float_of_string"

(** Runtime float formatting primitive. *)
external caml_format_float : string -> float -> string = "caml_format_float"

(** Exponentiation primitive. *)
external pow : float -> float -> float = "caml_power_float"

(** Square root primitive. *)
external sqrt : float -> float = "caml_sqrt_float"

(** Cube root primitive. *)
external cbrt : float -> float = "caml_cbrt_float"

(** Base-$e$ exponential primitive. *)
external exp : float -> float = "caml_exp_float"

(** Base-2 exponential primitive. *)
external exp2 : float -> float = "caml_exp2_float"

(** Natural logarithm primitive. *)
external log : float -> float = "caml_log_float"

(** Base-10 logarithm primitive. *)
external log10 : float -> float = "caml_log10_float"

(** Base-2 logarithm primitive. *)
external log2 : float -> float = "caml_log2_float"

(** Accurate $e^x - 1$ primitive. *)
external expm1 : float -> float = "caml_expm1_float"

(** Accurate $\ln(1 + x)$ primitive. *)
external log1p : float -> float = "caml_log1p_float"

(** Cosine primitive. *)
external cos : float -> float = "caml_cos_float"

(** Sine primitive. *)
external sin : float -> float = "caml_sin_float"

(** Tangent primitive. *)
external tan : float -> float = "caml_tan_float"

(** Arc-cosine primitive. *)
external acos : float -> float = "caml_acos_float"

(** Arc-sine primitive. *)
external asin : float -> float = "caml_asin_float"

(** Arc-tangent primitive. *)
external atan : float -> float = "caml_atan_float"

(** Quadrant-preserving arc-tangent primitive. *)
external atan2 : float -> float -> float = "caml_atan2_float"

(** Euclidean hypotenuse primitive. *)
external hypot : float -> float -> float = "caml_hypot_float"

(** Hyperbolic cosine primitive. *)
external cosh : float -> float = "caml_cosh_float"

(** Hyperbolic sine primitive. *)
external sinh : float -> float = "caml_sinh_float"

(** Hyperbolic tangent primitive. *)
external tanh : float -> float = "caml_tanh_float"

(** Inverse hyperbolic cosine primitive. *)
external acosh : float -> float = "caml_acosh_float"

(** Inverse hyperbolic sine primitive. *)
external asinh : float -> float = "caml_asinh_float"

(** Inverse hyperbolic tangent primitive. *)
external atanh : float -> float = "caml_atanh_float"

(** Gauss error function primitive. *)
external erf : float -> float = "caml_erf_float"

(** Complementary error function primitive. *)
external erfc : float -> float = "caml_erfc_float"

(** Truncation-toward-zero integral float primitive. *)
external trunc : float -> float = "caml_trunc_float"

(** Round-half-away-from-zero primitive. *)
external round : float -> float = "caml_round_float"

(** Ceiling primitive. *)
external ceil : float -> float = "caml_ceil_float"

(** Floor primitive. *)
external floor : float -> float = "caml_floor_float"

(** IEEE-754 copysign primitive. *)
external copy_sign : float -> float -> float = "caml_copysign_float"

(** Mantissa/exponent split primitive. *)
external frexp : float -> float * int = "caml_frexp_float"

(** Power-of-two scaling primitive. *)
external ldexp : float -> int -> float = "caml_ldexp_float"

(** Fractional/integral split primitive. *)
external modf : float -> float * float = "caml_modf_float"

(** Reinterprets a [float] as its raw 64-bit IEEE-754 bit pattern. *)
external bits_of_float : float -> int64 = "caml_int64_bits_of_float"

(** Reinterprets raw 64-bit IEEE-754 bits as a [float]. *)
external float_of_bits : int64 -> float = "caml_int64_float_of_bits"

(** 64-bit bitwise AND. *)
external i64_and : int64 -> int64 -> int64 = "%int64_and"

(** 64-bit logical shift right. *)
external i64_lsr : int64 -> int -> int64 = "%int64_lsr"

(** Narrows [int64] to [int]. *)
external i64_to_int : int64 -> int = "%int64_to_int"

(** String byte length primitive. *)
external str_len : string -> int = "caml_ml_string_length"

(** Unchecked string byte read primitive. *)
external str_unsafe_get : string -> int -> char = "caml_string_unsafe_get"

(** Mutable byte allocation primitive. *)
external create_bytes : int -> bytes = "caml_create_bytes"

(** Unchecked mutable byte write primitive. *)
external bytes_unsafe_set : bytes -> int -> char -> unit = "caml_bytes_unsafe_set"

(** Bytes-to-string conversion primitive. *)
external bytes_to_string : bytes -> string = "caml_string_of_bytes"

(** Unchecked integer-to-char cast. *)
external unsafe_chr : int -> char = "%identity"

(** Allocates an array of length [n] filled with [init]. *)
external caml_make_vect : int -> 'a -> 'a array = "caml_make_vect"

(** Positive zero `0.0`. *)
let zero : float = 0.0

(** Multiplicative identity `1.0`. *)
let one : float = 1.0

(** Constant `-1.0`. *)
let minus_one : float = -1.0

(** Positive infinity (`0x7ff0_0000_0000_0000L`). *)
let infinity : float = float_of_bits 0x7ff0000000000000L

(** Negative infinity (`0xfff0_0000_0000_0000L`). *)
let neg_infinity : float = float_of_bits 0xfff0000000000000L

(** Quiet `NaN` (`0x7ff8_0000_0000_0001L`). *)
let quiet_nan : float = float_of_bits 0x7ff8000000000001L

(** Default `NaN` constant. *)
let nan : float = quiet_nan

(** Signaling `NaN` (`0x7ff0_0000_0000_0001L`). *)
let signaling_nan : float = float_of_bits 0x7ff0000000000001L

(** $\pi$ (`0x400921fb54442d18L`). *)
let pi : float = float_of_bits 0x400921fb54442d18L

(** Largest finite positive double. *)
let max_float : float = float_of_bits 0x7fefffffffffffffL

(** Smallest positive normalized double. *)
let min_float : float = float_of_bits 0x0010000000000000L

(** Machine epsilon $2^{-52}$. *)
let epsilon : float = float_of_bits 0x3cb0000000000000L

(** Five-way IEEE-754 value classification matching {!Stdlib.fpclass}. *)
type fpclass = Stdlib.fpclass =
  | FP_normal
  | FP_subnormal
  | FP_zero
  | FP_infinite
  | FP_nan

(** Classifies [x] into its IEEE-754 {!fpclass} category. *)
let classify_float (x : float) : fpclass =
  let bits = bits_of_float x in
  let exp_bits = i64_and (i64_lsr bits 52) 0x7ffL in
  let mant_bits = i64_and bits 0x000fffffffffffffL in
  if exp_bits = 0x7ffL then if mant_bits = 0L then FP_infinite else FP_nan
  else if exp_bits = 0L then if mant_bits = 0L then FP_zero else FP_subnormal
  else FP_normal

(** Next representable float toward $+\infty$. *)
let succ (x : float) : float = next_after x infinity

(** Previous representable float toward $-\infty$. *)
let pred (x : float) : float = next_after x neg_infinity

(** Inspects bit 63 of [x]. *)
let sign_bit (x : float) : bool = i64_lsr (bits_of_float x) 63 <> 0L

(** Returns [true] iff [x] is `NaN`. *)
let is_nan (x : float) : bool = x <> x

(** Returns [true] iff [x] is $+\infty$ or $-\infty$. *)
let is_infinite (x : float) : bool =
  let bits = bits_of_float x in
  i64_and (i64_lsr bits 52) 0x7ffL = 0x7ffL && i64_and bits 0x000fffffffffffffL = 0L

(** Returns [true] iff [x] is neither infinite nor `NaN`. *)
let is_finite (x : float) : bool =
  i64_and (i64_lsr (bits_of_float x) 52) 0x7ffL <> 0x7ffL

(** Returns [true] iff [x] is finite and equal to `trunc x`. *)
let is_integer (x : float) : bool = is_finite x && trunc x = x

(** Parses a float literal option without raising on malformed syntax. *)
let of_string_opt (s : string) : float option =
  try Some (of_string s) with Failure _ -> None

(** Formats [x] as a valid OCaml decimal/special literal string. *)
let to_string (x : float) : string =
  match classify_float x with
  | FP_nan -> "nan"
  | FP_infinite -> if sign_bit x then "-infinity" else "infinity"
  | FP_zero | FP_normal | FP_subnormal ->
      let raw = caml_format_float "%.12g" x in
      let n = str_len raw in
      let rec all_digits_or_minus (i : int) : bool =
        if i >= n then true
        else
          let c = str_unsafe_get raw i in
          if (c >= '0' && c <= '9') || c = '-' then all_digits_or_minus (i + 1) else false
      in
      if all_digits_or_minus 0 then raw ^ "." else raw

(** Formats [x] in exact IEEE-754 hexadecimal `[-]0x1.<mant>p[+-]<exp>` notation. *)
let to_hex_string (x : float) : string =
  let bits = bits_of_float x in
  let sgn = if i64_lsr bits 63 <> 0L then "-" else "" in
  let exp_raw = i64_to_int (i64_and (i64_lsr bits 52) 0x7ffL) in
  let mant = i64_and bits 0x000fffffffffffffL in
  if exp_raw = 0x7ff then if mant = 0L then sgn ^ "inf" else "nan"
  else if exp_raw = 0 && mant = 0L then sgn ^ "0x0p+0"
  else (
    let lead, unbiased = if exp_raw = 0 then ("0", -1022) else ("1", exp_raw - 1023) in
    let hex13 = create_bytes 13 in
    let rec fill_hex (idx : int) (cur : int64) : unit =
      if idx >= 0 then (
        let d = i64_to_int (i64_and cur 15L) in
        let ch = if d < 10 then unsafe_chr (48 + d) else unsafe_chr (87 + d) in
        bytes_unsafe_set hex13 idx ch;
        fill_hex (idx - 1) (i64_lsr cur 4))
    in
    fill_hex 12 mant;
    let full_s = bytes_to_string hex13 in
    let rec trim_z (len : int) : int =
      if len <= 0 then 0
      else if str_unsafe_get full_s (len - 1) = '0' then trim_z (len - 1)
      else len
    in
    let keep = trim_z 13 in
    let frac =
      if keep = 0 then ""
      else (
        let out = create_bytes (keep + 1) in
        bytes_unsafe_set out 0 '.';
        let rec cp (i : int) : unit =
          if i < keep then (
            bytes_unsafe_set out (i + 1) (str_unsafe_get full_s i);
            cp (i + 1))
        in
        cp 0;
        bytes_to_string out)
    in
    let exp_str =
      let mag_s = caml_format_float "%.0f" (of_int (if unbiased < 0 then -unbiased else unbiased)) in
      if unbiased >= 0 then "+" ^ mag_s else "-" ^ mag_s
    in
    sgn ^ "0x" ^ lead ^ frac ^ "p" ^ exp_str)

(** Total ordering on IEEE-754 floats: `nan = nan`, `nan < neg_infinity`, and `-0.0 = +0.0`. *)
let compare (x : t) (y : t) : int =
  if x < y then -1
  else if x > y then 1
  else if x = y then 0
  else if is_nan x then if is_nan y then 0 else -1
  else 1

(** Equality consistent with {!compare} (`equal nan nan = true` and `equal (-0.0) 0.0 = true`). *)
let equal (x : t) (y : t) : bool = compare x y = 0

(** NaN-propagating minimum distinguishing `-0.0 < +0.0`. *)
let min (x : t) (y : t) : t =
  if is_nan x || is_nan y then nan
  else if x < y then x
  else if y < x then y
  else if sign_bit x then x
  else y

(** NaN-propagating maximum distinguishing `-0.0 < +0.0`. *)
let max (x : t) (y : t) : t =
  if is_nan x || is_nan y then nan
  else if x > y then x
  else if y > x then y
  else if sign_bit x then y
  else x

(** Simultaneous `(min x y, max x y)`. *)
let min_max (x : t) (y : t) : t * t = (min x y, max x y)

(** Number-preferring minimum (`min_num nan x = x`). *)
let min_num (x : t) (y : t) : t =
  if is_nan x then y else if is_nan y then x else min x y

(** Number-preferring maximum (`max_num nan x = x`). *)
let max_num (x : t) (y : t) : t =
  if is_nan x then y else if is_nan y then x else max x y

(** Simultaneous number-preferring `(min_num x y, max_num x y)`. *)
let min_max_num (x : t) (y : t) : t * t = (min_num x y, max_num x y)

(** Seeded 30-bit hash canonicalizing `-0.0` to `+0.0` and all `NaN` payloads to a single key. *)
let seeded_hash (seed : int) (x : t) : int =
  let canon_bits =
    if is_nan x then 0x7ff8000000000001L
    else if x = 0.0 then 0L
    else bits_of_float x
  in
  let lo = i64_to_int (i64_and canon_bits 0xffffffffL) in
  let hi = i64_to_int (i64_lsr canon_bits 32) in
  let h1 = (seed lxor lo) * 0x9e3779b1 in
  let h2 = ((h1 lxor hi) lxor (h1 lsr 16)) * 0x85ebca6b in
  (h2 lxor (h2 lsr 13)) land 0x3fffffff

(** Unseeded 30-bit hash. *)
let hash (x : t) : int = seeded_hash 0 x

(** Flat unboxed [floatarray] operations. *)
module Array = struct
  (** Flat float array type. *)
  type t = floatarray

  (** Returns the number of elements in [a]. *)
  let length (a : t) : int = Array.length a

  (** Bounds-checked read from [a]. *)
  let get (a : t) (i : int) : float =
    if i < 0 || i >= Array.length a then invalid_arg "index out of bounds" else Array.get a i

  (** Bounds-checked write into [a]. *)
  let set (a : t) (i : int) (v : float) : unit =
    if i < 0 || i >= Array.length a then invalid_arg "index out of bounds" else Array.set a i v

  (** Unchecked unboxed float read at [i]. *)
  external unsafe_get : t -> int -> float = "%floatarray_unsafe_get"

  (** Unchecked unboxed float write at [i]. *)
  external unsafe_set : t -> int -> float -> unit = "%floatarray_unsafe_set"

  (** Allocates a float array of length [n] filled with [x]. *)
  let make (n : int) (x : float) : t =
    if n < 0 then invalid_arg "Float.Array.make" else if n = 0 then [||] else caml_make_vect n x

  (** Allocates a float array of length [n] initialized to `0.0`. *)
  let create (n : int) : t = make n 0.0

  (** Allocates a float array of length [n] with `a.(i) = f i`. *)
  let init (n : int) (f : int -> float) : t =
    if n < 0 then invalid_arg "Float.Array.init"
    else if n = 0 then [||]
    else (
      let out = caml_make_vect n (f 0) in
      let rec fill_from (i : int) : unit =
        if i < n then (
          Array.set out i (f i);
          fill_from (i + 1))
      in
      fill_from 1;
      out)

  (** Concatenates [a1] and [a2]. *)
  let append (a1 : t) (a2 : t) : t =
    let l1 = Array.length a1 in
    let l2 = Array.length a2 in
    if l1 = 0 && l2 = 0 then [||]
    else (
      let out = caml_make_vect (l1 + l2) 0.0 in
      let rec cp1 (i : int) : unit =
        if i < l1 then (
          Array.set out i (Array.get a1 i);
          cp1 (i + 1))
      in
      let rec cp2 (j : int) : unit =
        if j < l2 then (
          Array.set out (l1 + j) (Array.get a2 j);
          cp2 (j + 1))
      in
      cp1 0;
      cp2 0;
      out)

  (** Concatenates a list of float arrays. *)
  let concat (arrs : t list) : t =
    let rec sum_len (acc : int) (xs : t list) : int =
      match xs with
      | [] -> acc
      | a :: rest -> sum_len (acc + Array.length a) rest
    in
    let total = sum_len 0 arrs in
    if total = 0 then [||]
    else (
      let out = caml_make_vect total 0.0 in
      let rec copy_all (ofs : int) (xs : t list) : unit =
        match xs with
        | [] -> ()
        | a :: rest ->
            let alen = Array.length a in
            let rec cp (i : int) : unit =
              if i < alen then (
                Array.set out (ofs + i) (Array.get a i);
                cp (i + 1))
            in
            cp 0;
            copy_all (ofs + alen) rest
      in
      copy_all 0 arrs;
      out)

  (** Extracts slice `[pos .. pos + len)` from [a]. *)
  let sub (a : t) (pos : int) (len : int) : t =
    let alen = Array.length a in
    if pos < 0 || len < 0 || pos > alen - len then invalid_arg "Float.Array.sub"
    else if len = 0 then [||]
    else (
      let out = caml_make_vect len 0.0 in
      let rec cp (i : int) : unit =
        if i < len then (
          Array.set out i (Array.get a (pos + i));
          cp (i + 1))
      in
      cp 0;
      out)

  (** Shallow-clones [a]. *)
  let copy (a : t) : t = sub a 0 (Array.length a)

  (** Fills `[pos .. pos + len)` in [a] with [v]. *)
  let fill (a : t) (pos : int) (len : int) (v : float) : unit =
    let alen = Array.length a in
    if pos < 0 || len < 0 || pos > alen - len then invalid_arg "Float.Array.fill"
    else (
      let stop = pos + len in
      let rec loop (i : int) : unit =
        if i < stop then (
          Array.set a i v;
          loop (i + 1))
      in
      loop pos)

  (** Overlap-safe copy of [len] elements from [src] at [src_pos] to [dst] at [dst_pos]. *)
  let blit (src : t) (src_pos : int) (dst : t) (dst_pos : int) (len : int) : unit =
    let slen = Array.length src in
    let dlen = Array.length dst in
    if len < 0 || src_pos < 0 || src_pos > slen - len || dst_pos < 0 || dst_pos > dlen - len then
      invalid_arg "Float.Array.blit"
    else if src_pos < dst_pos then (
      let rec rev_cp (i : int) : unit =
        if i >= 0 then (
          Array.set dst (dst_pos + i) (Array.get src (src_pos + i));
          rev_cp (i - 1))
      in
      rev_cp (len - 1))
    else (
      let rec fwd_cp (i : int) : unit =
        if i < len then (
          Array.set dst (dst_pos + i) (Array.get src (src_pos + i));
          fwd_cp (i + 1))
      in
      fwd_cp 0)

  (** Converts [a] to a [float list]. *)
  let to_list (a : t) : float list =
    let rec loop (i : int) (acc : float list) : float list =
      if i < 0 then acc else loop (i - 1) (Array.get a i :: acc)
    in
    loop (Array.length a - 1) []

  (** Builds a float array from [xs]. *)
  let of_list (xs : float list) : t =
    match xs with
    | [] -> [||]
    | first :: _ ->
        let rec count (n : int) (rem : float list) : int =
          match rem with
          | [] -> n
          | _ :: tl -> count (n + 1) tl
        in
        let out = caml_make_vect (count 0 xs) first in
        let rec populate (i : int) (rem : float list) : unit =
          match rem with
          | [] -> ()
          | v :: tl ->
              Array.set out i v;
              populate (i + 1) tl
        in
        populate 0 xs;
        out

  (** Applies [f] to each element of [a]. *)
  let iter (f : float -> unit) (a : t) : unit =
    let n = Array.length a in
    let rec loop (i : int) : unit =
      if i < n then (
        f (Array.get a i);
        loop (i + 1))
    in
    loop 0

  (** Applies [f i x] to each indexed element of [a]. *)
  let iteri (f : int -> float -> unit) (a : t) : unit =
    let n = Array.length a in
    let rec loop (i : int) : unit =
      if i < n then (
        f i (Array.get a i);
        loop (i + 1))
    in
    loop 0

  (** Maps [f] over [a] into a fresh float array. *)
  let map (f : float -> float) (a : t) : t =
    let n = Array.length a in
    if n = 0 then [||]
    else (
      let first = f (Array.get a 0) in
      let out = caml_make_vect n first in
      let rec loop (i : int) : unit =
        if i < n then (
          Array.set out i (f (Array.get a i));
          loop (i + 1))
      in
      loop 1;
      out)

  (** Mutates each element `a.(i) <- f a.(i)` in-place. *)
  let map_inplace (f : float -> float) (a : t) : unit =
    let n = Array.length a in
    let rec loop (i : int) : unit =
      if i < n then (
        Array.set a i (f (Array.get a i));
        loop (i + 1))
    in
    loop 0

  (** Maps [f i x] over [a] into a fresh float array. *)
  let mapi (f : int -> float -> float) (a : t) : t =
    let n = Array.length a in
    if n = 0 then [||]
    else (
      let first = f 0 (Array.get a 0) in
      let out = caml_make_vect n first in
      let rec loop (i : int) : unit =
        if i < n then (
          Array.set out i (f i (Array.get a i));
          loop (i + 1))
      in
      loop 1;
      out)

  (** Left fold over [a]. *)
  let fold_left (f : 'acc -> float -> 'acc) (init_acc : 'acc) (a : t) : 'acc =
    let n = Array.length a in
    let rec loop (i : int) (acc : 'acc) : 'acc =
      if i >= n then acc else loop (i + 1) (f acc (Array.get a i))
    in
    loop 0 init_acc

  (** Right fold over [a]. *)
  let fold_right (f : float -> 'acc -> 'acc) (a : t) (init_acc : 'acc) : 'acc =
    let rec loop (i : int) (acc : 'acc) : 'acc =
      if i < 0 then acc else loop (i - 1) (f (Array.get a i) acc)
    in
    loop (Array.length a - 1) init_acc

  (** Universal quantifier over [a]. *)
  let for_all (p : float -> bool) (a : t) : bool =
    let n = Array.length a in
    let rec loop (i : int) : bool =
      if i >= n then true else if p (Array.get a i) then loop (i + 1) else false
    in
    loop 0

  (** Existential quantifier over [a]. *)
  let exists (p : float -> bool) (a : t) : bool =
    let n = Array.length a in
    let rec loop (i : int) : bool =
      if i >= n then false else if p (Array.get a i) then true else loop (i + 1)
    in
    loop 0

  (** Stable bottom-up merge sort on [a] using auxiliary scratch storage. *)
  let sort (cmp : float -> float -> int) (a : t) : unit =
    let n = Array.length a in
    if n > 1 then (
      let tmp = copy a in
      let merge_run (lo : int) (mid : int) (hi : int) : unit =
        let rec copy_to_tmp (k : int) : unit =
          if k < hi then (
            Array.set tmp k (Array.get a k);
            copy_to_tmp (k + 1))
        in
        copy_to_tmp lo;
        let rec step (i : int) (j : int) (dst : int) : unit =
          if dst < hi then
            if i >= mid then (
              Array.set a dst (Array.get tmp j);
              step i (j + 1) (dst + 1))
            else if j >= hi then (
              Array.set a dst (Array.get tmp i);
              step (i + 1) j (dst + 1))
            else if cmp (Array.get tmp i) (Array.get tmp j) <= 0 then (
              Array.set a dst (Array.get tmp i);
              step (i + 1) j (dst + 1))
            else (
              Array.set a dst (Array.get tmp j);
              step i (j + 1) (dst + 1))
        in
        step lo mid lo
      in
      let rec pass_width (w : int) : unit =
        if w < n then (
          let rec sweep (lo : int) : unit =
            if lo < n then (
              let mid = if lo + w < n then lo + w else n in
              let hi = if lo + (2 * w) < n then lo + (2 * w) else n in
              if mid < hi then merge_run lo mid hi;
              sweep (lo + (2 * w)))
          in
          sweep 0;
          pass_width (w * 2))
      in
      pass_width 1)
end

(** Labeled interface to {!Float.Array}. *)
module ArrayLabels = struct
  (** Flat float array type. *)
  type t = floatarray

  (** Returns the number of elements in [a]. *)
  let length (a : t) : int = Array.length a

  (** Bounds-checked read from [a]. *)
  let get (a : t) (i : int) : float = Array.get a i

  (** Bounds-checked write into [a]. *)
  let set (a : t) (i : int) (v : float) : unit = Array.set a i v

  (** Unchecked unboxed float read at [i]. *)
  external unsafe_get : t -> int -> float = "%floatarray_unsafe_get"

  (** Unchecked unboxed float write at [i]. *)
  external unsafe_set : t -> int -> float -> unit = "%floatarray_unsafe_set"

  (** Allocates a float array of length [n] filled with [x]. *)
  let make (n : int) (x : float) : t = Array.make n x

  (** Allocates a float array of length [n] initialized to `0.0`. *)
  let create (n : int) : t = Array.create n

  (** Allocates a float array of length [n] with `f i`. *)
  let init (n : int) ~(f : int -> float) : t = Array.init n f

  (** Extracts slice `[pos .. pos + len)` from [a]. *)
  let sub (a : t) ~(pos : int) ~(len : int) : t = Array.sub a pos len

  (** Fills `[pos .. pos + len)` in [a] with [v]. *)
  let fill (a : t) ~(pos : int) ~(len : int) (v : float) : unit = Array.fill a pos len v

  (** Overlap-safe copy between float arrays. *)
  let blit ~(src : t) ~(src_pos : int) ~(dst : t) ~(dst_pos : int) ~(len : int) : unit =
    Array.blit src src_pos dst dst_pos len

  (** Applies [f] to each element of [a]. *)
  let iter ~(f : float -> unit) (a : t) : unit = Array.iter f a

  (** Maps [f] over [a]. *)
  let map ~(f : float -> float) (a : t) : t = Array.map f a

  (** Left fold over [a]. *)
  let fold_left ~(f : 'acc -> float -> 'acc) ~(init : 'acc) (a : t) : 'acc =
    Array.fold_left f init a

  (** Sorts [a] in-place according to [cmp]. *)
  let sort ~(cmp : float -> float -> int) (a : t) : unit = Array.sort cmp a
end
