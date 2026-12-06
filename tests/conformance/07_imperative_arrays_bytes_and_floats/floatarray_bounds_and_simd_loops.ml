(** Clean-room conformance suite: static `floatarray` SIMD kernels, odd scalar epilogues, bounds checks, unsafe accessors, and IEEE-754 bit patterns. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#flat-float-arrays-and-generational-write-barriers
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

(** Polymorphic array length helper verifying boxed/flat tag-agnostic length dispatch.
    @param arr Polymorphic ['a array] value (including flat [float array]).
    @return Number of elements in [arr]. *)
let poly_array_length (arr : 'a array) : int = Array.length arr

(** Computes exact dyadic dot-product over a statically typed [float array].
    @param x Left input vector.
    @param y Right input vector of matching length.
    @return Sum of [x.(i) *. y.(i)] across [0 .. Array.length x - 1]. *)
let dot_float_array (x : float array) (y : float array) : float =
  let n = Array.length x in
  let sum = ref 0.0 in
  for i = 0 to n - 1 do
    sum := !sum +. (x.(i) *. y.(i))
  done;
  !sum

(** Computes exact dyadic dot-product over a statically typed [floatarray].
    @param x Left [floatarray] vector.
    @param y Right [floatarray] vector.
    @return Sum of [Float.Array.get x i *. Float.Array.get y i]. *)
let dot_floatarray (x : floatarray) (y : floatarray) : float =
  let n = Float.Array.length x in
  let sum = ref 0.0 in
  for i = 0 to n - 1 do
    sum := !sum +. (Float.Array.get x i *. Float.Array.get y i)
  done;
  !sum

(** Computes exact dyadic dot-product over a statically typed [Float.Array.t].
    @param x Left [Float.Array.t] vector.
    @param y Right [Float.Array.t] vector.
    @return Sum of [Float.Array.get x i *. Float.Array.get y i]. *)
let dot_float_array_mod (x : Float.Array.t) (y : Float.Array.t) : float =
  let n = Float.Array.length x in
  let sum = ref 0.0 in
  for i = 0 to n - 1 do
    sum := !sum +. (Float.Array.get x i *. Float.Array.get y i)
  done;
  !sum

(** Performs in-place AXPY [y.(i) <- a *. x.(i) +. y.(i)] over [float array].
    @param a Scalar multiplier.
    @param x Input vector.
    @param y In-place accumulator vector. *)
let axpy_float_array (a : float) (x : float array) (y : float array) : unit =
  let n = Array.length y in
  for i = 0 to n - 1 do
    y.(i) <- (a *. x.(i)) +. y.(i)
  done

(** Performs in-place AXPY over [floatarray].
    @param a Scalar multiplier.
    @param x Input [floatarray].
    @param y In-place accumulator [floatarray]. *)
let axpy_floatarray (a : float) (x : floatarray) (y : floatarray) : unit =
  let n = Float.Array.length y in
  for i = 0 to n - 1 do
    Float.Array.set y i ((a *. Float.Array.get x i) +. Float.Array.get y i)
  done

(** Performs in-place AXPY over [Float.Array.t].
    @param a Scalar multiplier.
    @param x Input [Float.Array.t].
    @param y In-place accumulator [Float.Array.t]. *)
let axpy_float_array_mod (a : float) (x : Float.Array.t) (y : Float.Array.t) : unit =
  let n = Float.Array.length y in
  for i = 0 to n - 1 do
    Float.Array.set y i ((a *. Float.Array.get x i) +. Float.Array.get y i)
  done

(** Evaluates pairwise antisymmetric harmonic interaction forces across [n] particles.
    @param pos Particle coordinate [float array] of length [n].
    @return Pair [(energy_like_weighted_sum, net_force_sum)]. *)
let pairwise_harmonic_kernel (pos : float array) : float * float =
  let n = Array.length pos in
  let forces : float array = Array.make n 0.0 in
  for i = 0 to n - 1 do
    let pi = pos.(i) in
    for j = i + 1 to n - 1 do
      let dx = pos.(j) -. pi in
      let f = 1.0 /. ((dx *. dx) +. 1.0) in
      forces.(i) <- forces.(i) +. f;
      forces.(j) <- forces.(j) -. f
    done
  done;
  let weighted = ref 0.0 in
  let net = ref 0.0 in
  for i = 0 to n - 1 do
    weighted := !weighted +. (forces.(i) *. Float.of_int (i + 1));
    net := !net +. forces.(i)
  done;
  (!weighted, !net)

(** Exercises dot-product, AXPY, and pairwise harmonic kernels across SIMD and odd-tail lengths.
    @return Summary tuple [(dot_total, axpy_total, harmonic_quantized)]. *)
let test_simd_and_epilogue_lengths () : float * float * int =
  let lengths = [ 0; 1; 2; 3; 4; 7; 8; 15; 16; 31; 32; 65 ] in
  let dot_total = ref 0.0 in
  let axpy_total = ref 0.0 in
  let harmonic_total = ref 0.0 in
  List.iter
    (fun len ->
      let x_arr : float array = Array.make len 0.0 in
      let y_arr : float array = Array.make len 0.0 in
      let x_fa : floatarray = Float.Array.make len 0.0 in
      let y_fa : floatarray = Float.Array.make len 0.0 in
      let x_mod : Float.Array.t = Float.Array.make len 0.0 in
      let y_mod : Float.Array.t = Float.Array.make len 0.0 in
      let pos : float array = Array.make len 0.0 in
      for i = 0 to len - 1 do
        let xv = Float.of_int (((i * 3) + 1) land 15) *. 0.25 in
        let yv = Float.of_int (((i * 5) + 2) land 15) *. 0.125 in
        x_arr.(i) <- xv;
        y_arr.(i) <- yv;
        Float.Array.set x_fa i xv;
        Float.Array.set y_fa i yv;
        Float.Array.set x_mod i xv;
        Float.Array.set y_mod i yv;
        pos.(i) <- Float.of_int i *. 0.5
      done;
      let d1 = dot_float_array x_arr y_arr in
      let d2 = dot_floatarray x_fa y_fa in
      let d3 = dot_float_array_mod x_mod y_mod in
      assert (d1 = d2 && d2 = d3);
      dot_total := !dot_total +. d1;

      axpy_float_array 1.5 x_arr y_arr;
      axpy_floatarray 1.5 x_fa y_fa;
      axpy_float_array_mod 1.5 x_mod y_mod;
      let s1 = dot_float_array y_arr x_arr in
      let s2 = dot_floatarray y_fa x_fa in
      let s3 = dot_float_array_mod y_mod x_mod in
      assert (s1 = s2 && s2 = s3);
      axpy_total := !axpy_total +. s1;

      let weighted, net = pairwise_harmonic_kernel pos in
      assert (Float.abs net < 1e-9);
      harmonic_total := !harmonic_total +. weighted)
    lengths;
  let harmonic_q = Int.of_float (Float.round (!harmonic_total *. 1000.0)) in
  (!dot_total, !axpy_total, harmonic_q)

(** Checks that [thunk ()] raises [Invalid_argument "index out of bounds"].
    @param thunk Zero-argument closure performing an out-of-bounds array access.
    @return [true] iff [Invalid_argument "index out of bounds"] was raised. *)
let traps_index_oob (thunk : unit -> unit) : bool =
  try
    thunk ();
    false
  with Invalid_argument msg -> msg = "index out of bounds"

(** Exercises out-of-bounds reads and writes at [-1], [len], [min_int], and empty [[||].(0)].
    @return Count of verified out-of-bounds traps. *)
let test_bounds_checks () : int =
  let a : float array = Array.make 5 2.5 in
  let len = Array.length a in
  let empty : float array = Sys.opaque_identity [||] in
  let fa : Float.Array.t = Float.Array.make 3 1.0 in
  let checks =
    [
      traps_index_oob (fun () -> ignore a.(-1));
      traps_index_oob (fun () -> a.(-1) <- 9.0);
      traps_index_oob (fun () -> ignore a.(len));
      traps_index_oob (fun () -> a.(len) <- 9.0);
      traps_index_oob (fun () -> ignore a.(min_int));
      traps_index_oob (fun () -> a.(min_int) <- 9.0);
      traps_index_oob (fun () -> ignore ([||] : float array).(0));
      traps_index_oob (fun () -> ignore empty.(0));
      traps_index_oob (fun () -> empty.(0) <- 4.0);
      traps_index_oob (fun () -> ignore (Float.Array.get fa (-1)));
      traps_index_oob (fun () -> Float.Array.set fa 3 7.0);
    ]
  in
  List.fold_left (fun acc ok -> if ok then acc + 1 else acc) 0 checks

(** Exercises [Array.unsafe_get]/[Array.unsafe_set] and [Float.Array.unsafe_get]/[Float.Array.unsafe_set] round-trips.
    @return Exact dyadic sum across unsafe round-trip slots. *)
let test_unsafe_accessors () : float =
  let arr : float array = Array.make 6 0.0 in
  let fa : Float.Array.t = Float.Array.make 6 0.0 in
  for i = 0 to 5 do
    let v = Float.of_int ((i * 2) + 1) *. 0.5 in
    Array.unsafe_set arr i v;
    Float.Array.unsafe_set fa i (v +. 1.25)
  done;
  let total = ref 0.0 in
  for i = 0 to 5 do
    let x = Array.unsafe_get arr i in
    let y = Float.Array.unsafe_get fa i in
    assert (y -. x = 1.25);
    total := !total +. x +. y
  done;
  !total

(** Stores IEEE-754 special values in [float array], inspects raw [Int64.bits_of_float] bit patterns,
    and passes [float array] through polymorphic [poly_array_length].
    @return Tuple [(neg_zero_bits, pos_zero_bits, pos_inf_bits, neg_inf_bits, nan_ok, poly_lens)]. *)
let test_ieee754_specials_and_poly_len () : int64 * int64 * int64 * int64 * bool * int =
  let neg_zero = Float.neg (Sys.opaque_identity 0.0) in
  let pos_zero = 0.0 in
  let specials : float array =
    [| neg_zero; pos_zero; Float.infinity; Float.neg_infinity; Float.nan |]
  in
  assert (Obj.tag (Obj.repr specials) = Obj.double_array_tag);
  let b_nz = Int64.bits_of_float specials.(0) in
  let b_pz = Int64.bits_of_float specials.(1) in
  let b_pinf = Int64.bits_of_float specials.(2) in
  let b_ninf = Int64.bits_of_float specials.(3) in
  let b_nan = Int64.bits_of_float specials.(4) in
  let nan_exp_mask = 0x7ff0_0000_0000_0000L in
  let nan_frac_mask = 0x000f_ffff_ffff_ffffL in
  let nan_ok =
    Float.is_nan specials.(4)
    && Int64.logand b_nan nan_exp_mask = nan_exp_mask
    && Int64.logand b_nan nan_frac_mask <> 0L
  in
  let flt_len = poly_array_length specials in
  let box_len = poly_array_length [| "alpha"; "beta"; "gamma" |] in
  (b_nz, b_pz, b_pinf, b_ninf, nan_ok, (flt_len * 10) + box_len)

(** Entry point running all static [floatarray], bounds, unsafe, and IEEE-754 conformance checks. *)
let () =
  let dot_tot, axpy_tot, harm_q = test_simd_and_epilogue_lengths () in
  let oob_cnt = test_bounds_checks () in
  let unsafe_tot = test_unsafe_accessors () in
  let b_nz, b_pz, b_pinf, b_ninf, nan_ok, poly_lens =
    test_ieee754_specials_and_poly_len ()
  in
  assert (oob_cnt = 11);
  assert (b_nz = 0x8000_0000_0000_0000L);
  assert (b_pz = 0x0000_0000_0000_0000L);
  assert (b_pinf = 0x7ff0_0000_0000_0000L);
  assert (b_ninf = 0xfff0_0000_0000_0000L);
  assert nan_ok;
  assert (poly_lens = 53);
  Printf.printf
    "dot=%.4f axpy=%.4f harm=%d oob=%d unsafe=%.2f bits=%Lx,%Lx,%Lx,%Lx nan=%b poly=%d"
    dot_tot
    axpy_tot
    harm_q
    oob_cnt
    unsafe_tot
    b_nz
    b_pz
    b_pinf
    b_ninf
    nan_ok
    poly_lens;
  print_newline ()
