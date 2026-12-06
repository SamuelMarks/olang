(** Clean-room conformance suite: 16-entry curried combinator dispatch arrays, over-application, and GC-live closure environments. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#polymorphism-and-value-restriction
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

(** Heap-allocated record captured inside long-lived closures across minor and major GC cycles. *)
type captured_env = {
  label : string; (** Identifier string verifying heap string survival. *)
  weights : int list; (** Heap-allocated list spine captured by closure environment. *)
  bias : int; (** Scalar bias combined with list weights. *)
}

(** Two-argument curried reverse-application ([pipe]) combinator.
    @param x Input value.
    @param f Consumer function.
    @return Result of applying [f] to [x]. *)
let pipe (x : 'a) (f : 'a -> 'b) : 'b = f x

(** Three-argument curried function composition ([compose]) combinator.
    @param f Outer transformation.
    @param g Inner transformation.
    @param x Input argument.
    @return [f (g x)]. *)
let compose (f : 'b -> 'c) (g : 'a -> 'b) (x : 'a) : 'c = f (g x)

(** Four-argument curried weighted fold-step ([fold_step]) combinator.
    @param combine Binary accumulator combiner.
    @param weight Multiplicative weight on incoming element.
    @param acc Running accumulator.
    @param x Incoming integer element.
    @return Updated accumulator. *)
let fold_step (combine : int -> int -> int) (weight : int) (acc : int) (x : int) : int =
  combine acc (x * weight)

(** Two-argument affine helper partially applied inside combinator tables.
    @param k Affine offset.
    @param x Input integer.
    @return [x + k]. *)
let add_offset (k : int) (x : int) : int = x + k

(** Two-argument scaling helper partially applied inside combinator tables.
    @param m Multiplier.
    @param x Input integer.
    @return [(x * m) land 0x3fffff]. *)
let scale_masked (m : int) (x : int) : int = (x * m) land 0x3fffff

(** Arity-1 stage constructor returning an explicit arity-2 closure to exercise over-application [f x y z].
    @param seed Outer stage configuration integer.
    @return Two-argument closure computing a linear combination with [seed]. *)
let make_over_stage (seed : int) : int -> int -> int =
  let base = (seed * 17) + 9 in
  fun (x : int) (y : int) -> base + (x * 5) - (y * 2)

(** Builds and dispatches 16-entry arrays of partially applied 2-, 3-, and 4-argument curried combinators.
    @return Deterministic checksum across unary and binary 16-entry combinator dispatch tables. *)
let test_sixteen_entry_combinator_arrays () : int =
  let unary_table : (int -> int) array =
    Array.init 16 (fun slot ->
      match slot mod 4 with
      | 0 -> compose (add_offset (slot + 3)) (scale_masked ((slot land 3) + 2))
      | 1 ->
          let step_fn = fold_step (fun a b -> (a + b) land 0x3fffff) (slot + 1) (slot * 10) in
          step_fn
      | 2 ->
          let f_inner = compose (scale_masked 3) (add_offset slot) in
          fun v -> pipe (pipe v f_inner) (add_offset 7)
      | _ ->
          compose
            (fold_step (fun a b -> (a lxor b) land 0x3fffff) ((slot land 7) + 1) 19)
            (add_offset (slot * 2)))
  in
  let binary_table : (int -> int -> int) array =
    Array.init 16 (fun slot ->
      if (slot land 1) = 0 then
        fold_step (fun a b -> (a + b + slot) land 0x3fffff) ((slot land 3) + 1)
      else
        fold_step (fun a b -> ((a lxor b) + slot) land 0x3fffff) ((slot land 5) + 2))
  in
  let acc = ref 13 in
  for round = 0 to 63 do
    let idx = round land 15 in
    let u = unary_table.(idx) (!acc land 0xfff) in
    let b = binary_table.(idx) u (round + 1) in
    acc := (!acc + u + b) land 0x3fffffff
  done;
  !acc

(** Exercises over-application where an arity-1 function returns an arity-2 closure applied as [f x y z].
    @return Deterministic sum of direct, opaque, and array-dispatched over-applications. *)
let test_over_application () : int =
  let direct = make_over_stage 4 10 3 in
  let opaque_fn = Sys.opaque_identity make_over_stage in
  let via_opaque = opaque_fn 7 12 5 in
  let builders : (int -> int -> int -> int) array =
    Array.init 16 (fun idx ->
      if (idx land 1) = 0 then make_over_stage
      else fun s ->
        let k = (s * 11) + idx in
        fun a b -> k + (a * 3) + b)
  in
  let loop_sum = ref 0 in
  for i = 0 to 31 do
    let f = builders.(i land 15) in
    loop_sum := !loop_sum + f (i + 1) (i * 2) (i land 7)
  done;
  direct + via_opaque + !loop_sum

(** Allocates closures capturing heap records and lists, forces [Gc.minor ()] and [Gc.full_major ()],
    and verifies all captured environments remain intact across collection cycles.
    @return Deterministic checksum over post-GC closure invocations. *)
let test_gc_live_captured_closures () : int =
  let closures : (int -> int) array =
    Array.init 16 (fun slot ->
      let env : captured_env =
        {
          label = "env_" ^ string_of_int slot;
          weights = [ slot + 1; (slot * 2) + 3; (slot * 3) + 5; (slot * 5) + 7 ];
          bias = (slot * 19) + 100;
        }
      in
      let extra_spine = List.init ((slot land 3) + 2) (fun k -> k + slot + 10) in
      fun (input : int) ->
        let w_sum = List.fold_left ( + ) 0 env.weights in
        let e_sum = List.fold_left ( + ) 0 extra_spine in
        String.length env.label + env.bias + w_sum + e_sum + (input * (slot + 1)))
  in
  (* Churn transient minor-heap blocks, force minor + full major collections, then invoke closures. *)
  for turn = 1 to 200 do
    let transient = List.init 8 (fun k -> (turn + k, "tmp_" ^ string_of_int k)) in
    ignore (Sys.opaque_identity transient);
    if turn = 50 || turn = 150 then Gc.minor ();
    if turn = 100 then Gc.full_major ()
  done;
  Gc.minor ();
  Gc.full_major ();
  let total = ref 0 in
  for slot = 0 to 15 do
    total := !total + closures.(slot) (slot + 5)
  done;
  !total

(** Entry point running all curried combinator dispatch, over-application, and GC closure tests. *)
let () =
  let comb_sum = test_sixteen_entry_combinator_arrays () in
  let over_sum = test_over_application () in
  let gc_sum = test_gc_live_captured_closures () in
  Printf.printf "comb=%d over=%d gc=%d" comb_sum over_sum gc_sum;
  print_newline ()
