(** Wave 6 differential conformance: OCaml 5.5 `Complex`, `Type.Id`, nominal `Seq`, `[@tail_mod_cons]`, and float records. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#ocaml-552-codegen-and-gc-invariants
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

(** Flat all-float 3D vector record exercising `Double_array_tag` (`254`) unboxed representation. *)
type vec3 = {
  x : float;
  y : float;
  z : float;
}

(** Computes squared Euclidean norm of [v]. *)
let norm2_vec3 (v : vec3) : float =
  (v.x *. v.x) +. (v.y *. v.y) +. (v.z *. v.z)

(** Tail-modulo-cons list mapper running in $O(1)$ call-stack space. *)
let[@tail_mod_cons] rec tmc_map_inc (xs : int list) : int list =
  match xs with
  | [] -> []
  | h :: tl -> (h + 1) :: tmc_map_inc tl

(** Builds `[0; 1; ...; n - 1]` tail-recursively. *)
let build_range (n : int) : int list =
  let rec loop (i : int) (acc : int list) : int list =
    if i < 0 then acc else loop (i - 1) (i :: acc)
  in
  loop (n - 1) []

(** Exercises `Type.Id.provably_equal` witness extraction. *)
let cast_via_type_id (type a b) (ka : a Type.Id.t) (kb : b Type.Id.t) (v : a) : b option =
  match Type.Id.provably_equal ka kb with
  | Some Type.Equal -> Some v
  | None -> None

(** Entrypoint comparing `olang` vs `ocamlopt 5.5.2`. *)
let () =
  let v = { x = 1.5; y = 2.0; z = 2.5 } in
  let z1 = { Complex.re = 3.0; im = 4.0 } in
  let z2 = Complex.mul z1 (Complex.conj z1) in
  let mapped = tmc_map_inc (build_range 2000) in
  let sum_tmc = List.fold_left ( + ) 0 mapped in
  let seq_sum =
    Seq.ints 1
    |> Seq.take 10
    |> Seq.filter (fun k -> k mod 2 = 0)
    |> Seq.fold_left ( + ) 0
  in
  let id_int : int Type.Id.t = Type.Id.make () in
  let id_str : string Type.Id.t = Type.Id.make () in
  let eq_hit = match cast_via_type_id id_int id_int 77 with Some n -> n | None -> -1 in
  let eq_miss = match cast_via_type_id id_int id_str 77 with Some _ -> "bad" | None -> "none" in
  let dist = String.edit_distance "kitten" "sitting" in
  let first_cut =
    match String.split_first ~sep:"::" "Stdlib::String::sub" with
    | Some (a, b) -> a ^ "|" ^ b
    | None -> "none"
  in
  Printf.printf "vec=%.2f complex=%.1f tmc=%d seq=%d ty=%d/%s dist=%d cut=%s\n"
    (norm2_vec3 v) z2.Complex.re sum_tmc seq_sum eq_hit eq_miss dist first_cut
