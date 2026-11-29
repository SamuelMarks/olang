(** Clean-room conformance suite: width and depth object/class subtyping coercions (`:>`). *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/05-objects-and-classes.md#objects-and-method-dispatch
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

class type base_shape = object
  method kind : string
  method bounds : int * int
end

class type rich_node = object
  method kind : string
  method bounds : int * int
  method child : rich_node option
  method extra_tag : int
end

class type base_node = object
  method kind : string
  method bounds : int * int
  method child : base_shape option
end

let rec make_node (k : string) (w : int) (c : rich_node option) : rich_node =
  object
    method kind = k
    method bounds = (w, w * 2)
    method child = c
    method extra_tag = w + 100
  end

let () =
  let leaf = make_node "leaf" 3 None in
  let parent = make_node "parent" 8 (Some leaf) in
  (* Simultaneous width + covariant depth coercion across nested `option` method return type! *)
  let coerced_base : base_node = (parent :> base_node) in
  let shapes : base_shape list = [ (leaf :> base_shape); (parent :> base_shape) ] in
  let child_kind =
    match coerced_base#child with
    | None -> "none"
    | Some s -> s#kind
  in
  let sum_w = List.fold_left (fun acc (s : base_shape) -> acc + fst s#bounds) 0 shapes in
  print_endline (Printf.sprintf "parent=%s child=%s sum=%d" coerced_base#kind child_kind sum_w)
