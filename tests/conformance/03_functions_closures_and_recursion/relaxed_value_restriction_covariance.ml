(** Clean-room conformance suite: Garrigue relaxed value restriction on covariant positions. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#polymorphism-and-value-restriction
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type +'a producer = Producer of (unit -> 'a list)

let make_empty_list () = []
let generalized_covariant = make_empty_list ()
let generalized_producer = (fun () -> Producer (fun () -> [])) ()

let () =
  let ints : int list = 1 :: generalized_covariant in
  let strs : string list = "ok" :: generalized_covariant in
  let (Producer p_int) : int producer = generalized_producer in
  let (Producer p_str) : string producer = generalized_producer in
  print_endline
    (Printf.sprintf "%d %d %d %d"
       (List.length ints)
       (List.length strs)
       (List.length (p_int ()))
       (List.length (p_str ())))
