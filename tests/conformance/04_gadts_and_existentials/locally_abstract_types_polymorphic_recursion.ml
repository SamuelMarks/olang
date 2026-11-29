(** Clean-room conformance suite: `(type a)` locally abstract types with local modules/exns. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/03-gadts-and-polymorphic-variants.md#generalized-algebraic-data-types
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let find_via_local_exn (type a) (pred : a -> bool) (items : a list) : a option =
  let module M = struct
    exception Found of a
  end in
  try
    List.iter (fun x -> if pred x then raise (M.Found x)) items;
    None
  with M.Found hit -> Some hit

let () =
  let r_int = find_via_local_exn (fun n -> n mod 7 = 0) [3; 5; 14; 21] in
  let r_str = find_via_local_exn (fun s -> String.length s = 4) ["a"; "bb"; "four"] in
  let r_miss = find_via_local_exn (fun n -> n < 0) [1; 2; 3] in
  print_endline
    (Printf.sprintf "%d %s %b"
       (Option.value ~default:(-1) r_int)
       (Option.value ~default:"none" r_str)
       (r_miss = None))
