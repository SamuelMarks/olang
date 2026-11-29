(** Clean-room conformance suite: predefined standard exceptions parity. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#pattern-matching-compilation-and-exhaustiveness
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let classify_exn f =
  try
    ignore (f ());
    "none"
  with
  | Not_found -> "not_found"
  | Invalid_argument s -> "invalid:" ^ s
  | Failure s -> "failure:" ^ s
  | Match_failure (_, _, _) -> "match_failure"
  | Assert_failure (_, _, _) -> "assert_failure"
  | Division_by_zero -> "div_zero"
  | Out_of_memory -> "oom"

let () =
  let results =
    [
      classify_exn (fun () -> raise Not_found);
      classify_exn (fun () -> invalid_arg "bounds");
      classify_exn (fun () -> failwith "bad");
      classify_exn (fun () -> raise (Match_failure ("f.ml", 1, 0)));
      classify_exn (fun () -> assert false);
      classify_exn (fun () -> 1 / (Sys.opaque_identity 0));
      classify_exn (fun () -> raise Out_of_memory);
    ]
  in
  print_endline (String.concat "|" results)
