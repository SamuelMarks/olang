(** Clean-room conformance suite: `Fun.protect ~finally`, reraise, and `Finally_raised`. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/06-effects-and-fibers.md#one-shot-linearity-and-discontinue
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

exception WorkFailed of int
exception CleanupFailed of string

let () =
  let log = Buffer.create 32 in
  let v_ok =
    Fun.protect
      ~finally:(fun () -> Buffer.add_string log "fin1;")
      (fun () ->
        Buffer.add_string log "body1;";
        42)
  in
  let caught_work =
    try
      Fun.protect
        ~finally:(fun () -> Buffer.add_string log "fin2;")
        (fun () -> raise (WorkFailed 7))
    with WorkFailed n -> n
  in
  let caught_finally =
    try
      Fun.protect
        ~finally:(fun () -> raise (CleanupFailed "cleanup"))
        (fun () -> raise (WorkFailed 9))
    with Fun.Finally_raised (CleanupFailed s) -> s
  in
  print_endline (Printf.sprintf "%d %d %s %s" v_ok caught_work caught_finally (Buffer.contents log))
