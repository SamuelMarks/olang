(** Clean-room conformance suite: `Effect.Deep.try_with` handling effects with identity return. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/06-effects-and-fibers.md#deep-and-shallow-handlers
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type _ Effect.t +=
  | Lookup : string -> int Effect.t
  | Emit : int -> unit Effect.t

let () =
  let acc = ref 0 in
  let direct_val =
    Effect.Deep.try_with
      (fun () ->
        let a = Effect.perform (Lookup "alpha") in
        let b = Effect.perform (Lookup "beta") in
        Effect.perform (Emit (a + b));
        (a * 10) + b)
      ()
      {
        effc =
          (fun (type c) (eff : c Effect.t) ->
            match eff with
            | Lookup key ->
                Some
                  (fun (k : (c, _) Effect.Deep.continuation) ->
                    let v = String.length key in
                    Effect.Deep.continue k v)
            | Emit n ->
                Some
                  (fun (k : (c, _) Effect.Deep.continuation) ->
                    acc := !acc + n;
                    Effect.Deep.continue k ())
            | _ -> None);
      }
  in
  let pure_val =
    Effect.Deep.try_with (fun () -> 777) () { effc = (fun _ -> None) }
  in
  print_endline (Printf.sprintf "direct=%d acc=%d pure=%d" direct_val !acc pure_val)
