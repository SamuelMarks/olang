(** Clean-room conformance suite: 3-level nested effect forwarding across parent fiber links. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/06-effects-and-fibers.md#deep-and-shallow-handlers
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type _ Effect.t +=
  | OuterEff : int -> int Effect.t
  | MidEff : int -> int Effect.t
  | InnerEff : int -> int Effect.t

let () =
  let res =
    Effect.Deep.try_with
      (fun () ->
        1
        + Effect.Deep.try_with
            (fun () ->
              10
              + Effect.Deep.try_with
                  (fun () ->
                    let a = Effect.perform (InnerEff 2) in
                    let b = Effect.perform (MidEff 3) in
                    let c = Effect.perform (OuterEff 4) in
                    a + b + c)
                  ()
                  {
                    effc =
                      (fun (type x) (eff : x Effect.t) ->
                        match eff with
                        | InnerEff n ->
                            Some
                              (fun (k : (x, int) Effect.Deep.continuation) ->
                                Effect.Deep.continue k (n * 100))
                        | _ -> None);
                  })
            ()
            {
              effc =
                (fun (type x) (eff : x Effect.t) ->
                  match eff with
                  | MidEff n ->
                      Some
                        (fun (k : (x, int) Effect.Deep.continuation) ->
                          Effect.Deep.continue k (n * 1000))
                  | _ -> None);
            })
      ()
      {
        effc =
          (fun (type x) (eff : x Effect.t) ->
            match eff with
            | OuterEff n ->
                Some
                  (fun (k : (x, int) Effect.Deep.continuation) ->
                    Effect.Deep.continue k (n * 10000))
            | _ -> None);
      }
  in
  print_endline (Printf.sprintf "%d" res)
