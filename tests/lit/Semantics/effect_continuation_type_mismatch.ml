(** Clean-room negative semantic test: effect continuation resume type mismatch. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/06-effects-and-fibers.md#deep-and-shallow-handlers
   RUN: %olang_test check-errors --mode oracle %s
   RUN: %olang_test check-errors --mode fc1 --compiler-bin %olang_fc1 %s
*)

type _ Effect.t += AskInt : int Effect.t

let bad_handler () =
  Effect.Deep.match_with
    (fun () -> Effect.perform AskInt)
    ()
    {
      retc = (fun n -> n);
      exnc = raise;
      effc =
        (fun (type a) (eff : a Effect.t) ->
          match eff with
          (* ERROR@+1: string is not compatible with type int *)
          | AskInt -> Some (fun (k : (a, _) Effect.Deep.continuation) -> Effect.Deep.continue k "not_an_int")
          | _ -> None);
    }
