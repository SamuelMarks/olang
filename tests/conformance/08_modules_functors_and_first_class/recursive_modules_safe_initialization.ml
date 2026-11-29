(** Clean-room conformance suite: `module rec` safe closure knots and `Undefined_recursive_module`. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/04-modules-and-functors.md#recursive-and-first-class-modules
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

module rec Even : sig
  val check : int -> bool
end = struct
  let check n = if n = 0 then true else Odd.check (n - 1)
end

and Odd : sig
  val check : int -> bool
end = struct
  let check n = if n = 0 then false else Even.check (n - 1)
end

let trap_ill_founded_cycle () : bool =
  try
    let module M = struct
      module rec BadA : sig
        val f : int -> int
        val v : int
      end = struct
        let f x = x + 1
        let v = BadB.f 10
      end

      and BadB : sig
        val f : int -> int
      end = struct
        (* Calling `BadA.f` while `BadA` is still evaluating `v` triggers `Undefined_recursive_module`! *)
        let init = BadA.f 0
        let f x = x + init
      end
    end in
    ignore M.BadA.v;
    false
  with Undefined_recursive_module _ -> true

let () =
  assert (Even.check 24 && not (Odd.check 24));
  assert (Odd.check 19 && not (Even.check 19));
  let trapped = trap_ill_founded_cycle () in
  print_endline (Printf.sprintf "even24=%b odd19=%b trapped=%b" (Even.check 24) (Odd.check 19) trapped)
