(** Clean-room conformance suite: diamond multiple inheritance and `super` method delegation. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/05-objects-and-classes.md#classes-inheritance-and-functional-copy
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

class root =
  object
    method score = 10
    method path = "root"
  end

class left_branch =
  object
    inherit root as super_root
    method! score = super_root#score + 5
    method! path = super_root#path ^ "->L"
  end

class right_branch =
  object
    inherit root as super_root
    method! score = super_root#score * 2
    method! path = super_root#path ^ "->R"
  end

class diamond =
  object
    inherit left_branch as super_a
    inherit! right_branch as super_b
    method! score = super_a#score + super_b#score + 1
    method combined_path = super_a#path ^ "+" ^ super_b#path
  end

let () =
  let d = new diamond in
  print_endline (Printf.sprintf "score=%d path=%s comb=%s" d#score d#path d#combined_path)
