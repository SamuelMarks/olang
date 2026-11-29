(** Clean-room conformance suite: OCaml 5.3 `Dynarray` growth, pop, capacity, truncate, and iteration. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/09-stdlib-and-system-libraries.md#ocaml-53-and-54-container-additions
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let () =
  let d : int Dynarray.t = Dynarray.create () in
  let init_empty = Dynarray.is_empty d && Dynarray.capacity d = 0 in

  for i = 1 to 10 do
    Dynarray.add_last d (i * 10)
  done;

  let popped1 = Dynarray.pop_last d in
  let popped2 = match Dynarray.pop_last_opt d with Some v -> v | None -> -1 in
  let len_after_pop = Dynarray.length d in

  Dynarray.ensure_capacity d 64;
  let cap_grown = Dynarray.capacity d >= 64 in

  Dynarray.truncate d 5;
  Dynarray.fit_capacity d;
  let fitted_exact = Dynarray.capacity d = 5 && Dynarray.length d = 5 in

  Dynarray.set d 2 999;
  let sum = Dynarray.fold_left ( + ) 0 d in

  let resize_caught =
    try
      Dynarray.iter (fun x -> if x = 999 then Dynarray.add_last d 1) d;
      false
    with Invalid_argument _ -> true
  in

  let empty_pop_opt =
    let e = Dynarray.create () in
    Dynarray.pop_last_opt e = None
  in
  let bstr b = if b then "true" else "false" in

  print_endline
    ("empty=" ^ bstr init_empty
   ^ " p1=" ^ string_of_int popped1
   ^ " p2=" ^ string_of_int popped2
   ^ " len=" ^ string_of_int len_after_pop
   ^ " cap=" ^ bstr cap_grown
   ^ " fit=" ^ bstr fitted_exact
   ^ " sum=" ^ string_of_int sum
   ^ " guard=" ^ bstr resize_caught
   ^ " epop=" ^ bstr empty_pop_opt)
