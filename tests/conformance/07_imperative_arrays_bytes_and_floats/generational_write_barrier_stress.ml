(** Clean-room conformance suite: generational write barrier stress across minor/major GC. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#flat-float-arrays-and-generational-write-barriers
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type payload = {
  id : int;
  label : string;
  pair : int * int;
}

let () =
  let slots : payload option array = Array.make 64 None in
  let anchor_ref : payload list ref = ref [] in
  (* Promote `slots` and `anchor_ref` to the major heap before mutating them. *)
  Gc.minor ();
  Gc.full_major ();
  for i = 0 to 63 do
    let fresh = { id = i * 3; label = Printf.sprintf "item_%d" i; pair = (i, i + 100) } in
    (* Triggers `caml_modify` major-to-minor remembered-set barrier. *)
    slots.(i) <- Some fresh;
    anchor_ref := fresh :: !anchor_ref;
    if i mod 8 = 7 then Gc.minor ()
  done;
  Gc.minor ();
  Gc.full_major ();
  let array_sum =
    Array.fold_left
      (fun acc opt ->
        match opt with
        | None -> assert false
        | Some p ->
            let a, b = p.pair in
            assert (p.label = Printf.sprintf "item_%d" a);
            acc + p.id + a + b)
      0
      slots
  in
  let list_sum = List.fold_left (fun acc p -> acc + p.id) 0 !anchor_ref in
  print_endline (Printf.sprintf "%d %d" array_sum list_sum)
