(** Phase 5 LIT regression: built-in `[@@deriving show, eq, ord, hash, make, sexp_of_lite, yojson_of_lite]`. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/01-lexical-and-syntax.md#attributes-and-extension-nodes
   RUN: rm -rf %t.dir && mkdir -p %t.dir
   RUN: %olang %s -o %t.dir/derive_app.exe
   RUN: %t.dir/derive_app.exe | %FileCheck %s
*)

(* CHECK: eq_same=true eq_diff=false cmp_lt=true
   CHECK: show_ok=true sexp_ok=true json_ok=true hash_det=true
*)

(** Record type exercising all 7 built-in derivers including `make` with `[@default]` and `option`. *)
type endpoint = {
  host : string;
  port : int [@default 8080];
  note : string option;
}
[@@deriving show, eq, ord, hash, make, sexp_of_lite, yojson_of_lite]

(** Parametric algebraic data type exercising polymorphic deriver dictionary passing. *)
type 'a packet =
  | Empty
  | Payload of 'a * endpoint
[@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]

(** Entrypoint verifying derived constructors, equality, ordering, hashing, formatting, S-exp, and JSON. *)
let () =
  let e1 = make_endpoint ~host:"localhost" () in
  let e2 = make_endpoint ~host:"localhost" ~port:9090 ~note:"tls" () in
  let p1 = Payload (7, e1) in
  let p2 = Payload (7, make_endpoint ~host:"localhost" ()) in
  let p3 = Payload (9, e2) in
  let eq_same = equal_packet Int.equal p1 p2 in
  let eq_diff = equal_packet Int.equal p1 p3 in
  let cmp_lt = compare_packet Int.compare p1 p3 < 0 in
  let shown = show_packet (fun fmt n -> Format.fprintf fmt "%d" n) p3 in
  let sexp = sexp_of_packet string_of_int p3 in
  let json = yojson_of_packet string_of_int p3 in
  let h1 = hash_packet Hashtbl.hash p1 in
  let h2 = hash_packet Hashtbl.hash p2 in
  Printf.printf "eq_same=%b eq_diff=%b cmp_lt=%b\n" eq_same eq_diff cmp_lt;
  Printf.printf "show_ok=%b sexp_ok=%b json_ok=%b hash_det=%b\n"
    (String.length shown > 10)
    (String.length sexp > 10)
    (String.length json > 10)
    (h1 = h2)
