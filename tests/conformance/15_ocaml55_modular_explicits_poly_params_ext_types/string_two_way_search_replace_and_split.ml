(** Clean-room conformance suite: OCaml 5.5 two-way `String` search, replace, split, and affixes. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/09-stdlib-and-system-libraries.md#core-primitives-and-two-way-string-algorithms
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let drop_prefix ~(prefix : string) (s : string) : string option =
  if String.starts_with ~prefix s then
    let plen = String.length prefix in
    Some (String.sub s plen (String.length s - plen))
  else None

let drop_suffix ~(suffix : string) (s : string) : string option =
  if String.ends_with ~suffix s then
    let slen = String.length suffix in
    Some (String.sub s 0 (String.length s - slen))
  else None

let cut_affix ~(prefix : string) ~(suffix : string) (s : string) : string option =
  match drop_prefix ~prefix s with
  | None -> None
  | Some rest -> drop_suffix ~suffix rest

let opt_int (o : int option) : string =
  match o with None -> "none" | Some i -> string_of_int i

let opt_str (o : string option) : string =
  match o with None -> "none" | Some s -> s

let opt_pair (o : (string * string) option) : string =
  match o with None -> "none" | Some (a, b) -> a ^ "|" ^ b

let () =
  let hay = "zzababa_aba_ababa" in
  let f_first = String.find_first ~sub:"aba" hay in
  let f_from = String.find_first ~start:3 ~sub:"aba" hay in
  let f_last = String.find_last ~sub:"aba" hay in
  let f_miss = String.find_first ~sub:"xyz" hay in
  let f_all_rev =
    String.find_all ~sub:"aba" (fun idx acc -> idx :: acc) hay []
  in
  let has_inc = String.includes ~affix:"_aba_" hay in

  let src = "aa::bb::aa::cc" in
  let r_first = String.replace_first ~sub:"aa" ~by:"XX" src in
  let r_last = String.replace_last ~sub:"aa" ~by:"YY" src in
  let r_all = String.replace_all ~sub:"aa" ~by:"Z" src in

  let sp_first = String.split_first ~sep:"::" src in
  let sp_last = String.split_last ~sep:"::" src in
  let sp_all = String.split_all ~sep:"::" "::a::b::" in

  let cut_ok = cut_affix ~prefix:"<<" ~suffix:">>" "<<payload>>" in
  let cut_bad = cut_affix ~prefix:"<<" ~suffix:">>" "<<a>" in
  let dp_ok = drop_prefix ~prefix:"mod_" "mod_kernel" in
  let ds_ok = drop_suffix ~suffix:".ml" "driver.ml" in

  let idxs = String.concat "," (List.map string_of_int (List.rev f_all_rev)) in
  let parts = String.concat "/" sp_all in
  print_endline
    (opt_int f_first ^ " " ^ opt_int f_from ^ " " ^ opt_int f_last ^ " "
   ^ opt_int f_miss ^ " [" ^ idxs ^ "] "
   ^ (if has_inc then "true" else "false")
   ^ " " ^ r_first ^ " " ^ r_last ^ " " ^ r_all ^ " "
   ^ opt_pair sp_first ^ " " ^ opt_pair sp_last ^ " [" ^ parts ^ "] "
   ^ opt_str cut_ok ^ " " ^ opt_str cut_bad ^ " "
   ^ opt_str dp_ok ^ " " ^ opt_str ds_ok)
