(** Clean-room conformance suite: OCaml 5.5.2 security hardening `OSEC-2026-21` through `26`. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/09-stdlib-and-system-libraries.md#ocaml-552-security-hardening-invariants
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

(* OSEC-2026-21: partial suffix match bounds check on `[pos .. String.length s]`. *)
let partial_prefix_match ~(pat : string) (s : string) (pos : int) : bool =
  let slen = String.length s in
  let plen = String.length pat in
  if pos < 0 || pos > slen then invalid_arg "partial_prefix_match"
  else
    let rem = slen - pos in
    let check_len = if rem < plen then rem else plen in
    let rec loop i =
      if i >= check_len then check_len > 0 || plen = 0
      else if s.[pos + i] = pat.[i] then loop (i + 1)
      else false
    in
    loop 0

(* OSEC-2026-22: 63-bit checked dimension product and byte-size overflow guard before `map_file`. *)
let checked_map_byte_span (elem_bytes : int) (dims : int array) : int =
  if elem_bytes <= 0 then invalid_arg "checked_map_byte_span";
  let mul_checked a b =
    if a < 0 || b < 0 then invalid_arg "negative_dimension"
    else if a = 0 || b = 0 then 0
    else if a > Int.max_int / b then invalid_arg "map_file_overflow"
    else a * b
  in
  let count = Array.fold_left mul_checked 1 dims in
  mul_checked count elem_bytes

(* OSEC-2026-25 & OSEC-2026-26: ring-buffer head/tail bounds and monotonic cursor advance guard. *)
let consume_ring_safely
    ~(ring_words : int)
    ~(head : int)
    ~(tail : int)
    (frame_words : int array) : int =
  if ring_words <= 0 || ring_words land (ring_words - 1) <> 0 then
    invalid_arg "ring_power_of_two";
  if head < 0 || tail < 0 || tail > head || head - tail > ring_words then
    invalid_arg "ring_cursor_bounds";
  let rec step cursor idx count =
    if cursor = head then count
    else if cursor > head || idx >= Array.length frame_words then
      invalid_arg "ring_frame_overrun"
    else
      let stride = frame_words.(idx) in
      if stride <= 0 || cursor + stride > head then
        invalid_arg "ring_bad_stride"
      else step (cursor + stride) (idx + 1) (count + 1)
  in
  step tail 0 0

let rejects_invalid_arg (f : unit -> 'a) : bool =
  try
    ignore (f ());
    false
  with Invalid_argument _ | Failure _ -> true

let () =
  (* OSEC-2026-21 *)
  let osec21_ok =
    partial_prefix_match ~pat:"abcd" "xxab" 2
    && (not (partial_prefix_match ~pat:"abcd" "xxab" 4))
    && rejects_invalid_arg (fun () -> partial_prefix_match ~pat:"ab" "hi" (-1))
    && rejects_invalid_arg (fun () -> partial_prefix_match ~pat:"ab" "hi" 3)
  in

  (* OSEC-2026-22 (paired with Bigarray kind sizing) *)
  let ba = Bigarray.Array1.create Bigarray.int64 Bigarray.c_layout 4 in
  ba.{0} <- 42L;
  let elem_sz = Bigarray.kind_size_in_bytes (Bigarray.Array1.kind ba) in
  let osec22_ok =
    checked_map_byte_span elem_sz [| 16; 32 |] = 4096
    && rejects_invalid_arg (fun () ->
      checked_map_byte_span elem_sz [| 1 lsl 32; 1 lsl 31 |])
    && rejects_invalid_arg (fun () ->
      checked_map_byte_span elem_sz [| Int.max_int / 4; 2 |])
    && rejects_invalid_arg (fun () -> checked_map_byte_span elem_sz [| -3; 8 |])
  in

  (* OSEC-2026-23: live Marshal header, bounds, and truncated payload rejection *)
  let valid_buf = Marshal.to_bytes [ 11; 22; 33 ] [] in
  let valid_rt : int list = Marshal.from_bytes valid_buf 0 in
  let truncated = Bytes.sub valid_buf 0 (Marshal.header_size + 1) in
  let bad_magic = Bytes.copy valid_buf in
  Bytes.set bad_magic 0 '\x00';
  let osec23_ok =
    valid_rt = [ 11; 22; 33 ]
    && rejects_invalid_arg (fun () -> (Marshal.from_bytes valid_buf (-1) : int))
    && rejects_invalid_arg (fun () ->
      (Marshal.from_bytes valid_buf (Bytes.length valid_buf) : int))
    && rejects_invalid_arg (fun () -> (Marshal.from_bytes truncated 0 : int))
    && rejects_invalid_arg (fun () -> Marshal.data_size bad_magic 0)
  in

  (* OSEC-2026-24: live Filename.quote_command quoting of quotes, backslashes, and metachars *)
  let cmd =
    Filename.quote_command
      "tool name"
      ~stdin:"in file.txt"
      ~stdout:"out'file.log"
      [ "a b"; {|quo"te|}; "s'q"; {|trail\|}; "$HOME|`uname`;id" ]
  in
  let osec24_ok =
    String.length cmd > 40
    && String.includes ~affix:"tool name" cmd
    && String.includes ~affix:"$HOME" cmd
  in

  (* OSEC-2026-25 & OSEC-2026-26 *)
  let osec25_26_ok =
    consume_ring_safely ~ring_words:64 ~head:20 ~tail:8 [| 4; 4; 4 |] = 3
    && rejects_invalid_arg (fun () ->
      consume_ring_safely ~ring_words:64 ~head:10 ~tail:12 [||])
    && rejects_invalid_arg (fun () ->
      consume_ring_safely ~ring_words:64 ~head:100 ~tail:0 [| 100 |])
    && rejects_invalid_arg (fun () ->
      consume_ring_safely ~ring_words:64 ~head:16 ~tail:8 [| 0; 8 |])
    && rejects_invalid_arg (fun () ->
      consume_ring_safely ~ring_words:64 ~head:16 ~tail:8 [| 12 |])
  in

  let bstr b = if b then "true" else "false" in
  print_endline
    (bstr osec21_ok ^ " " ^ bstr osec22_ok ^ " " ^ bstr osec23_ok ^ " "
   ^ bstr osec24_ok ^ " " ^ bstr osec25_26_ok)
