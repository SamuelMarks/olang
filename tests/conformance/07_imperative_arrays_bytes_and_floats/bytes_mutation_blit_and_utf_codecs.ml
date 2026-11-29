(** Clean-room conformance suite: `Bytes` mutation, overlapping `blit`, integer endians, and UTF-8. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#scalar-and-arithmetic-semantics
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let () =
  let buf = Bytes.of_string "abcdefgh" in
  (* Overlapping in-place blit shifting bytes right by 2 positions. *)
  Bytes.blit buf 0 buf 2 5;
  let shifted = Bytes.to_string buf in

  let raw = Bytes.create 16 in
  Bytes.fill raw 0 16 '\x00';
  Bytes.set_int64_le raw 0 0x0102_0304_0506_0708L;
  let b0 = Char.code (Bytes.get raw 0) in
  let b7 = Char.code (Bytes.get raw 7) in
  let roundtrip_i64 = Bytes.get_int64_le raw 0 in

  let utf_buf = Bytes.create 8 in
  let n1 = Bytes.set_utf_8_uchar utf_buf 0 (Uchar.of_int 0x03BB) in
  let n2 = Bytes.set_utf_8_uchar utf_buf n1 (Uchar.of_int 0x1F680) in
  let d1 = Bytes.get_utf_8_uchar utf_buf 0 in
  let d2 = Bytes.get_utf_8_uchar utf_buf n1 in
  assert (Uchar.utf_decode_is_valid d1 && Uchar.utf_decode_is_valid d2);
  let u1 = Uchar.to_int (Uchar.utf_decode_uchar d1) in
  let u2 = Uchar.to_int (Uchar.utf_decode_uchar d2) in
  print_endline
    (Printf.sprintf "%s %d %d %Ld %d %x %x" shifted b0 b7 roundtrip_i64 (n1 + n2) u1 u2)
