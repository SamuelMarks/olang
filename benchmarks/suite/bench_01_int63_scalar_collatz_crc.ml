(** Clean-room benchmark 01: bounded 63-bit Collatz trajectory length and IEEE 802.3 CRC-32 bit mixing. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)

(** Counts bounded 63-bit Collatz steps from [n] down toward [1] within [budget] transitions.
    @param n positive 63-bit starting integer.
    @param steps accumulated step counter.
    @param budget remaining step fuel guaranteeing termination.
    @return total Collatz steps taken before reaching [1] or exhausting [budget]. *)
let rec collatz_steps (n : int) (steps : int) (budget : int) : int =
  if n <= 1 || budget = 0 then steps
  else if (n land 1) = 0 then
    (collatz_steps [@tailcall]) (n lsr 1) (steps + 1) (budget - 1)
  else
    (collatz_steps [@tailcall]) ((3 * n) + 1) (steps + 1) (budget - 1)

(** Folds 8 bits of one byte into an unsigned 32-bit IEEE 802.3 CRC-32 (`0xedb8_8320`) state word.
    @param bit current bit index in `0..8`.
    @param crc 32-bit masked CRC state word.
    @return updated 32-bit masked CRC state word after 8 polynomial shifts. *)
let rec crc32_bits (bit : int) (crc : int) : int =
  if bit = 8 then crc
  else
    let next_crc =
      if (crc land 1) <> 0 then (crc lsr 1) lxor 0xedb8_8320
      else crc lsr 1
    in
    (crc32_bits [@tailcall]) (bit + 1) next_crc

(** Mixes a single byte [byte_v] into [crc] via IEEE 802.3 reflected polynomial `0xedb8_8320`.
    @param crc current 32-bit CRC accumulator.
    @param byte_v low-8-bit payload byte.
    @return updated 32-bit CRC accumulator. *)
let crc32_byte (crc : int) (byte_v : int) : int =
  crc32_bits 0 ((crc lxor (byte_v land 0xff)) land 0xffff_ffff)

(** Runs [fuel] coupled Collatz-trajectory and two-byte CRC-32 rounds without heap allocation.
    @param fuel remaining outer loop iterations.
    @param crc running 32-bit CRC register.
    @param acc running 60-bit mixed scalar checksum.
    @return final deterministic 60-bit checksum combining [crc] and [acc]. *)
let rec collatz_crc_reduce (fuel : int) (crc : int) (acc : int) : int =
  if fuel = 0 then ((crc lxor 0xffff_ffff) + acc) land 0x3fff_ffff_ffff_ffff
  else
    let start = ((fuel lxor (crc land 0x3ffff)) land 0x7ffff) + 1 in
    let steps = collatz_steps start 0 48 in
    let crc1 = crc32_byte crc (steps lxor (fuel land 0xff)) in
    let crc2 = crc32_byte crc1 ((steps lsr 3) lxor ((fuel lsr 8) land 0xff)) in
    let next_acc = (acc + steps + (crc2 land 0x3fff_ffff)) land 0x3fff_ffff_ffff_ffff in
    (collatz_crc_reduce [@tailcall]) (fuel - 1) crc2 next_acc

let () =
  let ans = collatz_crc_reduce 400_000 0xffff_ffff 0x5a5a_5a5a in
  print_int ans;
  print_newline ()
