(** Clean-room benchmark 04: IEEE-754 floating-point harmonic coupled-oscillator simulation. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)

let body_count : int = 32

let init_positions () : float array =
  Array.init body_count (fun i -> Float.of_int (i + 1) *. 0.125)

let init_velocities () : float array =
  Array.init body_count (fun i -> Float.of_int ((i mod 7) - 3) *. 0.05)

let advance (pos : float array) (vel : float array) (dt : float) : unit =
  for i = 0 to body_count - 1 do
    let xi = pos.(i) in
    let dv = ref 0.0 in
    for j = 0 to body_count - 1 do
      if i <> j then (
        let dx = pos.(j) -. xi in
        let dist2 = (dx *. dx) +. 0.25 in
        dv := !dv +. (dx /. dist2))
    done;
    vel.(i) <- (vel.(i) *. 0.9999) +. (!dv *. dt)
  done;
  for i = 0 to body_count - 1 do
    pos.(i) <- pos.(i) +. (vel.(i) *. dt)
  done

let () =
  let pos = init_positions () in
  let vel = init_velocities () in
  for _ = 1 to 2_500 do
    advance pos vel 0.001
  done;
  let energy = ref 0.0 in
  for i = 0 to body_count - 1 do
    energy := !energy +. (pos.(i) *. pos.(i)) +. (vel.(i) *. vel.(i))
  done;
  let scaled = Int.of_float (!energy *. 1000.0) in
  print_int scaled;
  print_newline ()
