(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Std_exit] — invokes {!Stdlib.do_at_exit}
    upon completion of all user module initializers. *)

let () = Stdlib.do_at_exit ()
